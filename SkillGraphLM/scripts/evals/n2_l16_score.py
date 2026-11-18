"""N2 / L16: per-token log-likelihood scoring of SkillSpan sentences and their rule-based paraphrases (forward passes only).

Passes (each resumable; DONE_<model>_<mode>.json marks completion; GPU python = the Stage 1 venv):
  base_raw          base Mistral-Small-3.1-24B (4-bit NF4, adapter DISABLED), BOS + raw sentence text, no prompt
  adapter_raw       base + the anchor LoRA adapter, same inputs                      (positive control on TRAIN, specificity on dev/test)
  base_templated / adapter_templated   sentence scored INSIDE the anchor's training prompt (tokens of the sentence only);
                    paraphrasable rows only (secondary analysis)
Tokenisation never truncates (the stored tokenizer.json has a 512-token truncation setting); a sentence longer than MAX_LEN
aborts the run instead of being silently cut.  Output: artifacts/skillgraphlm/evals_gpu/l16_scores/<model>_<mode>.jsonl with
{"id","n_tokens_total","logprobs":[...scored tokens...],"truncated":false}.

  bash scripts/evals/gpu_n2_run.sh <gpu> scripts/evals/n2_l16_score.py [--smoke --limit 40]
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO_ROOT / "artifacts/skillgraphlm/evals_gpu"
INPUT = REPO_ROOT / "inputs/evals/research/L16_contamination/sentences.jsonl"
DEFAULT_ADAPTER = REPO_ROOT / "artifacts/skillgraphlm/mistral_lora/model"
MODEL_PATH = REPO_ROOT / "models/mistral-small-3.1-24b-instruct-2503"
MAX_LEN = 2048
MAX_BATCH_TOKENS = 6000
MAX_BATCH = 32


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(INPUT))
    ap.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    ap.add_argument("--models", nargs="+", default=["base", "adapter"])
    ap.add_argument("--modes", nargs="+", default=["raw", "templated"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--debug-tiny", action="store_true", help="CPU pipeline check with a tiny random Llama (same vocab); never a result")
    args = ap.parse_args()
    os.chdir(REPO_ROOT)
    sys.path.insert(0, str(REPO_ROOT / "src"))
    import numpy as np  # noqa: F401
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoTokenizer, BitsAndBytesConfig

    from skillgraphlm.extract.mistral_extractor import _ensure_chat_template, _load_model, _load_tokenizer, build_prompt_messages

    out = OUT_ROOT / ("smoke" if args.smoke or args.debug_tiny else "") / ("l16_scores_tiny" if args.debug_tiny else "l16_scores")
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in Path(args.input).read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.limit:
        keep = {r["pair_id"] for r in rows[: args.limit]}
        rows = [r for r in rows if r["pair_id"] in keep]
    print(f"{utc()} rows={len(rows)} smoke={args.smoke}", flush=True)
    todo = [(m, mo) for m in args.models for mo in args.modes
            if args.force or not (out / f"DONE_{m}_{mo}.json").exists()]
    if not todo:
        print("all passes done", flush=True)
        return
    tok = _load_tokenizer(AutoTokenizer, str(MODEL_PATH))
    _ensure_chat_template(tok, str(MODEL_PATH))
    tok.truncation_side = "right"
    t0 = time.perf_counter()
    if args.debug_tiny:
        class _Tiny(torch.nn.Module):  # adapter == base; only exercises tokenisation, batching, padding and offsets
            def __init__(self) -> None:
                super().__init__()
                torch.manual_seed(0)
                self.m = transformers.LlamaForCausalLM(transformers.LlamaConfig(
                    vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=4, max_position_embeddings=4096))

            def forward(self, **kw):  # noqa: ANN003, ANN201
                return self.m(**kw)

            def disable_adapter(self):  # noqa: ANN201
                return contextlib.nullcontext()
        model = _Tiny()
    else:
        model = _load_model(transformers, str(MODEL_PATH), {
            "quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16),
            "device_map": "auto", "trust_remote_code": True})
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    dev = next(model.parameters()).device
    print(f"{utc()} model+adapter loaded in {time.perf_counter() - t0:.0f}s alloc="
          f"{(torch.cuda.memory_allocated() / 1e9) if torch.cuda.is_available() else 0:.1f}GB debug_tiny={args.debug_tiny}", flush=True)
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    bos = tok.bos_token_id

    def encode_raw(text: str):
        ids = tok(text, add_special_tokens=True, truncation=False)["input_ids"]
        if bos is not None and (not ids or ids[0] != bos):
            ids = [bos] + ids
        return ids, list(range(1, len(ids)))

    def encode_templated(text: str):
        prompt = tok.apply_chat_template(build_prompt_messages(text, "original"), tokenize=False, add_generation_prompt=True)
        start = prompt.rfind(text)
        if start < 0:
            raise ValueError("sentence not found in rendered prompt")
        enc = tok(prompt, truncation=False, return_offsets_mapping=True)  # default special tokens, as in training
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        end = start + len(text)
        pos = [t for t, (a, b) in enumerate(offs) if t >= 1 and a >= start and b <= end and b > a]
        if not pos:
            raise ValueError("no sentence tokens located")
        return ids, pos

    summaries = {}
    for model_name, mode in todo:
        sel = [r for r in rows if mode == "raw" or r["paraphrasable"]]
        path = out / f"{model_name}_{mode}.jsonl"
        done = {}
        if path.exists() and not args.force:
            for line in path.read_text().splitlines():
                if line.strip():
                    try:
                        done[json.loads(line)["id"]] = 1
                    except json.JSONDecodeError:
                        pass
        elif path.exists():
            path.unlink()
        enc = {}
        for r in sel:
            if r["id"] in done:
                continue
            ids, pos = (encode_raw if mode == "raw" else encode_templated)(r["text"])
            if len(ids) > MAX_LEN:
                raise RuntimeError(f"{r['id']}: {len(ids)} tokens > MAX_LEN {MAX_LEN} (would need truncation)")
            enc[r["id"]] = (ids, pos)
        order = sorted(enc, key=lambda i: len(enc[i][0]))
        ctx = model.disable_adapter() if model_name == "base" else contextlib.nullcontext()
        t1, n_tok = time.perf_counter(), 0
        print(f"{utc()} pass {model_name}_{mode}: {len(order)} sentences to score ({len(done)} already done)", flush=True)
        with ctx, torch.inference_mode(), path.open("a", encoding="utf-8") as fh:
            k = 0
            while k < len(order):
                batch, width = [], 0
                while k < len(order) and len(batch) < MAX_BATCH:
                    L = len(enc[order[k]][0])
                    if batch and max(width, L) * (len(batch) + 1) > MAX_BATCH_TOKENS:
                        break
                    batch.append(order[k])
                    width = max(width, L)
                    k += 1
                ids = torch.full((len(batch), width), pad, dtype=torch.long)
                mask = torch.zeros((len(batch), width), dtype=torch.long)
                for b, i in enumerate(batch):
                    seq = enc[i][0]
                    ids[b, :len(seq)] = torch.tensor(seq)
                    mask[b, :len(seq)] = 1
                logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits
                for b, i in enumerate(batch):
                    seq, pos = enc[i]
                    L = len(seq)
                    lg = logits[b, :L - 1].float()
                    lp_all = lg.gather(1, torch.tensor(seq[1:], device=lg.device)[:, None])[:, 0] - torch.logsumexp(lg, dim=1)
                    lps = [round(float(lp_all[t - 1]), 5) for t in pos]
                    fh.write(json.dumps({"id": i, "n_tokens_total": L, "logprobs": lps, "truncated": False}) + "\n")
                    n_tok += len(lps)
                fh.flush()
                del logits
        el = time.perf_counter() - t1
        all_rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        have = {r["id"] for r in all_rows}
        missing = [r["id"] for r in sel if r["id"] not in have]
        if missing:
            raise RuntimeError(f"incomplete pass {model_name}_{mode}: {len(missing)} missing")
        import numpy as np
        mean_lp = float(np.mean([x for r in all_rows for x in r["logprobs"]]))
        done_json = {"model": model_name, "mode": mode, "status": "complete", "completed_utc": utc(), "n_sentences": len(all_rows),
                     "n_scored_tokens_this_run": n_tok, "seconds_this_run": el, "mean_token_logprob": mean_lp,
                     "input": {"path": str(Path(args.input).relative_to(REPO_ROOT)) if Path(args.input).is_relative_to(REPO_ROOT) else args.input,
                               "sha256": sha256_file(Path(args.input))},
                     "outputs": {path.name: sha256_file(path)}, "max_len": MAX_LEN, "truncation": False, "smoke": args.smoke, "debug_tiny": args.debug_tiny,
                     "adapter": {"path": args.adapter, "sha256": sha256_file(Path(args.adapter) / "adapter_model.safetensors")},
                     "base_model_path": str(MODEL_PATH), "quantization": "bnb nf4 4-bit, bf16 compute",
                     "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "python": sys.version.split()[0],
                                  "host": platform.node()},
                     "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")}, "command": " ".join(sys.argv)}
        (out / f"DONE_{model_name}_{mode}.json").write_text(json.dumps(done_json, indent=2) + "\n")
        print(f"{utc()} pass {model_name}_{mode} done: {len(all_rows)} sentences, mean token logprob {mean_lp:.3f}, {el:.0f}s", flush=True)
    (out / "DONE.json").write_text(json.dumps({"status": "complete", "completed_utc": utc(),
                                               "passes": sorted(p.name for p in out.glob("DONE_*.json"))}, indent=2) + "\n")


if __name__ == "__main__":
    main()
