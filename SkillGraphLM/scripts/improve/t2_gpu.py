"""GPU jobs of the robust-training track (T2): Stage-2 LoRA training, batched greedy generation, teacher-forced NLL.

    train : continue the Stage-1 LoRA on a mixture jsonl (completion-only loss, same recipe as loop_trainer.QLoraBackend)
    gen   : batched greedy generation with the SAME model loader and decoding as the anchor eval (MistralExtractor: NF4 without
            double-quant, bf16 compute, max_new_tokens=512, do_sample=False), left-padded batches sorted by prompt length
    nll   : per-example teacher-forced NLL of the gold JSON target (hard-example proxy), same loader as ``gen``

Every command is resumable (jsonl appended per batch; DONE.json per output dir) and writes timing / VRAM into DONE.json.
Rows: jsonl with ``id`` and ``text`` (eval rows) or ``input`` (SFT rows); NLL needs ``output.skills`` or ``gold_spans``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
MODEL_PATH = "models/mistral-small-3.1-24b-instruct-2503"
STAGE1_ADAPTER = "artifacts/skillgraphlm/mistral_lora/model"


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"{utc()} {msg}", flush=True)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_of(row: Dict[str, Any]) -> str:
    return row["text"] if "text" in row else row["input"]


def gold_of(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    return row["output"]["skills"] if "output" in row else row["gold_spans"]


def parse_sets(items: List[str]) -> Dict[str, Path]:
    out = {}
    for it in items or []:
        name, path = it.split("=", 1)
        out[name] = Path(path)
    return out


def done_rows(path: Path) -> Dict[str, Dict[str, Any]]:
    got: Dict[str, Dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # truncated tail of an interrupted write
                got[r["id"]] = r
    return got


# ----------------------------------------------------------------------------- inference model (anchor-identical loader)
def load_inference(adapter: str):  # noqa: ANN201
    from skillgraphlm.extract import MistralExtractor

    ex = MistralExtractor(model_path=MODEL_PATH, adapter_path=adapter, use_4bit=True, max_new_tokens=512,
                          allow_fallback=False, prompt_version="original")
    t0 = time.perf_counter()
    ex.load()
    if not ex.is_model_loaded():
        raise RuntimeError(f"model not loaded: {ex.load_error}")
    ex._model.eval()
    return ex, time.perf_counter() - t0


def cmd_gen(args: argparse.Namespace) -> None:
    import torch
    from skillgraphlm.extract.mistral_extractor import parse_skill_json

    sets = parse_sets(args.set)
    todo_sets = {n: p for n, p in sets.items() if not (Path(args.out_dir) / n / "DONE.json").exists()}
    if not todo_sets:
        log("all sets done")
        return
    ex, t_load = load_inference(args.adapter)
    tok, model = ex._tokenizer, ex._model
    log(f"loaded adapter={args.adapter} in {t_load:.0f}s alloc={torch.cuda.memory_allocated() / 1e9:.1f} GB")
    for name, path in todo_sets.items():
        rows = read_jsonl(path)
        if args.limit:
            rows = rows[: args.limit]
        out = Path(args.out_dir) / name
        out.mkdir(parents=True, exist_ok=True)
        pred_path = out / "predictions.jsonl"
        have = done_rows(pred_path)
        todo = [r for r in rows if r["id"] not in have]
        log(f"set={name} rows={len(rows)} done={len(have)} todo={len(todo)}")
        prompts = {r["id"]: tok.apply_chat_template(ex.build_messages(text_of(r)), tokenize=False, add_generation_prompt=True) for r in todo}
        order = sorted(todo, key=lambda r: len(prompts[r["id"]]))
        tok.padding_side = "left"
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with pred_path.open("a", encoding="utf-8") as fh:
            for s in range(0, len(order), args.batch_size):
                batch = order[s: s + args.batch_size]
                t_b = time.perf_counter()
                enc = tok([prompts[r["id"]] for r in batch], return_tensors="pt", padding=True).to(model.device)
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=512, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t_b
                for k, r in enumerate(batch):
                    ids = gen[k][enc["input_ids"].shape[-1]:]
                    raw = tok.decode(ids, skip_special_tokens=True)
                    n_gen = int((ids != tok.pad_token_id).sum())
                    try:
                        preds = [c.to_dict() for c in ex._skills_from_payload(text_of(r), parse_skill_json(raw))]
                        status = "ok"
                    except ValueError:
                        preds, status = [], "parse_error"
                    fh.write(json.dumps({"id": r["id"], "text": text_of(r), "predictions": preds, "status": status,
                                         "gen_seconds": dt / len(batch), "batch_seconds": dt, "batch_size": len(batch),
                                         "n_gen_tokens": n_gen, "raw_output": raw, "meta": r.get("meta", {})}, ensure_ascii=False) + "\n")
                fh.flush()
                if (s // args.batch_size) % 10 == 0:
                    el = time.perf_counter() - t0
                    log(f"  [{s + len(batch)}/{len(order)}] {el:.0f}s {el / (s + len(batch)):.2f}s/doc")
        have = done_rows(pred_path)
        final = [have[r["id"]] for r in rows]
        stat = {"n": len(final), "parse_errors": sum(1 for r in final if r["status"] != "ok"),
                "wall_seconds_this_run": time.perf_counter() - t0, "peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
                "mean_gen_seconds_per_doc_batched": sum(r["gen_seconds"] for r in final) / max(1, len(final))}
        (out / "DONE.json").write_text(json.dumps({
            "status": "complete", "utc": utc(), "adapter": args.adapter, "input": str(path), "input_sha256": sha256_file(path),
            "predictions_sha256": sha256_file(pred_path), "decoding": {"do_sample": False, "max_new_tokens": 512, "batch_size": args.batch_size,
                                                                        "loader": "MistralExtractor (NF4, no double-quant, bf16)"},
            "load_seconds": t_load, "stats": stat, "argv": sys.argv, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}, indent=2) + "\n")
        log(f"set={name} DONE {stat}")


def cmd_nll(args: argparse.Namespace) -> None:
    import torch

    sets = parse_sets(args.set)
    todo_sets = {n: p for n, p in sets.items() if not (Path(args.out_dir) / n / "DONE.json").exists()}
    if not todo_sets:
        return
    ex, t_load = load_inference(args.adapter)
    tok, model = ex._tokenizer, ex._model
    for name, path in todo_sets.items():
        rows = read_jsonl(path)
        if args.limit:
            rows = rows[: args.limit]
        out = Path(args.out_dir) / name
        out.mkdir(parents=True, exist_ok=True)
        res_path = out / "nll.jsonl"
        have = done_rows(res_path)
        todo = [r for r in rows if r["id"] not in have]
        enc_rows = []
        for r in todo:
            prompt_ids = tok(tok.apply_chat_template(ex.build_messages(text_of(r)), tokenize=False, add_generation_prompt=True))["input_ids"]
            target = json.dumps({"skills": [{"text": s.get("surface_form") or s.get("text"), "label": s.get("label", "HARD_SKILL")} for s in gold_of(r)]},
                                ensure_ascii=False, separators=(",", ":"))
            tgt = tok(target, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
            enc_rows.append((r["id"], prompt_ids, tgt))
        enc_rows.sort(key=lambda x: len(x[1]) + len(x[2]))
        log(f"nll set={name} rows={len(rows)} todo={len(enc_rows)}")
        t0 = time.perf_counter()
        with res_path.open("a", encoding="utf-8") as fh:
            for s in range(0, len(enc_rows), args.batch_size):
                b = enc_rows[s: s + args.batch_size]
                width = max(len(p) + len(t) for _, p, t in b)
                ids = torch.full((len(b), width), tok.pad_token_id, dtype=torch.long)
                mask = torch.zeros((len(b), width), dtype=torch.long)
                for k, (_, p, t) in enumerate(b):
                    ids[k, : len(p) + len(t)] = torch.tensor(p + t)
                    mask[k, : len(p) + len(t)] = 1
                with torch.no_grad():
                    logits = model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device), use_cache=False).logits
                for k, (rid, p, t) in enumerate(b):
                    sl = logits[k, len(p) - 1: len(p) + len(t) - 1].float()
                    lp = torch.log_softmax(sl, dim=-1)
                    tgt = torch.tensor(t, device=lp.device)
                    nll = -lp.gather(1, tgt[:, None])[:, 0]
                    fh.write(json.dumps({"id": rid, "mean_nll": float(nll.mean()), "max_nll": float(nll.max()), "sum_nll": float(nll.sum()),
                                         "n_target_tokens": len(t)}) + "\n")
                fh.flush()
                del logits
        n = len(done_rows(res_path))
        (out / "DONE.json").write_text(json.dumps({"status": "complete", "utc": utc(), "adapter": args.adapter, "n": n,
                                                   "input_sha256": sha256_file(path), "seconds": time.perf_counter() - t0,
                                                   "load_seconds": t_load}, indent=2) + "\n")
        log(f"nll set={name} DONE n={n} {time.perf_counter() - t0:.0f}s")


# ----------------------------------------------------------------------------- training
def cmd_train(args: argparse.Namespace) -> None:
    from skillgraphlm.train.loop_trainer import BudgetTracker, QLoraBackend

    out = Path(args.out_adapter)
    if (out / "TRAIN_DONE.json").exists():
        log("training already done")
        return
    rows = read_jsonl(Path(args.train_file))
    config = {
        "seed": args.seed,
        "model": {"model_path": MODEL_PATH, "init_adapter_path": args.init_adapter, "use_4bit": True, "device_index": 0,
                  "min_free_gb": 19.0, "attn_implementation": "sdpa", "upcast_norms": False},
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05},
        "train": {"micro_batch_size": 2, "grad_accum": 8, "learning_rate": args.lr, "min_lr_ratio": 0.1, "warmup_ratio": 0.1,
                  "weight_decay": 0.0, "max_grad_norm": 1.0, "max_seq_length": 768, "gradient_checkpointing": True,
                  "optimizer": "paged_adamw_8bit", "max_oom": 3, "log_every_steps": 5},
        "eval": {"batch_size": 8, "max_new_tokens": 512},
    }
    backend = QLoraBackend(config, Path(args.init_adapter))
    budget = BudgetTracker(max_gpu_hours=args.max_gpu_hours, max_train_tokens=10_000_000, eval_reserve_frac=0.0)
    t0 = time.perf_counter()
    summary = {}
    for epoch in range(args.epochs):
        log(f"train epoch {epoch + 1}/{args.epochs} rows={len(rows)} lr={args.lr} seed={args.seed}")
        summary[f"epoch{epoch + 1}"] = backend.train_round(rows, args.lr, epoch, budget, args.seed)
        log(f"epoch summary {summary[f'epoch{epoch + 1}']}")
    backend.save_adapter(out)
    (out / "TRAIN_DONE.json").write_text(json.dumps({
        "status": "complete", "utc": utc(), "seed": args.seed, "lr": args.lr, "epochs": args.epochs, "init_adapter": args.init_adapter,
        "train_file": args.train_file, "train_file_sha256": sha256_file(Path(args.train_file)), "n_rows": len(rows),
        "wall_seconds": time.perf_counter() - t0, "gpu_hours_billed": budget.gpu_hours, "tokens": budget.train_tokens,
        "round_summaries": summary, "argv": sys.argv}, indent=2) + "\n")
    log(f"saved {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "nll"):
        p = sub.add_parser(name)
        p.add_argument("--adapter", default=STAGE1_ADAPTER)
        p.add_argument("--set", action="append", required=True, help="name=path.jsonl (repeatable)")
        p.add_argument("--out-dir", required=True)
        p.add_argument("--batch-size", type=int, default=8)
        p.add_argument("--limit", type=int, default=None)
    t = sub.add_parser("train")
    t.add_argument("--init-adapter", default=STAGE1_ADAPTER)
    t.add_argument("--train-file", required=True)
    t.add_argument("--out-adapter", required=True)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--max-gpu-hours", type=float, default=3.0)
    args = ap.parse_args()
    os.chdir(ROOT)
    {"gen": cmd_gen, "nll": cmd_nll, "train": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    main()
