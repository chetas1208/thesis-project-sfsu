"""Phase A (T1): dev-tuned BERT-family token-classification baselines for SkillSpan (A0 bert-base-cased, A1 JobBERT).

Reuses the model/decoding/scoring code of ``scripts/evals/gpu_bert_fair.py`` (two BIO heads, gold-identical span
decoding) and replaces its fixed recipe by a configurable one tuned on SkillSpan DEV only:

* hyper-parameters: learning rate, schedule horizon (epochs), weight decay, batch size, warm-up fraction, B/I class weight;
* early stopping on dev exact span F1 with the best-dev checkpoint kept; the horizon cap is raised (30-50 epochs) so a
  run is never stopped by the cap while still improving (the earlier 20-epoch cap was hit by bert-base-cased);
* tuning runs NEVER read test text or test labels (no test prediction at all); only the final seeds predict test.

Commands (GPU, one model per process)::

    python -m skillgraphlm.improve.baseline_tuning tune  --model jjzha/jobbert-base-cased [--smoke]
    python -m skillgraphlm.improve.baseline_tuning final --model jjzha/jobbert-base-cased --seeds 42 43 44 45 46

``tune`` is a greedy coordinate search on seed 42 (stage 1: learning rate; stage 2: one-at-a-time changes around the
best learning rate; stage 3: all stage-2 changes that helped, combined) and writes ``SELECTED.json``. ``final`` trains
the selected configuration with several seeds (seed 42 reuses the tuning checkpoint, same config and seed) and writes
test + dev predictions, per-run cost measurements (latency p50/p95 at batch 1, batched throughput, peak VRAM, params).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import importlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
A_DIR = REPO_ROOT / "reports/skillgraphlm/improvements/A_baseline_fairness"
CKPT_ROOT = Path(os.environ.get("T1_CKPT_ROOT", str(REPO_ROOT.parent.parent / "skillgraphlm_improve_ckpt" / "A")))
MODELS = {"A0": "bert-base-cased", "A1": "jjzha/jobbert-base-cased"}
TAGS = ["O", "B", "I"]


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slug(model: str) -> str:
    return model.replace("/", "__")


@dataclass(frozen=True)
class Config:
    lr: float = 5e-5
    batch_size: int = 16
    epochs: int = 30            # linear-decay horizon AND hard cap (early stopping usually ends sooner)
    patience: int = 6
    weight_decay: float = 0.01
    warmup_frac: float = 0.1
    class_weight: float = 1.0   # weight of the B and I tags relative to O (1.0 = unweighted)

    @property
    def cid(self) -> str:
        return (f"lr{self.lr:g}_bs{self.batch_size}_ep{self.epochs}_wd{self.weight_decay:g}"
                f"_wu{self.warmup_frac:g}_cw{self.class_weight:g}")


STAGE1_LRS = (2e-5, 3e-5, 5e-5, 8e-5, 1.2e-4)
STAGE2_VARIANTS: Dict[str, Dict[str, Any]] = {  # name -> overrides on the best stage-1 config
    "bs8": {"batch_size": 8}, "bs32": {"batch_size": 32}, "ep50": {"epochs": 50},
    "wd0.1": {"weight_decay": 0.1}, "cw2": {"class_weight": 2.0}, "wu0.2": {"warmup_frac": 0.2},
}
SMOKE_N = 200


def stage1_configs() -> List[Config]:
    return [Config(lr=lr) for lr in STAGE1_LRS]


def stage2_configs(base: Config) -> List[Config]:
    return [dataclasses.replace(base, **ov) for ov in STAGE2_VARIANTS.values()]


def stage3_config(base: Config, results: Dict[str, float], min_gain: float = 0.002) -> Optional[Config]:
    """Combine every stage-2 override whose dev F1 beats the base by more than ``min_gain``; None if none or only one
    (a single helpful override is already a stage-2 config)."""
    helpful = [n for n, ov in STAGE2_VARIANTS.items()
               if results.get(dataclasses.replace(base, **ov).cid, -1) > results.get(base.cid, 0) + min_gain]
    if len(helpful) < 2:
        return None
    merged: Dict[str, Any] = {}
    for n in helpful:
        merged.update(STAGE2_VARIANTS[n])
    return dataclasses.replace(base, **merged)


def pick_best(dev_f1: Dict[str, float]) -> str:
    """Highest dev exact F1; ties broken by config id for determinism."""
    return sorted(dev_f1.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def config_from_cid(cid: str, pool: Sequence[Config]) -> Config:
    for c in pool:
        if c.cid == cid:
            return c
    raise KeyError(cid)


# --------------------------------------------------------------------------------------------- gpu_bert_fair bridge
def _gbf():
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "evals"))
    sys.path.insert(0, str(REPO_ROOT / "src"))
    return importlib.import_module("gpu_bert_fair")


def _load_data(smoke: bool):
    g = _gbf()
    os.chdir(REPO_ROOT)
    data = g.prepare_data()
    if smoke:
        data = {s: v[:SMOKE_N] for s, v in data.items()}
    return data


def _seed_all(seed: int) -> None:
    import numpy as np
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def _build(model_name: str, device):
    g = _gbf()
    return g.TwoHeadTagger.build(model_name).to(device)


def train_run(model_name: str, cfg: Config, seed: int, data: Dict[str, List[Dict[str, Any]]], run_dir: Path,
              ckpt_dir: Path, smoke: bool = False) -> Dict[str, Any]:
    """Train one (config, seed); dev-only. Resumable via ``run_dir/DONE.json``. No test prediction here."""
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    g = _gbf()
    if (run_dir / "DONE.json").exists():
        return json.loads((run_dir / "DONE.json").read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = _build(model_name, device)
    feats_train, trunc_train = g.encode(tok, data["train"], with_labels=True)
    feats_dev, trunc_dev = g.encode(tok, data["dev"], with_labels=False)
    spe = math.ceil(len(feats_train) / cfg.batch_size)
    total = spe * cfg.epochs
    no_decay = ("bias", "LayerNorm.weight")
    groups = [{"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)],
               "weight_decay": cfg.weight_decay},
              {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_frac * total), total)
    weight = torch.tensor([1.0, cfg.class_weight, cfg.class_weight], device=device)
    ce = torch.nn.CrossEntropyLoss(weight=weight, ignore_index=-100)
    rng = random.Random(seed)
    best, best_state, best_epoch, bad, log = -1.0, None, -1, 0, []
    t_train = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, tot = time.perf_counter(), 0.0
        for _, ids, att, labs in g.batches(feats_train, cfg.batch_size, True, rng, tok.pad_token_id, device):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(ids, att)
                loss = sum(ce(lg.float().reshape(-1, len(TAGS)), lb.reshape(-1)) for lg, lb in zip(logits, labs))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(loss)
        dev_rows = g.predict(model, feats_dev, data["dev"], 64, device, tok.pad_token_id)
        dm = g.exact_f1(data["dev"], dev_rows)
        log.append({"epoch": epoch, "train_loss": tot / spe, "dev": dm, "epoch_seconds": time.perf_counter() - t0})
        print(f"{utc()} {model_name} {cfg.cid} s{seed} ep{epoch} loss={tot / spe:.4f} dev_exact_f1={dm['exact_span_f1']:.4f}",
              flush=True)
        if dm["exact_span_f1"] > best:
            best, best_epoch, bad = dm["exact_span_f1"], epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    train_seconds = time.perf_counter() - t_train
    torch.save(best_state, ckpt_dir / "model.pt")
    (run_dir / "train_log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    done = {"model": model_name, "seed": seed, "config": dataclasses.asdict(cfg), "cid": cfg.cid, "status": "complete",
            "completed_utc": utc(), "best_epoch": best_epoch, "epochs_run": len(log),
            "stopped_by": "cap" if len(log) == cfg.epochs else "patience",
            "best_dev": log[best_epoch - 1]["dev"], "train_seconds": train_seconds, "smoke": smoke,
            "truncated_words": {"train": trunc_train, "dev": trunc_dev},
            "ckpt": str(ckpt_dir / "model.pt"), "test_read": False}
    (run_dir / "DONE.json").write_text(json.dumps(done, indent=2) + "\n")
    del model, opt
    torch.cuda.empty_cache()
    return done


# --------------------------------------------------------------------------------------------- tuning
def tune(model_name: str, smoke: bool = False) -> Dict[str, Any]:
    root = (A_DIR / "smoke" if smoke else A_DIR) / "tuning" / slug(model_name)
    ck = (CKPT_ROOT / "smoke" if smoke else CKPT_ROOT) / "tuning" / slug(model_name)
    data = _load_data(smoke)
    seed = 42
    results: Dict[str, float] = {}
    dones: Dict[str, Dict[str, Any]] = {}
    pool: List[Config] = []

    def run(cfg: Config) -> None:
        if smoke:
            cfg = dataclasses.replace(cfg, epochs=1)
        pool.append(cfg)
        d = train_run(model_name, cfg, seed, data, root / cfg.cid, ck / cfg.cid, smoke)
        results[cfg.cid] = d["best_dev"]["exact_span_f1"]
        dones[cfg.cid] = d

    for c in stage1_configs():
        run(c)
    base = config_from_cid(pick_best({c.cid: results[c.cid] for c in pool}), pool)
    for c in stage2_configs(base):
        run(c)
    s3 = stage3_config(base, results)
    if s3 is not None:
        run(s3)
    best = config_from_cid(pick_best(results), pool)
    sel = {"model": model_name, "selected_cid": best.cid, "config": dataclasses.asdict(best),
           "selection": "greedy coordinate search, seed 42, max dev exact_span_f1 (SkillSpan dev only; test unread)",
           "dev_exact_f1": results, "stage1_best_lr": base.lr, "stage3": s3.cid if s3 else None,
           "runs": {k: {"best_epoch": v["best_epoch"], "epochs_run": v["epochs_run"], "stopped_by": v["stopped_by"],
                        "train_seconds": v["train_seconds"]} for k, v in dones.items()},
           "completed_utc": utc(), "smoke": smoke}
    (root / "SELECTED.json").write_text(json.dumps(sel, indent=2) + "\n")
    (root / "DONE.json").write_text(json.dumps({"status": "complete", "completed_utc": utc()}) + "\n")
    return sel


# --------------------------------------------------------------------------------------------- final seeds + cost
def _cuda_sync() -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_cost(model, tok, data_test: List[Dict[str, Any]], device, n_latency: int = 974) -> Dict[str, Any]:
    """Inference cost on the 974 gold-bearing test sentences (tokens only; no labels used): batch-1 end-to-end latency
    (tokenise + forward + span decode), batched throughput (batch 64) and peak CUDA memory of inference."""
    import numpy as np
    import torch
    g = _gbf()
    docs = [d for d in data_test if d["gold_spans"]][:n_latency]
    model.eval()
    for d in docs[:20]:  # warm-up
        f, _ = g.encode(tok, [d], with_labels=False)
        g.predict(model, f, [d], 1, device, tok.pad_token_id)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    lat = []
    for d in docs:
        t0 = time.perf_counter()
        f, _ = g.encode(tok, [d], with_labels=False)
        g.predict(model, f, [d], 1, device, tok.pad_token_id)
        _cuda_sync()
        lat.append(time.perf_counter() - t0)
    feats, _ = g.encode(tok, docs, with_labels=False)
    _cuda_sync()
    t0 = time.perf_counter()
    g.predict(model, feats, docs, 64, device, tok.pad_token_id)
    _cuda_sync()
    el = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None
    return {"n_sentences": len(docs), "device": device.type, "latency_p50_s": float(np.percentile(lat, 50)),
            "latency_p95_s": float(np.percentile(lat, 95)), "latency_mean_s": float(np.mean(lat)),
            "throughput_sent_per_s_bs64": len(docs) / el, "peak_vram_gb_inference": peak,
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "n_params_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad))}


def final(model_name: str, seeds: Sequence[int], smoke: bool = False) -> None:
    import torch
    from transformers import AutoTokenizer
    g = _gbf()
    tune_root = (A_DIR / "smoke" if smoke else A_DIR) / "tuning" / slug(model_name)
    sel = json.loads((tune_root / "SELECTED.json").read_text())
    cfg = Config(**sel["config"])
    data = _load_data(smoke)
    out_root = (A_DIR / "smoke" if smoke else A_DIR) / "runs" / slug(model_name)
    ck_root = (CKPT_ROOT / "smoke" if smoke else CKPT_ROOT) / "final" / slug(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    for seed in seeds:
        run = out_root / f"s{seed}"
        if (run / "DONE.json").exists():
            continue
        run.mkdir(parents=True, exist_ok=True)
        if seed == 42:  # same config + seed as the tuning run: reuse its dev-selected checkpoint
            t = tune_root / cfg.cid / "DONE.json"
            tdone = json.loads(t.read_text())
            ckpt = Path(tdone["ckpt"])
            tlog = tune_root / cfg.cid / "train_log.jsonl"
        else:
            d = train_run(model_name, cfg, seed, data, run / "train", ck_root / f"s{seed}", smoke)
            tdone, ckpt, tlog = d, Path(d["ckpt"]), run / "train" / "train_log.jsonl"
        model = _build(model_name, device)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.to(device).eval()
        feats_test, trunc = g.encode(tok, data["test"], with_labels=False)
        feats_dev, _ = g.encode(tok, data["dev"], with_labels=False)
        test_rows = g.predict(model, feats_test, data["test"], 64, device, tok.pad_token_id)
        dev_rows = g.predict(model, feats_dev, data["dev"], 64, device, tok.pad_token_id)
        g.write_jsonl(run / "predictions.jsonl", test_rows)
        g.write_jsonl(run / "dev_predictions.jsonl", dev_rows)
        cost = measure_cost(model, tok, data["test"], device)
        done = {"model": model_name, "seed": seed, "config": dataclasses.asdict(cfg), "cid": cfg.cid, "status": "complete",
                "completed_utc": utc(), "best_epoch": tdone["best_epoch"], "epochs_run": tdone["epochs_run"],
                "stopped_by": tdone["stopped_by"], "best_dev": tdone["best_dev"], "train_seconds": tdone["train_seconds"],
                "truncated_words_test": trunc, "cost": cost, "test_docs": len(test_rows), "smoke": smoke,
                "train_log": str(tlog), "reused_tuning_run": seed == 42,
                "outputs": {f: g.sha256_file(run / f) for f in ("predictions.jsonl", "dev_predictions.jsonl")}}
        (run / "DONE.json").write_text(json.dumps(done, indent=2) + "\n")
        del model
        torch.cuda.empty_cache()
        print(f"{utc()} final {model_name} s{seed} done dev={tdone['best_dev']['exact_span_f1']:.4f}", flush=True)
    (out_root / "DONE.json").write_text(json.dumps({"status": "complete", "seeds": list(seeds), "completed_utc": utc(),
                                                    "cid": cfg.cid, "smoke": smoke}) + "\n")


def measure(model_name: str, smoke: bool = False) -> None:
    """Re-measure inference cost of every final seed run in isolation (no concurrent training on the GPU) and store it as
    ``cost_isolated`` in the run's DONE.json. ``final`` also records ``cost``, but that one is taken while another worker
    shares the GPU and CPU, so the matrix prefers ``cost_isolated``."""
    import torch
    from transformers import AutoTokenizer
    root = (A_DIR / "smoke" if smoke else A_DIR) / "runs" / slug(model_name)
    data = _load_data(smoke)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    tune_root = (A_DIR / "smoke" if smoke else A_DIR) / "tuning" / slug(model_name)
    cfg = Config(**json.loads((tune_root / "SELECTED.json").read_text())["config"])
    for dp in sorted(root.glob("s*/DONE.json")):
        meta = json.loads(dp.read_text())
        if "cost_isolated" in meta:
            continue
        if meta["seed"] == 42:
            ckpt = Path(json.loads((tune_root / cfg.cid / "DONE.json").read_text())["ckpt"])
        else:
            ckpt = (CKPT_ROOT / "smoke" if smoke else CKPT_ROOT) / "final" / slug(model_name) / f"s{meta['seed']}" / "model.pt"
        model = _build(model_name, device)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.to(device).eval()
        meta["cost_isolated"] = measure_cost(model, tok, data["test"], device)
        dp.write_text(json.dumps(meta, indent=2) + "\n")
        del model
        torch.cuda.empty_cache()
        print(f"{utc()} measured {model_name} s{meta['seed']} {meta['cost_isolated']}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tune", "final", "measure"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "tune":
        tune(a.model, a.smoke)
    elif a.cmd == "measure":
        measure(a.model, a.smoke)
    else:
        final(a.model, a.seeds if not a.smoke else a.seeds[:2], a.smoke)


if __name__ == "__main__":
    main()
