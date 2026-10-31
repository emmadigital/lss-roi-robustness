"""Step 3: train condition-specific models (and the timing pilot).

Timing pilot (run first; sets the number of seeds you can afford):
    python 03_train.py --work ~/lss-work --pilot

Full training (resumable: finished runs are skipped):
    python 03_train.py --work ~/lss-work --arch convnext maxvit --seeds 1 2 3

Writes <work>/models/<arch>__<condition>__seed<k>.pt and a matching .json with the
training curve and the best validation accuracy.
If memory runs out, add --micro-batch 32 (gradient accumulation). Note: MaxViT contains
BatchNorm layers, whose statistics are then computed on micro-batches; report the setting.
No geometric augmentation is used, so measured robustness is that of a model not
trained to tolerate ROI shifts (state this in the thesis).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score

import config as C
from common import build_model, get_device, run_name, seed_everything, to_tensor_batch

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--arch", nargs="+", default=list(C.MODEL_CONFIGS))
ap.add_argument("--conditions", nargs="+", default=list(C.CONDITIONS))
ap.add_argument("--seeds", nargs="+", type=int, default=C.TRAIN_SEEDS)
ap.add_argument("--epochs", type=int, default=C.MAX_EPOCHS)
ap.add_argument("--pilot", action="store_true", help="time one epoch per architecture and project the total")
ap.add_argument("--amp", action="store_true", help="float16 autocast (off by default; test on MPS first)")
ap.add_argument("--micro-batch", type=int, default=C.BATCH_SIZE,
                help="split each batch of 128 into micro-batches (gradient accumulation) if memory runs out; "
                     "the effective batch size stays 128")
ap.add_argument("--no-pretrained", action="store_true", help="for offline smoke tests only")
args = ap.parse_args()

work = Path(args.work)
(work / "models").mkdir(parents=True, exist_ok=True)
device = get_device()
idx = pd.read_csv(work / "index.csv").set_index("roi_id")


def load_split(cond: str, split: str):
    d = np.load(work / "crops" / f"{cond}.npz")
    ids, crops = d["roi_id"], d["crops"]
    keep = idx.loc[ids, "split"].values == split
    return crops[keep], idx.loc[ids[keep], "label"].values.astype(np.int64)


def batches(x: np.ndarray, y: np.ndarray, bs: int, shuffle: bool, rng: np.random.Generator):
    order = rng.permutation(len(x)) if shuffle else np.arange(len(x))
    for s in range(0, len(x), bs):
        j = order[s:s + bs]
        yield to_tensor_batch(x[j]).to(device), torch.from_numpy(y[j]).to(device)


def evaluate(model, x, y) -> dict:
    """Validation accuracy, QWK and per-grade recall."""
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in batches(x, y, 256, False, np.random.default_rng(0)):
            preds.append(model(xb).argmax(1).cpu().numpy())
    p = np.concatenate(preds)
    qwk = cohen_kappa_score(y, p, weights="quadratic", labels=[0, 1, 2]) if len(np.unique(p)) > 1 else 0.0
    recall = [float((p[y == g] == g).mean()) if (y == g).any() else float("nan") for g in range(len(C.GRADES))]
    return dict(acc=float((p == y).mean()), qwk=float(np.nan_to_num(qwk)), recall=recall)


def train_one(arch: str, cond: str, seed: int, max_epochs: int) -> dict:
    cfg = C.MODEL_CONFIGS[arch][cond]
    seed_everything(seed)
    xtr, ytr = load_split(cond, "train")
    xva, yva = load_split(cond, "val")
    model = build_model(arch, cond, pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    # Per-step schedule: linear warm-up to the configured peak lr, then cosine decay to 0
    # over max_epochs. Warm-up prevents the early collapse to the majority grade seen in v1.
    steps_per_epoch = int(np.ceil(len(ytr) / C.BATCH_SIZE))
    warm, total = C.WARMUP_EPOCHS * steps_per_epoch, max_epochs * steps_per_epoch

    def lr_factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + np.cos(np.pi * min(1.0, (step - warm) / max(1, total - warm))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    best, best_ep, history, bad = -1.0, -1, [], 0
    out = work / "models" / run_name(arch, cond, seed)
    for ep in range(1, max_epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for xb, yb in batches(xtr, ytr, C.BATCH_SIZE, True, rng):
            opt.zero_grad(set_to_none=True)
            for s in range(0, len(yb), args.micro_batch):  # gradient accumulation
                xm, ym = xb[s:s + args.micro_batch], yb[s:s + args.micro_batch]
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=args.amp):
                    loss = loss_fn(model(xm), ym)
                (loss * len(ym) / len(yb)).backward()
                tot += loss.item() * len(ym)
            if C.GRAD_CLIP_NORM:
                torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP_NORM)
            opt.step()
            sched.step()
        ev = evaluate(model, xva, yva)
        secs = time.time() - t0
        history.append(dict(epoch=ep, train_loss=tot / len(ytr), val_acc=ev["acc"], val_qwk=ev["qwk"],
                            val_recall=ev["recall"], seconds=secs))
        rec = "/".join(f"{r:.2f}" for r in ev["recall"])
        print(f"  {arch} {cond} seed{seed} ep{ep:02d} loss {tot / len(ytr):.4f} val_acc {ev['acc']:.4f} "
              f"val_qwk {ev['qwk']:.4f} recall N/M/S {rec} ({secs:.0f}s)")
        score = ev[C.EARLY_STOP_METRIC]
        if score > best:
            best, best_ep, bad = score, ep, 0
            tmp = out.with_suffix(".pt.tmp")  # write then rename: a full disk can't leave a half-written model
            torch.save(model.state_dict(), tmp)
            os.replace(tmp, out.with_suffix(".pt"))
        else:
            bad += 1
            if bad >= C.EARLY_STOP_PATIENCE:
                break
    meta = dict(arch=arch, condition=cond, seed=seed, config=cfg, early_stop_metric=C.EARLY_STOP_METRIC,
                warmup_epochs=C.WARMUP_EPOCHS, grad_clip_norm=C.GRAD_CLIP_NORM,
                best_val_score=best, best_epoch=best_ep,
                best_val_acc=history[best_ep - 1]["val_acc"], best_val_qwk=history[best_ep - 1]["val_qwk"],
                epochs_run=len(history), n_train=len(ytr), n_val=len(yva), device=str(device),
                amp=args.amp, micro_batch=args.micro_batch, history=history)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return meta


def zero_qwk_epochs(meta: dict) -> int:
    """Epochs after warm-up whose validation QWK is 0 (prediction collapsed to one grade)."""
    return sum(1 for e in meta["history"][C.WARMUP_EPOCHS:] if e["val_qwk"] == 0)


def is_collapsed(meta: dict) -> bool:
    return zero_qwk_epochs(meta) >= C.COLLAPSE_ZERO_QWK_EPOCHS


if args.pilot:
    print(f"Timing pilot on {device}: one epoch per architecture, first condition only")
    rows = []
    for arch in args.arch:
        cond = args.conditions[0]
        t0 = time.time()
        m = train_one(arch, cond, seed=0, max_epochs=1)
        rows.append((arch, m["history"][0]["seconds"]))
        for p in (work / "models").glob(f"{arch}__{cond}__seed0.*"):
            p.unlink()  # pilot runs are not real results
    print(f"\nProjection for ONE condition and ONE seed ({args.conditions[0]}):")
    for arch, s in rows:
        lo, hi = s * 15 / 3600, s * C.MAX_EPOCHS / 3600
        print(f"  {arch:8s} {s:6.0f} s/epoch -> {lo:5.2f} h (if early stop ~15 epochs) "
              f"to {hi:5.2f} h (all {C.MAX_EPOCHS} epochs)")
    print("Multiply by 5 conditions and the number of seeds. The first epoch includes GPU warm-up.")
else:
    coll_dir = work / "models" / "collapsed"
    log_path = work / "models" / "collapse_log.csv"

    def set_aside(arch: str, cond: str, seed: int, meta: dict) -> None:
        """Apply the collapse rule: move the run out of models/ and log it (never deleted)."""
        coll_dir.mkdir(exist_ok=True)
        for ext in (".json", ".pt"):
            f = work / "models" / (run_name(arch, cond, seed) + ext)
            if f.exists():
                os.replace(f, coll_dir / f.name)
        new_file = not log_path.exists()
        with log_path.open("a") as fh:
            if new_file:
                fh.write("arch,condition,seed,zero_qwk_epochs_after_warmup,best_val_qwk,best_epoch\n")
            fh.write(f"{arch},{cond},{seed},{zero_qwk_epochs(meta)},{meta['best_val_qwk']:.4f},{meta['best_epoch']}\n")
        print(f"  COLLAPSED {arch} {cond} seed{seed}: set aside in models/collapsed/, a replacement seed follows")

    n_target = len(args.seeds)
    for arch in args.arch:
        for cond in args.conditions:
            # Re-apply the rule to runs already on disk (e.g. trained before the rule existed)
            for f in sorted((work / "models").glob(f"{arch}__{cond}__seed*.json")):
                meta = json.loads(f.read_text())
                if is_collapsed(meta):
                    set_aside(arch, cond, meta["seed"], meta)
            tried = {int(p.stem.split("seed")[-1]) for p in coll_dir.glob(f"{arch}__{cond}__seed*.json")} \
                if coll_dir.exists() else set()
            valid, seed, extra = 0, None, 0
            candidates = list(args.seeds) + list(range(max(args.seeds) + 1, max(args.seeds) + 1 + C.MAX_EXTRA_SEEDS))
            for seed in candidates:
                if valid >= n_target:
                    break
                if seed in tried:
                    continue
                done = work / "models" / (run_name(arch, cond, seed) + ".json")
                if done.exists():
                    print(f"skip {done.name} (done)")
                    valid += 1
                    continue
                free_gb = shutil.disk_usage(work).free / 1e9
                if free_gb < 3:
                    raise SystemExit(f"Only {free_gb:.1f} GB free on the disk holding {work}. "
                                     "Free at least 3 GB, then re-run this command (finished runs are skipped).")
                m = train_one(arch, cond, seed, args.epochs)
                print(f"DONE {arch} {cond} seed{seed}: best val {C.EARLY_STOP_METRIC} {m['best_val_score']:.4f} "
                      f"(acc {m['best_val_acc']:.4f}) at epoch {m['best_epoch']}")
                if is_collapsed(m):
                    set_aside(arch, cond, seed, m)
                else:
                    valid += 1
            if valid < n_target:
                print(f"  WARNING: only {valid}/{n_target} valid runs for {arch} {cond} after "
                      f"{C.MAX_EXTRA_SEEDS} extra seeds. Discuss with your supervisor.")
