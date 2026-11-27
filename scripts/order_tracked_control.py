"""
Post-hoc fairness controls for H3 (amendment_003.md). NOT preregistered; reported as exploratory.

Reviewer concern addressed: the envelope baselines receive shaft speed (and bearing geometry) while the end-to-end
deep networks receive neither, so "envelope beats deep" may reflect metadata rather than model family.

Control 1 - order-tracked deep networks (speed information for the deep models):
    Each 12 kHz recording is resampled from the time domain to the shaft-angle domain at a fixed SPR = 512 samples per
    shaft revolution, using the same nominal shaft speed f_r that the envelope features use (computed order tracking for
    constant-speed recordings; polyphase anti-aliased resampling). Windows of 2048 samples (4 revolutions) with 50%
    overlap, at most 60 per recording, are then cut exactly as in the core pipeline. 1D-CNN, WDCNN and ResNet-1D are
    trained with the core A2 protocol (same bearing-group splits, seeds, train-only standardization, default
    hyperparameters, early stopping) and evaluated in-dataset (A2,B1) and zero-shot cross-dataset (A2,B2).
    Bearing geometry is NOT given to the deep models (fault orders still differ between bearing types).

Control 2 - neural classifier on the envelope features (Env-MLP):
    A 2-hidden-layer MLP trained on exactly the 168-dim order-normalized envelope features used by Env-RF/Env-XGBoost,
    same protocol. Separates representation from classifier family.

Outputs: data/processed/order_{dataset}_bundle.npz, results/order_tracked_control/{runs.csv, preds/*.npz, summary.json}
"""
from __future__ import annotations

import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
from bearing_leakage_audit.data_pipeline import (  # noqa: E402
    FS_COMMON, LeakageSafeScaler, create_protocol_splits, load_cwru_recordings, load_hust_recordings,
    load_paderborn_recordings)
from bearing_leakage_audit.models import train_and_predict_deep  # noqa: E402
from bearing_leakage_audit.stats_eval import compute_point_metrics  # noqa: E402

PROC = BASE / "data" / "processed"
RAW = BASE / "data" / "raw"
OUT = BASE / "results" / "order_tracked_control"
(OUT / "preds").mkdir(parents=True, exist_ok=True)
DATASETS = ["CWRU", "Paderborn", "HUST"]
DEEP = ["1D-CNN", "WDCNN", "ResNet-1D"]
SEEDS = [42, 1042, 2042, 3042, 4042]
SPR = 512          # samples per shaft revolution in the angle domain
WIN, STRIDE, MAXW = 2048, 1024, 60
LOADERS = {"CWRU": (load_cwru_recordings, RAW / "cwru"),
           "Paderborn": (load_paderborn_recordings, RAW / "paderborn" / "extracted"),
           "HUST": (load_hust_recordings, RAW / "hust")}


def to_angle_domain(sig_12k: np.ndarray, rpm: float) -> np.ndarray:
    """Constant-speed computed order tracking: resample so that one shaft revolution spans SPR samples."""
    fr = float(rpm) / 60.0
    ratio = Fraction(SPR * fr / FS_COMMON).limit_denominator(2000)
    y = scipy.signal.resample_poly(sig_12k.astype(np.float64), ratio.numerator, ratio.denominator)
    return y.astype(np.float32)


def build_order_bundle(name: str) -> dict:
    out_file = PROC / f"order_{name.lower()}_bundle.npz"
    if out_file.exists():
        return dict(np.load(out_file, allow_pickle=False))
    loader, path = LOADERS[name]
    recs = loader(path)
    W, L, B, R, C, RPM = [], [], [], [], [], []
    for rec in recs:
        a = to_angle_domain(rec.signal_12k, rec.rpm)
        if len(a) < WIN:
            continue
        starts = np.arange(0, len(a) - WIN + 1, STRIDE)[:MAXW]
        W.append(np.stack([a[s:s + WIN] for s in starts]))
        n = len(starts)
        L.append(np.full(n, rec.label, dtype=np.int64))
        B += [rec.bearing_id] * n
        R += [rec.recording_id] * n
        C += [rec.condition_id] * n
        RPM += [rec.rpm] * n
    bundle = {"windows": np.concatenate(W).astype(np.float32), "labels": np.concatenate(L),
              "bearing_ids": np.array(B, dtype=str), "recording_ids": np.array(R, dtype=str),
              "condition_ids": np.array(C, dtype=str), "rpm": np.array(RPM, dtype=np.float32)}
    np.savez_compressed(out_file, **bundle)
    return bundle


def main():
    t0 = time.time()
    core = {d: dict(np.load(PROC / f"{d.lower()}_bundle.npz", allow_pickle=False)) for d in DATASETS}
    order = {}
    for d in DATASETS:
        order[d] = build_order_bundle(d)
        same = set(np.unique(order[d]["bearing_ids"])) == set(np.unique(core[d]["bearing_ids"]))
        rec_same = set(np.unique(order[d]["recording_ids"])) == set(np.unique(core[d]["recording_ids"]))
        print(d, "order windows", order[d]["windows"].shape, "core windows", core[d]["windows"].shape,
              "same bearing groups:", same, "same recordings:", rec_same, flush=True)
        assert same and rec_same

    rows = []
    runs_csv = OUT / "runs.csv"
    done = set()
    if runs_csv.exists():
        prev = pd.read_csv(runs_csv)
        rows = prev.to_dict("records")
        done = {(r["source_dataset"], r["model"], int(r["seed"])) for r in rows}

    jobs = [(m, "order", order) for m in DEEP] + [("Env-MLP", "env", core)]
    for src in DATASETS:
        for seed in SEEDS:
            for model, kind, bundles in jobs:
                if (src, model if kind == "env" else f"OT-{model}", seed) in done:
                    continue
                b = bundles[src]
                key = "env_features" if kind == "env" else "windows"
                y = b["labels"]
                tr, va, te = create_protocol_splits(y, b["bearing_ids"], b["recording_ids"], protocol="A2", seed=seed)
                sc = LeakageSafeScaler(mode="train_only").fit(b[key][tr], train_ids=tr)
                ev = {src: sc.transform(b[key][te])}
                for t in DATASETS:
                    if t != src:
                        ev[t] = sc.transform(bundles[t][key])
                probs, tt, bs = train_and_predict_deep(model, sc.transform(b[key][tr]), y[tr], sc.transform(b[key][va]), y[va],
                                                       ev, seed=seed, max_epochs=50, patience=10, initial_batch_size=128)
                name = model if kind == "env" else f"OT-{model}"
                np.savez_compressed(OUT / "preds" / f"ctrl_{src}_A2_{name}_s{seed}.npz", **{f"probs_{k}": v for k, v in probs.items()})
                for k, p in probs.items():
                    yt = y[te] if k == src else bundles[k]["labels"]
                    pm = compute_point_metrics(yt, p)
                    rows.append({"source_dataset": src, "target_dataset": k,
                                 "regime": "B1_InDataset" if k == src else "B2_CrossDataset", "model": name, "seed": seed,
                                 "macro_f1": round(pm["macro_f1"], 6), "ece": round(pm["ece"], 6),
                                 "train_time_sec": round(tt, 2)})
                pd.DataFrame(rows).to_csv(runs_csv, index=False)
                b1 = [r for r in rows if r["model"] == name and r["seed"] == seed and r["target_dataset"] == src][-1]["macro_f1"]
                print(f"{src} s{seed} {name}: B1 F1 {b1:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    summary = {"spr": SPR, "window": "2048 angle-domain samples = 4 revolutions, 50% overlap, <=60 per recording",
               "mean_macro_f1": df.groupby(["regime", "model"]).macro_f1.mean().round(4).unstack().to_dict(orient="index"),
               "mean_ece": df.groupby(["regime", "model"]).ece.mean().round(4).unstack().to_dict(orient="index")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
