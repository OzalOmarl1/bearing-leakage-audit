"""
Preregistered fixed-Hz envelope control (preregistration Sec. 4.3; amendment_002.md).

Isolates the contribution of kinematic (shaft-speed + bearing-geometry) normalization in the envelope baselines.
The fixed-Hz features use exactly the same demodulation pipeline as `compute_order_envelope_features`
(per-window standardization, zero-phase 4th-order Butterworth band-pass 2-5.5 kHz, Hilbert squared envelope,
DC removal, Hann-windowed spectrum, unit L1 energy) but
  * interpolate the envelope spectrum onto a FIXED frequency grid (145 bins, 10-450 Hz) instead of the shaft-order grid, and
  * drop the BPFO/BPFI harmonic features and the BPFO/BPFI contrast (they require shaft speed and bearing geometry),
keeping the 4 scalar indicators (time kurtosis, crest factor, envelope kurtosis, spectral entropy) -> 149 features.
No recording metadata (rpm, bearing model) is used.

Runs Env-RF and Env-XGBoost with the core A2 protocol (same splits, seeds, train-only scaling, default
hyperparameters) and evaluates in-dataset (A2,B1) and zero-shot cross-dataset (A2,B2).

Outputs: results/fixed_hz_control/{runs.csv, preds/*.npz, summary.json}
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
from bearing_leakage_audit.data_pipeline import LeakageSafeScaler, create_protocol_splits  # noqa: E402
from bearing_leakage_audit.models import train_and_predict_shallow  # noqa: E402
from bearing_leakage_audit.stats_eval import compute_point_metrics  # noqa: E402

PROC = BASE / "data" / "processed"
OUT = BASE / "results" / "fixed_hz_control"
(OUT / "preds").mkdir(parents=True, exist_ok=True)
DATASETS = ["CWRU", "Paderborn", "HUST"]
MODELS = ["Env-RF", "Env-XGBoost"]
SEEDS = [42, 1042, 2042, 3042, 4042]
FS = 12000
GRID_HZ = np.linspace(10.0, 450.0, 145)


def fixed_hz_envelope_features(windows: np.ndarray, band=(2000.0, 5500.0), chunk: int = 2048) -> np.ndarray:
    out = []
    nyq = 0.5 * FS
    sos = scipy.signal.butter(4, [max(100.0, band[0]) / nyq, min(nyq * 0.95, band[1]) / nyq], btype="bandpass", output="sos")
    L = windows.shape[1]
    hann = np.hanning(L)[None, :]
    freqs = np.fft.rfftfreq(L, d=1.0 / FS)
    for i in range(0, len(windows), chunk):
        w = windows[i:i + chunk].astype(np.float64)
        w = (w - w.mean(1, keepdims=True)) / (w.std(1, keepdims=True) + 1e-8)
        kurt = np.mean(w ** 4, axis=1, keepdims=True)
        crest = np.max(np.abs(w), axis=1, keepdims=True)
        env = np.abs(scipy.signal.hilbert(scipy.signal.sosfiltfilt(sos, w, axis=1), axis=1)) ** 2
        env_kurt = np.mean(((env - env.mean(1, keepdims=True)) / (env.std(1, keepdims=True) + 1e-8)) ** 4, axis=1, keepdims=True)
        env = env - env.mean(1, keepdims=True)
        spec = np.abs(np.fft.rfft(env * hann, axis=1))
        spec = spec / (spec.sum(1, keepdims=True) + 1e-8)
        ent = -np.sum(spec * np.log(spec + 1e-12), axis=1, keepdims=True) / math.log(spec.shape[1])
        grid = np.stack([np.interp(GRID_HZ, freqs, row) for row in spec])
        out.append(np.concatenate([grid, kurt, crest, env_kurt, ent], axis=1).astype(np.float32))
    return np.concatenate(out, axis=0)


def main():
    bundles = {d: dict(np.load(PROC / f"{d.lower()}_bundle.npz", allow_pickle=False)) for d in DATASETS}
    feats = {}
    for d in DATASETS:
        f = OUT / f"features_{d}.npy"
        if f.exists():
            feats[d] = np.load(f)
        else:
            feats[d] = fixed_hz_envelope_features(bundles[d]["windows"])
            np.save(f, feats[d])
        print(d, "features", feats[d].shape, flush=True)
    rows = []
    for src in DATASETS:
        b = bundles[src]
        y = b["labels"]
        for seed in SEEDS:
            tr, va, te = create_protocol_splits(y, b["bearing_ids"], b["recording_ids"], protocol="A2", seed=seed)
            sc = LeakageSafeScaler(mode="train_only").fit(feats[src][tr], train_ids=tr)
            ev = {src: sc.transform(feats[src][te])}
            for t in DATASETS:
                if t != src:
                    ev[t] = sc.transform(feats[t])
            for m in MODELS:
                probs, _ = train_and_predict_shallow(m, sc.transform(feats[src][tr]), y[tr], ev, seed=seed)
                np.savez_compressed(OUT / "preds" / f"fixedhz_{src}_A2_{m}_s{seed}.npz", **{f"probs_{k}": v for k, v in probs.items()})
                for k, p in probs.items():
                    yt = y[te] if k == src else bundles[k]["labels"]
                    pm = compute_point_metrics(yt, p)
                    rows.append({"source_dataset": src, "target_dataset": k, "regime": "B1_InDataset" if k == src else "B2_CrossDataset",
                                 "model": m, "seed": seed, "macro_f1": round(pm["macro_f1"], 6), "ece": round(pm["ece"], 6)})
                print(src, seed, m, "B1 F1", round([r for r in rows if r["target_dataset"] == src][-1]["macro_f1"], 4), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "runs.csv", index=False)
    summary = {"features": "fixed-Hz envelope spectrum, 145 bins 10-450 Hz + 4 scalar indicators (149), no rpm / bearing geometry",
               "mean_macro_f1": df.groupby(["regime", "model"]).macro_f1.mean().round(4).unstack().to_dict(orient="index")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
