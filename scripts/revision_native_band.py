"""
Revision analyses on CPU (amendment_003.md):

(1) Preregistered native-band sensitivity analysis (preregistration Sec. 4.3: "dataset-native high-frequency band in
    sensitivity analysis"; omitted from the first submission draft and now carried out). Envelope features are computed
    at each recording's NATIVE sampling rate (CWRU 12/48 kHz, Paderborn 64 kHz, HUST 51.2 kHz) with the same 170.7 ms
    windows (stride 85.3 ms, <= 60 per recording) and the same order-normalized feature definition (168 features).
    The demodulation band is chosen per recording without labels: among fixed candidate bands
    [2-5.5, 5.5-10, 10-16, 16-24] kHz below 0.95 x native Nyquist, the band with the largest kurtosis of the band-passed
    recording is used (a simplified spectral-kurtosis selection; identical rule on source and target).
(2) Trivial vibration-level baseline: Random Forest on the window log-RMS (1 feature) of the core 12 kHz windows.

Both use the core A2 protocol (same bearing-group splits, seeds, default RF / XGBoost) and evaluate (A2,B1) and (A2,B2).
Outputs: results/revision/{native_band,logrms}/runs.csv, preds/*.npz
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal
import scipy.stats

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
import bearing_leakage_audit.data_pipeline as dp  # noqa: E402
from bearing_leakage_audit.models import train_and_predict_shallow  # noqa: E402
from bearing_leakage_audit.stats_eval import compute_point_metrics  # noqa: E402

DATASETS = ["CWRU", "Paderborn", "HUST"]
SEEDS = [42, 1042, 2042, 3042, 4042]
OUT = BASE / "results" / "revision"
CANDIDATES = [(2000.0, 5500.0), (5500.0, 10000.0), (10000.0, 16000.0), (16000.0, 24000.0)]
LOADERS = {"CWRU": (dp.load_cwru_recordings, BASE / "data" / "raw" / "cwru"),
           "Paderborn": (dp.load_paderborn_recordings, BASE / "data" / "raw" / "paderborn" / "extracted"),
           "HUST": (dp.load_hust_recordings, BASE / "data" / "raw" / "hust")}


def _native(raw_sig, fs_orig, fs_target=dp.FS_COMMON):  # keep native rate (DC removed), no resampling
    x = np.asarray(raw_sig, dtype=np.float64).ravel()
    return (x - x.mean()).astype(np.float32)


def select_band(sig, fs):
    nyq = 0.5 * fs
    best, best_k = CANDIDATES[0], -np.inf
    for lo, hi in CANDIDATES:
        if hi > 0.95 * nyq:
            continue
        sos = scipy.signal.butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        k = scipy.stats.kurtosis(scipy.signal.sosfiltfilt(sos, sig.astype(np.float64)))
        if k > best_k:
            best, best_k = (lo, hi), k
    return best


def native_bundle(name):
    f = OUT / "native_band" / f"native_{name.lower()}.npz"
    if f.exists():
        return dict(np.load(f, allow_pickle=False))
    orig = dp.resample_to_common_fs
    dp.resample_to_common_fs = _native
    try:
        loader, path = LOADERS[name]
        recs = loader(path)
    finally:
        dp.resample_to_common_fs = orig
    X, Y, Bi, R, BAND = [], [], [], [], []
    for rec in recs:
        fs = int(rec.fs_original)
        sig = rec.signal_12k  # native-rate signal (see _native)
        L = int(round(2048 * fs / dp.FS_COMMON))
        stride = L // 2
        starts = np.arange(0, len(sig) - L + 1, stride)[:60]
        if len(starts) == 0:
            continue
        wins = np.stack([sig[s:s + L] for s in starts]).astype(np.float32)
        band = select_band(sig, fs)
        feats = dp.compute_order_envelope_features(wins, fs=fs, rpm=rec.rpm, bearing_model=rec.bearing_model, band_hz=band)
        n = len(wins)
        X.append(feats); Y.append(np.full(n, rec.label)); Bi += [rec.bearing_id] * n; R += [rec.recording_id] * n
        BAND += [f"{band[0]:.0f}-{band[1]:.0f}"] * n
    b = {"env_features": np.concatenate(X).astype(np.float32), "labels": np.concatenate(Y).astype(np.int64),
         "bearing_ids": np.array(Bi, dtype=str), "recording_ids": np.array(R, dtype=str), "band": np.array(BAND, dtype=str)}
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **b)
    return b


def run(tag, bundles, key, models):
    out = OUT / tag
    (out / "preds").mkdir(parents=True, exist_ok=True)
    rows = []
    for src in DATASETS:
        b = bundles[src]
        y = b["labels"]
        for seed in SEEDS:
            tr, va, te = dp.create_protocol_splits(y, b["bearing_ids"], b["recording_ids"], protocol="A2", seed=seed)
            sc = dp.LeakageSafeScaler(mode="train_only").fit(b[key][tr], train_ids=tr)
            ev = {src: sc.transform(b[key][te])}
            for t in DATASETS:
                if t != src:
                    ev[t] = sc.transform(bundles[t][key])
            for m in models:
                probs, _ = train_and_predict_shallow(m, sc.transform(b[key][tr]), y[tr], ev, seed=seed)
                np.savez_compressed(out / "preds" / f"{tag}_{src}_A2_{m}_s{seed}.npz", **{f"probs_{k}": v for k, v in probs.items()})
                for k, p in probs.items():
                    yt = y[te] if k == src else bundles[k]["labels"]
                    pm = compute_point_metrics(yt, p)
                    rows.append({"source_dataset": src, "target_dataset": k, "regime": "B1" if k == src else "B2",
                                 "model": m, "seed": seed, "macro_f1": round(pm["macro_f1"], 6), "ece": round(pm["ece"], 6)})
        print(tag, src, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)
    print(df.groupby(["regime", "model"]).macro_f1.mean().round(4), flush=True)


def main():
    t0 = time.time()
    core = {d: dict(np.load(BASE / "data" / "processed" / f"{d.lower()}_bundle.npz", allow_pickle=False)) for d in DATASETS}
    logrms = {}
    for d in DATASETS:
        w = core[d]["windows"].astype(np.float64)
        logrms[d] = dict(core[d])
        logrms[d]["logrms"] = np.log(np.sqrt((w ** 2).mean(1)) + 1e-12)[:, None].astype(np.float32)
    run("logrms", logrms, "logrms", ["Env-RF"])
    nat = {}
    for d in DATASETS:
        nat[d] = native_bundle(d)
        same = set(np.unique(nat[d]["bearing_ids"])) == set(np.unique(core[d]["bearing_ids"]))
        bands, cnt = np.unique(nat[d]["band"], return_counts=True)
        print(d, "native windows", nat[d]["env_features"].shape, "same groups", same, "bands", dict(zip(bands, cnt)), flush=True)
        assert same
    run("native_band", nat, "env_features", ["Env-RF", "Env-XGBoost"])
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
