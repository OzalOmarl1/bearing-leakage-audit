"""
Split-level inference for in-dataset quantities and target-cluster contrasts for the fixed-Hz control (amendment_002.md).

Why split level: every A2 split holds out exactly ONE test bearing group per class (4-7 groups per class), and only
29 of the 47 groups ever enter a test set across the five seeds. A bearing-cluster bootstrap of in-dataset (B1)
quantities therefore either resamples never-tested groups (biasing the estimate towards zero) or, within a split,
has no between-bearing variation at all. The replicable unit for B1-based quantities is the train/test partition:
3 datasets x 5 seeds = 15 dataset-seed units. Intervals below resample seeds WITHIN each dataset (B = 10,000,
RandomState(42)); the point estimate is the mean over the 15 units (identical to the Table 2 / Table 4 cells).
Cross-dataset (B2) contrasts use a target-bearing cluster bootstrap (all target bearings are evaluated), with one shared
class-stratified resample of each target dataset per replicate; these intervals condition on the trained models.

Outputs: results/split_level_inference.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATASETS = ["CWRU", "Paderborn", "HUST"]
MODELS = ["Env-RF", "Env-XGBoost", "1D-CNN", "WDCNN", "ResNet-1D"]
DEEP, ENV = ["1D-CNN", "WDCNN", "ResNet-1D"], ["Env-RF", "Env-XGBoost"]
SEEDS = [42, 1042, 2042, 3042, 4042]
PAIRS = [(s, t) for s in DATASETS for t in DATASETS if s != t]
B = 10000


def r4(x):
    return round(float(x), 4)


def strat_seed_boot(units: pd.Series, rng) -> np.ndarray:
    """units indexed by (dataset, seed) -> bootstrap distribution of the mean (seeds resampled within dataset)."""
    arr = np.stack([units.loc[d].reindex(SEEDS).to_numpy() for d in DATASETS])  # (3, 5)
    idx = rng.randint(0, len(SEEDS), size=(B, len(DATASETS), len(SEEDS)))
    samp = np.take_along_axis(np.broadcast_to(arr, (B,) + arr.shape), idx, axis=2)
    return samp.mean(axis=(1, 2))


def summarize(units: pd.Series, rng) -> dict:
    bt = strat_seed_boot(units, rng)
    return {"point": r4(units.mean()), "ci_low": r4(np.percentile(bt, 2.5)), "ci_high": r4(np.percentile(bt, 97.5))}


def core_2x2(rng):
    raw = pd.read_csv(BASE / "results" / "raw_runs.csv")
    out = {}
    for m in MODELS:
        r = raw[raw.model == m]
        g = r.groupby(["protocol", "eval_regime", "source_dataset", "seed"]).macro_f1.mean()
        m11, m21 = g.loc[("A1", "B1_InDataset")], g.loc[("A2", "B1_InDataset")]
        m12, m22 = g.loc[("A1", "B2_CrossDataset")], g.loc[("A2", "B2_CrossDataset")]
        u = {"Delta_leak_B1": m11 - m21, "Delta_leak_B2": m12 - m22, "Delta_domain_A2": m21 - m22,
             "Delta_total": m11 - m22, "I_AxB": (m11 - m21) - (m12 - m22)}
        res = {k: summarize(v, rng) for k, v in u.items()}
        res["per_dataset_Delta_leak_B1"] = {
            d: {"mean": r4(u["Delta_leak_B1"].loc[d].mean()), "sd": r4(u["Delta_leak_B1"].loc[d].std(ddof=1)),
                "min": r4(u["Delta_leak_B1"].loc[d].min()), "max": r4(u["Delta_leak_B1"].loc[d].max())} for d in DATASETS}
        out[m] = res
    return out


def h2(rng):
    df = pd.read_csv(BASE / "results" / "h2_unperturbed" / "h2_unperturbed_runs.csv")
    out = {}
    for split in ["A2_CrossBearing", "A2_CrossCondition_3Class"]:
        out[split] = {}
        s = df[df.split_type == split]
        for m in MODELS:
            p = s[s.model == m].pivot_table(index=["source_dataset", "seed"], columns="norm_mode", values="macro_f1")
            out[split][m] = {"Delta_norm": summarize(p["global_leaky"] - p["train_only"], rng),
                             "Delta_inst": summarize(p["instance"] - p["train_only"], rng)}
    cr = df[df.split_type.str.startswith("CrossRig")]
    out["CrossRig"] = {}
    for m in MODELS:
        p = cr[cr.model == m].groupby(["source_dataset", "seed", "norm_mode"]).macro_f1.mean().unstack()
        out["CrossRig"][m] = {"Delta_inst": summarize(p["instance"] - p["train_only"], rng),
                              "Delta_global_target_stats": summarize(p["global_leaky"] - p["train_only"], rng)}
    return out


# ---------------------------------------------------------------- target-cluster bootstrap for B2 contrasts
def f1_from_cm(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    den = cm.sum(-1) + cm.sum(-2)
    return np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0).mean(-1)


def b2_bootstrap(bundles, pred_path_fn, rng_seed=7):
    """Return per (pair, seed) bootstrap Macro-F1 arrays (30, B) and point values (30,) for a prediction source."""
    rng = np.random.RandomState(rng_seed)
    ub, boot = {}, {}
    for t in DATASETS:
        bids = bundles[t]["bearing_ids"]
        ub[t] = np.unique(bids)
        lab = np.array([bundles[t]["labels"][bids == b][0] for b in ub[t]])
        idx = np.zeros((B, len(ub[t])), dtype=np.int64)
        p = 0
        for c in (0, 1, 2):
            ids = np.where(lab == c)[0]
            idx[:, p:p + len(ids)] = ids[rng.randint(0, len(ids), size=(B, len(ids)))]
            p += len(ids)
        boot[t] = idx

    def run(key):
        f1b, f1p = [], []
        for s, t in PAIRS:
            y, bids = bundles[t]["labels"], bundles[t]["bearing_ids"]
            pos = np.searchsorted(ub[t], bids)
            for seed in SEEDS:
                pr = np.load(pred_path_fn(key, s, seed))[f"probs_{t}"].argmax(1)
                cm = np.zeros((len(ub[t]), 3, 3))
                np.add.at(cm, (pos, y, pr), 1)
                f1b.append(f1_from_cm(cm[boot[t]].sum(1)))
                f1p.append(f1_from_cm(cm.sum(0)))
        return np.array(f1b), np.array(f1p)
    return run


def ci(bt, pt):
    return {"point": r4(pt), "ci_low": r4(np.percentile(bt, 2.5)), "ci_high": r4(np.percentile(bt, 97.5))}


def b2_contrasts():
    bundles = {d: dict(np.load(BASE / "data" / "processed" / f"{d.lower()}_bundle.npz", allow_pickle=False)) for d in DATASETS}
    core = lambda key, s, seed: BASE / "results" / "predictions" / f"core_{s}_{key[0]}_{key[1]}_s{seed}.npz"
    fixed = lambda key, s, seed: BASE / "results" / "fixed_hz_control" / "preds" / f"fixedhz_{s}_A2_{key}_s{seed}.npz"
    run_core = b2_bootstrap(bundles, core)
    run_fix = b2_bootstrap(bundles, fixed)  # same RNG seed -> identical target resamples (paired)
    C = {(p, m): run_core((p, m)) for p in ("A1", "A2") for m in MODELS}
    F = {m: run_fix(m) for m in ENV}
    mean_b = lambda d, k: d[k][0].mean(0)
    mean_p = lambda d, k: d[k][1].mean()
    out = {"Delta_leak_B2_target_cluster": {}, "fixed_hz": {}, "order_minus_fixed_hz": {}}
    for m in MODELS:
        out["Delta_leak_B2_target_cluster"][m] = ci(mean_b(C, ("A1", m)) - mean_b(C, ("A2", m)), mean_p(C, ("A1", m)) - mean_p(C, ("A2", m)))
    for m in ENV:
        out["fixed_hz"][m] = {"A2B2_mean_macro_f1": r4(mean_p(F, m))}
        out["order_minus_fixed_hz"][m] = ci(mean_b(C, ("A2", m)) - mean_b(F, m), mean_p(C, ("A2", m)) - mean_p(F, m))
    deep_b = np.stack([mean_b(C, ("A2", m)) for m in DEEP])
    deep_p = np.array([mean_p(C, ("A2", m)) for m in DEEP])
    fix_b = np.stack([mean_b(F, m) for m in ENV])
    fix_p = np.array([mean_p(F, m) for m in ENV])
    out["max_deep_minus_max_fixed_hz_env"] = ci(deep_b.max(0) - fix_b.max(0), deep_p.max() - fix_p.max())
    out["mean_deep_minus_mean_fixed_hz_env"] = ci(deep_b.mean(0) - fix_b.mean(0), deep_p.mean() - fix_p.mean())
    bt = deep_b.max(0) - fix_b.max(0)
    out["max_deep_minus_max_fixed_hz_env"]["p_one_sided_deep_superior_boot"] = r4((bt <= 0).mean())
    # per-pair fixed-Hz means
    pf = {}
    for m in ENV:
        vals = F[m][1].reshape(len(PAIRS), len(SEEDS)).mean(1)
        pf[m] = {f"{s}_to_{t}": r4(v) for (s, t), v in zip(PAIRS, vals)}
    out["fixed_hz_per_pair"] = pf
    return out


def main():
    rng = np.random.RandomState(42)
    res = {"meta": {"B": B, "unit_in_dataset": "dataset x seed (seeds resampled within dataset)",
                    "unit_cross_dataset": "target bearing cluster (class-stratified, shared per target dataset)"},
           "core_2x2_split_level": core_2x2(rng), "H2_split_level": h2(rng), "B2_target_cluster": b2_contrasts()}
    (BASE / "results" / "split_level_inference.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
