"""
Two-stage bootstrap for cross-dataset (B2) contrasts (amendment_002.md, section 10).

The target-cluster intervals in split_level_inference.py resample target bearings only and therefore condition on the
trained models (training-split and seed variability is ignored). This script adds training variability: in every
replicate, (1) target bearings are resampled exactly as in split_level_inference.b2_bootstrap (class-stratified,
shared per target dataset, so model contrasts stay paired), and (2) the five seeds are resampled with replacement
within each of the six transfer pairs (shared across models and protocols, so contrasts stay paired).
Point estimates are unchanged (mean over 6 pairs x 5 seeds). B = 10,000.

Outputs: results/two_stage_inference.json
"""
from __future__ import annotations

import json

import numpy as np

from split_level_inference import (BASE, DATASETS, DEEP, ENV, MODELS, PAIRS, SEEDS, B, b2_bootstrap, r4)


def summarize(bt, pt, extra=None):
    d = {"point": r4(pt), "ci_low": r4(np.percentile(bt, 2.5)), "ci_high": r4(np.percentile(bt, 97.5))}
    if extra:
        d.update(extra)
    return d


def main():
    bundles = {d: dict(np.load(BASE / "data" / "processed" / f"{d.lower()}_bundle.npz", allow_pickle=False)) for d in DATASETS}
    core = lambda key, s, seed: BASE / "results" / "predictions" / f"core_{s}_{key[0]}_{key[1]}_s{seed}.npz"
    fixed = lambda key, s, seed: BASE / "results" / "fixed_hz_control" / "preds" / f"fixedhz_{s}_A2_{key}_s{seed}.npz"
    run_core = b2_bootstrap(bundles, core)
    run_fix = b2_bootstrap(bundles, fixed)  # same RNG seed -> identical target resamples (paired)
    C = {(p, m): run_core((p, m)) for p in ("A1", "A2") for m in MODELS}
    F = {m: run_fix(m) for m in ENV}

    nP, nS = len(PAIRS), len(SEEDS)
    sidx = np.random.RandomState(2042).randint(0, nS, size=(B, nP, nS))  # seed resample within each pair
    rows = np.arange(nP)[None, :, None]
    cols = np.arange(B)[:, None, None]

    def two_stage(f1b):  # f1b: (30, B), units ordered pair-major / seed-minor -> (B,)
        A = f1b.reshape(nP, nS, B).transpose(2, 0, 1)  # (B, pairs, seeds)
        return A[cols, rows, sidx].mean(axis=(1, 2))

    T = {k: two_stage(v[0]) for k, v in C.items()}
    TF = {m: two_stage(F[m][0]) for m in ENV}
    P = {k: v[1].mean() for k, v in C.items()}
    PF = {m: F[m][1].mean() for m in ENV}

    out = {"meta": {"B": B, "stage_1": "target bearing clusters (class-stratified, shared per target dataset)",
                    "stage_2": "seeds resampled with replacement within each transfer pair (shared across models)"},
           "Delta_leak_B2": {}, "order_minus_fixed_hz": {}}
    for m in MODELS:
        bt = T[("A1", m)] - T[("A2", m)]
        out["Delta_leak_B2"][m] = summarize(bt, P[("A1", m)] - P[("A2", m)])

    deep_b = np.stack([T[("A2", m)] for m in DEEP]); env_b = np.stack([T[("A2", m)] for m in ENV])
    deep_p = np.array([P[("A2", m)] for m in DEEP]); env_p = np.array([P[("A2", m)] for m in ENV])
    bt = deep_b.max(0) - env_b.max(0)
    out["H3_max_deep_minus_max_env"] = summarize(bt, deep_p.max() - env_p.max(), {
        "p_one_sided_deep_superior_boot": r4((bt <= 0).mean()),
        "p_tost_noninferiority_env_delta_0.03_boot": r4((bt >= 0.03).mean())})
    bt = deep_b.mean(0) - env_b.mean(0)
    out["H3_mean_deep_minus_mean_env"] = summarize(bt, deep_p.mean() - env_p.mean(), {
        "p_one_sided_deep_superior_boot": r4((bt <= 0).mean()),
        "p_tost_noninferiority_env_delta_0.03_boot": r4((bt >= 0.03).mean())})

    for m in ENV:
        out["order_minus_fixed_hz"][m] = summarize(T[("A2", m)] - TF[m], P[("A2", m)] - PF[m])
    fix_b = np.stack([TF[m] for m in ENV]); fix_p = np.array([PF[m] for m in ENV])
    bt = deep_b.max(0) - fix_b.max(0)
    out["max_deep_minus_max_fixed_hz_env"] = summarize(bt, deep_p.max() - fix_p.max(), {
        "p_one_sided_deep_superior_boot": r4((bt <= 0).mean())})

    (BASE / "results" / "two_stage_inference.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
