"""
Two-stage intervals for the post-hoc H3 fairness controls (amendment_003.md).

Same procedure as scripts/two_stage_inference.py: stage 1 resamples target bearings (class-stratified, shared per target
dataset, identical RNG -> contrasts are paired across prediction sources), stage 2 resamples the five seeds within each
of the six transfer pairs. B = 10,000. Point estimates are means over 6 pairs x 5 seeds.

Outputs: results/order_tracked_control/inference.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
from split_level_inference import DATASETS, PAIRS, SEEDS, B, b2_bootstrap, r4  # noqa: E402

ENV = ["Env-RF", "Env-XGBoost"]
DEEP = ["1D-CNN", "WDCNN", "ResNet-1D"]
OT = [f"OT-{m}" for m in DEEP]


def summarize(bt, pt, extra=None):
    d = {"point": r4(pt), "ci_low": r4(np.percentile(bt, 2.5)), "ci_high": r4(np.percentile(bt, 97.5))}
    if extra:
        d.update(extra)
    return d


def main():
    P = BASE / "data" / "processed"
    core_b = {d: dict(np.load(P / f"{d.lower()}_bundle.npz", allow_pickle=False)) for d in DATASETS}
    ord_b = {d: dict(np.load(P / f"order_{d.lower()}_bundle.npz", allow_pickle=False)) for d in DATASETS}
    core = lambda m, s, seed: BASE / "results" / "predictions" / f"core_{s}_A2_{m}_s{seed}.npz"
    ctrl = lambda m, s, seed: BASE / "results" / "order_tracked_control" / "preds" / f"ctrl_{s}_A2_{m}_s{seed}.npz"
    fixed = lambda m, s, seed: BASE / "results" / "fixed_hz_control" / "preds" / f"fixedhz_{s}_A2_{m}_s{seed}.npz"

    run_core = b2_bootstrap(core_b, core)
    run_ctrl_core = b2_bootstrap(core_b, ctrl)     # Env-MLP (core windows / features)
    run_ctrl_ord = b2_bootstrap(ord_b, ctrl)       # order-tracked deep (angle-domain windows, same bearing groups)
    run_fix = b2_bootstrap(core_b, fixed)
    R = {m: run_core(m) for m in ENV + DEEP}
    R["Env-MLP"] = run_ctrl_core("Env-MLP")
    R.update({m: run_ctrl_ord(m) for m in OT})
    R.update({f"FixedHz-{m}": run_fix(m) for m in ENV})

    nP, nS = len(PAIRS), len(SEEDS)
    sidx = np.random.RandomState(2042).randint(0, nS, size=(B, nP, nS))
    rows = np.arange(nP)[None, :, None]
    cols = np.arange(B)[:, None, None]

    def two_stage(f1b):
        A = f1b.reshape(nP, nS, B).transpose(2, 0, 1)
        return A[cols, rows, sidx].mean(axis=(1, 2))

    T = {k: two_stage(v[0]) for k, v in R.items()}
    PT = {k: v[1].mean() for k, v in R.items()}
    out = {"meta": {"B": B, "procedure": "two-stage: target-bearing clusters + seeds within pairs (paired)"},
           "mean_B2_macro_f1": {k: summarize(T[k], PT[k]) for k in T}, "contrasts": {}}
    C = out["contrasts"]
    best = lambda names: (np.stack([T[n] for n in names]).max(0), max(PT[n] for n in names))
    ot_b, ot_p = best(OT)
    env_b, env_p = best(ENV)
    dp_b, dp_p = best(DEEP)
    fx_b, fx_p = best([f"FixedHz-{m}" for m in ENV])
    C["best_order_tracked_deep_minus_best_env"] = summarize(ot_b - env_b, ot_p - env_p, {"p_one_sided_deep_superior": r4(((ot_b - env_b) <= 0).mean())})
    C["best_order_tracked_deep_minus_best_time_deep"] = summarize(ot_b - dp_b, ot_p - dp_p)
    C["best_order_tracked_deep_minus_best_fixed_hz_env"] = summarize(ot_b - fx_b, ot_p - fx_p)
    for m in DEEP:
        C[f"OT-{m}_minus_{m}"] = summarize(T[f"OT-{m}"] - T[m], PT[f"OT-{m}"] - PT[m])
    for m in ENV:
        C[f"Env-MLP_minus_{m}"] = summarize(T["Env-MLP"] - T[m], PT["Env-MLP"] - PT[m])
    # Sensitivity (reviewer concern): exclude CWRU as target (its healthy class is one bearing from one acquisition bank)
    keep = np.array([t != "CWRU" for s, t in PAIRS])
    nK = int(keep.sum())
    sidx_k = np.random.RandomState(2043).randint(0, nS, size=(B, nK, nS))
    rows_k = np.arange(nK)[None, :, None]

    def two_stage_k(f1b):
        A = f1b.reshape(nP, nS, B)[keep].transpose(2, 0, 1)
        return A[cols, rows_k, sidx_k].mean(axis=(1, 2))

    TK = {k: two_stage_k(v[0]) for k, v in R.items()}
    PK = {k: v[1].reshape(nP, nS)[keep].mean() for k, v in R.items()}
    bestk = lambda names: (np.stack([TK[n] for n in names]).max(0), max(PK[n] for n in names))
    out["excluding_CWRU_target"] = {"pairs": [f"{s}->{t}" for (s, t), k in zip(PAIRS, keep) if k],
                                    "mean_B2_macro_f1": {k: summarize(TK[k], PK[k]) for k in TK}}
    E = out["excluding_CWRU_target"]
    for lab, a, b in [("best_time_deep_minus_best_env", DEEP, ENV), ("best_order_tracked_deep_minus_best_env", OT, ENV),
                      ("best_time_deep_minus_best_fixed_hz_env", DEEP, [f"FixedHz-{m}" for m in ENV])]:
        (xa, pa), (xb, pb) = bestk(a), bestk(b)
        E[lab] = summarize(xa - xb, pa - pb, {"p_one_sided_first_superior": r4(((xa - xb) <= 0).mean())})
    for m in ENV:
        E[f"Env-MLP_minus_{m}"] = summarize(TK["Env-MLP"] - TK[m], PK["Env-MLP"] - PK[m])
    E["mean_deep_minus_mean_env"] = summarize(np.mean([TK[m] for m in DEEP], 0) - np.mean([TK[m] for m in ENV], 0),
                                              np.mean([PK[m] for m in DEEP]) - np.mean([PK[m] for m in ENV]))

    (BASE / "results" / "order_tracked_control" / "inference.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
