"""
Corrected H3 pair-by-pair target-bearing cluster bootstrap CIs (erratum to audit_2, Part A).

Problem in scripts/run_phase3_5_redteam_audit.py (Part A, H3 pairs):
  * the reported point estimate was the mean over the 5 source seeds of the per-seed Macro-F1, but
  * the bootstrap resampled the Macro-F1 of the *seed-pooled* confusion matrix,
so the CI described a different statistic and could exclude its own point estimate
(e.g. CWRU->Paderborn Env-RF: 0.2924 with CI [0.3724, 0.4333]).

Correction: identical data, identical RNG (RandomState(42)), identical class-stratified resampling of
target bearings (B = 10,000); in every bootstrap replicate the statistic is now the same one that is
reported, i.e. mean over seeds of the per-seed Macro-F1 computed on the resampled bearings.
Model differences use the same per-replicate statistic. With the identity resample the statistic
reproduces the reported means exactly (checked below).

Output: results/red_team_audit/h3_pair_cis_corrected.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
PROC_DIR = BASE_DIR / "data" / "processed"
PREDS_DIR = BASE_DIR / "results" / "predictions"
AUDIT_DIR = BASE_DIR / "results" / "red_team_audit"

DATASETS = ["CWRU", "Paderborn", "HUST"]
MODELS = ["Env-RF", "Env-XGBoost", "1D-CNN", "WDCNN", "ResNet-1D"]
DEEP = ["1D-CNN", "WDCNN", "ResNet-1D"]
SEEDS = [42, 1042, 2042, 3042, 4042]
N_BOOT = 10000


def macro_f1_from_cm(cm: np.ndarray) -> np.ndarray:
    """Macro-F1 over the last two axes (..., 3, 3); classes with no support and no predictions count 0."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    denom = cm.sum(axis=-1) + cm.sum(axis=-2)
    f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1e-12), 0.0)
    return f1.mean(axis=-1)


def main() -> None:
    bundles = {n: dict(np.load(PROC_DIR / f"{n.lower()}_bundle.npz", allow_pickle=False)) for n in DATASETS}
    original = json.loads((AUDIT_DIR / "phase3_5_redteam_report.json").read_text(encoding="utf-8"))
    orig_pairs = original["2_true_cluster_level_inference"]["H3_pair_by_pair_target_bearing_cluster_bootstrap"]

    rng = np.random.RandomState(42)  # same RNG stream as the original audit
    out = {}
    for src in DATASETS:
        for tgt in DATASETS:
            if src == tgt:
                continue
            key = f"{src}_to_{tgt}"
            y_true = bundles[tgt]["labels"]
            bids = bundles[tgt]["bearing_ids"]
            ub = np.unique(bids)
            C = len(ub)

            # per-seed, per-bearing confusion matrices: (S, C, 3, 3) counts
            cms = {}
            for m in MODELS:
                cm = np.zeros((len(SEEDS), C, 3, 3))
                for si, seed in enumerate(SEEDS):
                    p = np.load(PREDS_DIR / f"core_{src}_A2_{m}_s{seed}.npz", allow_pickle=False)[f"probs_{tgt}"]
                    yp = np.argmax(p, axis=1)
                    for bi, b in enumerate(ub):
                        mask = bids == b
                        np.add.at(cm[si, bi], (y_true[mask], yp[mask]), 1)
                cms[m] = cm

            # identical class-stratified bootstrap indices as the original audit
            cls_idx = {c: [bi for bi, b in enumerate(ub) if y_true[bids == b][0] == c] for c in (0, 1, 2)}
            boot = np.zeros((N_BOOT, C), dtype=np.int64)
            ptr = 0
            for c in (0, 1, 2):
                idx = np.array(cls_idx[c], dtype=np.int64)
                boot[:, ptr:ptr + len(idx)] = idx[rng.randint(0, len(idx), size=(N_BOOT, len(idx)))]
                ptr += len(idx)

            stat, point = {}, {}
            for m in MODELS:
                # (B, S, 3, 3): per replicate, per seed, confusion matrix summed over the resampled bearings
                summed = cms[m][:, boot].sum(axis=2).transpose(1, 0, 2, 3)
                stat[m] = macro_f1_from_cm(summed).mean(axis=1)          # mean over seeds, per replicate
                point[m] = float(macro_f1_from_cm(cms[m].sum(axis=1)).mean())  # identity resample
                reported = orig_pairs[key]["models"][m]["mean_f1_across_5seeds"]
                assert abs(round(point[m], 4) - reported) < 1e-4, (key, m, point[m], reported)

            res = {"n_target_bearing_clusters": int(C), "models": {}, "differences_vs_EnvRF": {}, "differences_vs_EnvXGB": {}}
            for m in MODELS:
                res["models"][m] = {
                    "mean_f1_across_5seeds": round(point[m], 4),
                    "cluster_boot_ci_low": round(float(np.percentile(stat[m], 2.5)), 4),
                    "cluster_boot_ci_high": round(float(np.percentile(stat[m], 97.5)), 4),
                }
            for ref, name in (("Env-RF", "differences_vs_EnvRF"), ("Env-XGBoost", "differences_vs_EnvXGB")):
                for dm in DEEP:
                    d = stat[dm] - stat[ref]
                    res[name][dm] = {
                        "diff_deep_minus_ref": round(point[dm] - point[ref], 4),
                        "cluster_ci_low": round(float(np.percentile(d, 2.5)), 4),
                        "cluster_ci_high": round(float(np.percentile(d, 97.5)), 4),
                    }
            out[key] = res

    meta = {
        "description": "Corrected H3 pair-by-pair CIs: bootstrap statistic = mean over seeds of per-seed Macro-F1 "
                       "on resampled target bearings (matches the reported point estimate). Supersedes the CIs in "
                       "phase3_5_redteam_report.json -> 2_true_cluster_level_inference -> "
                       "H3_pair_by_pair_target_bearing_cluster_bootstrap.",
        "n_boot": N_BOOT, "rng": "numpy RandomState(42), same draw order as the original audit",
    }
    (AUDIT_DIR / "h3_pair_cis_corrected.json").write_text(json.dumps({"meta": meta, "pairs": out}, indent=2),
                                                          encoding="utf-8")

    print(f"{'pair':22s} {'model':12s} {'mean':>7s}  corrected CI        | original CI")
    for key, res in out.items():
        for m in MODELS:
            r, o = res["models"][m], orig_pairs[key]["models"][m]
            print(f"{key:22s} {m:12s} {r['mean_f1_across_5seeds']:7.4f}  [{r['cluster_boot_ci_low']:.4f}, "
                  f"{r['cluster_boot_ci_high']:.4f}] | [{o['cluster_boot_ci_low']:.4f}, {o['cluster_boot_ci_high']:.4f}]")
        for dm in DEEP:
            r = res["differences_vs_EnvRF"][dm]
            print(f"{'':22s} {dm + '-RF':12s} {r['diff_deep_minus_ref']:+7.4f}  [{r['cluster_ci_low']:+.4f}, {r['cluster_ci_high']:+.4f}]")
    print("identity-resample check passed: all point estimates reproduce the reported means")


if __name__ == "__main__":
    main()
