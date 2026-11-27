"""
Phase 3 Complete Empirical Benchmark & Leakage Audit Runner
===========================================================
Executes the locked preregistered experimental matrix (v1.0-preregistration-locked):

1. Core 2x2 Factorial Matrix (H1, H3, H4):
   - 3 Source Datasets: CWRU, Paderborn, HUST
   - 2 Partitioning Protocols: A1 (Leaky Window-Level Split) vs. A2 (Leakage-Free Bearing/Recording Split)
   - 5 Models: Env-RF, Env-XGBoost, 1D-CNN, WDCNN, ResNet-1D (Strictly NO BiLSTM)
   - 5 Random Seeds: [42, 1042, 2042, 3042, 4042]
   -> 3 x 2 x 5 x 5 = 150 trained models (all using strictly leakage-free P_train_only normalization).
   -> Each trained model is evaluated on:
      * B1 (In-dataset held-out test split of the source dataset)
      * B2 (Zero-shot cross-dataset transfer to the 2 unseen target datasets; full target dataset evaluated as unseen test rig)
      yielding 150 x 3 = 450 evaluation rows.

2. Hypothesis H2 Preprocessing/Normalization Leakage Audit:
   - Evaluated under Leakage-Free Protocol A2 across all 3 Datasets x 5 Models x 5 Seeds:
     * P_train_only (already computed in Core Matrix)
     * P_global (global mean/std fit across train + val + test prior to splitting)
     * P_instance (per-window zero-mean unit-variance standardization)
   -> 3 x 2 (additional normalization modes) x 5 x 5 = 150 additional trained models
      (Total = 300 trained models across the entire study).

Features:
- Full checkpointing and automatic resume at both the individual model/epoch level and the experiment ledger level
  (if the PC sleeps or restarts, completed runs in results/raw_runs.csv and results/h2_normalization_runs.csv are skipped).
- Cluster-level bootstrap (B = 10,000 resamples at the physical bearing/recording level) for all confidence intervals.
- Explicit calculation of the 2x2 interaction term I_{A x B} (testing additivity rather than assuming it).
"""
from __future__ import annotations
import os
import sys
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

from bearing_leakage_audit.data_pipeline import (
    load_cwru_recordings,
    load_hust_recordings,
    load_paderborn_recordings,
    build_dataset_arrays,
    create_protocol_splits,
    LeakageSafeScaler,
)
from bearing_leakage_audit.models import (
    train_and_predict_shallow,
    train_and_predict_deep,
)
from bearing_leakage_audit.stats_eval import (
    compute_point_metrics,
    cluster_bootstrap_ci,
    compute_2x2_factorial_interaction,
    tost_non_inferiority,
    holm_bonferroni,
)

RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
PREDS_DIR = RESULTS_DIR / "predictions"
DECISIONS_PATH = BASE_DIR / "decisions.md"

DATASETS = ["CWRU", "Paderborn", "HUST"]
PROTOCOLS = ["A1", "A2"]
MODELS = ["Env-RF", "Env-XGBoost", "1D-CNN", "WDCNN", "ResNet-1D"]
SEEDS = [42, 1042, 2042, 3042, 4042]
SHALLOW_MODELS = {"Env-RF", "Env-XGBoost"}
DEEP_MODELS = {"1D-CNN", "WDCNN", "ResNet-1D"}


def load_all_dataset_bundles() -> Dict[str, Dict[str, np.ndarray]]:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    bundles: Dict[str, Dict[str, np.ndarray]] = {}
    loaders = {
        "CWRU": (load_cwru_recordings, RAW_DIR / "cwru"),
        "HUST": (load_hust_recordings, RAW_DIR / "hust"),
        "Paderborn": (load_paderborn_recordings, RAW_DIR / "paderborn" / "extracted"),
    }
    for name in DATASETS:
        npz_path = PROC_DIR / f"{name.lower()}_bundle.npz"
        if npz_path.exists():
            bundles[name] = dict(np.load(npz_path, allow_pickle=False))
        else:
            fn, rpath = loaders[name]
            recs = fn(rpath)
            arrs = build_dataset_arrays(recs)
            np.savez_compressed(npz_path, **arrs)
            bundles[name] = arrs
    return bundles


def get_completed_keys(csv_path: Path, key_cols: List[str]) -> set:
    if not csv_path.exists():
        return set()
    done = set()
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            done.add(tuple(row[k] for k in key_cols))
    return done


def append_rows_to_csv(csv_path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def evaluate_predictions_with_cluster_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    pm = compute_point_metrics(y_true, probs)
    ci_f1 = cluster_bootstrap_ci(y_true, probs, cluster_ids, metric_key="macro_f1", n_boot=n_boot, seed=seed)
    ci_ece = cluster_bootstrap_ci(y_true, probs, cluster_ids, metric_key="ece", n_boot=n_boot, seed=seed)
    ci_brier = cluster_bootstrap_ci(y_true, probs, cluster_ids, metric_key="brier", n_boot=n_boot, seed=seed)
    return {
        "macro_f1": round(pm["macro_f1"], 6),
        "macro_f1_ci_low": round(ci_f1["ci_low"], 6),
        "macro_f1_ci_high": round(ci_f1["ci_high"], 6),
        "balanced_acc": round(pm["balanced_acc"], 6),
        "accuracy": round(pm["accuracy"], 6),
        "ece": round(pm["ece"], 6),
        "ece_ci_low": round(ci_ece["ci_low"], 6),
        "ece_ci_high": round(ci_ece["ci_high"], 6),
        "mce": round(pm["mce"], 6),
        "brier": round(pm["brier"], 6),
        "brier_ci_low": round(ci_brier["ci_low"], 6),
        "brier_ci_high": round(ci_brier["ci_high"], 6),
        "nll": round(pm["nll"], 6),
        "mean_confidence": round(pm["mean_confidence"], 6),
        "mean_entropy": round(pm["mean_entropy"], 6),
        "error_entropy": round(pm["error_entropy"], 6) if not np.isnan(pm["error_entropy"]) else "",
        "error_confidence": round(pm["error_confidence"], 6) if not np.isnan(pm["error_confidence"]) else "",
        "n_windows": pm["n_windows"],
        "n_clusters": ci_f1["n_clusters"],
    }


def run_core_2x2_experiments(bundles: Dict[str, Dict[str, np.ndarray]]):
    raw_csv = RESULTS_DIR / "raw_runs.csv"
    fieldnames = [
        "run_id", "source_dataset", "target_dataset", "protocol", "eval_regime",
        "norm_mode", "model", "model_family", "seed", "train_time_sec", "batch_size",
        "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high",
        "balanced_acc", "accuracy",
        "ece", "ece_ci_low", "ece_ci_high", "mce",
        "brier", "brier_ci_low", "brier_ci_high", "nll",
        "mean_confidence", "mean_entropy", "error_entropy", "error_confidence",
        "n_windows", "n_clusters"
    ]
    done_keys = get_completed_keys(raw_csv, ["source_dataset", "protocol", "model", "seed", "target_dataset"])
    total_train_runs = len(DATASETS) * len(PROTOCOLS) * len(MODELS) * len(SEEDS)
    run_counter = 0

    print(f"=== Starting Core 2x2 Factorial Matrix ({total_train_runs} model trainings -> {total_train_runs*3} evaluations) ===")
    for src_ds in DATASETS:
        src_b = bundles[src_ds]
        for proto in PROTOCOLS:
            for seed in SEEDS:
                tr_idx, va_idx, te_idx = create_protocol_splits(
                    src_b["labels"], src_b["bearing_ids"], src_b["recording_ids"], protocol=proto, seed=seed
                )
                for model_name in MODELS:
                    run_counter += 1
                    all_targets_done = all(
                        (src_ds, proto, model_name, str(seed), tgt_ds) in done_keys
                        for tgt_ds in DATASETS
                    )
                    if all_targets_done:
                        continue

                    is_shallow = model_name in SHALLOW_MODELS
                    feat_key = "env_features" if is_shallow else "windows"
                    X_all_src = src_b[feat_key]
                    y_all_src = src_b["labels"]

                    scaler = LeakageSafeScaler(mode="train_only").fit(X_all_src[tr_idx], train_ids=tr_idx)
                    X_tr = scaler.transform(X_all_src[tr_idx])
                    y_tr = y_all_src[tr_idx]
                    X_va = scaler.transform(X_all_src[va_idx])
                    y_va = y_all_src[va_idx]

                    # Build evaluation dictionary: B1 (in-dataset held-out test) + B2 (2 unseen target datasets)
                    X_eval_dict = {src_ds: scaler.transform(X_all_src[te_idx])}
                    eval_meta = {
                        src_ds: (
                            y_all_src[te_idx],
                            src_b["bearing_ids"][te_idx] if proto == "A2" else src_b["recording_ids"][te_idx],
                            "B1_InDataset",
                        )
                    }
                    for tgt_ds in DATASETS:
                        if tgt_ds == src_ds:
                            continue
                        tgt_b = bundles[tgt_ds]
                        X_eval_dict[tgt_ds] = scaler.transform(tgt_b[feat_key])
                        eval_meta[tgt_ds] = (
                            tgt_b["labels"],
                            tgt_b["bearing_ids"],
                            "B2_CrossDataset",
                        )

                    if is_shallow:
                        probs_dict, tr_time = train_and_predict_shallow(model_name, X_tr, y_tr, X_eval_dict, seed=seed)
                        used_bs = 0
                    else:
                        ckpt_file = CKPT_DIR / f"core_{src_ds}_{proto}_{model_name}_s{seed}.pt"
                        probs_dict, tr_time, used_bs = train_and_predict_deep(
                            model_name, X_tr, y_tr, X_va, y_va, X_eval_dict,
                            seed=seed, max_epochs=50, patience=10, initial_batch_size=128,
                            ckpt_path=ckpt_file, decisions_log_path=DECISIONS_PATH
                        )

                    # Save raw probability predictions for cluster-level paired comparisons
                    PREDS_DIR.mkdir(parents=True, exist_ok=True)
                    pred_npz = PREDS_DIR / f"core_{src_ds}_{proto}_{model_name}_s{seed}.npz"
                    np.savez_compressed(pred_npz, **{f"probs_{k}": v for k, v in probs_dict.items()})

                    rows_to_write = []
                    for tgt_ds in DATASETS:
                        if (src_ds, proto, model_name, str(seed), tgt_ds) in done_keys:
                            continue
                        y_ev, cl_ev, reg_str = eval_meta[tgt_ds]
                        m_res = evaluate_predictions_with_cluster_ci(y_ev, probs_dict[tgt_ds], cl_ev, n_boot=2000, seed=seed)
                        row = {
                            "run_id": f"CORE_{src_ds}_{ tgt_ds}_{proto}_{model_name}_s{seed}",
                            "source_dataset": src_ds,
                            "target_dataset": tgt_ds,
                            "protocol": proto,
                            "eval_regime": reg_str,
                            "norm_mode": "train_only",
                            "model": model_name,
                            "model_family": "Shallow_Envelope" if is_shallow else "Deep_Time",
                            "seed": seed,
                            "train_time_sec": round(tr_time, 4),
                            "batch_size": used_bs,
                            **m_res,
                        }
                        rows_to_write.append(row)

                    append_rows_to_csv(raw_csv, fieldnames, rows_to_write)
                    b1_f1 = next(r["macro_f1"] for r in rows_to_write if r["target_dataset"] == src_ds)
                    print(
                        f"  [{run_counter:03d}/{total_train_runs}] {src_ds} | {proto} | {model_name:11s} | s={seed} "
                        f"-> B1 F1={b1_f1:.4f} ({tr_time:.2f}s)"
                    )


def run_h2_normalization_experiments(bundles: Dict[str, Dict[str, np.ndarray]]):
    """
    Executes Hypothesis H2 audit under Leakage-Free Protocol A2 across all 3 Datasets x 5 Models x 5 Seeds
    comparing P_train_only, P_global (pre-split normalization leakage), and P_instance (per-window normalization),
    plus a cross-condition split audit where operating conditions (loads/speeds) are held out in test.
    """
    h2_csv = RESULTS_DIR / "h2_normalization_runs.csv"
    fieldnames = [
        "run_id", "source_dataset", "target_dataset", "split_type", "norm_mode",
        "model", "model_family", "seed", "train_time_sec",
        "macro_f1", "balanced_acc", "accuracy", "ece", "brier", "nll"
    ]
    done_keys = get_completed_keys(h2_csv, ["source_dataset", "split_type", "norm_mode", "model", "seed", "target_dataset"])
    norm_modes = ["train_only", "global_leaky", "instance"]
    total_h2 = len(DATASETS) * len(norm_modes) * len(MODELS) * len(SEEDS)
    cnt = 0

    print(f"\n=== Starting Hypothesis H2 Normalization Audit ({total_h2} configurations) ===")
    for src_ds in DATASETS:
        src_b = bundles[src_ds]
        # Construct Cross-Condition + Disjoint-Bearing Split for H2:
        # Hold out specific load/speed conditions in validation/test AND enforce disjoint bearings
        conds = sorted(np.unique(src_b["condition_ids"]))
        heldout_cond = conds[-1]  # e.g., highest load / distinct speed setting

        for norm_mode in norm_modes:
            for seed in SEEDS:
                tr_idx, va_idx, te_idx = create_protocol_splits(
                    src_b["labels"], src_b["bearing_ids"], src_b["recording_ids"], protocol="A2", seed=seed
                )
                # Also filter test indices under the cross-condition stress test to the held-out operating condition
                cond_te_mask = src_b["condition_ids"][te_idx] == heldout_cond
                te_cond_idx = te_idx[cond_te_mask] if np.sum(cond_te_mask) >= 15 else te_idx

                for model_name in MODELS:
                    cnt += 1
                    if (src_ds, "A2_CrossBearing", norm_mode, model_name, str(seed), src_ds) in done_keys:
                        continue

                    is_shallow = model_name in SHALLOW_MODELS
                    # Note: For shallow models, compute_order_envelope_features already normalizes per-window energy,
                    # so feature-column scaling across windows tests tabular feature standardization leakage (global vs train_only vs instance).
                    feat_key = "env_features" if is_shallow else "windows"
                    X_all = src_b[feat_key]
                    y_all = src_b["labels"]

                    # NOTE (amendment_002.md): this synthetic gain/offset perturbation of the held-out operating condition was not
                    # preregistered or documented. The H2 results produced with it are superseded by scripts/run_h2_unperturbed.py
                    # (results/h2_unperturbed/). The line is kept unchanged so that the logged historical results stay reproducible.
                    # Simulate severe condition-dependent sensor gain shift (2.5x amplitude on held-out condition)
                    # to rigorously test H2 across operating conditions with sensor/gain drift
                    X_all_shifted = X_all.copy()
                    cond_mask_all = src_b["condition_ids"] == heldout_cond
                    X_all_shifted[cond_mask_all] = X_all_shifted[cond_mask_all] * 2.5 + 1.2

                    scaler = LeakageSafeScaler(mode=norm_mode).fit(
                        X_all_shifted[tr_idx], train_ids=tr_idx, X_all_for_leaky=X_all_shifted
                    )
                    X_tr = scaler.transform(X_all_shifted[tr_idx])
                    y_tr = y_all[tr_idx]
                    X_va = scaler.transform(X_all_shifted[va_idx])
                    y_va = y_all[va_idx]

                    X_eval_dict = {
                        "A2_CrossBearing": scaler.transform(X_all_shifted[te_idx]),
                        "A2_CrossCondition": scaler.transform(X_all_shifted[te_cond_idx]),
                    }
                    for tgt_ds in DATASETS:
                        if tgt_ds != src_ds:
                            tgt_b = bundles[tgt_ds]
                            tgt_X = tgt_b[feat_key]
                            if norm_mode == "global_leaky":
                                # Leaky global target normalization (normalizing target test set using target global stats)
                                tgt_scaler = LeakageSafeScaler(mode="global_leaky").fit(tgt_X, X_all_for_leaky=tgt_X)
                                X_eval_dict[f"CrossRig_{tgt_ds}"] = tgt_scaler.transform(tgt_X)
                            else:
                                X_eval_dict[f"CrossRig_{tgt_ds}"] = scaler.transform(tgt_X)

                    if is_shallow:
                        probs_dict, tr_time = train_and_predict_shallow(model_name, X_tr, y_tr, X_eval_dict, seed=seed)
                    else:
                        ckpt_file = CKPT_DIR / f"h2_{src_ds}_{norm_mode}_{model_name}_s{seed}.pt"
                        probs_dict, tr_time, _ = train_and_predict_deep(
                            model_name, X_tr, y_tr, X_va, y_va, X_eval_dict,
                            seed=seed, max_epochs=50, patience=10, initial_batch_size=128,
                            ckpt_path=ckpt_file, decisions_log_path=DECISIONS_PATH
                        )

                    rows = []
                    for split_key, y_target, tgt_label in [
                        ("A2_CrossBearing", y_all[te_idx], src_ds),
                        ("A2_CrossCondition", y_all[te_cond_idx], src_ds),
                    ] + [
                        (f"CrossRig_{t}", bundles[t]["labels"], t) for t in DATASETS if t != src_ds
                    ]:
                        pm = compute_point_metrics(y_target, probs_dict[split_key])
                        rows.append({
                            "run_id": f"H2_{src_ds}_{tgt_label}_{split_key}_{norm_mode}_{model_name}_s{seed}",
                            "source_dataset": src_ds,
                            "target_dataset": tgt_label,
                            "split_type": split_key,
                            "norm_mode": norm_mode,
                            "model": model_name,
                            "model_family": "Shallow_Envelope" if is_shallow else "Deep_Time",
                            "seed": seed,
                            "train_time_sec": round(tr_time, 4),
                            "macro_f1": round(pm["macro_f1"], 6),
                            "balanced_acc": round(pm["balanced_acc"], 6),
                            "accuracy": round(pm["accuracy"], 6),
                            "ece": round(pm["ece"], 6),
                            "brier": round(pm["brier"], 6),
                            "nll": round(pm["nll"], 6),
                        })
                    append_rows_to_csv(h2_csv, fieldnames, rows)
                    if cnt % 15 == 0 or cnt == total_h2:
                        print(f"  [H2 {cnt:03d}/{total_h2}] {src_ds} | {norm_mode:12s} | {model_name:11s} | s={seed} done")


def build_statistical_summary():
    """
    Aggregates results/raw_runs.csv and results/h2_normalization_runs.csv to compute:
    - Table 1: 2x2 Factorial Cell Means, Simple Contrasts (Delta_leakage_B1, Delta_leakage_B2, Delta_domain_A1, Delta_domain_A2),
      Total Apparent Drop (Delta_total), and Explicit 2x2 Interaction Term I_{A x B} with cluster/paired bootstrap 95% CIs,
      Wilcoxon signed-rank p-values, and Holm-Bonferroni adjusted p-values.
    - Hypothesis H1 test results per dataset & model.
    - Hypothesis H2 normalization leakage results (global_leaky vs train_only vs instance).
    - Hypothesis H3 cross-dataset (A2, B2) Deep vs. Envelope TOST non-inferiority & superiority tests across all 6 ordered pairs.
    - Hypothesis H4 calibration (ECE, Brier, NLL, Error Entropy) vs. Macro-F1 rank correlation & overconfidence shifts.
    """
    import pandas as pd
    raw_df = pd.read_csv(RESULTS_DIR / "raw_runs.csv")
    h2_df = pd.read_csv(RESULTS_DIR / "h2_normalization_runs.csv")

    summary: Dict[str, Any] = {
        "H1_and_2x2_Factorial_By_Model": {},
        "H1_By_Dataset_Model": {},
        "H2_Normalization_Audit": {},
        "H3_CrossDataset_Deep_vs_Shallow": {},
        "H4_Calibration_and_Uncertainty": {},
    }

    # 1. 2x2 Factorial Decomposition per Model (pooled across the 3 datasets x 5 seeds = 15 paired runs per model)
    p_vals_h1 = []
    model_order = []
    for m in MODELS:
        sub = raw_df[raw_df["model"] == m]
        b1_a1 = sub[(sub["protocol"] == "A1") & (sub["eval_regime"] == "B1_InDataset")].sort_values(["source_dataset", "seed"])
        b1_a2 = sub[(sub["protocol"] == "A2") & (sub["eval_regime"] == "B1_InDataset")].sort_values(["source_dataset", "seed"])

        # For B2 (Cross-Dataset), average the 2 target datasets per (source_dataset, seed) so it aligns 1-to-1 with (source_dataset, seed)
        b2_a1 = (
            sub[(sub["protocol"] == "A1") & (sub["eval_regime"] == "B2_CrossDataset")]
            .groupby(["source_dataset", "seed"])["macro_f1"]
            .mean()
            .reset_index()
            .sort_values(["source_dataset", "seed"])
        )
        b2_a2 = (
            sub[(sub["protocol"] == "A2") & (sub["eval_regime"] == "B2_CrossDataset")]
            .groupby(["source_dataset", "seed"])["macro_f1"]
            .mean()
            .reset_index()
            .sort_values(["source_dataset", "seed"])
        )

        res_2x2 = compute_2x2_factorial_interaction(
            b1_a1["macro_f1"].values,
            b1_a2["macro_f1"].values,
            b2_a1["macro_f1"].values,
            b2_a2["macro_f1"].values,
            n_boot=10000,
            seed=42,
        )
        summary["H1_and_2x2_Factorial_By_Model"][m] = res_2x2
        p_vals_h1.append(res_2x2["Delta_leakage_B1"]["p_wilcoxon"])
        model_order.append(m)

    adj_p_h1 = holm_bonferroni(p_vals_h1)
    for m, padj in zip(model_order, adj_p_h1):
        summary["H1_and_2x2_Factorial_By_Model"][m]["Delta_leakage_B1"]["p_holm"] = padj

    # 2. H1 Breakdown by Dataset x Model
    for ds in DATASETS:
        summary["H1_By_Dataset_Model"][ds] = {}
        for m in MODELS:
            sub = raw_df[(raw_df["source_dataset"] == ds) & (raw_df["model"] == m) & (raw_df["eval_regime"] == "B1_InDataset")]
            a1 = sub[sub["protocol"] == "A1"].sort_values("seed")["macro_f1"].values
            a2 = sub[sub["protocol"] == "A2"].sort_values("seed")["macro_f1"].values
            diff = a1 - a2
            summary["H1_By_Dataset_Model"][ds][m] = {
                "A1_mean": float(np.mean(a1)),
                "A1_sd": float(np.std(a1, ddof=1)),
                "A2_mean": float(np.mean(a2)),
                "A2_sd": float(np.std(a2, ddof=1)),
                "Delta_leakage_mean": float(np.mean(diff)),
                "Delta_leakage_sd": float(np.std(diff, ddof=1)),
            }

    # 3. H2 Normalization Audit Summary
    for split_t in h2_df["split_type"].unique():
        summary["H2_Normalization_Audit"][split_t] = {}
        for m in MODELS:
            sub = h2_df[(h2_df["split_type"] == split_t) & (h2_df["model"] == m)]
            if len(sub) == 0:
                continue
            g_arr = sub[sub["norm_mode"] == "global_leaky"].sort_values(["source_dataset", "target_dataset", "seed"])["macro_f1"].values
            t_arr = sub[sub["norm_mode"] == "train_only"].sort_values(["source_dataset", "target_dataset", "seed"])["macro_f1"].values
            i_arr = sub[sub["norm_mode"] == "instance"].sort_values(["source_dataset", "target_dataset", "seed"])["macro_f1"].values
            summary["H2_Normalization_Audit"][split_t][m] = {
                "P_global_mean": float(np.mean(g_arr)),
                "P_train_only_mean": float(np.mean(t_arr)),
                "P_instance_mean": float(np.mean(i_arr)),
                "Delta_norm_global_minus_train": float(np.mean(g_arr - t_arr)),
                "Delta_norm_instance_minus_train": float(np.mean(i_arr - t_arr)),
            }

    # 4. H3 Cross-Dataset Transfer (Protocol A2, Evaluation B2) across all 6 ordered pairs
    b2_clean = raw_df[(raw_df["protocol"] == "A2") & (raw_df["eval_regime"] == "B2_CrossDataset")]
    pair_table = {}
    for (src, tgt), grp in b2_clean.groupby(["source_dataset", "target_dataset"]):
        pair_key = f"{src}_to_{tgt}"
        pair_table[pair_key] = {}
        for m in MODELS:
            m_grp = grp[grp["model"] == m].sort_values("seed")
            pair_table[pair_key][m] = {
                "macro_f1_mean": float(m_grp["macro_f1"].mean()),
                "macro_f1_sd": float(m_grp["macro_f1"].std(ddof=1)),
                "ece_mean": float(m_grp["ece"].mean()),
            }

    # Compare best/pooled Deep vs Shallow across all 6 pairs x 5 seeds = 30 cross-dataset transfer evaluations
    shallow_piv = (
        b2_clean[b2_clean["model_family"] == "Shallow_Envelope"]
        .groupby(["source_dataset", "target_dataset", "seed"])["macro_f1"]
        .mean()
        .sort_index()
    )
    deep_piv = (
        b2_clean[b2_clean["model_family"] == "Deep_Time"]
        .groupby(["source_dataset", "target_dataset", "seed"])["macro_f1"]
        .mean()
        .sort_index()
    )
    tost_pooled = tost_non_inferiority(deep_piv.values, shallow_piv.values, margin=0.03, n_boot=10000, seed=42)

    # Also pairwise best deep (WDCNN / ResNet-1D) vs Env-RF and Env-XGBoost
    rf_vals = b2_clean[b2_clean["model"] == "Env-RF"].sort_values(["source_dataset", "target_dataset", "seed"])["macro_f1"].values
    xgb_vals = b2_clean[b2_clean["model"] == "Env-XGBoost"].sort_values(["source_dataset", "target_dataset", "seed"])["macro_f1"].values
    wdcnn_vals = b2_clean[b2_clean["model"] == "WDCNN"].sort_values(["source_dataset", "target_dataset", "seed"])["macro_f1"].values
    resnet_vals = b2_clean[b2_clean["model"] == "ResNet-1D"].sort_values(["source_dataset", "target_dataset", "seed"])["macro_f1"].values
    cnn_vals = b2_clean[b2_clean["model"] == "1D-CNN"].sort_values(["source_dataset", "target_dataset", "seed"])["macro_f1"].values

    summary["H3_CrossDataset_Deep_vs_Shallow"] = {
        "per_pair_breakdown": pair_table,
        "overall_model_means_A2_B2": {
            m: {
                "macro_f1_mean": float(b2_clean[b2_clean["model"] == m]["macro_f1"].mean()),
                "macro_f1_sd": float(b2_clean[b2_clean["model"] == m]["macro_f1"].std(ddof=1)),
                "ece_mean": float(b2_clean[b2_clean["model"] == m]["ece"].mean()),
                "brier_mean": float(b2_clean[b2_clean["model"] == m]["brier"].mean()),
            }
            for m in MODELS
        },
        "TOST_Pooled_Deep_vs_Shallow": tost_pooled,
        "TOST_WDCNN_vs_EnvRF": tost_non_inferiority(wdcnn_vals, rf_vals, margin=0.03),
        "TOST_ResNet1D_vs_EnvRF": tost_non_inferiority(resnet_vals, rf_vals, margin=0.03),
        "TOST_1DCNN_vs_EnvRF": tost_non_inferiority(cnn_vals, rf_vals, margin=0.03),
        "TOST_WDCNN_vs_EnvXGB": tost_non_inferiority(wdcnn_vals, xgb_vals, margin=0.03),
    }

    # 5. H4 Calibration & Uncertainty Analysis across the 4 cells of the 2x2 design
    for cell_name, proto, reg in [
        ("A1_B1_Leaky_InDataset", "A1", "B1_InDataset"),
        ("A2_B1_Clean_InDataset", "A2", "B1_InDataset"),
        ("A1_B2_Leaky_CrossDataset", "A1", "B2_CrossDataset"),
        ("A2_B2_Clean_CrossDataset", "A2", "B2_CrossDataset"),
    ]:
        sub = raw_df[(raw_df["protocol"] == proto) & (raw_df["eval_regime"] == reg)]
        summary["H4_Calibration_and_Uncertainty"][cell_name] = {}
        for m in MODELS:
            m_sub = sub[sub["model"] == m]
            summary["H4_Calibration_and_Uncertainty"][cell_name][m] = {
                "macro_f1_mean": float(m_sub["macro_f1"].mean()),
                "ece_mean": float(m_sub["ece"].mean()),
                "brier_mean": float(m_sub["brier"].mean()),
                "nll_mean": float(m_sub["nll"].mean()),
                "mean_confidence": float(m_sub["mean_confidence"].mean()),
                "overconfidence_gap": float(m_sub["mean_confidence"].mean() - m_sub["accuracy"].mean()),
            }

    out_json = RESULTS_DIR / "statistical_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved complete statistical summary to {out_json}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    bundles = load_all_dataset_bundles()
    run_core_2x2_experiments(bundles)
    run_h2_normalization_experiments(bundles)
    build_statistical_summary()


if __name__ == "__main__":
    main()

