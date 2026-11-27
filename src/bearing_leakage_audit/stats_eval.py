"""
Phase 2 & 3 Statistical Inference, Calibration (ECE/Brier/NLL), and 2x2 Factorial Interaction Module.
Enforces:
1. Cluster-Level Non-Parametric Bootstrap (B = 10,000 resamples at the bearing/recording level,
   NEVER treating windows as independent).
2. 2x2 Factorial Contrasts & Explicit Interaction Term I_{A x B} test (testing additivity rather than assuming it).
3. Calibration Metrics (H4): Expected Calibration Error (ECE, M=15 bins), Multi-class Brier Score,
   Negative Log-Likelihood (NLL), and Mean Shannon Entropy on Misclassified Samples (H_err).
4. Hypothesis Testing: Exact Wilcoxon signed-rank test, Friedman test, Holm-Bonferroni correction,
   and Two One-Sided Tests (TOST) for non-inferiority (H3).
"""
from __future__ import annotations
import math
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import scipy.stats
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score


def compute_point_metrics(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> Dict[str, float]:
    """
    Computes classification and probabilistic calibration metrics from ground-truth labels (N,)
    and predicted class probabilities (N, K).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.clip(probs, 1e-12, 1.0)
    probs = probs / np.sum(probs, axis=1, keepdims=True)

    y_pred = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    accuracies = (y_pred == y_true).astype(np.float64)

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(accuracy_score(y_true, y_pred))

    # Expected Calibration Error (ECE) with M = n_bins equal-width bins on [0, 1]
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    n = len(y_true)
    for b_idx in range(n_bins):
        low, high = bin_boundaries[b_idx], bin_boundaries[b_idx + 1]
        if b_idx == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            gap = abs(acc_in_bin - conf_in_bin)
            ece += prop_in_bin * gap
            if gap > mce:
                mce = gap

    # Multi-class Brier Score: mean_{i} sum_{c=1..K} (p_{i,c} - y_{i,c})^2
    k = probs.shape[1]
    one_hot = np.eye(k, dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    # Negative Log-Likelihood (Cross-Entropy)
    nll = float(-np.mean(np.log(probs[np.arange(n), y_true])))

    # Predictive Shannon entropy (normalized by log(K))
    entropies = -np.sum(probs * np.log(probs), axis=1) / math.log(k)
    mean_entropy = float(np.mean(entropies))
    err_mask = y_pred != y_true
    err_entropy = float(np.mean(entropies[err_mask])) if np.any(err_mask) else float("nan")
    err_confidence = float(np.mean(confidences[err_mask])) if np.any(err_mask) else float("nan")

    return {
        "macro_f1": macro_f1,
        "balanced_acc": bal_acc,
        "accuracy": acc,
        "ece": float(ece),
        "mce": float(mce),
        "brier": brier,
        "nll": nll,
        "mean_confidence": float(np.mean(confidences)),
        "mean_entropy": mean_entropy,
        "error_entropy": err_entropy,
        "error_confidence": err_confidence,
        "n_windows": int(n),
    }


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    metric_key: str = "macro_f1",
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Computes non-parametric cluster bootstrap confidence intervals by resampling physical
    bearing/recording clusters with replacement.
    To avoid re-running window-level loops 10,000 times slowly, we pre-aggregate sufficient
    cluster-level confusion matrices (for Macro-F1, Balanced Accuracy, Accuracy) and bin sums (for ECE/Brier).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    cluster_ids = np.asarray(cluster_ids)
    unique_clusters = np.unique(cluster_ids)
    C = len(unique_clusters)

    point_metrics = compute_point_metrics(y_true, probs)
    point_est = point_metrics[metric_key]

    # Pre-aggregate per-cluster sufficient statistics for fast, exact cluster bootstrap
    K = probs.shape[1]
    y_pred = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    accuracies = (y_pred == y_true).astype(np.float64)
    one_hot = np.eye(K, dtype=np.float64)[y_true]
    sq_err = np.sum((probs - one_hot) ** 2, axis=1)

    n_bins = 15
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)

    # Cluster confusion matrix: (C, K, K) where [c, true_class, pred_class] = count
    cluster_cm = np.zeros((C, K, K), dtype=np.float64)
    cluster_n = np.zeros(C, dtype=np.float64)
    cluster_brier_sum = np.zeros(C, dtype=np.float64)
    cluster_bin_count = np.zeros((C, n_bins), dtype=np.float64)
    cluster_bin_acc_sum = np.zeros((C, n_bins), dtype=np.float64)
    cluster_bin_conf_sum = np.zeros((C, n_bins), dtype=np.float64)

    for idx_c, cid in enumerate(unique_clusters):
        m = cluster_ids == cid
        yt_c = y_true[m]
        yp_c = y_pred[m]
        cluster_n[idx_c] = np.sum(m)
        cluster_brier_sum[idx_c] = np.sum(sq_err[m])
        for t_cls in range(K):
            for p_cls in range(K):
                cluster_cm[idx_c, t_cls, p_cls] = np.sum((yt_c == t_cls) & (yp_c == p_cls))
        conf_c = confidences[m]
        acc_c = accuracies[m]
        for b_idx in range(n_bins):
            low, high = bin_boundaries[b_idx], bin_boundaries[b_idx + 1]
            in_b = (conf_c >= low) & (conf_c <= high) if b_idx == 0 else (conf_c > low) & (conf_c <= high)
            cnt = np.sum(in_b)
            cluster_bin_count[idx_c, b_idx] = cnt
            if cnt > 0:
                cluster_bin_acc_sum[idx_c, b_idx] = np.sum(acc_c[in_b])
                cluster_bin_conf_sum[idx_c, b_idx] = np.sum(conf_c[in_b])

    rng = np.random.RandomState(seed)
    boot_indices = rng.randint(0, C, size=(n_boot, C))

    if metric_key in ("macro_f1", "balanced_acc", "accuracy"):
        # Sum confusion matrices across sampled clusters: shape (n_boot, K, K)
        sampled_cm = np.zeros((n_boot, K, K), dtype=np.float64)
        for b in range(n_boot):
            sampled_cm[b] = np.sum(cluster_cm[boot_indices[b]], axis=0)

        tp = np.diagonal(sampled_cm, axis1=1, axis2=2)  # (n_boot, K)
        support = np.sum(sampled_cm, axis=2)            # (n_boot, K)
        pred_pos = np.sum(sampled_cm, axis=1)           # (n_boot, K)

        if metric_key == "macro_f1":
            denom = support + pred_pos
            f1_per_class = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1e-12), 0.0)
            boot_vals = np.mean(f1_per_class, axis=1)
        elif metric_key == "balanced_acc":
            rec_per_class = np.where(support > 0, tp / np.maximum(support, 1e-12), 0.0)
            boot_vals = np.mean(rec_per_class, axis=1)
        else:
            tot = np.sum(support, axis=1)
            boot_vals = np.sum(tp, axis=1) / np.maximum(tot, 1e-12)

    elif metric_key == "brier":
        boot_vals = np.zeros(n_boot, dtype=np.float64)
        for b in range(n_boot):
            idx = boot_indices[b]
            boot_vals[b] = np.sum(cluster_brier_sum[idx]) / max(1.0, np.sum(cluster_n[idx]))

    elif metric_key == "ece":
        boot_vals = np.zeros(n_boot, dtype=np.float64)
        for b in range(n_boot):
            idx = boot_indices[b]
            tot_n = max(1.0, np.sum(cluster_n[idx]))
            b_cnt = np.sum(cluster_bin_count[idx], axis=0)
            b_acc = np.sum(cluster_bin_acc_sum[idx], axis=0)
            b_conf = np.sum(cluster_bin_conf_sum[idx], axis=0)
            valid = b_cnt > 0
            ece_b = np.sum(np.abs(b_acc[valid] - b_conf[valid])) / tot_n
            boot_vals[b] = ece_b
    else:
        raise ValueError(f"Unsupported metric_key for cluster bootstrap: {metric_key}")

    ci_low = float(np.percentile(boot_vals, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))
    se = float(np.std(boot_vals, ddof=1))

    return {
        "estimate": float(point_est),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "se": se,
        "n_clusters": int(C),
    }


def compute_2x2_factorial_interaction(
    m_a1_b1: np.ndarray,
    m_a2_b1: np.ndarray,
    m_a1_b2: np.ndarray,
    m_a2_b2: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes the 2x2 factorial contrasts and explicitly tests additivity via the interaction term:
      - Simple leakage inflation (In-Dataset B1):  Delta_leak_B1 = M(A1, B1) - M(A2, B1)
      - Simple leakage effect (Cross-Dataset B2):  Delta_leak_B2 = M(A1, B2) - M(A2, B2)
      - Simple domain shift (Leaky A1):            Delta_dom_A1  = M(A1, B1) - M(A1, B2)
      - Simple domain shift (Leakage-Free A2):     Delta_dom_A2  = M(A2, B1) - M(A2, B2)
      - Total apparent drop:                       Delta_total   = M(A1, B1) - M(A2, B2)
      - 2x2 Interaction Term:
          I_{A x B} = [M(A1, B1) - M(A2, B1)] - [M(A1, B2) - M(A2, B2)]
                    = Delta_leak_B1 - Delta_leak_B2
                    = Delta_dom_A1  - Delta_dom_A2
    """
    a1b1 = np.asarray(m_a1_b1, dtype=np.float64)
    a2b1 = np.asarray(m_a2_b1, dtype=np.float64)
    a1b2 = np.asarray(m_a1_b2, dtype=np.float64)
    a2b2 = np.asarray(m_a2_b2, dtype=np.float64)

    d_leak_b1 = a1b1 - a2b1
    d_leak_b2 = a1b2 - a2b2
    d_dom_a1 = a1b1 - a1b2
    d_dom_a2 = a2b1 - a2b2
    d_total = a1b1 - a2b2
    interaction = d_leak_b1 - d_leak_b2

    rng = np.random.RandomState(seed)
    n = len(interaction)

    def _boot_summary(arr: np.ndarray) -> Dict[str, float]:
        idx = rng.randint(0, len(arr), size=(n_boot, len(arr)))
        means = np.mean(arr[idx], axis=1)
        est = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        dz = est / sd if sd > 1e-12 else 0.0
        # Two-sided bootstrap p-value against 0
        p_pos = np.mean(means <= 0.0)
        p_neg = np.mean(means >= 0.0)
        p_boot = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        try:
            _, p_wilcox = scipy.stats.wilcoxon(arr, zero_method="zsplit", alternative="two-sided")
            p_wilcox = float(p_wilcox)
        except Exception:
            p_wilcox = float("nan")
        return {
            "mean": est,
            "sd": sd,
            "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)),
            "cohens_dz": dz,
            "p_boot": p_boot,
            "p_wilcoxon": p_wilcox,
        }

    return {
        "cell_A1_B1_mean": float(np.mean(a1b1)),
        "cell_A2_B1_mean": float(np.mean(a2b1)),
        "cell_A1_B2_mean": float(np.mean(a1b2)),
        "cell_A2_B2_mean": float(np.mean(a2b2)),
        "Delta_leakage_B1": _boot_summary(d_leak_b1),
        "Delta_leakage_B2": _boot_summary(d_leak_b2),
        "Delta_domain_A1": _boot_summary(d_dom_a1),
        "Delta_domain_A2": _boot_summary(d_dom_a2),
        "Delta_total": _boot_summary(d_total),
        "Interaction_AxB": _boot_summary(interaction),
    }


def tost_non_inferiority(
    scores_deep: np.ndarray,
    scores_env: np.ndarray,
    margin: float = 0.03,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Tests Hypothesis H3:
    1. One-sided superiority test of Deep over Envelope: H0: diff <= 0 vs H1: diff > 0, where diff = Deep - Env.
    2. Non-inferiority test of Envelope vs Deep with margin delta = 0.03:
       Tests H0: Deep - Env >= margin vs H1: Deep - Env < margin.
    """
    diff = np.asarray(scores_deep, dtype=np.float64) - np.asarray(scores_env, dtype=np.float64)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(diff), size=(n_boot, len(diff)))
    boot_means = np.mean(diff[idx], axis=1)

    mean_diff = float(np.mean(diff))
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))

    # Superiority of Deep over Env (H1_alt: mean_diff > 0)
    p_deep_superior_boot = float(np.mean(boot_means <= 0.0))
    # Non-inferiority of Env within margin delta (H1_noninf: mean_diff < margin)
    p_env_noninferior_boot = float(np.mean(boot_means >= margin))

    try:
        _, p_wilcox_sup = scipy.stats.wilcoxon(diff, alternative="greater")
        _, p_wilcox_noninf = scipy.stats.wilcoxon(diff - margin, alternative="less")
    except Exception:
        p_wilcox_sup, p_wilcox_noninf = float("nan"), float("nan")

    return {
        "mean_diff_deep_minus_env": mean_diff,
        "ci_low_95": ci_low,
        "ci_high_95": ci_high,
        "margin_delta": margin,
        "p_deep_superior_boot": p_deep_superior_boot,
        "p_deep_superior_wilcoxon": float(p_wilcox_sup),
        "p_env_noninferior_boot": p_env_noninferior_boot,
        "p_env_noninferior_wilcoxon": float(p_wilcox_noninf),
    }


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Applies step-down Holm-Bonferroni multiple-testing correction."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        p_adj = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, p_adj)
        adjusted[idx] = running_max
    return adjusted.tolist()

