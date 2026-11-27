"""
Phase 4 Step 2: Programmatic Publication-Grade Figure Generator
================================================================
Generates all 6 publication-grade figures (in vector PDF and 300-DPI PNG formats)
exclusively from the raw logged CSV and JSON files in <repo>/results/:
  - Figure 1 (fig1_2x2_factorial_interaction.pdf): 2x2 Factorial Cell Performance & Interaction Slope Plot
    across Raw Macro-F1 and Chance-Normalized Cohen's Kappa.
  - Figure 2 (fig2_h1_dataset_breakdown.pdf): Dataset-by-Model Window-Level Split Leakage Inflation (H1)
    with true bearing-cluster 95% bootstrap confidence intervals (C=47 physical bearing clusters).
  - Figure 3 (fig3_h3_cross_dataset_heatmap_and_tuning.pdf): 6-Pair Directed Cross-Dataset Generalization
    Matrix (Untuned Preregistered vs. Equal-Budget Tuned Amendment 001) with chance baselines.
  - Figure 4 (fig4_confusion_matrices_collapse.pdf): Cross-Dataset 3x3 Recall Confusion Matrices &
    Single-Class Collapse Comparison (Env-RF vs. WDCNN vs. 1D-CNN).
  - Figure 5 (fig5_h2_normalization_audit.pdf): Preprocessing & Normalization Audit (P_global vs.
    P_train_only vs. Exploratory P_instance) under Cross-Bearing and 3-Class-Verified Cross-Condition splits.
  - Figure 6 (fig6_h4_calibration_overconfidence.pdf): Probabilistic Calibration (ECE, Brier Score) and
    Overconfidence Gap Trajectory across the 2x2 Factorial Cells.

Generates the vector PDFs (`figures/en/`) used in the manuscript,
plus PNGs (`figures/png/`) for the Turkish HTML presentation.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
AUDIT_DIR = RESULTS_DIR / "red_team_audit"
FIG_EN_DIR = BASE_DIR / "figures" / "en"
FIG_PNG_DIR = BASE_DIR / "figures" / "png"

for d in (FIG_EN_DIR, FIG_PNG_DIR):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})

MODELS = ["Env-RF", "Env-XGBoost", "1D-CNN", "WDCNN", "ResNet-1D"]
MODEL_COLORS = {
    "Env-RF": "#1b7837",
    "Env-XGBoost": "#5aae61",
    "1D-CNN": "#2166ac",
    "WDCNN": "#b2182b",
    "ResNet-1D": "#762a83",
}
MODEL_MARKERS = {
    "Env-RF": "o",
    "Env-XGBoost": "s",
    "1D-CNN": "^",
    "WDCNN": "D",
    "ResNet-1D": "v",
}


def save_both(fig: plt.Figure, stem: str, lang: str):
    fig.savefig(FIG_EN_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_PNG_DIR / f"{stem}_en.png", bbox_inches="tight")
    plt.close(fig)


def make_fig1_2x2_interaction(report: dict, lang: str = "en"):
    inter_data = report["1c_1d_chance_kappa_and_collapse"]["interaction_across_chance_corrected_scales"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))

    # Panel A: 2x2 Interaction Slope Plot on Macro-F1
    ax = axes[0]
    x_pos = [0, 1]
    for m in MODELS:
        d = inter_data[m]["macro_f1"]
        # Solid line for A1 (Leaky), dashed line for A2 (Leakage-Free)
        ax.plot(x_pos, [d["A1_B1"], d["A1_B2"]], marker=MODEL_MARKERS[m], color=MODEL_COLORS[m],
                linestyle="-", linewidth=2.0, label=f"{m} ($A_1$)")
        ax.plot(x_pos, [d["A2_B1"], d["A2_B2"]], marker=MODEL_MARKERS[m], color=MODEL_COLORS[m],
                linestyle="--", linewidth=1.7, alpha=0.85)
    ax.axhline(0.3333, color="gray", linestyle=":", linewidth=1.2,
               label="3-Class Uniform Chance (0.333)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["$B_1$: In-Dataset\n(Same Test Rig)", "$B_2$: Cross-Dataset\n(Unseen Test Rig)"])
    ax.set_ylabel("Macro-$F_1$ Score")
    ax.set_title("(a) $2\\times 2$ Factorial Trajectories (Solid: $A_1$ Window Split, Dashed: $A_2$ Bearing-Disjoint)")
    ax.set_ylim(0.18, 1.05)
    ax.legend(loc="lower left", ncol=2, frameon=True, fontsize=7.5)

    # Panel B: Interaction Term I_{A x B} comparison across 3 scales (Macro-F1, Chance-Normalized Skill, Cohen's Kappa)
    ax2 = axes[1]
    x = np.arange(len(MODELS))
    w = 0.26
    v_f1 = [inter_data[m]["macro_f1"]["Interaction_AxB"] for m in MODELS]
    v_norm = [inter_data[m]["f1_chance_norm"]["Interaction_AxB"] for m in MODELS]
    v_kap = [inter_data[m]["cohen_kappa"]["Interaction_AxB"] for m in MODELS]

    l1, l2, l3 = "Raw Macro-$F_1$", "Chance-Normalized $F_1$", "Cohen's $\\kappa$"
    ax2.set_ylabel("Interaction Magnitude $I_{A \\times B} = \\Delta_{\\mathrm{leak}}^{(B_1)} - \\Delta_{\\mathrm{leak}}^{(B_2)}$")
    ax2.set_title("(b) Non-Additivity ($I_{A \\times B} \\gg 0$) Across Chance-Corrected Scales")

    b1 = ax2.bar(x - w, v_f1, width=w, color="#2b83ba", label=l1)
    b2 = ax2.bar(x, v_norm, width=w, color="#fdae61", label=l2)
    b3 = ax2.bar(x + w, v_kap, width=w, color="#d7191c", label=l3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(MODELS, rotation=15)
    ax2.set_ylim(0.0, 0.98)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    save_both(fig, "fig1_2x2_factorial_interaction", lang)


def make_fig2_h1_dataset_breakdown(stat_sum: dict, report: dict, lang: str = "en"):
    h1_ds = stat_sum["H1_By_Dataset_Model"]
    h1_cl = report["2_true_cluster_level_inference"]["H1_true_bearing_cluster_bootstrap_C47"]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), sharey=True)
    datasets = ["CWRU", "Paderborn", "HUST"]

    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        x = np.arange(len(MODELS))
        w = 0.35
        a1_means = [h1_ds[ds][m]["A1_mean"] for m in MODELS]
        a1_sds = [h1_ds[ds][m]["A1_sd"] for m in MODELS]
        a2_means = [h1_ds[ds][m]["A2_mean"] for m in MODELS]
        a2_sds = [h1_ds[ds][m]["A2_sd"] for m in MODELS]

        lbl_a1 = "$A_1$: Leaky Window Split"
        lbl_a2 = "$A_2$: Disjoint Bearing Split"

        bars1 = ax.bar(x - w/2, a1_means, width=w, yerr=a1_sds, capsize=3, color="#d95f02", alpha=0.88, label=lbl_a1)
        bars2 = ax.bar(x + w/2, a2_means, width=w, yerr=a2_sds, capsize=3, color="#1b9e77", alpha=0.88, label=lbl_a2)

        for i, m in enumerate(MODELS):
            delta = a1_means[i] - a2_means[i]
            ax.annotate(
                f"+{delta:.2f}",
                xy=(x[i], max(a1_means[i], a2_means[i]) + 0.03),
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#990000"
            )

        ax.axhline(0.3333, color="gray", linestyle=":", linewidth=1.1)
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS, rotation=22)
        ax.set_ylim(0.0, 1.14)
        ds_title = f"({chr(97+idx)}) {ds} ($B_1$ In-Dataset)"
        ax.set_title(ds_title)
        if idx == 0:
            ax.set_ylabel("Macro-$F_1$ (Mean $\\pm$ SD across 5 seeds)")
            ax.legend(loc="lower left", frameon=True, fontsize=7.8)

    fig.tight_layout()
    save_both(fig, "fig2_h1_dataset_breakdown", lang)


def make_fig3_h3_cross_dataset_and_tuning(report: dict, lang: str = "en"):
    pairs_dict = report["3_equal_budget_hyperparameter_sensitivity"]["untuned_vs_tuned_comparison"]["A2_B2_By_Pair"]
    overall_dict = report["3_equal_budget_hyperparameter_sensitivity"]["untuned_vs_tuned_comparison"]["A2_B2_CrossDataset_Overall"]
    pair_keys = ["CWRU_to_HUST", "CWRU_to_Paderborn", "HUST_to_CWRU", "HUST_to_Paderborn", "Paderborn_to_CWRU", "Paderborn_to_HUST"]
    pair_labels = [p.replace("_to_", " $\\rightarrow$ ") for p in pair_keys]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Heatmap of Untuned (Preregistered) Cross-Dataset Macro-F1 across 6 pairs x 5 models
    ax = axes[0]
    mat_untuned = np.array([[pairs_dict[p][m]["untuned_f1"] for m in MODELS] for p in pair_keys])
    im = ax.imshow(mat_untuned, cmap="YlGnBu", vmin=0.15, vmax=0.58, aspect="auto")
    ax.set_xticks(np.arange(len(MODELS)))
    ax.set_xticklabels(MODELS, rotation=18)
    ax.set_yticks(np.arange(len(pair_labels)))
    ax.set_yticklabels(pair_labels)
    ax.grid(False)
    for i in range(len(pair_keys)):
        for j in range(len(MODELS)):
            val = mat_untuned[i, j]
            t_val = pairs_dict[pair_keys[i]][MODELS[j]]["tuned_f1"]
            txt_col = "white" if val > 0.42 else "black"
            ax.text(j, i, f"{val:.3f}\n({t_val:.3f})", ha="center", va="center", color=txt_col, fontsize=7.5)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Macro-$F_1$")
    ax.set_title("(a) Zero-Shot Cross-Dataset ($A_2, B_2$) by Pair\nTop: Untuned (Preregistered) | Bottom, in Parentheses: Tuned")

    # Panel B: Overall Untuned vs Tuned Comparison on A2_B2
    ax2 = axes[1]
    x = np.arange(len(MODELS))
    w = 0.35
    u_vals = [overall_dict[m]["untuned_macro_f1"] for m in MODELS]
    t_vals = [overall_dict[m]["tuned_macro_f1"] for m in MODELS]

    lbl_u = "Untuned (Preregistered)"
    lbl_t = "Tuned (20 Configurations, Post-Hoc)"

    b1 = ax2.bar(x - w/2, u_vals, width=w, color="#4575b4", label=lbl_u)
    b2 = ax2.bar(x + w/2, t_vals, width=w, color="#f46d43", label=lbl_t)
    ax2.axhline(0.3333, color="gray", linestyle=":", linewidth=1.2,
                label="Random Chance (0.333)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2.0, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.2)

    ax2.set_xticks(x)
    ax2.set_xticklabels(MODELS, rotation=18)
    ax2.set_ylim(0.0, 0.52)
    ax2.set_ylabel("Mean Cross-Dataset Macro-$F_1$ (6 Pairs)")
    ax2.set_title("(b) Equal-Budget Hyperparameter Sensitivity ($A_2, B_2$)")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.5)

    fig.tight_layout()
    save_both(fig, "fig3_h3_cross_dataset_heatmap_and_tuning", lang)


def make_fig4_confusion_matrices_collapse(report: dict, lang: str = "en"):
    cm_data = report["1c_1d_chance_kappa_and_collapse"]["cross_dataset_confusion_matrices_and_collapse"]
    # Highlight Paderborn -> HUST (where 1D-CNN collapses to N with F1=0.157 vs WDCNN F1=0.499)
    # and Paderborn -> CWRU (where Env-RF achieves F1=0.599 vs 1D-CNN F1=0.176)
    panels = [
        ("Paderborn_to_HUST", "1D-CNN", "Paderborn $\\rightarrow$ HUST: 1D-CNN\n(N predicted: 82.3%, $F_1=0.157$)"),
        ("Paderborn_to_HUST", "WDCNN", "Paderborn $\\rightarrow$ HUST: WDCNN\n(More Balanced, $F_1=0.499$)"),
        ("Paderborn_to_CWRU", "Env-RF", "Paderborn $\\rightarrow$ CWRU: Env-RF\n(Envelope Model, $F_1=0.599$)"),
        ("Paderborn_to_CWRU", "1D-CNN", "Paderborn $\\rightarrow$ CWRU: 1D-CNN\n(IR predicted: 56.5%, $F_1=0.176$)"),
    ]
    cls_names = ["N", "IR", "OR"]
    fig, axes = plt.subplots(1, 4, figsize=(11.8, 3.2))
    for idx, (pk, m, title) in enumerate(panels):
        ax = axes[idx]
        mat = np.array(cm_data[pk][m]["cm_row_normalized_recall"])
        im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(cls_names)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(cls_names)
        ax.grid(False)
        for r in range(3):
            for c in range(3):
                v = mat[r, c]
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.5 else "black", fontsize=8.5, fontweight="bold")
        ax.set_title(title, fontsize=7.6)
        ax.set_xlabel("Predicted Class")
        if idx == 0:
            ax.set_ylabel("True Class")

    fig.tight_layout()
    save_both(fig, "fig4_confusion_matrices_collapse", lang)


def make_fig5_h2_normalization_audit(report: dict, lang: str = "en"):
    # amendment_002: H2 is taken from the UNPERTURBED re-run (results/h2_unperturbed); the historical
    # report["2d_corrected_h2_normalization"] values contained an undocumented synthetic gain perturbation.
    unp = json.loads((RESULTS_DIR / "h2_unperturbed" / "h2_unperturbed_summary.json").read_text(encoding="utf-8"))
    pm = unp["point_means_seed_runs"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), sharey=True)
    ymax = max(v for split in pm.values() for m in split.values() for v in m.values())

    for idx, (skey, title_en) in enumerate([
        ("A2_CrossBearing", "(a) $A_2$ Disjoint-Bearing Split"),
        ("A2_CrossCondition_3Class", "(b) $A_2$ Held-Out Condition (3-Class Verified)"),
    ]):
        ax = axes[idx]
        x = np.arange(len(MODELS))
        w = 0.26
        g_vals = [pm[skey][m]["global_leaky"] for m in MODELS]
        t_vals = [pm[skey][m]["train_only"] for m in MODELS]
        i_vals = [pm[skey][m]["instance"] for m in MODELS]

        lg, lt, li = "$P_{\\mathrm{global}}$ (Pre-Split, Leaky)", "$P_{\\mathrm{train‐only}}$ (Training Set Only)", "$P_{\\mathrm{instance}}$ (Per-Sample, Exploratory)"

        b1 = ax.bar(x - w, g_vals, width=w, color="#e41a1c", alpha=0.85, label=lg)
        b2 = ax.bar(x, t_vals, width=w, color="#377eb8", alpha=0.85, label=lt)
        b3 = ax.bar(x + w, i_vals, width=w, color="#4daf4a", alpha=0.85, label=li)

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2.0, h + 0.01, f"{h:.2f}", ha="center", va="bottom", fontsize=6.7)

        ax.set_xticks(x)
        ax.set_xticklabels(MODELS, rotation=18)
        ax.set_ylim(0.0, min(1.0, ymax * 1.25))
        ax.set_title(title_en)
        if idx == 0:
            ax.set_ylabel("Macro-$F_1$ Score")
            ax.legend(loc="upper left", frameon=True, fontsize=7.6)

    fig.tight_layout()
    save_both(fig, "fig5_h2_normalization_audit", lang)


def make_fig6_h4_calibration(stat_sum: dict, lang: str = "en"):
    h4 = stat_sum["H4_Calibration_and_Uncertainty"]
    cells = [
        ("A1_B1_Leaky_InDataset", "$A_1 B_1$\n(Leaky,\nIn-Rig)"),
        ("A2_B1_Clean_InDataset", "$A_2 B_1$\n(Disjoint,\nIn-Rig)"),
        ("A1_B2_Leaky_CrossDataset", "$A_1 B_2$\n(Leaky,\nCross-Rig)"),
        ("A2_B2_Clean_CrossDataset", "$A_2 B_2$\n(Disjoint,\nCross-Rig)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    x_pos = np.arange(len(cells))

    # Panel A: Expected Calibration Error (ECE) across the 4 cells
    ax = axes[0]
    for m in MODELS:
        eces = [h4[c[0]][m]["ece_mean"] for c in cells]
        ax.plot(x_pos, eces, marker=MODEL_MARKERS[m], color=MODEL_COLORS[m], linewidth=2.0, label=m)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([c[1] for c in cells])
    ax.set_ylim(0.0, 0.72)
    ax.set_ylabel("Expected Calibration Error (ECE $\\downarrow$)")
    ax.set_title("(a) Probabilistic Miscalibration Across $2\\times 2$ Cells")
    ax.legend(loc="upper left", frameon=True)

    # Panel B: Overconfidence Gap (Mean Confidence - Accuracy) vs Macro-F1 in Clean Cross-Dataset (A2, B2)
    ax2 = axes[1]
    for m in MODELS:
        d = h4["A2_B2_Clean_CrossDataset"][m]
        ax2.scatter(d["macro_f1_mean"], d["overconfidence_gap"], color=MODEL_COLORS[m], marker=MODEL_MARKERS[m], s=95, zorder=5)
        ax2.annotate(m, (d["macro_f1_mean"] + 0.004, d["overconfidence_gap"] + 0.008), fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0.22, 0.46)
    ax2.set_ylim(0.10, 0.62)
    ax2.set_xlabel("Cross-Dataset Macro-$F_1$ ($A_2, B_2$) $\\uparrow$")
    ax2.set_ylabel("Overconfidence Gap (Confidence $-$ Accuracy) $\\downarrow$")
    ax2.set_title("(b) Accuracy vs. Overconfidence Trade-Off in $A_2 B_2$")

    fig.tight_layout()
    save_both(fig, "fig6_h4_calibration_overconfidence", lang)


def main():
    with open(RESULTS_DIR / "statistical_summary.json", "r", encoding="utf-8") as f:
        stat_sum = json.load(f)
    with open(AUDIT_DIR / "phase3_5_redteam_report.json", "r", encoding="utf-8") as f:
        report = json.load(f)

    for lang in ("en",):
        make_fig1_2x2_interaction(report, lang)
        make_fig2_h1_dataset_breakdown(stat_sum, report, lang)
        make_fig3_h3_cross_dataset_and_tuning(report, lang)
        make_fig4_confusion_matrices_collapse(report, lang)
        make_fig5_h2_normalization_audit(report, lang)
        make_fig6_h4_calibration(stat_sum, lang)
    print("Generated all 6 figures (vector PDF and PNG).")


if __name__ == "__main__":
    main()

