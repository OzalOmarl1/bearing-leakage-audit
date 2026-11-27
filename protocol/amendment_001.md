# Protocol Amendment 001 (`amendment_001.md`): Phase 3.5 Red-Team Audit, Cluster-Level Inference Refinement, and Equal-Budget Hyperparameter Sensitivity Analysis

**Status:** Post-Hoc / Exploratory Red-Team Audit & Methodological Refinement  
**Date:** 2026-11-01  
**Parent Preregistration:** `preregistration.md` (`v1.0-preregistration-locked`, SHA-256: `145FD95F50C6566297D97DB72F7A8B50EC1C53DFDDC8ECF6EE3D5BCA24FFAF55` — **UNCHANGED**)  
**Authors:** Ozal Omarli, Ali Ari *(TR: Ali Arı)*

---

## 1. Purpose and Transparency Commitment

Per the locked preregistration rule (*"sonradan değişiklik gerekirse ayrı 'amendment' dosyasına gerekçeyle yaz"*), `preregistration.md` remains 100% untouched and frozen at commit tag `v1.0-preregistration-locked`. This document (`amendment_001.md`) records **Phase 3.5 ("Red-Team Audit / Kırmızı Takım Denetimi")**, conducted after obtaining Phase 3 raw outputs and **before** authoring Phase 4 manuscript interpretations.

All analyses added in this amendment are explicitly labeled as **`[Post-Hoc / Exploratory / Red-Team Audit]`** in both the data artifacts and the manuscript text, and all results are reported verbatim regardless of direction.

---

## 2. Red-Team Audit Items & Rationale

### 2.1 Item 1: Accuracy, Label Mapping, Chance Baselines, Collapse, Validation Split, and Confounder Audit
1. **1a — Programmatic Table Verification:** Re-compute every cell mean, standard deviation, and contrast directly from `results/raw_runs.csv` and `results/h2_normalization_runs.csv` via `scripts/run_phase3_5_redteam_audit.py` and verify exact numerical match (to 4 decimal places) against the Phase 3 summary tables.
2. **1b — Label Mapping & Split Class-Presence Audit:** Tabulate exact window counts, recording counts, and physical bearing group counts per class $\{0:\text{N}, 1:\text{IR}, 2:\text{OR}\}$ across CWRU, Paderborn, and HUST, and across every $(A_1, A_2) \times \text{seed}$ train/val/test partition. Inspect why `sklearn` emitted `UserWarning: y_pred contains classes not in y_true` during the H2 `A2_CrossCondition` sub-split on CWRU (specifically checking whether filtering the CWRU $A_2$ test set to a single load condition `HP_3` left fewer than 3 classes when `n_test=1` bearing group was selected, and how `f1_score(..., average='macro', zero_division=0)` handles missing classes vs. macro-averaging only over present true classes).
3. **1c — Chance-Level Baselines, Cohen's $\kappa$, and Chance-Normalized $2 \times 2$ Interaction:**
   - Compute analytical and empirical **Majority-Class Predictor** and **Uniform / Stratified Random Predictor** baselines for Macro-$F_1$, Balanced Accuracy, and **Cohen's Kappa ($\kappa$)** across every dataset and split.
   - Because cross-dataset Macro-$F_1$ approaches the 3-class chance floor ($\approx 0.167\text{--}0.333$), raw additive contrasts could be affected by a floor effect. We compute the **Chance-Normalized Skill Score** (analogous to Cohen's $\kappa$ / normalized skill):
     $$S_{\text{norm}}(M) = \frac{M - M_{\text{chance}}}{1 - M_{\text{chance}}}$$
     and re-estimate the $2 \times 2$ interaction term $I_{A \times B}^{(\text{norm})}$ on both the chance-normalized Macro-$F_1$ scale and directly on **Cohen's $\kappa$** and **Balanced Accuracy** to test whether the non-additivity ($I_{A \times B} \gg 0$) is an artifact of floor compression or a genuine structural phenomenon.
4. **1d — Confusion Matrices & Single-Class Collapse Audit:** Compute and save the $3 \times 3$ confusion matrices (summed and normalized across seeds) for all 6 directed cross-dataset transfer pairs $\times$ 5 models under Protocol $A_2$, quantifying the **Collapse Index** (maximum fraction of target samples predicted into a single class) and diagnosing the physical/statistical root cause of single-class collapse (e.g., `Paderborn -> HUST` `1D-CNN` Macro-$F_1 = 0.1574$).
5. **1e — Early Stopping & Model-Selection Validation Disjointness Proof:** Formally verify via code inspection and automated unit test (`test_phase2_mandatory.py`) that the validation split (`val_idx`) used for early stopping and checkpoint selection in `train_and_predict_deep` under Protocol $A_2$ has **strictly zero overlap** in both `bearing_ids` and `recording_ids` with `train_idx` and `test_idx`.
6. **1f — Paderborn Bearing Cohort & CWRU Confounder Audit:**
   - Document the exact 17 Paderborn bearings used (`K001`–`K006` healthy, `KA04, KA15, KA16, KA22, KA30` real accelerated-lifetime outer race damage, `KI04, KI14, KI16, KI17, KI18, KI21` real accelerated-lifetime inner race damage), confirming zero artificial EDM/drilled bearings (`KA01`–`KA09`, `KI01`–`KI08`) were mixed with real damage, and analyzing damage mode (pitting vs. plastic deformation/indentation) as a within-class heterogeneity source.
   - Audit CWRU for structural confounders: (i) Normal recordings (`97`–`100`) were natively sampled at $48\text{ kHz}$ on a single baseline bearing across 4 loads (`CWRU_N_L0..L3`), whereas faulted bearings span multiple defect diameters (`007`, `014`, `021`, `028` mil) and both $12\text{ kHz}$ and $48\text{ kHz}$ banks (`CWRU_IR_007_@6`, etc.). Explain how holding out an entire defect diameter in $A_2$ forces the classifier to extrapolate across defect severities (where `007`, `014`, `021` were mounted on separate test stands/runs per Smith & Randall 2015).

---

### 2.2 Item 2: Statistical Inference Corrections (True Cluster-Level Units vs. Seed Pseudoreplication)
1. **True Unit of Independence:**
   - Random seeds (`[42, 1042, 2042, 3042, 4042]`) trained on the same dataset are **within-cluster repeated measures**, NOT independent observations. Treating $3 \text{ datasets} \times 5 \text{ seeds} = 15$ runs (or $6 \text{ pairs} \times 5 \text{ seeds} = 30$ runs) as independent in a Wilcoxon signed-rank test commits pseudoreplication.
   - **Correction:**
     1. All predictions across the 5 seeds are first aggregated (mean per-cluster performance across seeds) onto the **physical bearing / recording clusters** ($C = 15$ physical bearing/condition groups in CWRU, $C = 17$ physical bearings in Paderborn, $C = 15$ physical bearings in HUST; **Total $C_{\text{total}} = 47$ independent physical bearing/recording clusters** across the 3 datasets).
     2. Paired cluster-bootstrap confidence intervals ($B = 10{,}000$) are computed by resampling the **$C = 47$ physical bearing clusters** (stratified by dataset/class) with replacement.
     3. Any Wilcoxon $p$-value computed over $n=15$ or $n=30$ dataset-seed runs is explicitly labeled **"non-independent seed replicates (exploratory reference only)"** or replaced by cluster-level bootstrap CIs and descriptive dataset-pair summaries, because with only 3 datasets (6 directed pairs), cross-dataset inference at the rig level has $N_{\text{rigs}} = 3$ and must be presented descriptively alongside target-bearing cluster CIs.
2. **H3 Pair-Specific Differences & Directional Heterogeneity:**
   - Replace the single pooled cross-dataset test with **pair-by-pair effect sizes and target-bearing cluster-bootstrap 95% CIs** for each of the 6 directed transfer pairs (`CWRU->HUST`, `CWRU->Paderborn`, `HUST->CWRU`, `HUST->Paderborn`, `Paderborn->CWRU`, `Paderborn->HUST`).
   - Explicitly highlight directional heterogeneity: when `CWRU` is the source dataset (`CWRU->HUST` and `CWRU->Paderborn`), `WDCNN` (`0.4119` and `0.3486`) and `1D-CNN` (`0.4037` and `0.3413`) outperform `Env-RF` (`0.3755` and `0.2924`), whereas when `HUST` or `Paderborn` is the source dataset (`HUST->CWRU`, `HUST->Paderborn`, `Paderborn->CWRU`), `Env-RF` outperforms all deep models, and in `Paderborn->HUST` `WDCNN` (`0.4985`) leads `Env-RF` (`0.4148`).
3. **H2 Cluster-Level CIs and Exact Labeling:**
   - Fix `A2_CrossCondition` evaluation so that every class is guaranteed to be present in the held-out condition test set (conducting a complete leave-one-condition-out / condition-disjoint + bearing-disjoint evaluation across all operating conditions so no class is missing in `y_true`), and compute cluster-bootstrap 95% CIs for $\Delta_{\text{norm}} = P_{\text{global}} - P_{\text{train-only}}$ and $\Delta_{\text{inst}} = P_{\text{instance}} - P_{\text{train-only}}$.
   - Explicitly label `P_instance` (window-level zero-mean unit-variance standardization) as **"[Exploratory / Post-Hoc Architectural Baseline]"** and explain $\Delta_{\text{norm}} \approx 0$ in `Env-RF` and `Env-XGBoost` as **"mathematically expected due to monotonic affine scale invariance of decision-tree split thresholds."**

---

### 2.3 Item 3: Equal-Budget Hyperparameter Sensitivity Analysis (`[Post-Hoc / Exploratory]`)
- **Motivation:** In the locked preregistration (Section 5), each model was evaluated at its standard canonical hyperparameter configuration (`lr=1e-3`, `weight_decay=1e-4`, fixed channels, no dropout for deep models; `n_estimators=300`, `max_depth=6` for shallow models). A skeptical reviewer (Red Team) may ask whether deep models underperformed under $A_2$ and $B_2$ simply because they lacked regularization (dropout, weight decay, label smoothing, input jitter, or learning rate tuning) or optimal width.
- **Equal-Budget Protocol (20 Configurations per Model Family/Architecture, Strictly Selected on $A_2$ Group-Disjoint Validation Set):**
  - For each of the 5 models (`Env-RF`, `Env-XGBoost`, `1D-CNN`, `WDCNN`, `ResNet-1D`) and each of the 3 source datasets (`CWRU`, `Paderborn`, `HUST`), we define a **20-configuration random/Latin-hypercube hyperparameter search space** ($N_{\text{configs}} = 20$ per model $\times$ 5 models $\times$ 3 source datasets = **300 tuning runs**, followed by multi-seed evaluation of the validation-selected best configuration across all 5 locked seeds `[42, 1042, 2042, 3042, 4042]` = **75 tuned multi-seed runs**).
  - **Strict No-Leakage Selection Rule:** Hyperparameter selection is performed **exclusively using Macro-$F_1$ (and validation loss tie-breaking) on the Protocol $A_2$ bearing/recording-disjoint validation set (`val_idx`)** of the source dataset. The in-dataset test set (`test_idx`, $B_1$) and the unseen target datasets ($B_2$) are **never** accessed during hyperparameter selection.
  - **Search Spaces (20 configurations each):**
    1. **Deep Models (`1D-CNN`, `WDCNN`, `ResNet-1D`):**
       - `learning_rate`: $\{3\times 10^{-4}, 5\times 10^{-4}, 1\times 10^{-3}, 2\times 10^{-3}, 3\times 10^{-3}\}$
       - `weight_decay`: $\{10^{-5}, 10^{-4}, 10^{-3}, 5\times 10^{-3}, 10^{-2}\}$
       - `dropout_rate` (inserted before classifier head & after conv stages): $\{0.0, 0.1, 0.2, 0.3, 0.5\}$
       - `width_multiplier` (channel scaling): $\{0.5\times, 1.0\times, 1.5\times\}$
       - `label_smoothing`: $\{0.0, 0.05, 0.10\}$
       - `input_noise_std` (time-domain Gaussian jitter augmentation during training): $\{0.0, 0.02, 0.05\}$
    2. **`Env-RF`:**
       - `n_estimators`: $\{100, 200, 300, 500, 800\}$
       - `max_depth`: $\{\text{None}, 6, 10, 15, 25\}$
       - `min_samples_leaf`: $\{1, 2, 4, 8, 12\}$
       - `max_features`: $\{\text{'sqrt'}, \text{'log2'}, 0.3, 0.5, 0.8\}$
    3. **`Env-XGBoost`:**
       - `n_estimators`: $\{100, 200, 300, 500\}$
       - `max_depth`: $\{3, 4, 6, 8, 10\}$
       - `learning_rate`: $\{0.01, 0.03, 0.05, 0.1, 0.2\}$
       - `subsample`: $\{0.6, 0.8, 1.0\}$
       - `colsample_bytree`: $\{0.5, 0.7, 0.9, 1.0\}$
       - `reg_lambda` (L2 regularization): $\{0.1, 1.0, 5.0, 10.0\}$
       - `min_child_weight`: $\{1, 3, 5, 10\}$
- **Reporting Commitment:** Both **"Untuned Default Configuration (Preregistered)"** and **"Equal-Budget Group-Validation Tuned Configuration (Amendment 001)"** results will be reported side by side for $A_2 B_1$ (in-dataset leakage-free) and $A_2 B_2$ (cross-dataset zero-shot transfer).

## 3. Erratum (2026-11-01): Corrected H3 Pair-by-Pair Target-Bearing Cluster CIs

- **Issue found during manuscript pre-submission review:** In the Phase 3.5 audit (`scripts/run_phase3_5_redteam_audit.py`, `audit_2_true_cluster_level_inference`, Part A), the reported point estimate for each directed transfer pair was the **mean over the 5 source seeds of the per-seed Macro-$F_1$**, whereas the bootstrap resampled the **Macro-$F_1$ of the seed-pooled confusion matrix**. The CI therefore described a different statistic and, where seeds disagreed strongly, excluded its own point estimate (e.g., `CWRU -> Paderborn`, `Env-RF`: $0.2924$ with CI $[0.3724, 0.4333]$; also `CWRU -> Paderborn` `Env-XGBoost` and `HUST -> Paderborn` `1D-CNN`).
- **Correction:** `scripts/recompute_h3_pair_cis.py` recomputes the CIs with identical data, identical RNG stream (`RandomState(42)`), identical class-stratified resampling of target bearings ($B = 10{,}000$), but with the reported statistic in every replicate (mean over seeds of the per-seed Macro-$F_1$ on the resampled bearings); model differences use the same per-replicate statistic. The identity resample reproduces all 30 reported point estimates exactly (asserted in the script). Output: `results/red_team_audit/h3_pair_cis_corrected.json`, which supersedes the H3 pair CIs in `phase3_5_redteam_report.json`.
- **Impact:** No point estimate, ranking, or hypothesis conclusion changes. Only the bracketed CIs in Panel A of the H3 pair table and three in-text CIs change (`Paderborn -> CWRU`: `Env-RF` $[0.5017, 0.6282]$; `1D-CNN - Env-RF` $[-0.4793, -0.2887]$; `WDCNN - Env-RF` $[-0.3492, -0.0907]$, all still excluding zero). All 30 Panel A estimates now lie inside their CIs.
