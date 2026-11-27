# Preregistration Protocol: Disentangling Data Leakage from Domain Shift in Bearing Fault Diagnosis

**Status:** Locked (Phase 1 — Pre-Data / Pre-Experiment)  
**Date:** 2026-11-01  
**Target Venue:** *International Journal of Prognostics and Health Management* (IJPHM, Official `PHMSociety.cls` Template)  

**Authors & Affiliations:**
1. **Ozal Omarli** (`ozalomerli011@gmail.com`) — Master's Program in Software Engineering, Institute of Science, OSTIM Technical University, Ankara, Türkiye *(TR: Yazılım Mühendisliği Yüksek Lisans Programı, Fen Bilimleri Enstitüsü, OSTİM Teknik Üniversitesi, Ankara, Türkiye)*
2. **Ali Ari** *(TR: Ali Arı)* (`ali.ari@ostimteknik.edu.tr`) — `[AFFILIATION-TBC]`, OSTIM Technical University, Ankara, Türkiye

---

## 1. Motivation, Novelty Audit, and Positioning

### 1.1 Prior Critique and Benchmark Literature (DOI-Verified)
Recent literature has progressively exposed methodological flaws in vibration-based rolling element bearing fault diagnosis:
1. **Smith & Randall (2015)** (`doi:10.1016/j.ymssp.2015.04.021`): Audited the Case Western Reserve University (CWRU) dataset using physical envelope spectrum diagnostic methods, showing that many recordings contain mechanical/electrical artifacts and non-classical bearing fault signatures that data-driven classifiers can memorize without learning true bearing defect frequencies.
2. **Hendriks, Dumond, & Knox (2022)** (`doi:10.1016/j.ymssp.2021.108732`): Demonstrated on CWRU that random window-level splitting leaks recording-specific and operating-condition cues into the test set, proposing strict separation across loads and fault severities.
3. **Abburi et al. (2023)** (`doi:10.36001/phmconf.2023.v15i1.3473`): Highlighted inconsistencies in train/test partitioning and evaluation metrics across bearing classification studies, showing that splitting segments from the same bearing unit yields over-optimistic performance estimates.
4. **Wheat, von Mohrenschildt, Habibi, & Al-Ani (2024)** (`doi:10.1109/ACCESS.2024.3497716`): Analyzed the impact of data leakage in vibration signals and preprocessing pipelines on diagnostic performance.
5. **Vieira, Bauler, Rosa, & Silva (2026)** (`doi:10.1016/j.ymssp.2026.114640`): Investigated segment-wise and condition-wise splits across CWRU, Paderborn (PU), and Ottawa (UORED-VAFCLS), proposing bearing-wise partitioning (`GroupKFold` by bearing ID) and multi-label AUROC evaluation within individual datasets.
6. **Knap, Jachymczyk, & Lalik (2026)** (`doi:10.36001/phme.2026.v9i1.4924`): Introduced a recording-level cross-domain benchmark (`pdm-bench`) on CWRU and Paderborn with six fixed source-target scenarios and repeated-seed validation.

### 1.2 Distinct Contribution of This Study (Why Not Covered & Orthogonal Pivot)
While **Vieira et al. (2026)** established bearing-wise splits *within* single datasets and **Knap et al. (2026)** evaluated recording-level cross-domain scenarios on CWRU and PU, existing studies in our reviewed literature treat data leakage and cross-dataset domain shift largely in isolation. To the best of our knowledge within the surveyed literature, prior benchmarks do not simultaneously:
1. **Orthogonally decompose the apparent generalization drop ($\Delta_{\text{total}}$) via a $2 \times 2$ factorial design (including the interaction term $I_{A \times B}$)** into: (a) the **Data Leakage Inflation ($\Delta_{\text{leakage}}$)** caused by window-level/preprocessing contamination within the source dataset, (b) the **Cross-Rig Domain Shift ($\Delta_{\text{domain}}$)** between leakage-free in-dataset evaluation and zero-shot cross-dataset evaluation across independent test rigs, and (c) the **Protocol $\times$ Regime Interaction ($I_{A \times B}$)**, explicitly testing rather than assuming additivity ($\Delta_{\text{total}} \stackrel{?}{=} \Delta_{\text{leakage}} + \Delta_{\text{domain}}$).
2. **Quantify Normalized Order-Domain Envelope Spectrum Baselines vs. Raw/Time-Series Deep Learning Under Zero-Shot Cross-Dataset Transfer:** Because fault characteristic frequencies ($BPFI, BPFO$) depend on shaft rotational speed ($f_r$) and bearing geometry, raw time-domain or fixed-Hz spectral inputs suffer from deterministic kinematic misalignment across rigs. Testing whether simple shallow classifiers (Random Forest, XGBoost) trained on order-normalized envelope spectra equal or outperform end-to-end deep architectures (1D-CNN, WDCNN, ResNet-1D) under strict cross-dataset transfer directly tests the utility of inductive physical priors over parameter capacity.
3. **Audit Probabilistic Calibration and Uncertainty Under Leakage vs. Domain Shift:** Prior leakage audits evaluate point-estimate classification metrics (Accuracy, Macro-$F_1$, AUROC). Evaluating Expected Calibration Error (ECE), Brier Score, and predictive entropy across the $2 \times 2$ cells examines how window-level leakage induces overconfidence that manifests as uncalibrated high-confidence errors under cross-dataset deployment.

---

## 2. Experimental Design ($2 \times 2$ Factorial Architecture)

The core experimental framework crosses two primary factors (**Factor A: Partitioning Protocol** $\times$ **Factor B: Evaluation Regime**), supplemented by a nested sub-factor for preprocessing/normalization leakage (H2).

| Factor A \ Factor B | **B1: In-Dataset Evaluation** (Same Test Rig) | **B2: Cross-Dataset Evaluation** (Zero-Shot Unseen Rig) |
| :--- | :--- | :--- |
| **A1: Leaky Protocol** *(Window-Level Random Split)* | **Cell $(A_1, B_1)$:** Standard literature practice; sliding windows from all recordings pooled and randomly split ($70\%/15\%/15\%$). | **Cell $(A_1, B_2)$:** Model trained/selected under $A_1$ on Source Dataset $D_S$, evaluated zero-shot on full Target Dataset $D_T$. |
| **A2: Leakage-Free Protocol** *(Bearing/Recording-Wise Disjoint Split)* | **Cell $(A_2, B_1)$:** Strict `GroupKFold` / grouped split by physical bearing unit (PU, HUST) or disjoint recording/load file (CWRU) *before* windowing. | **Cell $(A_2, B_2)$:** Model trained/selected under $A_2$ on Source Dataset $D_S$, evaluated zero-shot on full Target Dataset $D_T$. |

### Factorial Contrasts and Interaction Testing (Testing Additivity):
For any performance metric $M \in \{\text{Macro-}F_1, \text{Balanced Accuracy}, \text{ECE}\}$:
- **Simple Leakage Effect (In-Dataset):** $\Delta_{\text{leakage}}^{(B_1)} = M(A_1, B_1) - M(A_2, B_1)$
- **Simple Leakage / Model-Selection Effect (Cross-Dataset):** $\Delta_{\text{leakage}}^{(B_2)} = M(A_1, B_2) - M(A_2, B_2)$
- **Simple Domain Shift Effect (Under Leaky Training):** $\Delta_{\text{domain}}^{(A_1)} = M(A_1, B_1) - M(A_1, B_2)$
- **Simple Domain Shift Effect (Under Leakage-Free Training):** $\Delta_{\text{domain}}^{(A_2)} = M(A_2, B_1) - M(A_2, B_2)$
- **Apparent Total Drop (Leaky In-Dataset to Leakage-Free Cross-Dataset):** $\Delta_{\text{total}} = M(A_1, B_1) - M(A_2, B_2)$
- **$2 \times 2$ Factorial Interaction Term ($I_{A \times B}$):**
  $$I_{A \times B} = \left[ M(A_1, B_1) - M(A_2, B_1) \right] - \left[ M(A_1, B_2) - M(A_2, B_2) \right] = \Delta_{\text{leakage}}^{(B_1)} - \Delta_{\text{leakage}}^{(B_2)}$$
  Notice that $\Delta_{\text{total}}$ can be expressed either via path $(A_1, B_1) \to (A_2, B_1) \to (A_2, B_2)$ as $\Delta_{\text{leakage}}^{(B_1)} + \Delta_{\text{domain}}^{(A_2)}$, or via path $(A_1, B_1) \to (A_1, B_2) \to (A_2, B_2)$ as $\Delta_{\text{domain}}^{(A_1)} + \Delta_{\text{leakage}}^{(B_2)}$. The difference between the two domain shift estimates ($\Delta_{\text{domain}}^{(A_1)} - \Delta_{\text{domain}}^{(A_2)}$) is identically the interaction term $I_{A \times B}$. Rather than assuming additivity ($I_{A \times B} = 0$), we explicitly estimate $I_{A \times B}$ and its 95% cluster-bootstrap confidence interval. A large positive interaction ($I_{A \times B} \gg 0$) indicates that window-level leakage inflates in-dataset scores without transferring any useful representation to unseen test rigs, thereby exaggerating the apparent domain shift $\Delta_{\text{domain}}^{(A_1)}$ compared to the true physical domain shift $\Delta_{\text{domain}}^{(A_2)}$.

---

## 3. Preregistered Hypotheses, Metrics, Statistical Tests, and Falsification Criteria

All primary classification comparisons use **Macro-$F_1$** as the primary metric and **Balanced Accuracy** as the secondary metric to account for any class size imbalance across recordings. All statistical inference is conducted at the **cluster level (physical bearing / recording unit)**, never treating individual sliding windows as independent observations ($N \neq N_{\text{windows}}$).

### Hypothesis H1 (Window-Level Split Leakage Inflation)
- **Statement:** Partitioning vibration recordings into sliding windows prior to train/test splitting ($A_1$: window-level random split) artificially inflates in-dataset diagnostic performance compared to splitting strictly by disjoint physical bearing or recording units prior to windowing ($A_2$: bearing/recording-wise split).
- **Primary Metric:** Macro-$F_1$ on held-out in-dataset test sets; difference $\Delta_{\text{leakage}} = \text{Macro-}F_1(A_1, B_1) - \text{Macro-}F_1(A_2, B_1)$.
- **Comparison:** Paired comparison across identical model architectures ($M_1 \dots M_5$), random seeds ($S=5$), and datasets ($D_1, D_2, D_3$) between Protocol $A_1$ and Protocol $A_2$ under Regime $B_1$.
- **Statistical Test:** Paired cluster-bootstrap test ($B = 10{,}000$ resamples at the recording/bearing cluster level) and exact two-sided Wilcoxon signed-rank test across the dataset-by-fold-by-model units, with Holm–Bonferroni correction for multiple comparisons ($\alpha = 0.05$). Standardized effect size reported via paired Cohen's $d_z$ and Rank-Biserial Correlation $r_{rb}$.
- **Failure / Falsification Criterion:** H1 is falsified if the 95% cluster-bootstrap confidence interval for mean $\Delta_{\text{leakage}}$ includes zero or is negative ($\Delta_{\text{leakage}} \le 0$), or if the Holm–Bonferroni adjusted $p$-value is $p_{\text{adj}} \ge 0.05$.

### Hypothesis H2 (Pre-Split Preprocessing and Normalization Leakage)
- **Statement:** Computing signal preprocessing parameters (specifically global $z$-score mean/variance, min-max bounds, or spectral feature standardization across all recordings/conditions) prior to train/test partitioning ($P_{\text{global}}$) introduces optimistic performance bias compared to computing statistics strictly on the training split ($P_{\text{train-only}}$) or per-instance ($P_{\text{instance}}$), particularly under cross-operating-condition evaluation under $A_2$.
- **Primary Metric:** $\Delta_{\text{norm}} = \text{Macro-}F_1(A_2, P_{\text{global}}) - \text{Macro-}F_1(A_2, P_{\text{train-only}})$ evaluated on held-out operating conditions (load/speed shifts) and held-out bearings.
- **Comparison:** Within the leakage-free split ($A_2$), comparing three normalization regimes: (i) $P_{\text{global}}$ (leaky pre-split dataset/condition-wide statistics), (ii) $P_{\text{train-only}}$ (strictly training-set statistics applied to test set), and (iii) $P_{\text{instance}}$ (window-level zero-mean unit-variance standardization).
- **Statistical Test:** Paired cluster-bootstrap test ($B = 10{,}000$) and Friedman test with Conover post-hoc comparisons across normalization regimes ($\alpha = 0.05$).
- **Failure / Falsification Criterion:** H2 is falsified if $\Delta_{\text{norm}}$ is statistically indistinguishable from zero ($p_{\text{adj}} \ge 0.05$ or 95% CI spans zero). *Commitment:* If $\Delta_{\text{norm}}$ is negligible (e.g., overshadowed by $\Delta_{\text{leakage}}$), this negative/null finding will be reported transparently in full detail as evidence that split-level contamination dominates normalization-level contamination.

### Hypothesis H3 (Cross-Dataset Generalization: Deep Models vs. Envelope Spectrum Baselines)
- **Statement:** Under leakage-free cross-dataset zero-shot evaluation ($A_2, B_2$), end-to-end deep neural networks trained on time-series windows ($\mathcal{M}_{\text{deep}} = \{\text{1D-CNN}, \text{WDCNN}, \text{ResNet-1D}\}$) do **not** significantly outperform shallow machine learning classifiers trained on physically demeaned, demodulated envelope spectrum features ($\mathcal{M}_{\text{env}} = \{\text{Envelope+RF}, \text{Envelope+XGBoost}\}$).
- **Primary Metric:** Cross-dataset Macro-$F_1$ across all $3 \times 2 = 6$ directed source–target dataset pairs ($D_S \to D_T$, where $D_S \neq D_T$); difference $\Delta_{\text{deep-env}} = \max_{m \in \mathcal{M}_{\text{deep}}} \text{Macro-}F_1(m) - \max_{m \in \mathcal{M}_{\text{env}}} \text{Macro-}F_1(m)$ (and mean group difference $\overline{\text{Macro-}F_1}(\mathcal{M}_{\text{deep}}) - \overline{\text{Macro-}F_1}(\mathcal{M}_{\text{env}})$).
- **Comparison:** One-sided superiority test of $\mathcal{M}_{\text{deep}}$ over $\mathcal{M}_{\text{env}}$ and Two One-Sided Tests (TOST) for non-inferiority of $\mathcal{M}_{\text{env}}$ relative to $\mathcal{M}_{\text{deep}}$ (with preregistered equivalence/non-inferiority margin $\delta = 0.03$ Macro-$F_1$ points) across the 6 cross-dataset transfer tasks.
- **Statistical Test:** Cluster-bootstrap difference test ($B = 10{,}000$ resamples over target-dataset bearing/recording clusters) and exact Wilcoxon signed-rank test across the $6 \text{ pairs} \times 5 \text{ seeds}$.
- **Failure / Falsification Criterion:** H3 is falsified if $\mathcal{M}_{\text{deep}}$ achieves a statistically significant superiority over $\mathcal{M}_{\text{env}}$ ($\Delta_{\text{deep-env}} > 0$ with $p_{\text{adj}} < 0.05$ and lower 95% cluster-bootstrap CI bound $> 0$) across the cross-dataset tasks.

### Hypothesis H4 (Secondary / Exploratory: Calibration and Uncertainty Under Leakage and Shift)
- **Statement:** Point classification accuracy / Macro-$F_1$ masks severe reliability degradation: models trained under leaky splits ($A_1$) or deep architectures transferred across datasets ($B_2$) exhibit elevated Expected Calibration Error (ECE) and overconfident misclassifications (high confidence on wrong predictions) compared to calibrated shallow envelope baselines, yielding a divergent ranking of model trustworthiness when evaluated by calibration metrics vs. Macro-$F_1$.
- **Primary Metrics:**
  1. **Expected Calibration Error (ECE):** Computed with $M = 15$ equal-width confidence bins:
     $$\text{ECE} = \sum_{b=1}^{M} \frac{|B_b|}{N} \left| \text{acc}(B_b) - \text{conf}(B_b) \right|$$
  2. **Multi-class Brier Score:** $\text{BS} = \frac{1}{N} \sum_{i=1}^{N} \sum_{c=1}^{K} (\hat{p}_{i,c} - y_{i,c})^2$
  3. **Negative Log-Likelihood (NLL)** and **Mean Predictive Shannon Entropy on Incorrect Predictions** ($H_{\text{err}}$).
- **Comparison:** Comparing model rankings and metric shifts across the $2 \times 2$ cells using Kendall's rank correlation ($\tau$) between Macro-$F_1$ ranking and ECE/Brier ranking, and testing $\Delta\text{ECE} = \text{ECE}(A_1, B_2) - \text{ECE}(A_2, B_2)$ and $\text{ECE}(\mathcal{M}_{\text{deep}}) - \text{ECE}(\mathcal{M}_{\text{env}})$.
- **Statistical Test:** Cluster-bootstrap 95% CIs ($B = 10{,}000$) on ECE and Brier Score; Kendall's $\tau$ rank concordance test.
- **Failure / Falsification Criterion:** H4 is falsified if ECE and Brier Score rankings are strictly concordant with Macro-$F_1$ rankings ($\tau \le -0.80$, since lower ECE is better while higher $F_1$ is better) and $\Delta\text{ECE}$ between $A_1$ and $A_2$ or between $\mathcal{M}_{\text{deep}}$ and $\mathcal{M}_{\text{env}}$ is not statistically different from zero ($p \ge 0.05$).

---

## 4. Datasets, Licensing Verification, Label Harmonization, and Sampling Alignment

### 4.1 Included Benchmark Datasets (Maximum 3; NASA IMS Explicitly Excluded)
NASA IMS is excluded due to its run-to-failure unlabelled early-stage ambiguity and lack of balanced multi-bearing single-defect classes across comparable operating regimes. The study locks **three** open-access datasets:

1. **Case Western Reserve University (CWRU) Bearing Data Center**
   - **Reference:** Smith & Randall (2015), *Mechanical Systems and Signal Processing*, `doi:10.1016/j.ymssp.2015.04.021`.
   - **Access & License:** Publicly hosted by CWRU Bearing Data Center (`https://engineering.case.edu/bearingdatacenter`); open academic benchmark access.
   - **Native Sampling Rate:** $12{,}000\text{ Hz}$ (Drive End baseline/faults) and $48{,}000\text{ Hz}$ (Drive End faults).
   - **Bearing Type:** 6205-2RS JEM SKF deep-groove ball bearing (Drive End).
   - **Structure Warning:** CWRU has only one physical bearing test per fault severity/location recorded across 4 motor loads ($0, 1, 2, 3\text{ HP}$, approx. $1797\text{--}1730\text{ RPM}$). Consequently, in Protocol $A_2$, CWRU is partitioned by **disjoint recording files / defect sizes / motor loads** (recording/condition-level grouping) so that no recording file or defect-size instance is shared between train and test.

2. **Paderborn University (PU) Bearing Dataset (KAt-DataCenter)**
   - **Reference:** Lessmeier, Kimotho, Zimmer, & Sextro (2016), *PHM Society European Conference*, `doi:10.36001/phme.2016.v3i1.1577`.
   - **Access & License:** Openly available for academic research via Paderborn University KAt-DataCenter and Zenodo mirrors under Creative Commons Attribution / academic open benchmark terms.
   - **Native Sampling Rate:** $64{,}000\text{ Hz}$ ($64\text{ kHz}$), 20 measurements of $4\text{ s}$ each per bearing under 4 operating settings.
   - **Bearing Type:** 6203 deep-groove ball bearing ($32$ distinct physical bearings: $6$ healthy, $12$ artificially damaged, $14$ real accelerated-lifetime damaged).
   - **Protocol $A_2$ Grouping:** Strictly grouped by **physical bearing code** (e.g., `K001`–`K006`, `KI01`–`KI21`, `KA01`–`KA30`), ensuring all recordings and operating conditions of a given physical bearing reside exclusively in either train, validation, or test.

3. **HUST Bearing Dataset (Hanoi University of Science and Technology)** *(Selected as Dataset 3; Ottawa UORED-VAFCLS `doi:10.1016/j.dib.2023.109327` / `doi:10.17632/y2px5tg92h.5` documented as alternative)*
   - **Reference:** Thuan & Hong (2023), *BMC Research Notes*, `doi:10.1186/s13104-023-06400-4`; Mendeley Data `doi:10.17632/cbv7jyx4p9.3`.
   - **Access & License:** **CC BY 4.0** (Creative Commons Attribution 4.0 International).
   - **Native Sampling Rate:** $51{,}200\text{ Hz}$ ($51.2\text{ kHz}$), $10\text{ s}$ duration per recording across multiple load levels ($0\text{ W}, 200\text{ W}, 400\text{ W}$) and 5 bearing models (6204, 6205, 6206, 6207, 6208).
   - **Protocol $A_2$ Grouping:** Strictly grouped by **physical bearing instance / bearing type ID**.

### 4.2 Common Label Space Harmonization and the Ball/Rolling-Element Fault Inconsistency
- **Unified 3-Class Target Space:**
  $$\mathcal{Y} = \{0: \text{Healthy / Normal (N)}, \; 1: \text{Inner Race Defect (IR)}, \; 2: \text{Outer Race Defect (OR)}\}$$
- **Explicit Treatment of Ball / Rolling Element Fault (B) and Compound Faults:**
  - **Why Ball Faults Are Excluded from the Primary Unified Space:** Across datasets, rolling element (ball) faults are physically and taxonomically inconsistent:
    1. In **Paderborn (PU)**, real-damage experiments (`KA`/`KI`/`KB`) contain healthy, inner race, outer race, and combined inner+outer defects, but **do not contain isolated single-defect ball/rolling-element spalls** in the natural degradation set.
    2. In **Ottawa (UORED-VAFCLS)**, ball faults were recorded under **$0\text{ N}$ (no-load)** conditions because ball defects failed to propagate stably under the nominal $400\text{ N}$ load used for Healthy, IR, and OR, confounding fault class with radial load.
    3. In **CWRU**, Smith & Randall (2015) demonstrated that several ball fault recordings fail to exhibit classic ball-spin/cage modulation in the envelope spectrum and are dominated by test-rig mechanical looseness.
  - Therefore, to prevent label-space mismatch and load-confounding in cross-dataset transfer ($B_2$), the primary $2 \times 2$ design uses the strictly aligned 3-class space $\{N, IR, OR\}$.Compound faults (e.g., IR+OR in PU and HUST) are excluded from the single-label benchmark to preserve mutually exclusive ground truth.

### 4.3 Sampling Rate Harmonization and Physical Frequency Alignment Plan
Because CWRU ($12\text{ kHz} / 48\text{ kHz}$), PU ($64\text{ kHz}$), and HUST ($51.2\text{ kHz}$) operate at different sampling rates ($f_s$) and bearing geometries/speeds, naive window slicing of $L = 2048$ samples represents different physical durations ($170.7\text{ ms}$ at $12\text{ kHz}$ vs. $32.0\text{ ms}$ at $64\text{ kHz}$). We enforce a two-track physical harmonization protocol:

1. **Time-Series Track (for 1D-CNN, WDCNN, ResNet-1D):**
   - **Anti-Aliased Resampling to Common Sampling Frequency:** All raw vibration signals are low-pass filtered (zero-phase Butterworth/polyphase FIR filter at $0.8 \times f_{\text{Nyquist, target}}$) and resampled via polyphase rational resampling (`scipy.signal.resample_poly`) to a unified common rate of **$f_{s,\text{common}} = 12{,}000\text{ Hz}$** (matching the lowest native Nyquist limit among the three datasets).
   - **Fixed Physical Window Duration:** Window length is fixed at **$L = 2048\text{ samples}$ at $12\text{ kHz}$** ($\Delta t \approx 170.67\text{ ms}$, covering $\approx 4.2\text{ to } 5.1$ full shaft revolutions at $1500\text{--}1800\text{ RPM}$, sufficient to capture multiple impacts of $BPFO$ and $BPFI$).
   - **Window Stride / Overlap:** In training, $50\%$ overlap ($\text{stride} = 1024$) is used; in test evaluation, non-overlapping windows ($\text{stride} = 2048$) are used to avoid artificial test-set duplication, while Protocol $A_1$ vs. $A_2$ explicitly tests the impact of pre-split sliding-window overlap.

2. **Envelope Spectrum Track (for RF and XGBoost Baselines — H3):**
   - **Demodulation:** Band-pass filtering in the structural resonance band ($[2{,}000\text{ Hz}, 5{,}500\text{ Hz}]$ at $12\text{ kHz}$, or dataset-native high-frequency band in sensitivity analysis) followed by the Hilbert transform $z(t) = x(t) + j\mathcal{H}\{x(t)\}$, squared envelope $|z(t)|^2$, DC removal, and Hann-windowed FFT.
   - **Order / Characteristic-Frequency Normalization:** To align across shaft speeds ($f_r$) and bearing geometries ($BPFO, BPFI$), spectral bins are interpolated onto a standardized **shaft-order grid** ($0.5 \times \text{order}$ to $15.0 \times \text{order}$ with $\Delta\text{order} = 0.1$, yielding 145 order-domain features) plus harmonic energy ratios around normalized defect orders ($1\times, 2\times, 3\times$ of $BPFO/f_r$ and $BPFI/f_r$). *(We will also report fixed-Hz envelope spectra alongside order-normalized envelope spectra to isolate the benefit of kinematic normalization).*

---

## 5. Model Suite and Hyperparameter Parity (No BiLSTM)

Per locked constraints, **BiLSTM and recurrent architectures are excluded**. Exactly five models (2 shallow envelope baselines + 3 deep 1D convolutional architectures) will be evaluated under identical training/validation splits and identical random seeds:

### 5.1 Shallow Envelope Spectrum Baselines ($\mathcal{M}_{\text{env}}$)
1. **Envelope + Random Forest (`Env-RF`):**
   - Input: Standardized envelope spectrum feature vector.
   - Architecture: `RandomForestClassifier` (`n_estimators=300`, `max_features='sqrt'`, `class_weight='balanced'`, `min_samples_leaf=2`).
2. **Envelope + Gradient Boosted Trees (`Env-XGBoost`):**
   - Input: Standardized envelope spectrum feature vector.
   - Architecture: `XGBClassifier` (`n_estimators=300`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, multi-class `multi:softprob` objective).

### 5.2 Deep Learning Time-Series Baselines ($\mathcal{M}_{\text{deep}}$)
All deep models receive $1 \times 2048$ time-series windows, trained with AdamW (`lr=1e-3`, `weight_decay=1e-4`), Cosine Annealing learning rate schedule, Cross-Entropy loss, batch size $64$, max $50$ epochs with early stopping (patience $= 10$ epochs on validation loss).
3. **Standard 1D-CNN (`1D-CNN`):**
   - 4-stage 1D convolutional backbone (`Conv1d` with kernel sizes $[7, 5, 3, 3]$, channels $[32, 64, 128, 128]$, `BatchNorm1d`, `ReLU`, `MaxPool1d`), followed by Global Average Pooling (`AdaptiveAvgPool1d(1)`) and a linear classification head.
4. **Wide First-Layer Kernel Deep CNN (`WDCNN`):**
   - Reference: Zhang et al. (2017) (`doi:10.3390/s17020425`).
   - First convolutional layer uses a wide kernel (`kernel_size=64`, `stride=16`, `out_channels=16`) to suppress high-frequency noise and capture short-time impulsive periodicity, followed by 4 stages of small-kernel (`kernel_size=3`, channels $[32, 64, 64, 64]$) `Conv1d-BN-ReLU-MaxPool1d` blocks and a 2-layer MLP head (`100 -> 3`).
5. **1D Residual Network (`ResNet-1D`):**
   - ResNet-18-inspired 1D architecture: initial stem (`kernel_size=15, stride=2, out_channels=32`), followed by 4 residual stages with 2 basic residual blocks each (channels $[32, 64, 128, 256]$, `kernel_size=3`, skip connections with $1 \times 1$ projection when downsampling), Global Average Pooling, and linear head.

---

## 6. Statistical Rigor, Clustering, and Reproducibility Protocol

1. **Unit of Analysis (Cluster-Level Inference):**
   - Because $N_{\text{windows}}$ (often $>10{,}000$) is artificially large due to temporal slicing of a small number of physical bearings ($N_{\text{bearings}} \in [12, 32]$), standard window-level binomial confidence intervals or window-level $t$-tests severely underestimate variance (Type-I error inflation).
   - All confidence intervals and $p$-values are computed using **Non-Parametric Cluster Bootstrap ($B = 10{,}000$ resamples)** where resampling is performed over **recording/bearing clusters** $c \in \{1, \dots, C\}$, sampling $C$ clusters with replacement and aggregating predictions across the resampled clusters.
2. **Multi-Seed Repetition:**
   - Every training run in every cell of the $2 \times 2$ design is repeated across **$S = 5$ fixed, preregistered random seeds**: `Seeds = [42, 1042, 2042, 3042, 4042]`.
   - Random seeds control: (i) random window split in $A_1$, (ii) weight initialization and mini-batch shuffling in $\mathcal{M}_{\text{deep}}$, and (iii) tree sub-sampling in `Env-RF` and `Env-XGBoost`.
3. **Reporting Policy (Zero Fabrication & Negative Results Guarantee):**
   - Every table and figure in the manuscript will be generated programmatically from logged JSON/CSV experiment outputs.
   - If any hypothesis (H1, H2, H3, or H4) fails its preregistered statistical criterion, the null/negative result will be reported verbatim without post-hoc hypothesis alteration (no HARKing or $p$-hacking).

