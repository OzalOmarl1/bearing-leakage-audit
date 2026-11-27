# Protocol Amendment 002 (`amendment_002.md`): Pre-Submission Consistency Audit, Unperturbed H2 Re-Run, Missing Preregistered Analyses, and Corrected Manuscript Statements

**Date:** 2026-11-01 · **Preregistration:** `preregistration.md` (SHA-256 `145FD95F50C6566297D97DB72F7A8B50EC1C53DFDDC8ECF6EE3D5BCA24FFAF55`, unchanged) · **Previous amendment:** `amendment_001.md`

## 1. Purpose

Before submission, the code, data, result files, manuscripts (EN/TR), handbook and presentation were cross-checked line by line. This amendment records every substantive problem found, how it was corrected, and which results changed. `preregistration.md` is not modified. All corrections were made by re-analysing logged predictions or by re-running experiments with otherwise identical settings; no result was edited by hand.

## 2. Undocumented synthetic perturbation in the H2 experiments (critical)

- **Finding.** `scripts/run_phase3_experiments.py` (H2 block) and `scripts/run_phase3_5_redteam_audit.py` (`audit_2d…`) multiplied the held-out operating condition by 2.5 and added 1.2 (`X[cond] = X[cond] * 2.5 + 1.2`) *before* normalization, for raw windows and envelope features alike. This step was not part of the preregistration, `amendment_001.md`, `decisions.md` or the manuscript. All previously reported H2 numbers (e.g. Env-RF $P_{\text{global}}$ 0.4831) came from these perturbed runs.
- **Correction.** `scripts/run_h2_unperturbed.py` re-runs the identical H2 design (same splits, seeds, models, schedules: 50 epochs, patience 10, batch 128; 3 datasets × 3 regimes × 5 models × 5 seeds = 225 configurations, 900 logged evaluations) on the unmodified data. Output: `results/h2_unperturbed/` (`h2_unperturbed_runs.csv`, per-bearing confusion matrices, `h2_unperturbed_summary.json`, `run_log.txt`). The perturbation lines in the two historical scripts are kept unchanged (so the logged historical runs stay reproducible) but are now annotated.
- **Consistency check.** Under $P_{\text{train-only}}$, the unperturbed cross-bearing means reproduce the $(A_2, B_1)$ cells of the main 2 × 2 table exactly (Env-RF 0.5834, Env-XGBoost 0.5811, 1D-CNN 0.4569, WDCNN 0.4550, ResNet-1D 0.5274).
- **Inference.** Split-level paired bootstrap over the 15 dataset × seed units (seeds resampled within datasets, $B$ = 10,000; see Section 8), point estimate = run mean. Friedman + Conover (Holm) across the three regimes on the 15 dataset × seed blocks, as preregistered. (A bearing-cluster bootstrap computed first was discarded because it resampled never-tested bearings, Section 8.)
- **Results (unperturbed).**

| Slice | Model | $\Delta_{\text{norm}}$ = global − train-only [95% CI] | $\Delta_{\text{inst}}$ = instance − train-only [95% CI] |
|---|---|---|---|
| cross-bearing | Env-RF | 0 (identical predictions) | -0.0466 [-0.0704, -0.0229] |
| cross-bearing | Env-XGBoost | 0 (identical predictions) | +0.0005 [-0.0414, +0.0518] |
| cross-bearing | 1D-CNN | +0.0107 [-0.0277, +0.0601] | +0.0366 [-0.0384, +0.1324] |
| cross-bearing | WDCNN | -0.0139 [-0.0559, +0.0323] | +0.0462 [-0.0185, +0.1176] |
| cross-bearing | ResNet-1D | -0.0258 [-0.0820, +0.0236] | -0.0161 [-0.1291, +0.0879] |
| held-out condition | Env-RF | 0 (identical predictions) | -0.0640 [-0.0859, -0.0412] |
| held-out condition | Env-XGBoost | 0 (identical predictions) | -0.0191 [-0.0654, +0.0361] |
| held-out condition | 1D-CNN | +0.0062 [-0.0534, +0.0761] | +0.0385 [-0.0102, +0.0902] |
| held-out condition | WDCNN | -0.0118 [-0.0616, +0.0490] | +0.0305 [-0.0467, +0.1189] |
| held-out condition | ResNet-1D | -0.0633 [-0.1317, +0.0040] | -0.0631 [-0.2000, +0.0562] |

  Friedman $p \ge 0.038$ (the smallest value, Env-RF, is driven by the instance regime); Conover $P_{\text{global}}$ vs $P_{\text{train-only}}$, Holm-adjusted: $p \ge 0.55$ for every model and slice. Cross-rig ($B_2$), instance minus train-only (split-level CIs): Env-RF -0.1222 [-0.1768, -0.0701]; Env-XGBoost -0.0712 [-0.1210, -0.0281]; 1D-CNN +0.0183 [-0.0479, +0.0886]; WDCNN -0.1000 [-0.1454, -0.0539]; ResNet-1D -0.0830 [-0.1153, -0.0506].
- **Impact on conclusions.**
  - H2 (pre-split global standardization inflates performance) remains **not supported**: no optimistic bias, no CI excludes zero for the deep networks, and the largest deviation is negative.
  - The previously reported large exploratory within-rig gain of instance normalization for deep networks (+0.1107 to +0.1847) **does not replicate** without the perturbation (deep-network changes −0.0631 to +0.0462, all split-level CIs include zero; Env-RF is even lowered, −0.0466 and −0.0640). That gain was an artifact: per-sample standardization removes the injected gain by construction. The claim was removed from the abstract, results, discussion, recommendations and conclusion of both manuscripts, and from the presentation.
  - Figure 5 is now generated from `results/h2_unperturbed/h2_unperturbed_summary.json` (`scripts/generate_figures.py`, `make_fig5_h2_normalization_audit`).

## 3. Preregistered analyses missing from the first draft

Computed with `scripts/preregistered_supplementary_analyses.py` from logged runs / saved predictions only (no retraining). Output: `results/preregistered_supplementary_analyses.json`.

- **H1 effect sizes (preregistration §3, H1).** Exact two-sided Wilcoxon over the 15 dataset × seed units, Holm across models: $p_{\text{Holm}} \le 0.0003$ for all models (the draft's 0.0013 came from a normal approximation). Paired Cohen's $d_z$: Env-RF 1.99, Env-XGBoost 2.83, 1D-CNN 3.37, WDCNN 3.82, ResNet-1D 2.49; rank-biserial $r_{rb}$ = 1.00 for every model.
- **H3 preregistered primary contrast (max deep − max env).** −0.0606, target-bearing cluster bootstrap 95% CI [−0.1083, −0.0077]; mean-group contrast −0.0856 [−0.1234, −0.0436]. One-sided deep-superiority bootstrap $p$ = 0.99 / > 0.999; exact one-sided Wilcoxon over 30 pair × seed units $p$ = 0.74 / 0.99; TOST non-inferiority of the envelope models ($\delta$ = 0.03) $p_{\text{boot}} \le 0.0003$. H3 is not falsified.
- **H4 Kendall's τ and calibration contrasts.** τ(Macro-$F_1$ ranking, ECE ranking) = −0.80 in both leaky cells and −0.60 in both leakage-free cells (n = 5 models, not significant); Brier analogous. ΔECE = ECE(A1,B2) − ECE(A2,B2): +0.1148 to +0.2004 for the deep networks (all CIs > 0), −0.0680 / −0.0708 for the envelope models (CIs < 0); ECE(deep) − ECE(env) at (A2,B2) = +0.1435 [+0.1035, +0.1715]. Mean predictive entropy on errors $H_{\text{err}}$ at (A1,B2): 0.06–0.14 (normalized by ln 3) for deep networks vs 0.84 for Env-RF. Under the preregistered rule (strict concordance τ ≤ −0.80 **and** null contrasts) H4 is not falsified; the manuscript now reports the rank divergence as moderate instead of "strongly supported".
- **H2 Friedman + Conover.** See Section 2.
- **Fixed-Hz envelope control (§4.3).** Carried out late; see Section 8.

## 4. Statistical corrections

- **H3 pair-wise CIs.** See `amendment_001.md` §3 (bootstrap statistic aligned with the reported statistic; `results/red_team_audit/h3_pair_cis_corrected.json`).
- **Table 2 interaction CIs.** The bracketed intervals for $I_{A\times B}$ are seed-level bootstrap intervals over 15 dataset × seed units, not bearing-cluster intervals; the caption and note now say so. A conditional-on-split cluster bootstrap was tried and rejected because, with one test bearing per class per split, it ignores between-split variability and yields implausibly narrow intervals.
- **Additivity argument.** $\Delta_{\text{total}} = \Delta_{\text{leakage}}^{(B_1)} + \Delta_{\text{domain}}^{(A_2)}$ is an algebraic identity, so it cannot be "refuted". The manuscripts now state the identity and frame non-additivity correctly as $I_{A\times B} = \Delta_{\text{leakage}}^{(B_1)} - \Delta_{\text{leakage}}^{(B_2)} = \Delta_{\text{domain}}^{(A_1)} - \Delta_{\text{domain}}^{(A_2)} \neq 0$. The reported $I_{A\times B}$ values were already computed correctly.

## 5. Documented deviations from the preregistration (now disclosed in the manuscripts)

1. Batch size 128 instead of 64 (`decisions.md` D-006).
2. A single seed-specific, class-stratified group split (20% of groups to test, 20% to validation, at least one each; ≈ 60/20/20 of groups) instead of 5-fold `GroupKFold`. With 4–7 groups per class, every split holds out exactly one test group per class; the 5 seeds cover 2–4 distinct test groups per class and dataset.
3. Windows with stride 1024 (50% overlap), at most the first 60 per recording, in all splits, instead of non-overlapping test windows.
4. Paderborn: 17 of 32 bearings (6 healthy + all 11 single-ring bearings with real accelerated-lifetime damage) and the first 5 of 20 measurements per operating condition (D-003).
5. Fixed-Hz envelope control carried out only after the main analysis (Section 8).
6. H2 perturbation (Section 2).
7. Clusters: physical bearings in Paderborn/HUST; defect configurations in CWRU, where the four load recordings of the single healthy bearing form four clusters.

## 6. Manuscript statements corrected to match the code and the data

- **Envelope features:** band 2000–5500 Hz (not 1000–5400), per-window standardization, Hann-windowed spectrum, 145 order bins on [0.5, 15], 18 kinematic harmonic features, 1 BPFO/BPFI contrast, 4 scalar indicators = **168** features (not 160; there were no skewness/shape/impulse/clearance/centroid features and no 32-band block).
- **Resampling:** `resample_poly` with its default Kaiser (β = 5) FIR filter at the target Nyquist frequency (no separate 5.4 kHz zero-phase filter).
- **Architectures:** 1D-CNN kernels [7, 5, 3, 3] without dropout (not [32, 16, 8, 4] with p = 0.2); ResNet-1D with four stages [32, 64, 128, 256] (not three); WDCNN head with 100 hidden units.
- **Training:** 50 epochs, patience 10 on validation loss, cosine annealing to 1e-5, class-weighted cross-entropy (not 35/8); RF with balanced class weights, √d features, min leaf 2.
- **Tuning:** deterministic structured 20-configuration design (not a random search); dropout set {0, 0.1, 0.2, 0.3, 0.5} (no 0.4); search runs 35 epochs / patience 8 on the seed-42 split; selected configurations retrained with 50 / 10; 75 trainings, 225 evaluations. Because seeds use different partitions, some seed-42 validation bearings lie in other seeds' test sets, so tuned $(A_2, B_1)$ scores may be mildly optimistic ($B_2$ unaffected).
- **Paderborn taxonomy:** all 11 damaged bearings carry real accelerated-lifetime damage (not "10 artificial + KI14 real"); the discussion confounder was rewritten accordingly.
- **Numbers:** CWRU IR share 31.9% (not 32.0%); CWRU-source envelope models predict IR/OR on 88–97% (not 88–95%) of target windows; HUST→Paderborn 1D-CNN predicts N on 78.6% of windows on average (89.01% was the mean majority-class share); ResNet-1D (A1,B2) confidence 97.05% overall, 97.33% on errors; A1 deep-vs-shallow gap +0.04 to +0.07; A2,B1 range 0.41–0.66.
- **Other:** Table 3 note on the cluster Δ definition; Table 6 shows three cells (A1,B2 reported in text); CWRU data obtained from a public mirror of the official archive and verified by SHA-256; internal project jargon ("Phase 3.5 Red-Team Audit") and promotional wording removed; AI-use disclosure extended to the assistant used for this audit (Anthropic Claude via Claude Code).
- **Turkish manuscript:** in addition to the above, three statements that contradicted its own tables (H2 rationale, ECE/Brier bounds for deep networks, generalization of shallow superiority to all Paderborn/HUST-source pairs and an unlabeled tuned comparison), the missing H4 verdict, the missing negative $\Delta_{\text{leakage}}^{(B_2)}$ finding, a misattributed citation (Holm–Bonferroni), the Figure 4 caption, nomenclature, data-availability URLs and the AI-use responsibility clause were corrected.

## 7. Other deliverables and project hygiene

- Presentation (`scripts/generate_presentation_html.py` → `deliverables/sunum_tr.html`) and handbook (`deliverables/el_kitabi_tr.tex`) corrected for the same issues (e.g. the handbook implied that the deep networks use envelope features).
- 13 one-off manuscript-editing scripts that would revert these corrections were moved to `scripts/_archive_oneoff_edits/` (with a README); `README.md` now documents the full pipeline.
- Figures are rendered at print size with the manuscript font (`scripts/render_print_figures.py`).
- References: two entries changed to `@inproceedings` (ICML 2017, ICLR 2019); the verification note in the `.bib` header now states exactly what was verified.

## 8. Changes after an independent referee-style review (2026-11-02)

An independent reviewer-style assessment of the corrected manuscript recommended major revision. The following changes address it.

- **Inference framework.** Every $A_2$ split holds out exactly one test bearing group per class, and only 29 of the 47 groups enter a test set across the five seeds (CWRU 11/15, Paderborn 8/17, HUST 10/15). A bearing-cluster bootstrap of in-dataset quantities therefore either resamples never-tested groups (biasing estimates towards zero; e.g. the cluster Δleak means 0.3053–0.5829 differed from the run means 0.3492–0.5425) or has no between-bearing variation within a split. In-dataset quantities (Δleak(B1), I, H2 contrasts) are now reported with split-level intervals (15 dataset × seed units, seeds resampled within datasets, $B$ = 10,000; point = run mean), cross-dataset quantities with target-bearing cluster intervals (all target bearings evaluated). Script: `scripts/split_level_inference.py`; output: `results/split_level_inference.json`. All "C = 47 cluster bootstrap" claims were removed from the manuscripts, presentation and handbook.
- **Key split-level results.** Δleak(B1): Env-RF +0.3492 [+0.2878, +0.4100]; Env-XGBoost +0.3674 [+0.3238, +0.4122]; 1D-CNN +0.5425 [+0.4688, +0.6232]; WDCNN +0.5382 [+0.4688, +0.6012]; ResNet-1D +0.4719 [+0.3874, +0.5478]. I: Env-RF +0.3021 [+0.2223, +0.3724]; Env-XGBoost +0.2957 [+0.2293, +0.3631]; 1D-CNN +0.5612 [+0.4781, +0.6468]; WDCNN +0.5477 [+0.4609, +0.6265]; ResNet-1D +0.5134 [+0.4133, +0.6036].
- **Δleak(B2) with paired target-cluster CIs** (the informative quantity under a near-chance floor): Env-RF +0.0471 [+0.0186, +0.0779]; Env-XGBoost +0.0717 [+0.0383, +0.1015]; 1D-CNN -0.0187 [-0.0532, +0.0094]; WDCNN -0.0095 [-0.0367, +0.0174]; ResNet-1D -0.0415 [-0.0636, -0.0200]. The interaction is now framed as largely reflecting near-chance cross-rig performance (κ ≈ 0.02–0.08 for deep networks), and the claim that κ/skill rescaling rules out a floor effect was removed; the early-stopping mechanism is presented as an untested hypothesis.
- **Preregistered fixed-Hz envelope control.** `scripts/fixed_hz_envelope_control.py` (output `results/fixed_hz_control/`): same demodulation, envelope spectrum on a fixed 10–450 Hz grid (145 bins) plus 4 scalar indicators (149 features), no shaft speed and no bearing geometry; Env-RF/Env-XGBoost with the core A2 protocol. A2,B2 Macro-$F_1$: Env-RF 0.3185, Env-XGBoost 0.3067. Order minus fixed-Hz: Env-RF +0.0950 [+0.0545, +0.1331], Env-XGBoost +0.0660 [+0.0335, +0.1015]. Best deep minus best fixed-Hz envelope: +0.0344 [-0.0148, +0.0801] (one-sided p = 0.09). The envelope models' cross-rig advantage is attributable to kinematic normalization with known shaft speed and bearing geometry; without it, deep and envelope models are indistinguishable.
- **Reframed claims.** H3 described as pair-dependent (3:3 pair split) with no evidence of deep superiority; the limited, saturated tuning is no longer said to "verify" H3, and an incorrect causal explanation for WDCNN was deleted; H4 is "partially supported" (ΔECE range corrected to +0.1148…+0.2004; Env-XGBoost is also overconfident; τ = −0.80 in the leaky cells is strict concordance by the preregistration's own definition); collapse mechanisms are labelled as hypotheses.
- **Additional disclosures.** CWRU healthy class is one physical bearing (not bearing-disjoint) and comes only from the 48 kHz bank, whereas faults mix 12 kHz and 48 kHz (class-correlated acquisition path); the envelope baselines use target-rig kinematic metadata; the preregistration is hash-identified and git-committed but not deposited in a third-party registry; HUST shaft frequency corrected to 22.6–24.9 Hz (read from the raw files); split proportions corrected to 50/25/25–71/14/14 of the groups.
- **Environment.** A `uv` re-sync (triggered after `pyproject.toml` was edited) left the manually installed CUDA PyTorch broken. It was reinstalled at the version used for all experiments (torch 2.11.0+cu128), and `pyproject.toml`/`uv.lock` now pin this build from the PyTorch cu128 index so that `uv sync` reproduces the GPU environment.

## 9. Final pre-submission editorial audit (2026-11-02)

No experiment was re-run and no number changed in this round; all changes are editorial or presentational.

- **Abstract truncation.** An unescaped `%` in the confidence-interval clause of both abstracts commented out the rest of the line in the compiled PDF; escaped (`\%`) and verified in the output.
- **Citations.** Narrative citations switched to `\citeA`; Turkish apacite connectors set to "ve" for narrative citations while keeping "&" in parenthetical ones; the Turkish reference list is typeset in English. Five methodological references added and verified (Holm 1979; Friedman 1937; Conover 1999; Kendall 1938; Kumar et al. 2019), listed in `references_verification.csv`; the `.bib` files of both manuscripts are identical.
- **Hypotheses.** H1–H4 are stated explicitly in the Methods; verdict wording aligned with the statistics (e.g. "H1 is supported", H4 "partially supported"); headings no longer use promotional wording.
- **Figures.** Internal jargon removed from figure labels ("Clean", "Group-Val", "PU"); bar charts carry hatching and dark edges so that they remain readable in grayscale print (`scripts/render_print_figures.py`, `_grayscale_safe`).
- **Typesetting.** Overfull boxes 0, undefined references 0; compound tokens (Env-RF, 1D-CNN, ResNet-1D, Macro-$F_1$, SHA-256, …) protected against line breaks; Turkish hyphenation exception for "Yüksekokulu"; proper names excluded from hyphenation.
- **Repository statement.** The code/data archive "will be deposited with a persistent identifier (DOI) upon acceptance; available to editors and reviewers on request". The DOI must be created by the authors before publication.
- **Author information.** Second author's affiliation, title (head of department, Weapons Industry Technician Program, Vocational School) and research areas updated in both manuscripts, the presentation and the handbook.

## 10. CWRU loader correction and full re-run (2026-11-02)

An independent, read-only pre-submission code audit (two auditors: data/model/training code and statistics/reported numbers) found the following. All findings were verified independently before acting on them.

- **CWRU loader (critical, previously undisclosed).** `load_cwru_recordings` used the first `*_DE_time` variable of each `.mat` file. Three files hold two recordings: `Normal/99_Normal_2.mat` (X098, X099), `48k/IR/014/175_1.mat` (X217, X175) and `48k/IR/021/217_3.mat` (X215, X217). Consequently `99_Normal_2` was a bit-identical copy of `98_Normal_1` (group `CWRU_N_L2` duplicated `CWRU_N_L1`, so in seeds 42/1042/2042 the CWRU healthy test windows were identical to training windows), group `CWRU_IR_014` contained a 0.021-in recording, and `217_3` duplicated `215_2`. The loader now selects the variable whose number matches the file number (and the matching RPM field). Labels, group IDs, window counts and all splits are unchanged; only the content of these three recordings changed. A new mandatory test (`test_no_duplicated_recording_content_in_cached_datasets`) fails on the old cache and passes on the corrected one.
- **H2 held-out-condition slice (moderate).** The three-class swap could move the CWRU early-stopping validation bearing (`CWRU_N_L3`, the only healthy group with the held-out load) into the test slice. The displaced test bearing now becomes the validation bearing; train/validation/test disjointness is asserted.
- **Re-run.** `scripts/rerun_after_cwru_fix.py` re-ran the 450 core evaluations, the equal-budget tuning (300 trials, 225 evaluations) and the unperturbed H2 audit (900 evaluations) on the GPU (07:11, about 1.5 h); the fixed-Hz control was re-run on the CPU; all analysis scripts were re-run. Training is deterministic: every run that involves neither CWRU as source nor CWRU as target reproduced its previous result exactly. Previous outputs, figures and manuscripts are archived in `archive_pre_cwru_fix/`.
- **Changes in the results.** H1 unchanged in substance (Delta_leak(B1) +0.3384 to +0.5654; I +0.2990 to +0.5525). Delta_leak(B2) is now small for every model and no two-stage interval excludes zero (the earlier negative ResNet-1D effect and the Env-XGBoost effect disappeared). H3 is stronger: best deep minus best envelope -0.0739, target-cluster CI [-0.1214, -0.0287], two-stage CI [-0.1517, -0.0036]; envelope models lead on five of six pairs untuned (four of six tuned); the earlier "CWRU-source prior-shift collapse" (88-97 % fault predictions) is replaced by a seed-unstable 61-71 % average. Fixed-Hz control: order minus fixed-Hz +0.0964 / +0.0757; best deep minus best fixed-Hz +0.0019 [-0.0466, +0.0532]. H2 still not supported (Conover p >= 0.50). H4 still partially supported (Delta ECE deep +0.0842 to +0.2024; tau -0.80, -0.60, -0.80, -0.40).
- **Two-stage inference.** Following the statistics audit, cross-dataset contrasts additionally report two-stage bootstrap intervals that resample the five seeds within each transfer pair in addition to target bearings (`scripts/two_stage_inference.py`, `results/two_stage_inference.json`); significance statements rely on these.
- **Other corrections from the audit.** The predictive entropy on errors (H_err) is normalized by ln 3 (not nats); the H4 ranking part is reported as not supported; Paderborn at 900 rpm has two always-zero envelope features (disclosed); the checkpoint replace step now retries on transient Windows file locks (no effect on results).
- **Manuscripts.** Tables 2-6 were regenerated from the result files with a positional check against the archived results; prose, abstract, conclusion, figures (including hard-coded panel titles), presentation and limitations (new deviation item) were updated. The AI-use statement was shortened.
