# Amendment 003 — Post-hoc fairness controls for H3 (exploratory, not preregistered)

**Logged:** 2026-11-10, before any of the runs below were executed.
**Status:** Post-hoc / exploratory. Does not modify `preregistration.md`; the preregistered H1–H4 analyses and their
reported results are unchanged.

## Motivation

A pre-submission internal review (three simulated reviewers) identified the main threat to the H3 conclusion:
the order-normalized envelope baselines use each recording's nominal shaft speed and the bearing geometry, whereas
the end-to-end deep networks receive neither. The preregistered fixed-Hz control (amendment_002.md) removes the
metadata from the envelope models; the two controls below give the speed information to the deep models and
separate representation from classifier family.

## Control 1 — Order-tracked deep networks

* Input: the same 12 kHz recordings, resampled from the time to the shaft-angle domain at a fixed 512 samples per
  shaft revolution (computed order tracking for constant-speed recordings, polyphase anti-aliased resampling with the
  nominal shaft speed used by the envelope features). Windows: 2048 samples (4 revolutions), stride 1024, at most 60
  per recording. Bearing geometry is not provided.
* Models: 1D-CNN, WDCNN, ResNet-1D with the default (untuned) configuration of the core runs.
* Protocol: A2 only (same bearing-group splits and seeds 42, 1042, 2042, 3042, 4042; train-only standardization;
  early stopping on the group-disjoint validation split); evaluation (A2,B1) and zero-shot (A2,B2).

## Control 2 — Neural classifier on the envelope features (Env-MLP)

* Input: the 168-dimensional order-normalized envelope features of Env-RF / Env-XGBoost.
* Model: MLP 168-256-128-3 with batch normalization, ReLU and dropout 0.2, same optimizer, schedule and early stopping
  as the deep networks. Same A2 protocol and seeds.

## Planned analysis (fixed before running)

* Mean cross-dataset Macro-F1 over the 6 transfer pairs x 5 seeds, with two-stage intervals (target-bearing clusters
  and seeds resampled, B = 10,000, same procedure as `scripts/two_stage_inference.py`).
* Contrasts: (a) best order-tracked deep minus best order-normalized envelope model; (b) order-tracked minus time-domain
  deep network, per model; (c) Env-MLP minus Env-RF and minus Env-XGBoost.
* Results are reported in the manuscript as exploratory, whatever their direction.

Code: `scripts/order_tracked_control.py`, `scripts/order_tracked_inference.py`; outputs in `results/order_tracked_control/`.

## Additions after the full internal review (logged 2026-11-10 before these runs produced results)

The three simulated reviews (signal processing, statistics/methodology, deep learning/domain generalization) were
completed after Controls 1-2 had finished. The following analyses were then specified and started before any of their
results were inspected. All are post-hoc and exploratory, except item 2, which carries out a preregistered sensitivity
analysis that had been omitted from the first draft.

1. **Exhaustive group rotation (A2)** — `scripts/revision_gpu.py rotation`. This is the closest feasible version of the
   preregistered 5-fold GroupKFold, which cannot give every class a test group because some classes have only 4 groups.
   For each class, the groups are shuffled once. Fold k tests group k mod n_c of every class and validates on group
   (k+1) mod n_c. Every bearing group is therefore tested at least once (K = 7/6/5 folds for CWRU/Paderborn/HUST).
   All five models use the default configuration. This enables bearing-level paired inference for H1.
2. **Preregistered native-band sensitivity analysis** (preregistration Sec. 4.3) — `scripts/revision_native_band.py`.
   - Envelope features are computed at the native sampling rate with the same 170.7 ms windows.
   - The band is selected per recording without labels: the maximum kurtosis among the 2-5.5, 5.5-10, 10-16 and
     16-24 kHz candidates below 0.95 Nyquist.
   - Models are Env-RF and Env-XGBoost on the core A2 seed splits.
3. **Trivial baseline**: Random Forest on window log-RMS (one feature), core A2 seed splits.
4. **Strengthened deep baseline** — `revision_gpu.py strong`. The changes relative to the core deep runs are:
   - denser windows (stride 512, at most 120 per recording);
   - scalar train-only standardization;
   - gain, circular-shift and speed-jitter augmentation;
   - a fixed 30-epoch schedule;
   - test-time AdaBN on the target corpus;
   - temperature scaling on the source validation split.

   An FFT-input 1D-CNN is trained in the same way.
5. **Leave-one-rig-out pooled-source training** — `revision_gpu.py loro`. Env-RF, Env-XGBoost and the strengthened deep
   models are trained on two rigs and evaluated on the third.
6. **Revised inference** — `scripts/revision_inference.py`. It covers:
   - seeds resampled by source in the two-stage bootstrap, because pairs sharing a source share the trained models;
   - the CWRU healthy class treated as one cluster;
   - B2 contrasts excluding CWRU as target, and with CWRU restricted to its 48 kHz bank as target;
   - equivalence tests (90% intervals within a margin of delta = 0.03, the preregistered H3 margin; 0.05 also reported);
   - balanced accuracy, and CIs for ECE/Brier.

   The CWRU-target exclusion was first computed for Controls 1-2 after their results were known, in response to the
   reviews.

**Provenance notes for the manuscript:**
- The "independent pre-submission code audit" of amendment_002.md was an AI-assisted audit (Anthropic Claude via Claude
  Code) run by the authors; it was not an audit by an independent person.
- The H2 gain perturbation (x2.5, +1.2) was introduced by the AI assistant (Google DeepMind Antigravity) when it
  generated `scripts/run_phase3_experiments.py` on 2026-11-01 04:40 (+03:00; Antigravity transcript, session
  fcac9545, step 385, `write_file`). None of the authors' preceding instructions asked for a gain or drift
  perturbation, and it is in no protocol document. It was found in the later AI-assisted audit (amendment_002.md).

## Outcomes (recorded 2026-11-10 after all runs; full numbers in `results/revision/inference.json`)

- **H1, bearing level (rotation, 44 units).** The A1 minus A2 accuracy difference is +0.27 to +0.53, with Holm-adjusted
  Wilcoxon p < 1e-5 for every model. Rotation in-dataset Macro-F1 agrees with the single-split results.
- **Delta_leak(B2), seed-by-source two-stage.** Values range from -0.010 to +0.039. All 95% intervals include zero.
  Equivalence within +/-0.03 is not established; within +/-0.05 it holds for ResNet-1D only.
- **H3 (best deep minus best envelope).** The contrast is -0.074 [-0.163, -0.003] over all pairs and
  -0.008 [-0.100, +0.081] with CWRU excluded as target. With the CWRU target restricted to its 48 kHz bank it is
  -0.092 [-0.177, -0.019].
- **Envelope variants (fixed-Hz, Env-MLP, native band).**
  - Without metadata (fixed-Hz), the contrast is +0.002 [-0.069, +0.070].
  - Env-MLP minus the best tree is +0.009 [-0.054, +0.058].
  - The native-band envelope features reach 0.24 and 0.26, lower than the 12 kHz features.
- **Deep-network controls.**
  - Best order-tracked network minus best envelope model: -0.094 [-0.166, -0.022].
  - Best time-domain network minus the log-RMS baseline: -0.023 [-0.101, +0.039].
  - Best strengthened deep network with AdaBN minus best envelope model: -0.066 [-0.135, -0.002].
- **Pooled-source training (leave one rig out).** Envelope models reach 0.55-0.57 and strengthened deep networks
  0.31-0.33.
- **Temperature scaling (strengthened deep networks, cross-rig).** ECE falls from 0.46-0.57 to 0.19-0.32.
- **Manuscript changes.** The manuscripts were rewritten accordingly (title, abstract, H3/H4 interpretation, deviation
  table). Details moved to the Supplementary Material.
