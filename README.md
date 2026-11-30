<div align="center">

# Partitioning Leakage vs. Cross-Rig Domain Shift in Bearing Fault Diagnosis

**A preregistered 2 × 2 factorial audit on CWRU, Paderborn, and HUST**

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Preregistered](https://img.shields.io/badge/study-preregistered-blueviolet)](protocol/preregistration.md)
[![Tests](https://img.shields.io/badge/leakage%20tests-pytest-brightgreen)](tests/test_phase2_mandatory.py)

Ozal OMARLI [![ORCID](https://img.shields.io/badge/ORCID-0009--0009--4351--6481-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0009-4351-6481) · Ali ARI [![ORCID](https://img.shields.io/badge/ORCID-0000--0003--2702--2982-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0003-2702-2982)  
OSTİM Technical University, Ankara, Türkiye

</div>

---

Vibration-based bearing fault diagnosis papers routinely report near-perfect accuracy on laboratory benchmarks, yet the same models fail on new bearings and new test rigs. This repository contains the complete code, protocol documents, and result logs of a **preregistered audit** that separates two effects usually conflated:

* **Partitioning leakage**: windows of the same bearing end up in both the training and the test set.
* **Cross-rig domain shift**: a model trained on one rig is deployed on a different rig.

The two factors are crossed in a 2 × 2 design and evaluated on **3 public datasets, 47 bearing groups, 23,172 windows, 5 models, and 5 seeds** (450 core runs plus post-hoc controls).

> The accompanying article is under review at the *International Journal of Prognostics and Health Management* (IJPHM).

## Key findings

| | Finding | Evidence |
|---|---|---|
| 1 | **Window-level splitting inflates in-dataset Macro-F1 by 0.34–0.57.** The inflation is confirmed at the level of 44 individual bearings (per-bearing accuracy +0.27 to +0.53, Holm-adjusted Wilcoxon *p* < 10⁻⁵). | [Table](#the-2--2-factorial-result), Fig. 1 |
| 2 | **The leakage advantage does not carry over to an unseen rig.** Cross-rig Δ<sub>leakage</sub> lies between −0.01 and +0.04 for every model, and all 95% intervals include zero. | Fig. 1 |
| 3 | **Source-only cross-rig transfer stays close to chance for every model** (balanced accuracy 0.36–0.52). | Fig. 2 |
| 4 | **Representation and metadata, not the classifier family, drive the remaining differences.** Envelope features normalized by shaft speed and bearing geometry transfer best, with trees *and* with a neural network (Env-MLP 0.439). Without the kinematic metadata, deep and envelope models do not differ (+0.002, 95% CI [−0.069, +0.070]). | [Controls](#what-drives-cross-rig-differences) |
| 5 | **Raw-waveform networks do not beat a one-feature baseline.** A Random Forest on the window log-RMS reaches 0.380. Order tracking, augmentation, test-time AdaBN, and pooled-source training do not change this. | [Controls](#what-drives-cross-rig-differences) |
| 6 | **Leaky splits hide overconfidence.** ResNet-1D looks perfectly calibrated under leakage (ECE 0.002) but keeps 91.5% mean confidence at 34.8% accuracy across rigs (ECE 0.57). Temperature scaling reduces deep-network ECE to 0.19–0.32. | Fig. 3 |

## Study design

```mermaid
flowchart LR
    subgraph A["Factor A: partitioning"]
        A1["A1: random window split<br/>(leaky)"]
        A2["A2: bearing-disjoint split<br/>(leakage-free)"]
    end
    subgraph B["Factor B: evaluation"]
        B1["B1: held-out test set<br/>of the same rig"]
        B2["B2: complete corpus of<br/>an unseen rig (6 directed pairs)"]
    end
    A1 --> B1
    A1 --> B2
    A2 --> B1
    A2 --> B2
```

| Dataset | Native rate | Recordings | Windows | Bearing groups | Fault origin |
|---|---|---:|---:|---:|---|
| [CWRU](https://engineering.case.edu/bearingdatacenter) | 12 / 48 kHz | 88 | 5,102 | 15 | EDM seeded defects |
| [Paderborn (PU)](https://doi.org/10.5281/zenodo.15845309) | 64 kHz | 340 | 15,370 | 17 | Real damage from accelerated life tests |
| [HUST](https://doi.org/10.17632/cbv7jyx4p9.3) | 51.2 kHz | 45 | 2,700 | 15 | Wire-cut micro-cracks |

All signals are resampled to a common 12 kHz rate and cut into 2048-sample windows with three health states (normal, inner race, outer race).

**Models:**
* Envelope-spectrum classifiers: **Env-RF** (Random Forest) and **Env-XGBoost**, on 168 order-normalized features.
* End-to-end deep networks: **1D-CNN**, **WDCNN**, and **ResNet-1D**, on raw windows.

**Preregistered hypotheses:**
* **H1:** leakage inflation.
* **H2:** pre-split normalization leakage.
* **H3:** deep vs. envelope under leakage-free transfer.
* **H4:** calibration.

## The 2 × 2 factorial result

Mean Macro-F1 over 5 seeds (15 dataset–seed runs for B1, 30 pair–seed runs for B2).

| Model | A1, B1 (leaky, same rig) | A2, B1 (clean, same rig) | A1, B2 (leaky, new rig) | A2, B2 (clean, new rig) | Δ<sub>leakage</sub> in-dataset [95% CI] |
|---|---:|---:|---:|---:|---|
| Env-RF | 0.932 | **0.594** | **0.467** | 0.428 | +0.338 [+0.264, +0.409] |
| Env-XGBoost | 0.949 | 0.583 | 0.439 | **0.430** | +0.366 [+0.312, +0.425] |
| 1D-CNN | **0.999** | 0.434 | 0.268 | 0.255 | +0.565 [+0.486, +0.647] |
| WDCNN | 0.993 | 0.459 | 0.346 | 0.357 | +0.534 [+0.471, +0.596] |
| ResNet-1D | **0.999** | 0.477 | 0.282 | 0.286 | +0.523 [+0.442, +0.603] |

The model ranking **reverses**: deep networks lead under leaky splitting and trail once bearings are held out.

<p align="center">
  <img src="docs/figures/fig1_2x2_factorial_interaction.png" width="900" alt="2x2 factorial trajectories and interaction term per model">
  <br><em>Figure 1. (a) Macro-F1 in the four cells: solid lines are leaky splits, dashed lines are bearing-disjoint splits. (b) Interaction term on three scales.</em>
</p>

## What drives cross-rig differences

Mean source-only cross-rig Macro-F1 (A2, B2, all six pairs), with two-stage 95% CIs that resample target bearings and seeds.

| Representation | Model | Macro-F1 |
|---|---|---:|
| Kinematic envelope features (speed + geometry) | Env-MLP / Env-XGBoost / Env-RF | **0.439** / 0.430 / 0.428 |
| Same envelope features, fixed-Hz grid (no metadata) | Env-XGBoost / Env-RF | 0.355 / 0.332 |
| Single feature: window log-RMS | Random Forest | 0.380 |
| Raw waveform | WDCNN / ResNet-1D / 1D-CNN | 0.357 / 0.286 / 0.255 |
| Raw waveform, order-tracked (speed information) | best: WDCNN | 0.337 |
| Raw waveform, augmentation + test-time AdaBN | best: ResNet-1D | 0.364 |

<p align="center">
  <img src="docs/figures/fig3_h3_cross_dataset_heatmap_and_tuning.png" width="900" alt="Cross-rig Macro-F1 heatmap per transfer pair and the effect of equal-budget tuning">
  <br><em>Figure 2. (a) Cross-rig Macro-F1 for each directed transfer pair. (b) Untuned vs. equal-budget tuned configurations.</em>
</p>

The envelope lead is concentrated in the two pairs with CWRU as target. Without CWRU as target, the best deep and the best envelope model are indistinguishable (−0.008, 95% CI [−0.100, +0.081]).

## Calibration under shift

<p align="center">
  <img src="docs/figures/fig6_h4_calibration_overconfidence.png" width="900" alt="Expected calibration error and overconfidence gap across the 2x2 cells">
  <br><em>Figure 3. ECE across the 2 × 2 cells, and accuracy vs. overconfidence in the leakage-free cross-rig cell.</em>
</p>

<details>
<summary><b>More figures</b> (per-dataset leakage, normalization audit, confusion matrices)</summary>
<br>
<img src="docs/figures/fig2_h1_dataset_breakdown.png" width="900" alt="Leakage inflation per dataset">
<img src="docs/figures/fig5_h2_normalization_audit.png" width="900" alt="H2 normalization audit">
<img src="docs/figures/fig4_confusion_matrices_collapse.png" width="900" alt="Cross-rig confusion matrices">
</details>

## Recommendations for PHM benchmarking

1. **Split by physical bearing** for training, validation (including early stopping), and testing.
2. **Evaluate on an unseen rig**, and report chance-level and trivial baselines such as log-RMS.
3. **Match metadata across compared models.** Report envelope baselines with and without kinematic normalization.
4. **Report uncertainty at the level of bearings and seeds**, not windows, and report calibration (ECE, Brier) alongside Macro-F1.

## Repository layout

```
├── src/bearing_leakage_audit/   data pipeline, models, statistics (importable package)
│   ├── data_pipeline.py         loading, resampling, windowing, envelope features, leakage-safe splits
│   ├── models.py                Env-RF, Env-XGBoost, 1D-CNN, WDCNN, ResNet-1D training and prediction
│   └── stats_eval.py            metrics, calibration, cluster bootstrap, TOST, Holm correction
├── scripts/                     end-to-end pipeline (see "Reproducing the results")
├── tests/                       mandatory leakage and disjointness unit tests
├── protocol/                    preregistration (+ SHA-256), three amendments, decision log
├── results/                     all run logs, summaries, and inference outputs (CSV / JSON / TXT)
├── figures/                     vector figures (PDF) as used in the article
├── docs/figures/                PNG previews used in this README
├── data_manifest.csv            URL, size, and SHA-256 of all 178 raw data files
├── pyproject.toml, uv.lock      exact, locked Python environment
└── CITATION.cff, LICENSE
```

## Reproducing the results

**Requirements:**
* Python 3.12 and [`uv`](https://docs.astral.sh/uv/).
* A CUDA GPU for the deep models. The lock file pins `torch 2.11.0+cu128`.
* [WinRAR's `UnRAR.exe`](https://www.win-rar.com/) to extract the Paderborn archives.

The pipeline was run on Windows. Paths are relative to the repository root.

```bash
git clone https://github.com/OzalOmarl1/bearing-leakage-audit.git
cd bearing-leakage-audit
uv sync                                                       # locked environment

# 1. Data (about 15 GB raw); files are verified against data_manifest.csv
uv run python scripts/download_datasets.py
uv run python scripts/prepare_cached_datasets.py              # resampling, windowing, envelope features
uv run pytest tests -q                                         # leakage / disjointness tests (7 tests)

# 2. Preregistered analyses
uv run python scripts/run_phase3_experiments.py               # 450 core 2x2 runs -> results/raw_runs.csv
uv run python scripts/run_phase3_5_redteam_audit.py           # audit, cluster CIs, equal-budget tuning
uv run python scripts/run_h2_unperturbed.py                   # H2 normalization audit
uv run python scripts/preregistered_supplementary_analyses.py # effect sizes, Kendall tau, Friedman/Conover
uv run python scripts/fixed_hz_envelope_control.py            # preregistered fixed-Hz envelope control
uv run python scripts/split_level_inference.py                # split-level intervals (in-dataset)
uv run python scripts/two_stage_inference.py                  # two-stage intervals (cross-rig)
uv run python scripts/recompute_h3_pair_cis.py                # per-pair H3 intervals

# 3. Post-hoc controls (protocol/amendment_003.md)
uv run python scripts/order_tracked_control.py                # order-tracked deep networks
uv run python scripts/order_tracked_inference.py
uv run python scripts/revision_gpu.py rotation strong loro    # exhaustive rotation, strengthened deep baseline, leave-one-rig-out
uv run python scripts/revision_native_band.py                 # native-band sensitivity, log-RMS baseline
uv run python scripts/revision_inference.py                   # two-stage inference for all controls

# 4. Figures
uv run python scripts/render_print_figures.py                 # -> figures/en/*.pdf at print size
```

`scripts/rerun_after_cwru_fix.py` re-runs every GPU-dependent result after the CWRU loader correction (amendment 2, §10) in a single call.

All runs use the seeds 42, 1042, 2042, 3042, and 4042.

## Transparency and protocol

* **Preregistration.** [`protocol/preregistration.md`](protocol/preregistration.md) is frozen. Verify it with:
  ```bash
  cd protocol && sha256sum -c preregistration.md.sha256
  # expected: 145FD95F50C6566297D97DB72F7A8B50EC1C53DFDDC8ECF6EE3D5BCA24FFAF55
  ```
* **Amendments.** Every post-hoc analysis and every deviation is logged before it was run:
  * [amendment 1](protocol/amendment_001.md): cluster-level inference and equal-budget tuning;
  * [amendment 2](protocol/amendment_002.md): unperturbed H2 re-run, missing preregistered analyses, CWRU loader fix;
  * [amendment 3](protocol/amendment_003.md): revision controls.
* **Decision log.** Operational decisions are in [`protocol/decisions.md`](protocol/decisions.md), with timestamps and the rejected alternatives.
* **Superseded files.** `results/h2_normalization_runs.csv` and `results/red_team_audit/h2_verified_3class_runs.csv` come from a code version with an undocumented gain perturbation. They are kept for transparency and superseded by `results/h2_unperturbed/` (amendment 2).

## Data

The raw data are **not** redistributed here. Download them from the original sources, which `scripts/download_datasets.py` does automatically, and check them against `data_manifest.csv`.

| Dataset | Source | License |
|---|---|---|
| CWRU | Case Western Reserve University Bearing Data Center | open academic use |
| Paderborn (KAt-DataCenter) | [doi:10.5281/zenodo.15845309](https://doi.org/10.5281/zenodo.15845309) | CC BY 4.0 |
| HUST | [doi:10.17632/cbv7jyx4p9.3](https://doi.org/10.17632/cbv7jyx4p9.3) | CC BY 4.0 |

Prediction arrays, confusion matrices, and the cached window/feature bundles (`data/processed/`, about 390 MB in total) will be archived on Zenodo together with this repository.

## Citation

If you use this code or protocol, please cite the article (citation details will be updated on publication) or the software entry in [`CITATION.cff`](CITATION.cff):

```bibtex
@misc{omarli2026leakage,
  author = {OMARLI, Ozal and ARI, Ali},
  title  = {Partitioning Leakage versus Cross-Rig Domain Shift in Vibration-Based Bearing Fault Diagnosis:
            A Preregistered Factorial Audit},
  year   = {2026},
  howpublished = {\url{https://github.com/OzalOmarl1/bearing-leakage-audit}},
  note   = {Code and protocol repository; article under review at the International Journal of
            Prognostics and Health Management}
}
```

## License

The code is released under the [MIT License](LICENSE). The datasets remain under their original licenses.

## Contact

Questions and reproduction issues are welcome through [GitHub Issues](../../issues). For other matters, contact Ozal OMARLI (ozalomerli011@gmail.com).
