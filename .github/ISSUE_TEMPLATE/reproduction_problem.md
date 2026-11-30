---
name: Reproduction problem
about: A script fails, or a number differs from the article or the logged results
title: "[Reproduction] "
labels: reproduction
---

**Which step?**
<!-- e.g. scripts/run_phase3_experiments.py, or tests/ -->

**What happened?**
<!-- Paste the error message, or the expected vs. obtained value and the file it comes from (e.g. results/raw_runs.csv). -->

**Environment**
- OS:
- Python / `uv` version:
- GPU and CUDA version (if any):
- Did `uv run pytest tests -q` pass? yes / no
- Did all files match `data_manifest.csv`? yes / no
