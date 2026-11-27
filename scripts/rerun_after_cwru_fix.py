"""
Re-run of every GPU-dependent result after the CWRU loader correction (amendment_002.md, section 10).

Three CWRU .mat files contain two recordings each; the loader used the first variable, so 99_Normal_2 duplicated
98_Normal_1 and two inner-race files carried the wrong recording. The loader now selects the variable whose number
matches the file. Labels, groups, windows counts and splits are unchanged; only the content of three recordings changed.

Steps (all previous outputs are archived in archive_pre_cwru_fix/):
  1. 450 core 2x2 runs (run_phase3_experiments.run_core_2x2_experiments) + statistical_summary.json
     (the historical, perturbed H2 part of that script is NOT re-run; it is superseded by run_h2_unperturbed.py)
  2. Red-team audit parts used by the manuscripts: label/split audit, chance/kappa/collapse, cluster inference,
     equal-budget tuning (the perturbed H2 part 2(d) is not re-run)
  3. Unperturbed H2 audit (run_h2_unperturbed.py, with the corrected validation/test swap)
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
sys.path.insert(0, str(BASE / "src"))

import run_phase3_experiments as p3  # noqa: E402
import run_phase3_5_redteam_audit as rt  # noqa: E402
import run_h2_unperturbed as h2  # noqa: E402

LOG = BASE / "results" / "rerun_after_cwru_fix_log.txt"


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def clean(paths):
    for p in paths:
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()


def main():
    t0 = time.perf_counter()
    R = BASE / "results"
    if not (R / "core_done.flag").exists():
        if not (R / "core_started.flag").exists():
            clean([R / "raw_runs.csv", R / "predictions", R / "checkpoints"])
            (R / "core_started.flag").write_text("ok", encoding="utf-8")
        log("step 1: core 2x2 runs")
        bundles = p3.load_all_dataset_bundles()
        p3.CKPT_DIR.mkdir(parents=True, exist_ok=True)
        p3.run_core_2x2_experiments(bundles)
        p3.build_statistical_summary()
        (R / "core_done.flag").write_text("ok", encoding="utf-8")
        log(f"step 1 done ({time.perf_counter() - t0:.0f}s)")

    A = R / "red_team_audit"
    if not (R / "redteam_done.flag").exists():
        log("step 2: red-team audit parts + equal-budget tuning")
        bundles = rt.load_bundles()
        old = json.loads((A / "phase3_5_redteam_report.json").read_text(encoding="utf-8"))
        clean([A / "hparam_search_300_trials.csv", A / "tuned_models_multiseed_eval.csv"])
        res_1b_1e = rt.audit_1b_1e_labels_and_splits(bundles)
        res_1c_1d = rt.audit_1c_1d_chance_kappa_and_confusion(bundles)
        res_2 = rt.audit_2_true_cluster_level_inference(bundles)
        res_3 = rt.run_equal_budget_hyperparameter_search(bundles)
        report = {
            "audit_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": "Re-run after the CWRU loader correction (amendment_002 section 10). 1(a) compared against "
                    "pre-correction chat tables and is omitted; 2(d) used the superseded perturbed H2 design and is "
                    "kept only as a historical record (see results/h2_unperturbed/).",
            "1b_1e_labels_and_validation_disjointness": {k: v for k, v in res_1b_1e.items() if k != "split_audit_table"},
            "1c_1d_chance_kappa_and_collapse": res_1c_1d,
            "2_true_cluster_level_inference": res_2,
            "2d_corrected_h2_normalization_HISTORICAL_PRE_CORRECTION": old.get("2d_corrected_h2_normalization"),
            "3_equal_budget_hyperparameter_sensitivity": res_3,
        }
        (A / "phase3_5_redteam_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (R / "redteam_done.flag").write_text("ok", encoding="utf-8")
        log(f"step 2 done ({time.perf_counter() - t0:.0f}s)")

    H = R / "h2_unperturbed"
    if not (R / "h2_done.flag").exists():
        log("step 3: unperturbed H2 audit")
        if not (R / "h2_started.flag").exists():
            clean([H / "h2_unperturbed_runs.csv", H / "checkpoints", H / "cms"])
            (R / "h2_started.flag").write_text("ok", encoding="utf-8")
        for d in (H, h2.CKPT_DIR, h2.CM_NPZ_DIR):
            d.mkdir(parents=True, exist_ok=True)
        bundles = h2.load_bundles()
        h2.run_all(bundles)
        h2.summarize(bundles)
        (R / "h2_done.flag").write_text("ok", encoding="utf-8")
        log(f"step 3 done ({time.perf_counter() - t0:.0f}s)")
    log("ALL GPU STEPS DONE")


if __name__ == "__main__":
    main()
