"""
Phase 3.6 (post-hoc correction, amendment_002.md): H2 normalization audit WITHOUT the undocumented
synthetic gain perturbation.

Background: run_phase3_experiments.py (line 316) and run_phase3_5_redteam_audit.py (line 674) applied
`X[held-out condition] = X * 2.5 + 1.2` to the held-out operating condition before scaling. That
perturbation is not in preregistration.md, amendment_001.md or decisions.md. This script re-runs the
preregistered H2 contrast (P_global vs P_train_only) plus the exploratory P_instance baseline on the
UNPERTURBED data. Original results are kept untouched.

Inference: per-bearing confusion matrices are accumulated over the 5 seeds (seeds = within-cluster
repeats), then test bearings are resampled (stratified by class, B=10,000) with paired indices across
normalization modes. Per-dataset Macro-F1 is computed from the pooled bootstrap confusion matrix and
averaged over the 3 datasets.
Resumable: completed (dataset, mode, model, seed) rows are skipped.
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))
from bearing_leakage_audit.data_pipeline import create_protocol_splits, LeakageSafeScaler
from bearing_leakage_audit.models import train_and_predict_shallow, train_and_predict_deep
from bearing_leakage_audit.stats_eval import compute_point_metrics

PROC_DIR = BASE_DIR / "data" / "processed"
OUT_DIR = BASE_DIR / "results" / "h2_unperturbed"
CKPT_DIR = OUT_DIR / "checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RUNS_CSV = OUT_DIR / "h2_unperturbed_runs.csv"
CM_NPZ_DIR = OUT_DIR / "cms"
CM_NPZ_DIR.mkdir(exist_ok=True)
DECISIONS = BASE_DIR / "decisions.md"

DATASETS = ["CWRU", "Paderborn", "HUST"]
MODES = ["train_only", "global_leaky", "instance"]
MODELS = ["Env-RF", "Env-XGBoost", "1D-CNN", "WDCNN", "ResNet-1D"]
SEEDS = [42, 1042, 2042, 3042, 4042]
SHALLOW = {"Env-RF", "Env-XGBoost"}
N_BOOT = 10000


def load_bundles():
    return {d: dict(np.load(PROC_DIR / f"{d.lower()}_bundle.npz", allow_pickle=False)) for d in DATASETS}


def three_class_condition_split(labels, bids, cids, tr_idx, va_idx, te_idx, heldout):
    """Same fix as amendment_001: swap held-out bearing so the held-out condition test slice has all 3 classes.

    The swapped-in bearing may be the early-stopping validation bearing (CWRU: only CWRU_N_L3 has the held-out load);
    in that case the displaced test bearing becomes the validation bearing, so validation and test stay disjoint.
    """
    n = len(labels)
    te_mask = np.isin(np.arange(n), te_idx) & (cids == heldout)
    if len(np.unique(labels[te_mask])) < 3:
        for c in [0, 1, 2]:
            if np.sum((labels == c) & te_mask) == 0:
                cand_b = np.unique(bids[(labels == c) & (cids == heldout)])[0]
                old_b = np.unique(bids[te_idx][labels[te_idx] == c])[0]
                if cand_b in set(bids[va_idx]):
                    va_idx = va_idx[bids[va_idx] != cand_b]
                    va_idx = np.concatenate([va_idx, np.where(bids == old_b)[0]])
                else:
                    tr_idx = tr_idx[bids[tr_idx] != cand_b]
                    tr_idx = np.concatenate([tr_idx, np.where(bids == old_b)[0]])
                te_idx = te_idx[bids[te_idx] != old_b]
                te_idx = np.concatenate([te_idx, np.where(bids == cand_b)[0]])
        te_mask = np.isin(np.arange(n), te_idx) & (cids == heldout)
    assert not set(bids[tr_idx]) & set(bids[te_idx]) and not set(bids[va_idx]) & set(bids[te_idx])
    assert not set(bids[tr_idx]) & set(bids[va_idx])
    return tr_idx, va_idx, te_idx, np.where(te_mask)[0]


def per_bearing_cm(y_true, y_pred, b_ids, u_bids):
    cm = np.zeros((len(u_bids), 3, 3))
    for i, b in enumerate(u_bids):
        m = b_ids == b
        for t in range(3):
            for p in range(3):
                cm[i, t, p] = np.sum((y_true[m] == t) & (y_pred[m] == p))
    return cm


def done_keys():
    if not RUNS_CSV.exists():
        return set()
    df = pd.read_csv(RUNS_CSV)
    return set(zip(df.source_dataset, df.norm_mode, df.model, df.seed.astype(int)))


def run_all(bundles):
    done = done_keys()
    total = len(DATASETS) * len(MODES) * len(MODELS) * len(SEEDS)
    k = 0
    t0 = time.time()
    for ds in DATASETS:
        b = bundles[ds]
        labels, bids, rids, cids = b["labels"], b["bearing_ids"], b["recording_ids"], b["condition_ids"]
        u_bids = np.unique(bids)
        heldout = sorted(np.unique(cids))[-1]
        for mode in MODES:
            for seed in SEEDS:
                tr_idx, va_idx, te_idx = create_protocol_splits(labels, bids, rids, protocol="A2", seed=seed)
                tr_c, va_c, te_c_full, te_cond_idx = three_class_condition_split(labels, bids, cids, tr_idx.copy(), va_idx.copy(), te_idx.copy(), heldout)
                for model in MODELS:
                    k += 1
                    if (ds, mode, model, seed) in done:
                        continue
                    feat = "env_features" if model in SHALLOW else "windows"
                    X = b[feat]  # UNPERTURBED
                    rows = []
                    # --- Cross-bearing split ---
                    sc = LeakageSafeScaler(mode=mode).fit(X[tr_idx], train_ids=tr_idx, X_all_for_leaky=X)
                    ev = {"A2_CrossBearing": sc.transform(X[te_idx])}
                    for tgt in DATASETS:
                        if tgt == ds:
                            continue
                        tX = bundles[tgt][feat]
                        if mode == "global_leaky":
                            ev[f"CrossRig_{tgt}"] = LeakageSafeScaler(mode="global_leaky").fit(tX, X_all_for_leaky=tX).transform(tX)
                        else:
                            ev[f"CrossRig_{tgt}"] = sc.transform(tX)
                    if model in SHALLOW:
                        probs, _ = train_and_predict_shallow(model, sc.transform(X[tr_idx]), labels[tr_idx], ev, seed=seed)
                    else:
                        probs, _, _ = train_and_predict_deep(
                            model, sc.transform(X[tr_idx]), labels[tr_idx], sc.transform(X[va_idx]), labels[va_idx], ev,
                            seed=seed, max_epochs=50, patience=10, initial_batch_size=128,
                            ckpt_path=CKPT_DIR / f"cb_{ds}_{mode}_{model}_s{seed}.pt", decisions_log_path=DECISIONS)
                    # --- Cross-condition (3-class verified) split ---
                    sc2 = LeakageSafeScaler(mode=mode).fit(X[tr_c], train_ids=tr_c, X_all_for_leaky=X)
                    ev2 = {"A2_CrossCondition_3Class": sc2.transform(X[te_cond_idx])}
                    if model in SHALLOW:
                        probs2, _ = train_and_predict_shallow(model, sc2.transform(X[tr_c]), labels[tr_c], ev2, seed=seed)
                    else:
                        probs2, _, _ = train_and_predict_deep(
                            model, sc2.transform(X[tr_c]), labels[tr_c], sc2.transform(X[va_c]), labels[va_c], ev2,
                            seed=seed, max_epochs=50, patience=10, initial_batch_size=128,
                            ckpt_path=CKPT_DIR / f"cc_{ds}_{mode}_{model}_s{seed}.pt", decisions_log_path=DECISIONS)
                    probs.update(probs2)

                    cm_store = {}
                    for key, idx_or_tgt in [("A2_CrossBearing", te_idx), ("A2_CrossCondition_3Class", te_cond_idx)] + \
                            [(f"CrossRig_{t}", t) for t in DATASETS if t != ds]:
                        if key.startswith("CrossRig"):
                            y_t = bundles[idx_or_tgt]["labels"]
                            tgt_name = idx_or_tgt
                        else:
                            y_t = labels[idx_or_tgt]
                            tgt_name = ds
                            cm_store[key] = per_bearing_cm(y_t, np.argmax(probs[key], 1), bids[idx_or_tgt], u_bids)
                        pm = compute_point_metrics(y_t, probs[key])
                        rows.append({"source_dataset": ds, "target_dataset": tgt_name, "split_type": key,
                                     "norm_mode": mode, "model": model, "seed": seed,
                                     "macro_f1": round(pm["macro_f1"], 6), "balanced_acc": round(pm["balanced_acc"], 6),
                                     "ece": round(pm["ece"], 6), "brier": round(pm["brier"], 6), "nll": round(pm["nll"], 6)})
                    np.savez_compressed(CM_NPZ_DIR / f"{ds}_{mode}_{model}_s{seed}.npz", u_bids=u_bids, **cm_store)
                    pd.DataFrame(rows).to_csv(RUNS_CSV, mode="a", header=not RUNS_CSV.exists(), index=False)
                    print(f"[{k:03d}/{total}] {ds} {mode:12s} {model:11s} s={seed} CB={rows[0]['macro_f1']:.4f} "
                          f"elapsed={time.time()-t0:.0f}s", flush=True)


def macro_f1_from_cm(cm):  # cm (..., 3, 3)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    denom = cm.sum(-1) + cm.sum(-2)
    return np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0), axis=-1)


def summarize(bundles):
    rng = np.random.RandomState(42)
    df = pd.read_csv(RUNS_CSV)
    out = {"note": "Unperturbed H2 re-run (amendment_002). CIs: paired stratified bearing-cluster bootstrap, B=10000, seeds pooled within bearing.",
           "point_means_seed_runs": {}, "cluster_contrasts": {}, "cross_rig_point_means": {}}
    for split in ["A2_CrossBearing", "A2_CrossCondition_3Class"]:
        out["point_means_seed_runs"][split] = (
            df[df.split_type == split].groupby(["model", "norm_mode"]).macro_f1.mean().round(4).unstack().to_dict(orient="index"))
        out["cluster_contrasts"][split] = {}
        # Pre-generate per-dataset stratified bootstrap indices (shared across models/modes => paired)
        boot_idx = {}
        for ds in DATASETS:
            b = bundles[ds]
            u = np.unique(b["bearing_ids"])
            cls = np.array([b["labels"][b["bearing_ids"] == x][0] for x in u])
            mat = np.zeros((N_BOOT, len(u)), dtype=int)
            p = 0
            for c in [0, 1, 2]:
                ids = np.where(cls == c)[0]
                mat[:, p:p + len(ids)] = ids[rng.randint(0, len(ids), size=(N_BOOT, len(ids)))]
                p += len(ids)
            boot_idx[ds] = mat
        for model in MODELS:
            # Bootstrap statistic = the reported statistic: per-seed Macro-F1 on the resampled test bearings,
            # averaged over seeds, then over datasets (same fix as the H3 erratum; identity resample = point estimate).
            f1, point = {}, {}
            for mode in MODES:
                per_ds, per_ds_pt = [], []
                for ds in DATASETS:
                    cms = np.stack([np.load(CM_NPZ_DIR / f"{ds}_{mode}_{model}_s{s}.npz")[split] for s in SEEDS])  # (S,C,3,3)
                    sampled = cms[:, boot_idx[ds]].sum(axis=2)  # (S,B,3,3)
                    per_ds.append(macro_f1_from_cm(sampled).mean(axis=0))
                    per_ds_pt.append(float(macro_f1_from_cm(cms.sum(axis=1)).mean()))
                f1[mode] = np.mean(per_ds, axis=0)
                point[mode] = float(np.mean(per_ds_pt))
            res = {}
            for name, a, bm in [("Delta_norm_global_minus_train", "global_leaky", "train_only"),
                                ("Delta_inst_instance_minus_train_EXPLORATORY", "instance", "train_only")]:
                d = f1[a] - f1[bm]
                res[name] = {"point": round(point[a] - point[bm], 4),
                             "boot_mean": round(float(d.mean()), 4),
                             "ci_low": round(float(np.percentile(d, 2.5)), 4),
                             "ci_high": round(float(np.percentile(d, 97.5)), 4)}
            out["cluster_contrasts"][split][model] = res
    cr = df[df.split_type.str.startswith("CrossRig")]
    out["cross_rig_point_means"] = cr.groupby(["model", "norm_mode"]).macro_f1.mean().round(4).unstack().to_dict(orient="index")
    (OUT_DIR / "h2_unperturbed_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    bundles = load_bundles()
    run_all(bundles)
    summarize(bundles)

