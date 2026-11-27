"""
Revised inference for the revision (amendment_003.md, item 6). Post-hoc; does not replace the preregistered analyses.

Cross-dataset (B2) quantities: two-stage bootstrap (B = 10,000)
  stage 1  target clusters, class-stratified, identical resamples for every prediction source (paired contrasts);
           the CWRU healthy class (one physical bearing recorded at four loads) is treated as ONE cluster;
  stage 2  the five seeds resampled per SOURCE dataset (pairs that share a source share the trained models).
Scenarios: all 6 pairs; excluding CWRU as target; CWRU target restricted to its 48 kHz bank (all healthy recordings
are 48 kHz, so this removes the acquisition-path confound on the target side).
Equivalence: 90% two-stage interval inside +/- delta (delta = 0.03 preregistered H3 margin; 0.05 also reported).
In-dataset H1 at bearing level: exhaustive-rotation A2 per-bearing accuracy vs A1 per-bearing accuracy (core seed splits),
paired exact/approximate Wilcoxon over bearing units (CWRU healthy merged into one unit), Holm across models.
Outputs: results/revision/inference.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
sys.path.insert(0, str(BASE / "scripts"))
from bearing_leakage_audit.data_pipeline import create_protocol_splits  # noqa: E402
from split_level_inference import f1_from_cm  # noqa: E402

DATASETS = ["CWRU", "Paderborn", "HUST"]
SEEDS = [42, 1042, 2042, 3042, 4042]
ENV, DEEP = ["Env-RF", "Env-XGBoost"], ["1D-CNN", "WDCNN", "ResNet-1D"]
PAIRS = [(s, t) for s in DATASETS for t in DATASETS if s != t]
B = 10000
R = BASE / "results"
P = BASE / "data" / "processed"


def r4(x):
    return float(np.round(x, 4))


def load_b(prefix=""):
    return {d: dict(np.load(P / f"{prefix}{d.lower()}_bundle.npz", allow_pickle=False)) for d in DATASETS}


CORE = load_b()
ORDER = load_b("order_")
NATIVE = {d: dict(np.load(R / "revision" / "native_band" / f"native_{d.lower()}.npz", allow_pickle=False)) for d in DATASETS} \
    if (R / "revision" / "native_band" / "native_cwru.npz").exists() else None


def cluster_ids(bundle, t):
    bid = bundle["bearing_ids"].astype(object).copy()
    if t == "CWRU":
        bid[bundle["labels"] == 0] = "CWRU_N"
    return bid.astype(str)


def target_mask(bundle, t, scenario):
    if scenario == "cwru48k" and t == "CWRU":
        r = bundle["recording_ids"]
        return np.array([("48k" in x) or ("Normal" in x) for x in r])
    return np.ones(len(bundle["labels"]), dtype=bool)


class Boot:
    """Shared stage-1 / stage-2 resamples for a scenario."""
    def __init__(self, scenario, pairs=PAIRS, rng_seed=7):
        self.scenario = scenario
        self.pairs = [p for p in pairs if not (scenario == "noCWRUtarget" and p[1] == "CWRU")]
        rng = np.random.RandomState(rng_seed)
        self.ub, self.idx = {}, {}
        for t in DATASETS:
            m = target_mask(CORE[t], t, scenario)
            cid = cluster_ids(CORE[t], t)[m]
            lab = CORE[t]["labels"][m]
            ub = np.unique(cid)
            cl = np.array([lab[cid == u][0] for u in ub])
            idx = np.zeros((B, len(ub)), dtype=np.int64)
            p = 0
            order = []
            for c in (0, 1, 2):
                ids = np.where(cl == c)[0]
                idx[:, p:p + len(ids)] = ids[rng.randint(0, len(ids), size=(B, len(ids)))]
                p += len(ids)
                order += list(ids)
            self.ub[t], self.idx[t] = ub, idx
        srcs = sorted({s for s, _ in self.pairs}, key=DATASETS.index)
        self.src_index = {s: i for i, s in enumerate(srcs)}
        self.sidx = np.random.RandomState(2042).randint(0, len(SEEDS), size=(B, len(srcs), len(SEEDS)))

    def run(self, pred_fn, bundles):
        """pred_fn(s, t, seed) -> predicted labels on bundles[t]; returns (two-stage boot (B,), point)."""
        F = np.zeros((len(self.pairs), len(SEEDS), B))
        pt = np.zeros((len(self.pairs), len(SEEDS)))
        for i, (s, t) in enumerate(self.pairs):
            bt = bundles[t]
            m = target_mask(bt, t, self.scenario)
            cid = cluster_ids(bt, t)[m]
            y = bt["labels"][m]
            pos = np.searchsorted(self.ub[t], cid)
            assert np.all(self.ub[t][pos] == cid)
            for j, seed in enumerate(SEEDS):
                pr = pred_fn(s, t, seed)[m]
                cm = np.zeros((len(self.ub[t]), 3, 3))
                np.add.at(cm, (pos, y, pr), 1)
                F[i, j] = f1_from_cm(cm[self.idx[t]].sum(1))
                pt[i, j] = f1_from_cm(cm.sum(0))
        srow = np.array([self.src_index[s] for s, _ in self.pairs])
        sel = self.sidx[:, srow, :]  # (B, pairs, seeds)
        A = F.transpose(2, 0, 1)  # (B, pairs, seeds)
        two = np.take_along_axis(A, sel, axis=2).mean(axis=(1, 2))
        return two, pt.mean()


def npz_pred(path, key):
    return lambda s, t, seed: np.load(path(s, seed))[f"{key}_{t}"].argmax(1)


SOURCES = {}


def add_sources():
    core = lambda proto, m: (lambda s, seed: R / "predictions" / f"core_{s}_{proto}_{m}_s{seed}.npz")
    for m in ENV + DEEP:
        SOURCES[f"A2:{m}"] = (npz_pred(core("A2", m), "probs"), CORE)
        SOURCES[f"A1:{m}"] = (npz_pred(core("A1", m), "probs"), CORE)
    for m in ENV:
        SOURCES[f"FixedHz:{m}"] = (npz_pred(lambda s, seed, m=m: R / "fixed_hz_control" / "preds" / f"fixedhz_{s}_A2_{m}_s{seed}.npz", "probs"), CORE)
    SOURCES["Env-MLP"] = (npz_pred(lambda s, seed: R / "order_tracked_control" / "preds" / f"ctrl_{s}_A2_Env-MLP_s{seed}.npz", "probs"), CORE)
    for m in DEEP:
        SOURCES[f"OT:{m}"] = (npz_pred(lambda s, seed, m=m: R / "order_tracked_control" / "preds" / f"ctrl_{s}_A2_OT-{m}_s{seed}.npz", "probs"), ORDER)
    lr = R / "revision" / "logrms" / "preds"
    if lr.exists():
        SOURCES["LogRMS-RF"] = (npz_pred(lambda s, seed: lr / f"logrms_{s}_A2_Env-RF_s{seed}.npz", "probs"), CORE)
    nb = R / "revision" / "native_band" / "preds"
    if nb.exists() and NATIVE is not None:
        for m in ENV:
            SOURCES[f"Native:{m}"] = (npz_pred(lambda s, seed, m=m: nb / f"native_band_{s}_A2_{m}_s{seed}.npz", "probs"), NATIVE)
    st = R / "revision" / "strong" / "preds"
    if st.exists() and len(list(st.glob("*.npz"))) >= 60:
        for m in DEEP + ["FFT-1D-CNN"]:
            f = lambda s, seed, m=m: st / f"strong_{s}_A2_S-{m}_s{seed}.npz"
            SOURCES[f"Strong:{m}"] = (npz_pred(f, "logits"), CORE)
            SOURCES[f"StrongAdaBN:{m}"] = (npz_pred(f, "logits_adabn"), CORE)


def summarize(bt, pt, delta=None):
    d = {"point": r4(pt), "ci95": [r4(np.percentile(bt, 2.5)), r4(np.percentile(bt, 97.5))],
         "ci90": [r4(np.percentile(bt, 5)), r4(np.percentile(bt, 95))]}
    if delta is not None:
        d["equivalent_within_0.03"] = bool(-0.03 < d["ci90"][0] and d["ci90"][1] < 0.03)
        d["equivalent_within_0.05"] = bool(-0.05 < d["ci90"][0] and d["ci90"][1] < 0.05)
    return d


def b2_block(scenario):
    bt = Boot(scenario)
    T = {k: bt.run(fn, bnd) for k, (fn, bnd) in SOURCES.items()}
    out = {"pairs": [f"{s}->{t}" for s, t in bt.pairs], "mean_macro_f1": {k: summarize(*v) for k, v in T.items()}, "contrasts": {}}
    C = out["contrasts"]

    def best(keys):
        keys = [k for k in keys if k in T]
        return np.stack([T[k][0] for k in keys]).max(0), max(T[k][1] for k in keys)

    def diff(name, a, b, eq=False):
        (xa, pa), (xb, pb) = a, b
        C[name] = summarize(xa - xb, pa - pb, delta=eq)
        C[name]["p_one_sided_first_greater"] = r4(((xa - xb) <= 0).mean())

    env = best([f"A2:{m}" for m in ENV])
    diff("H3_best_deep_minus_best_env", best([f"A2:{m}" for m in DEEP]), env, eq=True)
    diff("H3_mean_deep_minus_mean_env", (np.mean([T[f"A2:{m}"][0] for m in DEEP], 0), np.mean([T[f"A2:{m}"][1] for m in DEEP])),
         (np.mean([T[f"A2:{m}"][0] for m in ENV], 0), np.mean([T[f"A2:{m}"][1] for m in ENV])), eq=True)
    diff("best_deep_minus_best_fixedHz_env", best([f"A2:{m}" for m in DEEP]), best([f"FixedHz:{m}" for m in ENV]), eq=True)
    diff("Env-MLP_minus_best_env_tree", best(["Env-MLP"]), env, eq=True)
    diff("best_order_tracked_deep_minus_best_env", best([f"OT:{m}" for m in DEEP]), env)
    for m in ENV:
        diff(f"kinematic_minus_fixedHz_{m}", best([f"A2:{m}"]), best([f"FixedHz:{m}"]))
    if "LogRMS-RF" in T:
        diff("best_deep_minus_logRMS", best([f"A2:{m}" for m in DEEP]), best(["LogRMS-RF"]))
    if "Native:Env-RF" in T:
        diff("best_native_band_env_minus_best_env", best([f"Native:{m}" for m in ENV]), env)
    if "StrongAdaBN:1D-CNN" in T:
        diff("best_strong_adabn_deep_minus_best_env", best([f"StrongAdaBN:{m}" for m in DEEP + ["FFT-1D-CNN"]]), env, eq=True)
        diff("best_strong_adabn_deep_minus_best_core_deep", best([f"StrongAdaBN:{m}" for m in DEEP + ["FFT-1D-CNN"]]),
             best([f"A2:{m}" for m in DEEP]))
    for m in ENV + DEEP:
        diff(f"Delta_leak_B2_{m}", best([f"A1:{m}"]), best([f"A2:{m}"]), eq=True)
    return out


def h1_bearing_level():
    rot = R / "revision" / "rotation" / "preds"
    if not rot.exists():
        return None
    res = {}
    pvals = {}
    for m in ENV + DEEP:
        deltas, rows = [], []
        for d in DATASETS:
            b = CORE[d]
            y = b["labels"]
            unit = cluster_ids(b, d)
            # A2 rotation per-window correctness (averaged over repeated tests of the same window)
            hit = np.zeros(len(y)); cnt = np.zeros(len(y))
            k = 0
            while (rot / f"testidx_{d}_f{k}.npy").exists():
                te = np.load(rot / f"testidx_{d}_f{k}.npy")
                pr = np.load(rot / f"rot_{d}_f{k}_{m}.npz")[f"probs_{d}"].argmax(1)
                hit[te] += (pr == y[te]); cnt[te] += 1
                k += 1
            # A1 per-window correctness over the five seed splits
            hit1 = np.zeros(len(y)); cnt1 = np.zeros(len(y))
            for seed in SEEDS:
                _, _, te = create_protocol_splits(y, b["bearing_ids"], b["recording_ids"], protocol="A1", seed=seed)
                pr = np.load(R / "predictions" / f"core_{d}_A1_{m}_s{seed}.npz")[f"probs_{d}"].argmax(1)
                hit1[te] += (pr == y[te]); cnt1[te] += 1
            for u in np.unique(unit):
                mu = unit == u
                a2 = hit[mu].sum() / max(cnt[mu].sum(), 1)
                a1 = hit1[mu].sum() / max(cnt1[mu].sum(), 1)
                deltas.append(a1 - a2)
                rows.append({"dataset": d, "unit": u, "acc_A1": r4(a1), "acc_A2_rotation": r4(a2)})
        deltas = np.array(deltas)
        w = scipy.stats.wilcoxon(deltas, alternative="two-sided")
        bt = np.random.RandomState(11).choice(deltas, size=(B, len(deltas))).mean(1)
        pvals[m] = float(w.pvalue)
        res[m] = {"n_units": int(len(deltas)), "mean_delta_acc": r4(deltas.mean()), "ci95": [r4(np.percentile(bt, 2.5)), r4(np.percentile(bt, 97.5))],
                  "n_positive": int((deltas > 0).sum()), "wilcoxon_p": float(w.pvalue), "units": rows}
    order = sorted(pvals, key=pvals.get)
    run = 0.0
    for i, m in enumerate(order):
        run = max(run, min(1.0, pvals[m] * (len(order) - i)))
        res[m]["wilcoxon_p_holm"] = run
    # pooled rotation Macro-F1 (in-dataset) vs core single-split means
    rr = pd.read_csv(R / "revision" / "rotation" / "runs.csv")
    res["rotation_mean_macro_f1"] = rr.groupby(["regime", "model"]).macro_f1.mean().round(4).unstack().to_dict(orient="index")
    return res


def main():
    add_sources()
    print("prediction sources:", list(SOURCES), flush=True)
    out = {"meta": {"B": B, "stage1": "target clusters, class-stratified, CWRU healthy = 1 cluster",
                    "stage2": "seeds resampled per source dataset"}}
    for sc in ("all", "noCWRUtarget", "cwru48k"):
        out[f"B2_{sc}"] = b2_block(sc)
        print("done", sc, flush=True)
    out["H1_bearing_level"] = h1_bearing_level()
    raw = pd.read_csv(R / "raw_runs.csv")
    ba = raw.groupby(["protocol", "eval_regime", "model"]).balanced_acc.mean().round(4)
    out["balanced_accuracy"] = {"|".join(k): float(v) for k, v in ba.items()}
    for name in ("strong", "loro"):
        f = R / "revision" / name / "runs.csv"
        if f.exists():
            df = pd.read_csv(f)
            g = ["regime", "variant", "model"] if "regime" in df else ["variant", "model"]
            out[f"{name}_summary"] = {"macro_f1": df.groupby(g).macro_f1.mean().round(4).to_dict().__repr__(),
                                      "ece": df.groupby(g).ece.mean().round(4).to_dict().__repr__(),
                                      "ece_ts": df.groupby(g).ece_ts.mean().round(4).to_dict().__repr__() if "ece_ts" in df else None}
    (R / "revision" / "inference.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written")


if __name__ == "__main__":
    main()
