"""
Preregistered analyses that were missing from the manuscript (amendment_002.md, Section B).

Computed only from existing logged runs / saved predictions (no retraining):

H1  paired Cohen's d_z and rank-biserial correlation r_rb (exact Wilcoxon, Holm across models) on the
    15 dataset x seed units, A1 vs A2 under B1 (preregistration Sec. 3, H1).
H3  preregistered primary contrast Delta_deep-env = max_deep - max_env (and the mean-group contrast) with
    target-bearing cluster bootstrap (B = 10,000), one-sided superiority p, TOST non-inferiority (delta = 0.03),
    and exact one-sided Wilcoxon across the 6 pairs x 5 seeds (preregistration Sec. 3, H3).
H4  Kendall tau between Macro-F1 ranking and ECE / Brier rankings in each 2x2 cell, the falsification rule
    (tau <= -0.80 AND Delta-ECE not different from zero), cluster-bootstrap CIs for
    Delta-ECE = ECE(A1,B2) - ECE(A2,B2) per model and ECE(deep) - ECE(env) at (A2,B2), and the mean predictive
    entropy on incorrect predictions H_err (preregistration Sec. 3, H4).
H2  Friedman + Conover post-hoc (Holm) across the three normalization regimes on the UNPERTURBED re-run
    (results/h2_unperturbed/h2_unperturbed_runs.csv), if present.

Bootstrap: target / test bearings resampled with replacement, stratified by class (every bearing carries a
single class), B = 10,000, RandomState(42). Statistic in every replicate = the reported statistic
(per-run metric on the resampled bearings, averaged over runs), so the identity resample equals the point estimate.

Output: results/preregistered_supplementary_analyses.json
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parents[1]
PROC = BASE / "data" / "processed"
PRED = BASE / "results" / "predictions"
OUT = BASE / "results" / "preregistered_supplementary_analyses.json"
DATASETS = ["CWRU", "Paderborn", "HUST"]
MODELS = ["Env-RF", "Env-XGBoost", "1D-CNN", "WDCNN", "ResNet-1D"]
DEEP, ENV = ["1D-CNN", "WDCNN", "ResNet-1D"], ["Env-RF", "Env-XGBoost"]
SEEDS = [42, 1042, 2042, 3042, 4042]
PAIRS = [(s, t) for s in DATASETS for t in DATASETS if s != t]
B = 10000
N_BINS = 15


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def r4(x):
    return None if x is None else round(float(x), 4)


# --------------------------------------------------------------------------- H1
def h1(raw):
    b1 = raw[raw.eval_regime == "B1_InDataset"]
    piv = b1.pivot_table(index=["source_dataset", "seed"], columns=["model", "protocol"], values="macro_f1")
    res, ps = {}, []
    for m in MODELS:
        d = (piv[(m, "A1")] - piv[(m, "A2")]).to_numpy()
        w = stats.wilcoxon(d, alternative="two-sided", method="exact")
        ranks = stats.rankdata(np.abs(d))
        w_plus, w_minus = ranks[d > 0].sum(), ranks[d < 0].sum()
        res[m] = {"n_units": int(len(d)), "mean_diff": r4(d.mean()), "cohens_dz": r4(d.mean() / d.std(ddof=1)),
                  "rank_biserial_r": r4((w_plus - w_minus) / (w_plus + w_minus)), "wilcoxon_p": float(w.pvalue)}
        ps.append(w.pvalue)
    for m, pa in zip(MODELS, holm(ps)):
        res[m]["wilcoxon_p_holm"] = float(pa)
    return res


# --------------------------------------------------------------------------- shared bootstrap machinery
def strat_boot_indices(labels_per_bearing, rng):
    idx = np.zeros((B, len(labels_per_bearing)), dtype=np.int64)
    p = 0
    for c in (0, 1, 2):
        ids = np.where(labels_per_bearing == c)[0]
        idx[:, p:p + len(ids)] = ids[rng.randint(0, len(ids), size=(B, len(ids)))]
        p += len(ids)
    return idx


def per_bearing_stats(probs, y, bids, ub):
    """Per bearing: confusion matrix (3x3), ECE bin sums (count, conf, correct), Brier sum, n."""
    pred = probs.argmax(1)
    conf = probs.max(1)
    correct = (pred == y).astype(float)
    bins = np.minimum((conf * N_BINS).astype(int), N_BINS - 1)
    onehot = np.eye(3)[y]
    brier = ((probs - onehot) ** 2).sum(1)
    C = len(ub)
    cm = np.zeros((C, 3, 3))
    eb = np.zeros((C, 3, N_BINS))
    bs = np.zeros(C)
    n = np.zeros(C)
    pos = np.searchsorted(ub, bids)
    np.add.at(cm, (pos, y, pred), 1)
    np.add.at(eb, (pos, 0, bins), 1)
    np.add.at(eb, (pos, 1, bins), conf)
    np.add.at(eb, (pos, 2, bins), correct)
    np.add.at(bs, pos, brier)
    np.add.at(n, pos, 1)
    return cm, eb, bs, n


def f1_from_cm(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    den = cm.sum(-1) + cm.sum(-2)
    return np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0).mean(-1)


def ece_from_bins(eb):  # (..., 3, BINS)
    cnt, cs, cc = eb[..., 0, :], eb[..., 1, :], eb[..., 2, :]
    return np.abs(cc - cs).sum(-1) / np.maximum(cnt.sum(-1), 1)


# --------------------------------------------------------------------------- H3 + H4 (cross-dataset cells)
def cross_dataset_bootstrap(bundles):
    rng = np.random.RandomState(42)
    ub, boot = {}, {}
    for t in DATASETS:  # one resample of each target dataset per replicate, shared by every pair targeting it
        bids = bundles[t]["bearing_ids"]
        ub[t] = np.unique(bids)
        lab = np.array([bundles[t]["labels"][bids == b][0] for b in ub[t]])
        boot[t] = strat_boot_indices(lab, rng)
    # stats[(protocol, model)] -> list over (pair, seed) of per-replicate (f1, ece, brier) arrays and point values
    rep = {}
    for prot in ("A1", "A2"):
        for m in MODELS:
            f1s, eces, briers, pf1, pece, pbr = [], [], [], [], [], []
            for s, t in PAIRS:
                y, bids = bundles[t]["labels"], bundles[t]["bearing_ids"]
                for seed in SEEDS:
                    probs = np.load(PRED / f"core_{s}_{prot}_{m}_s{seed}.npz")[f"probs_{t}"]
                    cm, eb, bs, n = per_bearing_stats(probs, y, bids, ub[t])
                    bi = boot[t]
                    f1s.append(f1_from_cm(cm[bi].sum(1)))
                    eces.append(ece_from_bins(eb[bi].sum(1)))
                    briers.append(bs[bi].sum(1) / n[bi].sum(1))
                    pf1.append(f1_from_cm(cm.sum(0)))
                    pece.append(ece_from_bins(eb.sum(0)))
                    pbr.append(bs.sum() / n.sum())
            rep[(prot, m)] = {"f1": np.array(f1s), "ece": np.array(eces), "brier": np.array(briers),
                              "pf1": np.array(pf1), "pece": np.array(pece), "pbr": np.array(pbr)}
    return rep


def h3(rep):
    # per (pair, seed) unit and per bootstrap replicate: model F1; aggregate over the 30 units
    f1 = {m: rep[("A2", m)]["f1"] for m in MODELS}  # (30, B)
    pf1 = {m: rep[("A2", m)]["pf1"] for m in MODELS}  # (30,)
    # model means over units, then max/mean contrasts (preregistered primary = max-based)
    mean_b = {m: f1[m].mean(0) for m in MODELS}
    mean_p = {m: pf1[m].mean() for m in MODELS}
    out = {}
    for name, fn in (("max_deep_minus_max_env", lambda d: max(d[x] for x in DEEP) - max(d[x] for x in ENV)),
                     ("mean_deep_minus_mean_env", lambda d: np.mean([d[x] for x in DEEP]) - np.mean([d[x] for x in ENV]))):
        if name.startswith("max"):
            boot = np.max(np.stack([mean_b[x] for x in DEEP]), 0) - np.max(np.stack([mean_b[x] for x in ENV]), 0)
        else:
            boot = np.mean(np.stack([mean_b[x] for x in DEEP]), 0) - np.mean(np.stack([mean_b[x] for x in ENV]), 0)
        point = fn(mean_p)
        out[name] = {"point": r4(point), "ci_low": r4(np.percentile(boot, 2.5)), "ci_high": r4(np.percentile(boot, 97.5)),
                     "p_one_sided_deep_superior_boot": r4((boot <= 0).mean()),
                     "p_tost_env_noninferior_delta0.03_boot": r4((boot >= 0.03).mean())}
    # exact one-sided Wilcoxon across the 30 pair x seed units (deep superiority), max-based per unit
    unit_max = np.max(np.stack([pf1[x] for x in DEEP]), 0) - np.max(np.stack([pf1[x] for x in ENV]), 0)
    unit_mean = np.mean(np.stack([pf1[x] for x in DEEP]), 0) - np.mean(np.stack([pf1[x] for x in ENV]), 0)
    out["wilcoxon_one_sided_deep_superior_max_based_p"] = float(stats.wilcoxon(unit_max, alternative="greater").pvalue)
    out["wilcoxon_one_sided_deep_superior_mean_based_p"] = float(stats.wilcoxon(unit_mean, alternative="greater").pvalue)
    out["model_mean_macro_f1_A2B2"] = {m: r4(mean_p[m]) for m in MODELS}
    out["n_units"] = int(len(unit_max))
    return out


def h4(rep, raw, summary):
    cells = summary["H4_Calibration_and_Uncertainty"]
    out = {"kendall_tau_per_cell": {}}
    for cell, d in cells.items():
        f1 = [d[m]["macro_f1_mean"] for m in MODELS]
        ece = [d[m]["ece_mean"] for m in MODELS]
        br = [d[m]["brier_mean"] for m in MODELS]
        t_e = stats.kendalltau(f1, ece)
        t_b = stats.kendalltau(f1, br)
        out["kendall_tau_per_cell"][cell] = {"tau_f1_vs_ece": r4(t_e.statistic), "p_ece": r4(t_e.pvalue),
                                             "tau_f1_vs_brier": r4(t_b.statistic), "p_brier": r4(t_b.pvalue)}
    # Delta-ECE = ECE(A1,B2) - ECE(A2,B2) per model (cluster bootstrap)
    out["delta_ece_A1B2_minus_A2B2"] = {}
    for m in MODELS:
        bt = rep[("A1", m)]["ece"].mean(0) - rep[("A2", m)]["ece"].mean(0)
        pt = rep[("A1", m)]["pece"].mean() - rep[("A2", m)]["pece"].mean()
        out["delta_ece_A1B2_minus_A2B2"][m] = {"point": r4(pt), "ci_low": r4(np.percentile(bt, 2.5)),
                                               "ci_high": r4(np.percentile(bt, 97.5))}
    # ECE(deep) - ECE(env) at (A2,B2)
    bt = np.mean([rep[("A2", m)]["ece"].mean(0) for m in DEEP], 0) - np.mean([rep[("A2", m)]["ece"].mean(0) for m in ENV], 0)
    pt = np.mean([rep[("A2", m)]["pece"].mean() for m in DEEP]) - np.mean([rep[("A2", m)]["pece"].mean() for m in ENV])
    out["ece_deep_minus_env_A2B2"] = {"point": r4(pt), "ci_low": r4(np.percentile(bt, 2.5)), "ci_high": r4(np.percentile(bt, 97.5)),
                                      "p_two_sided_boot": r4(2 * min((bt <= 0).mean(), (bt >= 0).mean()))}
    # Brier CIs per model at (A2,B2) and (A1,B2)
    out["brier_ci_B2"] = {f"{p}_{m}": {"point": r4(rep[(p, m)]["pbr"].mean()),
                                       "ci_low": r4(np.percentile(rep[(p, m)]["brier"].mean(0), 2.5)),
                                       "ci_high": r4(np.percentile(rep[(p, m)]["brier"].mean(0), 97.5))}
                          for p in ("A1", "A2") for m in MODELS}
    out["ece_ci_B2"] = {f"{p}_{m}": {"point": r4(rep[(p, m)]["pece"].mean()),
                                     "ci_low": r4(np.percentile(rep[(p, m)]["ece"].mean(0), 2.5)),
                                     "ci_high": r4(np.percentile(rep[(p, m)]["ece"].mean(0), 97.5))}
                        for p in ("A1", "A2") for m in MODELS}
    # H_err: mean predictive entropy on incorrect predictions (logged per run)
    cellmap = {("A1", "B1_InDataset"): "A1_B1", ("A2", "B1_InDataset"): "A2_B1",
               ("A1", "B2_CrossDataset"): "A1_B2", ("A2", "B2_CrossDataset"): "A2_B2"}
    he = raw.groupby(["protocol", "eval_regime", "model"]).error_entropy.mean()
    out["H_err_mean_entropy_on_errors"] = {cellmap[(p, r)]: {m: r4(he[(p, r, m)]) for m in MODELS} for (p, r) in cellmap}
    # falsification rule
    taus = [v["tau_f1_vs_ece"] for v in out["kendall_tau_per_cell"].values()]
    strict = all(t is not None and t <= -0.80 for t in taus)
    d_ece_sig = any(not (v["ci_low"] <= 0 <= v["ci_high"]) for v in out["delta_ece_A1B2_minus_A2B2"].values())
    deep_env_sig = not (out["ece_deep_minus_env_A2B2"]["ci_low"] <= 0 <= out["ece_deep_minus_env_A2B2"]["ci_high"])
    out["falsification"] = {"rankings_strictly_concordant_all_cells(tau<=-0.80)": strict,
                            "delta_ece_A1_vs_A2_significant_for_any_model": d_ece_sig,
                            "ece_deep_vs_env_significant": deep_env_sig,
                            "H4_falsified": bool(strict and not d_ece_sig and not deep_env_sig)}
    return out


# --------------------------------------------------------------------------- H2 (unperturbed)
def conover_friedman(Y):
    """Y: (b blocks, k treatments). Returns Friedman (with ties) and Conover pairwise p-values (t, df=(b-1)(k-1))."""
    b, k = Y.shape
    R = np.apply_along_axis(stats.rankdata, 1, Y)
    Rj = R.sum(0)
    A = (R ** 2).sum()
    Cc = b * k * (k + 1) ** 2 / 4
    T1 = (k - 1) * ((Rj ** 2).sum() - b * Cc) / (A - Cc)
    p_fr = stats.chi2.sf(T1, k - 1)
    denom = np.sqrt(2 * (b * A - (Rj ** 2).sum()) / ((b - 1) * (k - 1)))
    df = (b - 1) * (k - 1)
    pw = {}
    for i, j in combinations(range(k), 2):
        t = abs(Rj[i] - Rj[j]) / denom if denom > 0 else 0.0
        pw[(i, j)] = 2 * stats.t.sf(t, df)
    return T1, p_fr, Rj, pw


def h2():
    f = BASE / "results" / "h2_unperturbed" / "h2_unperturbed_runs.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    modes = ["global_leaky", "train_only", "instance"]
    out = {}
    for split in ["A2_CrossBearing", "A2_CrossCondition_3Class"]:
        out[split] = {}
        for m in MODELS:
            sub = df[(df.split_type == split) & (df.model == m)]
            piv = sub.pivot_table(index=["source_dataset", "seed"], columns="norm_mode", values="macro_f1")
            piv = piv.reindex(columns=modes).dropna()
            if len(piv) < 15:
                out[split][m] = {"incomplete_blocks": int(len(piv))}
                continue
            T1, p, Rj, pw = conover_friedman(piv.to_numpy())
            keys = [(0, 1), (0, 2), (1, 2)]
            adj = holm([pw[k] for k in keys])
            out[split][m] = {"friedman_chi2": r4(T1), "friedman_p": float(p),
                             "mean_rank": {modes[i]: r4(Rj[i] / len(piv)) for i in range(3)},
                             "conover_holm": {f"{modes[i]}_vs_{modes[j]}": float(a) for (i, j), a in zip(keys, adj)}}
    return out


def main():
    raw = pd.read_csv(BASE / "results" / "raw_runs.csv")
    summary = json.loads((BASE / "results" / "statistical_summary.json").read_text(encoding="utf-8"))
    bundles = {d: dict(np.load(PROC / f"{d.lower()}_bundle.npz", allow_pickle=False)) for d in DATASETS}
    rep = cross_dataset_bootstrap(bundles)
    # sanity: identity-resample means reproduce the logged cell means
    for prot, cell in (("A2", "A2_B2_Clean_CrossDataset"), ("A1", "A1_B2_Leaky_CrossDataset")):
        for m in MODELS:
            logged = summary["H4_Calibration_and_Uncertainty"][cell][m]
            assert abs(rep[(prot, m)]["pf1"].mean() - logged["macro_f1_mean"]) < 2e-4, (prot, m, "f1")
            assert abs(rep[(prot, m)]["pece"].mean() - logged["ece_mean"]) < 2e-3, (prot, m, "ece", rep[(prot, m)]["pece"].mean(), logged["ece_mean"])
    result = {"meta": {"B": B, "rng": "RandomState(42)", "bins_ece": N_BINS,
                       "note": "Preregistered analyses missing from the first manuscript draft; see amendment_002.md."},
              "H1_effect_sizes": h1(raw), "H3_preregistered_contrasts": h3(rep), "H4": h4(rep, raw, summary),
              "H2_unperturbed_friedman_conover": h2()}
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
