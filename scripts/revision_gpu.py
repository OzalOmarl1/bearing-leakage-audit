"""
Revision experiments on GPU (amendment_003.md; post-hoc, reported as exploratory unless stated otherwise).

Stage "rotation": exhaustive group rotation under A2 (closest feasible version of the preregistered 5-fold GroupKFold).
    For each dataset and class, bearing groups are shuffled once (seed 42); fold k tests group k mod n_c of every class
    and validates on group (k+1) mod n_c, so EVERY bearing group is tested at least once (K = max_c n_c folds:
    CWRU 7, Paderborn 6, HUST 5). All five models, default (untuned) configuration, core pipeline.
Stage "strong": strengthened deep baseline on the core seed splits (A2): denser windows (stride 512, <= 120 per
    recording), scalar train-only standardization, augmentation (log-uniform gain x0.5-2, circular shift, batch-wise
    speed/resampling jitter x0.8-1.25), fixed 30-epoch cosine schedule (no early stopping), test-time AdaBN on each
    target corpus, temperature scaling fitted on the source validation split. Also an FFT-input 1D-CNN (log-magnitude
    spectrum of the same windows, same training).
Stage "loro": leave-one-rig-out pooled-source training (two source rigs pooled, A2 group splits within each source),
    evaluated on the complete held-out rig: Env-RF, Env-XGBoost, and the strengthened deep models (with AdaBN).
Outputs: results/revision/{rotation,strong,loro}/runs.csv and preds/*.npz
"""
from __future__ import annotations

import copy
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
import bearing_leakage_audit.data_pipeline as dp  # noqa: E402
from bearing_leakage_audit.models import build_deep_model, set_all_seeds, train_and_predict_deep, train_and_predict_shallow  # noqa: E402
from bearing_leakage_audit.stats_eval import compute_point_metrics  # noqa: E402

DATASETS = ["CWRU", "Paderborn", "HUST"]
SEEDS = [42, 1042, 2042, 3042, 4042]
ENV, DEEP = ["Env-RF", "Env-XGBoost"], ["1D-CNN", "WDCNN", "ResNet-1D"]
OUT = BASE / "results" / "revision"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOADERS = {"CWRU": (dp.load_cwru_recordings, BASE / "data" / "raw" / "cwru"),
           "Paderborn": (dp.load_paderborn_recordings, BASE / "data" / "raw" / "paderborn" / "extracted"),
           "HUST": (dp.load_hust_recordings, BASE / "data" / "raw" / "hust")}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def core_bundles():
    return {d: dict(np.load(BASE / "data" / "processed" / f"{d.lower()}_bundle.npz", allow_pickle=False)) for d in DATASETS}


def metrics_row(y, p, **kw):
    pm = compute_point_metrics(y, p)
    return {**kw, "macro_f1": round(pm["macro_f1"], 6), "balanced_acc": round(pm["balanced_acc"], 6),
            "accuracy": round(pm["accuracy"], 6), "ece": round(pm["ece"], 6), "nll": round(pm["nll"], 6)}


# ----------------------------------------------------------------------------- rotation
def rotation_folds(labels, groups, seed=42):
    rng = np.random.RandomState(seed)
    per = {}
    for c in sorted(np.unique(labels)):
        g = sorted(np.unique(groups[labels == c]))
        rng.shuffle(g)
        per[c] = g
    K = max(len(v) for v in per.values())
    folds = []
    for k in range(K):
        te = {per[c][k % len(per[c])] for c in per}
        va = {per[c][(k + 1) % len(per[c])] for c in per}
        tr = {g for c in per for g in per[c]} - te - va
        folds.append((np.where(np.isin(groups, list(tr)))[0], np.where(np.isin(groups, list(va)))[0],
                      np.where(np.isin(groups, list(te)))[0]))
    return folds


def stage_rotation():
    out = OUT / "rotation"
    (out / "preds").mkdir(parents=True, exist_ok=True)
    B = core_bundles()
    rows = []
    for src in DATASETS:
        b = B[src]
        folds = rotation_folds(b["labels"], b["bearing_ids"])
        for k, (tr, va, te) in enumerate(folds):
            seed = 42 + k
            np.save(out / "preds" / f"testidx_{src}_f{k}.npy", te)
            for m in ENV + DEEP:
                key = "env_features" if m in ENV else "windows"
                sc = dp.LeakageSafeScaler(mode="train_only").fit(b[key][tr], train_ids=tr)
                ev = {src: sc.transform(b[key][te])}
                for t in DATASETS:
                    if t != src:
                        ev[t] = sc.transform(B[t][key])
                if m in ENV:
                    probs, _ = train_and_predict_shallow(m, sc.transform(b[key][tr]), b["labels"][tr], ev, seed=seed)
                else:
                    probs, _, _ = train_and_predict_deep(m, sc.transform(b[key][tr]), b["labels"][tr], sc.transform(b[key][va]),
                                                         b["labels"][va], ev, seed=seed, max_epochs=50, patience=10)
                np.savez_compressed(out / "preds" / f"rot_{src}_f{k}_{m}.npz", **{f"probs_{t}": v for t, v in probs.items()})
                for t, p in probs.items():
                    y = b["labels"][te] if t == src else B[t]["labels"]
                    rows.append(metrics_row(y, p, source_dataset=src, target_dataset=t, regime="B1" if t == src else "B2",
                                            model=m, fold=k, n_folds=len(folds)))
            pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
            log("rotation", src, f"fold {k + 1}/{len(folds)} done")


# ----------------------------------------------------------------------------- strengthened deep
class FFTInput(nn.Module):
    """log-magnitude spectrum front end (mean removed per window -> gain invariant) followed by a 1D-CNN."""
    def __init__(self):
        super().__init__()
        self.body = build_deep_model("1D-CNN")

    def forward(self, x):
        if x.ndim == 3:
            x = x.squeeze(1)
        s = torch.log(torch.abs(torch.fft.rfft(x.float(), dim=-1)) + 1e-6)
        s = s - s.mean(-1, keepdim=True)
        return self.body(s)


def make_model(name):
    return FFTInput() if name == "FFT-1D-CNN" else build_deep_model(name)


def dense_bundle(name):
    f = OUT / "strong" / f"dense_{name.lower()}.npz"
    if f.exists():
        return dict(np.load(f, allow_pickle=False))
    loader, path = LOADERS[name]
    recs = loader(path)
    W, L, Bi, R = [], [], [], []
    for rec in recs:
        w = dp.extract_windows_from_recording(rec, window_length=2048, stride=512, max_windows=120)
        if len(w) == 0:
            continue
        W.append(w); L.append(np.full(len(w), rec.label)); Bi += [rec.bearing_id] * len(w); R += [rec.recording_id] * len(w)
    b = {"windows": np.concatenate(W).astype(np.float32), "labels": np.concatenate(L).astype(np.int64),
         "bearing_ids": np.array(Bi, dtype=str), "recording_ids": np.array(R, dtype=str)}
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **b)
    return b


def augment(x):
    n, L = x.shape
    g = torch.exp(torch.empty(n, 1, device=x.device).uniform_(math.log(0.5), math.log(2.0)))
    x = x * g
    shifts = torch.randint(0, L, (n, 1), device=x.device)
    idx = (torch.arange(L, device=x.device)[None, :] + shifts) % L
    x = torch.gather(x, 1, idx)
    r = float(np.random.uniform(0.8, 1.25))
    newL = int(round(L * r))
    y = F.interpolate(x[:, None, :], size=newL, mode="linear", align_corners=False)[:, 0, :]
    if newL >= L:
        s = np.random.randint(0, newL - L + 1)
        return y[:, s:s + L]
    reps = math.ceil(L / newL)
    return y.repeat(1, reps)[:, :L]


def logits_of(model, X, bs=512):
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs]).to(DEV)
            with torch.amp.autocast("cuda", enabled=DEV.type == "cuda"):
                out.append(model(xb).float().cpu())
    return torch.cat(out).numpy()


def adabn_logits(model, X, bs=512):
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.reset_running_stats()
            mod.momentum = None
    m.train()
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs]).to(DEV)
            with torch.amp.autocast("cuda", enabled=DEV.type == "cuda"):
                m(xb)
    return logits_of(m, X, bs)


def fit_temperature(logits, y):
    lt = torch.tensor(logits, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lt / torch.exp(log_t), yt)
        loss.backward()
        return loss
    opt.step(closure)
    return float(torch.exp(log_t).item())


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def train_strong(name, Xtr, ytr, seed, epochs=30, bs=128):
    set_all_seeds(seed)
    model = make_model(name).to(DEV)
    cnt = np.bincount(ytr, minlength=3).astype(np.float32)
    w = torch.tensor(len(ytr) / (3.0 * np.maximum(cnt, 1)), device=DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.CrossEntropyLoss(weight=w)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV.type == "cuda")
    Xt = torch.from_numpy(Xtr)
    yt = torch.from_numpy(ytr).long()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            j = perm[i:i + bs]
            xb, yb = augment(Xt[j].to(DEV)), yt[j].to(DEV)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=DEV.type == "cuda"):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
    return model


def eval_strong(net, Xva, yva, evals, rows, **kw):
    T = fit_temperature(logits_of(net, Xva), yva)
    store = {"T": np.array([T])}
    for t, (X, y, is_src) in evals.items():
        z = logits_of(net, X)
        za = z if is_src else adabn_logits(net, X)
        store[f"logits_{t}"], store[f"logits_adabn_{t}"] = z, za
        for variant, zz in (("plain", z), ("adabn", za)):
            r = metrics_row(y, softmax(zz), target_dataset=t, regime="B1" if is_src else "B2", variant=variant, **kw)
            pts = compute_point_metrics(y, softmax(zz, T))
            r["ece_ts"], r["nll_ts"], r["T"] = round(pts["ece"], 6), round(pts["nll"], 6), round(T, 4)
            rows.append(r)
    return store


def scalar_scaler(X):
    mu, sd = float(X.mean()), float(X.std() + 1e-8)
    return lambda Z: ((Z - mu) / sd).astype(np.float32)


def stage_strong():
    out = OUT / "strong"
    (out / "preds").mkdir(parents=True, exist_ok=True)
    core = core_bundles()
    dense = {d: dense_bundle(d) for d in DATASETS}
    for d in DATASETS:
        log("dense", d, dense[d]["windows"].shape)
    rows, done = [], set()
    if (out / "runs.csv").exists():
        rows = pd.read_csv(out / "runs.csv").to_dict("records")
        done = {(r["source_dataset"], r["model"], int(r["seed"])) for r in rows}
    for src in DATASETS:
        b = dense[src]
        for seed in SEEDS:
            tr, va, te = dp.create_protocol_splits(b["labels"], b["bearing_ids"], b["recording_ids"], protocol="A2", seed=seed)
            sc = scalar_scaler(b["windows"][tr])
            evals = {src: (sc(b["windows"][te]), b["labels"][te], True)}
            for t in DATASETS:
                if t != src:
                    evals[t] = (sc(core[t]["windows"]), core[t]["labels"], False)
            for m in DEEP + ["FFT-1D-CNN"]:
                if (src, f"S-{m}", seed) in done:
                    continue
                model = train_strong(m, sc(b["windows"][tr]), b["labels"][tr], seed)
                store = eval_strong(model, sc(b["windows"][va]), b["labels"][va], evals, rows,
                                    source_dataset=src, model=f"S-{m}", seed=seed)
                np.savez_compressed(out / "preds" / f"strong_{src}_A2_S-{m}_s{seed}.npz", **store)
                pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
                log("strong", src, seed, m)


def stage_loro():
    out = OUT / "loro"
    (out / "preds").mkdir(parents=True, exist_ok=True)
    core = core_bundles()
    dense = {d: dense_bundle(d) for d in DATASETS}
    rows = []
    for tgt in DATASETS:
        srcs = [d for d in DATASETS if d != tgt]
        for seed in SEEDS:
            parts = {s: dp.create_protocol_splits(core[s]["labels"], core[s]["bearing_ids"], core[s]["recording_ids"], protocol="A2", seed=seed) for s in srcs}
            for m in ENV:
                Xtr = np.concatenate([core[s]["env_features"][parts[s][0]] for s in srcs])
                ytr = np.concatenate([core[s]["labels"][parts[s][0]] for s in srcs])
                sc = dp.LeakageSafeScaler(mode="train_only").fit(Xtr, train_ids=np.arange(len(Xtr)))
                probs, _ = train_and_predict_shallow(m, sc.transform(Xtr), ytr, {tgt: sc.transform(core[tgt]["env_features"])}, seed=seed)
                np.savez_compressed(out / "preds" / f"loro_{tgt}_{m}_s{seed}.npz", probs=probs[tgt])
                rows.append(metrics_row(core[tgt]["labels"], probs[tgt], target_dataset=tgt, model=m, seed=seed, variant="plain"))
            dparts = {s: dp.create_protocol_splits(dense[s]["labels"], dense[s]["bearing_ids"], dense[s]["recording_ids"], protocol="A2", seed=seed) for s in srcs}
            Xtr = np.concatenate([dense[s]["windows"][dparts[s][0]] for s in srcs])
            ytr = np.concatenate([dense[s]["labels"][dparts[s][0]] for s in srcs])
            Xva = np.concatenate([dense[s]["windows"][dparts[s][1]] for s in srcs])
            yva = np.concatenate([dense[s]["labels"][dparts[s][1]] for s in srcs])
            sc = scalar_scaler(Xtr)
            for m in DEEP:
                model = train_strong(m, sc(Xtr), ytr, seed)
                tmp = []
                store = eval_strong(model, sc(Xva), yva, {tgt: (sc(core[tgt]["windows"]), core[tgt]["labels"], False)}, tmp,
                                    model=f"S-{m}", seed=seed)
                rows += tmp
                np.savez_compressed(out / "preds" / f"loro_{tgt}_S-{m}_s{seed}.npz", **store)
            pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
            log("loro", tgt, seed)


if __name__ == "__main__":
    for st in sys.argv[1:]:
        {"rotation": stage_rotation, "strong": stage_strong, "loro": stage_loro}[st]()
    log("all requested stages done")
