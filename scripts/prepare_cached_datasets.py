"""
Phase 2 & 3 Dataset Preprocessing & Caching Script.
Loads raw CWRU, HUST, and Paderborn .mat recordings, harmonizes sampling rates to 12 kHz,
extracts L=2048 windows and 168-dimensional order-normalized envelope spectrum features,
verifies class and bearing group distributions, and caches compressed .npz bundles in
<repo>/data/processed/ for instantaneous loading during Phase 3 experiments.
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

from bearing_leakage_audit.data_pipeline import (
    load_cwru_recordings,
    load_hust_recordings,
    load_paderborn_recordings,
    build_dataset_arrays,
    create_protocol_splits,
)

RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)


def prepare_one(name: str, loader_fn, raw_path: Path, force: bool = False):
    out_file = PROC_DIR / f"{name.lower()}_bundle.npz"
    t0 = time.perf_counter()
    if out_file.exists() and not force:
        data = dict(np.load(out_file, allow_pickle=False))
        print(f"[Cached] {name}: {len(data['labels'])} windows loaded in {time.perf_counter()-t0:.2f}s")
    else:
        if not raw_path.exists():
            print(f"[Skip] {name}: raw path {raw_path} does not exist yet.")
            return None
        recs = loader_fn(raw_path)
        if not recs:
            print(f"[Skip] {name}: 0 recordings found in {raw_path}.")
            return None
        data = build_dataset_arrays(recs)
        np.savez_compressed(out_file, **data)
        print(f"[Built] {name}: {len(recs)} recordings -> {len(data['labels'])} windows in {time.perf_counter()-t0:.2f}s")

    labels = data["labels"]
    bids = data["bearing_ids"]
    rids = data["recording_ids"]
    for cls in [0, 1, 2]:
        m = labels == cls
        print(
            f"  Class {cls}: {int(np.sum(m))} windows | "
            f"{len(np.unique(bids[m]))} physical bearing groups | "
            f"{len(np.unique(rids[m]))} recordings"
        )
    # Verify Protocol A2 split across all 5 locked seeds
    for seed in [42, 1042, 2042, 3042, 4042]:
        tr, va, te = create_protocol_splits(labels, bids, rids, protocol="A2", seed=seed)
        assert len(set(bids[tr]).intersection(set(bids[te]))) == 0
        assert len(set(rids[tr]).intersection(set(rids[te]))) == 0
    print(f"  Verified Protocol A2 zero bearing/recording overlap across all 5 seeds for {name}!")
    return data


def main():
    prepare_one("CWRU", load_cwru_recordings, RAW_DIR / "cwru")
    prepare_one("HUST", load_hust_recordings, RAW_DIR / "hust")
    pu_ext = RAW_DIR / "paderborn" / "extracted"
    if pu_ext.exists() and len(list(pu_ext.rglob("*.mat"))) >= 17 * 20:
        prepare_one("Paderborn", load_paderborn_recordings, pu_ext)
    else:
        print("[Info] Paderborn extraction not yet complete; will cache once download finishes.")


if __name__ == "__main__":
    main()

