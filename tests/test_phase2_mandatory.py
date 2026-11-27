"""
Mandatory Phase 2 Unit & Integrity Test Suite:
1. test_zero_bearing_and_recording_overlap: Verifies that Protocol A2 produces strictly disjoint
   train, validation, and test sets at both the physical bearing level and recording level.
2. test_normalization_strictly_from_train: Verifies that LeakageSafeScaler(mode='train_only')
   computes mean and standard deviation strictly from training indices and has zero dependence
   on validation or test data (changing test data to arbitrary extreme values does not alter scaler stats).
3. test_sampling_rate_and_order_transformation: Verifies anti-aliased polyphase resampling
   from 48 kHz, 51.2 kHz, and 64 kHz to 12 kHz preserves sinusoid/modulation frequencies without aliasing,
   and verifies that compute_order_envelope_features maps simulated fault impacts at BPFO/BPFI
   across different shaft speeds (RPM) onto the exact same shaft-order bins.
4. test_label_mapping_table_and_ball_fault_exclusion: Verifies exact 3-class mapping
   {N: 0, IR: 1, OR: 2} across CWRU, HUST, and Paderborn, and asserts that Ball (B) and compound
   faults (IB, IO, OB, KB) return None (excluded).
"""
import math
import numpy as np
import pytest

from bearing_leakage_audit.data_pipeline import (
    LABEL_MAP,
    FS_COMMON,
    WINDOW_LENGTH,
    BEARING_KINEMATICS,
    map_raw_fault_to_common_label,
    resample_to_common_fs,
    compute_order_envelope_features,
    LeakageSafeScaler,
    create_protocol_splits,
)


def test_label_mapping_table_and_ball_fault_exclusion():
    # 1. CWRU label checks
    assert map_raw_fault_to_common_label("CWRU", "Normal") == ("N", 0)
    assert map_raw_fault_to_common_label("CWRU", "IR") == ("IR", 1)
    assert map_raw_fault_to_common_label("CWRU", "OR") == ("OR", 2)
    assert map_raw_fault_to_common_label("CWRU", "B") is None
    assert map_raw_fault_to_common_label("CWRU", "Ball") is None

    # 2. HUST label checks (including ball & compound fault exclusion)
    for code in ["N400", "N502", "N804"]:
        assert map_raw_fault_to_common_label("HUST", code) == ("N", 0)
    for code in ["I400", "I602", "I804"]:
        assert map_raw_fault_to_common_label("HUST", code) == ("IR", 1)
    for code in ["O400", "O702", "O804"]:
        assert map_raw_fault_to_common_label("HUST", code) == ("OR", 2)
    for excluded_code in ["B500", "B804", "IB500", "IO402", "OB704"]:
        assert map_raw_fault_to_common_label("HUST", excluded_code) is None

    # 3. Paderborn label checks
    for code in ["K001", "K002", "K003", "K004", "K005", "K006"]:
        assert map_raw_fault_to_common_label("Paderborn", code) == ("N", 0)
    for code in ["KI04", "KI14", "KI16", "KI17", "KI18", "KI21", "KI01"]:
        assert map_raw_fault_to_common_label("Paderborn", code) == ("IR", 1)
    for code in ["KA04", "KA15", "KA16", "KA22", "KA30", "KA01"]:
        assert map_raw_fault_to_common_label("Paderborn", code) == ("OR", 2)
    for excluded_code in ["KB23", "KB24", "KB27"]:
        assert map_raw_fault_to_common_label("Paderborn", excluded_code) is None


def test_zero_bearing_and_recording_overlap():
    # Construct synthetic multi-bearing dataset with 6 bearings per class, 4 recordings per bearing, 10 windows per recording
    labels, bearings, recordings = [], [], []
    for cls in [0, 1, 2]:
        for b_idx in range(6):
            b_id = f"C{cls}_B{b_idx}"
            for r_idx in range(4):
                r_id = f"{b_id}_R{r_idx}"
                for _ in range(10):
                    labels.append(cls)
                    bearings.append(b_id)
                    recordings.append(r_id)

    labels = np.array(labels)
    bearings = np.array(bearings)
    recordings = np.array(recordings)

    for seed in [42, 1042, 2042, 3042, 4042]:
        tr, va, te = create_protocol_splits(labels, bearings, recordings, protocol="A2", seed=seed)
        # Disjoint indices
        assert len(set(tr).intersection(set(va))) == 0
        assert len(set(tr).intersection(set(te))) == 0
        assert len(set(va).intersection(set(te))) == 0
        # Strictly zero bearing overlap
        tr_b, va_b, te_b = set(bearings[tr]), set(bearings[va]), set(bearings[te])
        assert len(tr_b.intersection(va_b)) == 0, f"Train-Val bearing overlap: {tr_b.intersection(va_b)}"
        assert len(tr_b.intersection(te_b)) == 0, f"Train-Test bearing overlap: {tr_b.intersection(te_b)}"
        assert len(va_b.intersection(te_b)) == 0, f"Val-Test bearing overlap: {va_b.intersection(te_b)}"
        # Strictly zero recording overlap
        tr_r, va_r, te_r = set(recordings[tr]), set(recordings[va]), set(recordings[te])
        assert len(tr_r.intersection(va_r)) == 0
        assert len(tr_r.intersection(te_r)) == 0
        assert len(va_r.intersection(te_r)) == 0
        # Every class must be represented in train, val, and test
        assert set(labels[tr]) == {0, 1, 2}
        assert set(labels[va]) == {0, 1, 2}
        assert set(labels[te]) == {0, 1, 2}

        # Verify that leaky protocol A1 DOES have recording/bearing overlap (demonstrating the mechanism of H1)
        tr_a1, va_a1, te_a1 = create_protocol_splits(labels, bearings, recordings, protocol="A1", seed=seed)
        assert len(set(bearings[tr_a1]).intersection(set(bearings[te_a1]))) > 0


def test_normalization_strictly_from_train():
    rng = np.random.RandomState(42)
    X_train = rng.normal(loc=2.5, scale=1.5, size=(200, 32)).astype(np.float32)
    X_val = rng.normal(loc=10.0, scale=5.0, size=(50, 32)).astype(np.float32)
    X_test_1 = rng.normal(loc=-50.0, scale=20.0, size=(50, 32)).astype(np.float32)
    X_test_2 = rng.normal(loc=99999.0, scale=5000.0, size=(50, 32)).astype(np.float32)

    train_ids = np.arange(0, 200)
    test_ids = np.arange(250, 300)

    scaler1 = LeakageSafeScaler(mode="train_only").fit(X_train, train_ids=train_ids)
    scaler2 = LeakageSafeScaler(mode="train_only").fit(X_train, train_ids=train_ids)

    # Assert zero overlap between fitted_on_ids_ and test_ids
    assert len(scaler1.fitted_on_ids_.intersection(set(test_ids))) == 0

    # Assert exact match to sample statistics of X_train alone
    expected_mean = np.mean(X_train, axis=0, keepdims=True).astype(np.float32)
    expected_std = (np.std(X_train, axis=0, keepdims=True) + 1e-8).astype(np.float32)
    np.testing.assert_allclose(scaler1.mean_, expected_mean, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(scaler1.std_, expected_std, rtol=1e-6, atol=1e-6)

    # Assert transforming X_train is completely invariant to whatever X_test is used
    tr_norm_1 = scaler1.transform(X_train)
    _ = scaler1.transform(X_test_1)
    _ = scaler2.transform(X_test_2)
    tr_norm_2 = scaler2.transform(X_train)
    np.testing.assert_array_equal(tr_norm_1, tr_norm_2)


def test_sampling_rate_and_order_transformation():
    # 1. Test anti-aliased resampling from 48 kHz, 51.2 kHz, and 64 kHz to 12 kHz
    f_test = 430.0  # Hz (well within 12 kHz Nyquist of 6000 Hz)
    duration = 1.0  # second
    for fs_orig in [12000, 48000, 51200, 64000]:
        t = np.arange(int(fs_orig * duration)) / fs_orig
        sig = np.sin(2.0 * np.pi * f_test * t)
        res = resample_to_common_fs(sig, fs_orig=fs_orig, fs_target=FS_COMMON)
        assert len(res) == FS_COMMON
        freqs = np.fft.rfftfreq(len(res), d=1.0 / FS_COMMON)
        spec = np.abs(np.fft.rfft(res * np.hanning(len(res))))
        peak_freq = freqs[np.argmax(spec)]
        assert abs(peak_freq - f_test) <= 1.5, f"Peak freq {peak_freq} != {f_test} for fs_orig={fs_orig}"

    # 2. Test order-normalized envelope spectrum alignment across two different RPMs
    # Simulate an outer-race fault (order = 3.5848x shaft speed) modulating a 3500 Hz structural resonance carrier
    target_order = BEARING_KINEMATICS["CWRU_6205"]["bpfo_order"]  # ~3.5848
    t_win = np.arange(WINDOW_LENGTH) / FS_COMMON
    carrier = np.sin(2.0 * np.pi * 3500.0 * t_win)

    rpm_a = 1500.0  # f_r = 25 Hz -> fault freq = 89.62 Hz
    rpm_b = 1800.0  # f_r = 30 Hz -> fault freq = 107.54 Hz
    mod_a = (1.0 + 0.8 * np.cos(2.0 * np.pi * (target_order * (rpm_a / 60.0)) * t_win)) * carrier
    mod_b = (1.0 + 0.8 * np.cos(2.0 * np.pi * (target_order * (rpm_b / 60.0)) * t_win)) * carrier

    feats_a = compute_order_envelope_features(mod_a[None, :], fs=FS_COMMON, rpm=rpm_a, bearing_model="CWRU_6205")
    feats_b = compute_order_envelope_features(mod_b[None, :], fs=FS_COMMON, rpm=rpm_b, bearing_model="CWRU_6205")

    assert feats_a.shape == (1, 168)
    assert feats_b.shape == (1, 168)

    # First 145 features are the interpolated order spectrum on [0.5, 15.0] orders (step 0.1)
    order_grid = np.linspace(0.5, 15.0, 145)
    peak_order_a = order_grid[np.argmax(feats_a[0, :145])]
    peak_order_b = order_grid[np.argmax(feats_b[0, :145])]

    assert abs(peak_order_a - target_order) <= 0.25, f"Order peak A {peak_order_a} != {target_order}"
    assert abs(peak_order_b - target_order) <= 0.25, f"Order peak B {peak_order_b} != {target_order}"
    assert abs(peak_order_a - peak_order_b) <= 0.15, "Order normalization failed to align across speeds!"


def test_real_cached_datasets_integrity_and_zero_overlap():
    from pathlib import Path
    proc_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
    for ds_name in ["cwru", "hust", "paderborn"]:
        npz_path = proc_dir / f"{ds_name}_bundle.npz"
        if not npz_path.exists():
            continue
        b = dict(np.load(npz_path, allow_pickle=False))
        labels = b["labels"]
        bids = b["bearing_ids"]
        rids = b["recording_ids"]
        assert set(np.unique(labels)) == {0, 1, 2}, f"{ds_name} missing classes!"
        assert b["windows"].shape[1] == WINDOW_LENGTH
        assert b["env_features"].shape[1] == 168
        for seed in [42, 1042, 2042, 3042, 4042]:
            tr, va, te = create_protocol_splits(labels, bids, rids, protocol="A2", seed=seed)
            assert len(set(bids[tr]).intersection(set(bids[va]))) == 0
            assert len(set(bids[tr]).intersection(set(bids[te]))) == 0
            assert len(set(bids[va]).intersection(set(bids[te]))) == 0
            assert len(set(rids[tr]).intersection(set(rids[va]))) == 0
            assert len(set(rids[tr]).intersection(set(rids[te]))) == 0
            assert len(set(rids[va]).intersection(set(rids[te]))) == 0
            assert set(labels[tr]) == {0, 1, 2}
            assert set(labels[va]) == {0, 1, 2}
            assert set(labels[te]) == {0, 1, 2}


def test_early_stopping_validation_split_is_group_disjoint_in_a2():
    """
    Phase 3.5 Red-Team Audit 1(e): Explicitly verifies that the validation indices (va_idx)
    passed into train_and_predict_deep for early stopping and best-checkpoint selection under Protocol A2
    are 100% disjoint in both physical bearing_ids and recording_ids from both train_idx and test_idx
    across all 3 real datasets (CWRU, Paderborn, HUST) and all 5 seeds, and that LeakageSafeScaler
    never fits on validation or test samples.
    """
    from pathlib import Path
    proc_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
    for ds_name in ["cwru", "hust", "paderborn"]:
        npz_path = proc_dir / f"{ds_name}_bundle.npz"
        if not npz_path.exists():
            pytest.skip("processed bundles not built; run scripts/prepare_cached_datasets.py")
        b = dict(np.load(npz_path, allow_pickle=False))
        labels = b["labels"]
        bids = b["bearing_ids"]
        rids = b["recording_ids"]
        X = b["windows"]
        for seed in [42, 1042, 2042, 3042, 4042]:
            tr_idx, va_idx, te_idx = create_protocol_splits(labels, bids, rids, protocol="A2", seed=seed)
            # 1. Index disjointness
            assert len(set(tr_idx).intersection(set(va_idx))) == 0
            assert len(set(va_idx).intersection(set(te_idx))) == 0
            # 2. Physical bearing group disjointness for early-stopping validation set
            tr_bearings = set(bids[tr_idx])
            va_bearings = set(bids[va_idx])
            te_bearings = set(bids[te_idx])
            assert len(tr_bearings.intersection(va_bearings)) == 0, f"{ds_name} s={seed}: Train-Val bearing overlap!"
            assert len(va_bearings.intersection(te_bearings)) == 0, f"{ds_name} s={seed}: Val-Test bearing overlap!"
            assert len(tr_bearings.intersection(te_bearings)) == 0, f"{ds_name} s={seed}: Train-Test bearing overlap!"
            # 3. Recording ID disjointness for early-stopping validation set
            tr_recs = set(rids[tr_idx])
            va_recs = set(rids[va_idx])
            te_recs = set(rids[te_idx])
            assert len(tr_recs.intersection(va_recs)) == 0, f"{ds_name} s={seed}: Train-Val recording overlap!"
            assert len(va_recs.intersection(te_recs)) == 0, f"{ds_name} s={seed}: Val-Test recording overlap!"
            # 4. Verify scaler fitted on tr_idx has zero overlap with va_idx and te_idx
            scaler = LeakageSafeScaler(mode="train_only").fit(X[tr_idx], train_ids=tr_idx)
            assert len(scaler.fitted_on_ids_.intersection(set(va_idx))) == 0
            assert len(scaler.fitted_on_ids_.intersection(set(te_idx))) == 0




def test_no_duplicated_recording_content_in_cached_datasets():
    """Group/index disjointness cannot detect two recordings that carry the same signal (amendment_002 section 10:
    multi-variable CWRU .mat files once loaded the wrong variable). Every recording must have distinct content."""
    import hashlib
    from pathlib import Path
    proc_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
    for ds_name in ["cwru", "hust", "paderborn"]:
        npz_path = proc_dir / f"{ds_name}_bundle.npz"
        if not npz_path.exists():
            continue
        b = dict(np.load(npz_path, allow_pickle=False))
        rids, win = b["recording_ids"], b["windows"]
        seen = {}
        for r in np.unique(rids):
            first = win[np.where(rids == r)[0][0]]
            h = hashlib.sha256(np.ascontiguousarray(first).tobytes()).hexdigest()
            assert h not in seen, f"{ds_name}: recordings {seen.get(h)} and {r} have identical content"
            seen[h] = r
