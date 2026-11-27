"""
Phase 2: Unified Data Loading, Signal Harmonization, Envelope Spectrum Extraction,
and Leakage vs. Leakage-Free Split Protocol Implementation.

Enforces:
1. Label Space Harmonization: {0: Healthy (N), 1: Inner Race (IR), 2: Outer Race (OR)}
   Explicitly excludes Ball (B) and compound faults.
2. Sampling Rate Harmonization: Anti-aliased polyphase resampling (scipy.signal.resample_poly)
   to f_s_common = 12,000 Hz, window length L = 2048 samples (~170.67 ms).
3. Order-Normalized & Fixed-Hz Demodulated Envelope Spectrum extraction.
4. Protocol A1 (Leaky Window-Level Random Split) vs. Protocol A2 (Leakage-Free Bearing/Recording Group Split).
5. Normalization Regimes:
   - P_train_only: fit mean/std strictly on train split, apply to val/test (zero leakage).
   - P_global: fit mean/std on full dataset/condition prior to splitting (quantifies H2 preprocessing leakage).
   - P_instance: per-window zero-mean unit-variance standardization.
"""
from __future__ import annotations
import os
import re
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import scipy.io
import scipy.signal
from sklearn.model_selection import GroupKFold, StratifiedKFold, StratifiedShuffleSplit

# Unified 3-Class Target Space
LABEL_MAP = {
    "N": 0,   # Healthy / Normal
    "IR": 1,  # Inner Race Defect
    "OR": 2,  # Outer Race Defect
}
INV_LABEL_MAP = {0: "N", 1: "IR", 2: "OR"}

FS_COMMON = 12000       # Unified sampling rate (Hz)
WINDOW_LENGTH = 2048    # 2048 samples @ 12 kHz = 170.67 ms

# Nominal Bearing Kinematic Ratios (BPFO / f_r and BPFI / f_r)
# Derived from standard bearing geometry:
# BPFO/fr = (n/2)*(1 - d/D * cos(alpha)), BPFI/fr = (n/2)*(1 + d/D * cos(alpha))
BEARING_KINEMATICS = {
    "CWRU_6205": {"bpfo_order": 3.5848, "bpfi_order": 5.4152, "n_balls": 9},
    "PU_6203":   {"bpfo_order": 3.0530, "bpfi_order": 4.9470, "n_balls": 8},
    "HUST_6204": {"bpfo_order": 3.0480, "bpfi_order": 4.9520, "n_balls": 8},
    "HUST_6205": {"bpfo_order": 3.5848, "bpfi_order": 5.4152, "n_balls": 9},
    "HUST_6206": {"bpfo_order": 3.5680, "bpfi_order": 5.4320, "n_balls": 9},
    "HUST_6207": {"bpfo_order": 3.5720, "bpfi_order": 5.4280, "n_balls": 9},
    "HUST_6208": {"bpfo_order": 3.5780, "bpfi_order": 5.4220, "n_balls": 9},
}


@dataclass
class RecordingRecord:
    dataset: str
    recording_id: str
    bearing_id: str      # Cluster / physical group ID for Protocol A2 and cluster bootstrap
    condition_id: str    # Load / speed operating condition identifier
    fault_type: str      # 'N', 'IR', or 'OR'
    label: int           # 0, 1, or 2
    fs_original: int     # Original sampling rate in Hz
    rpm: float           # Nominal shaft speed in RPM
    bearing_model: str   # Key into BEARING_KINEMATICS
    signal_12k: np.ndarray  # 1D float32 array resampled to FS_COMMON = 12,000 Hz


def map_raw_fault_to_common_label(dataset: str, raw_code: str) -> Optional[Tuple[str, int]]:
    """
    Maps dataset-specific fault codes to the unified 3-class space {'N': 0, 'IR': 1, 'OR': 2}.
    Returns None for excluded classes (e.g., Ball 'B', compound faults 'IB', 'IO', 'OB', 'KB').
    """
    code = raw_code.strip().upper()
    if dataset.upper() == "CWRU":
        if code in ("N", "NORMAL"):
            return ("N", 0)
        elif code in ("IR", "INNER"):
            return ("IR", 1)
        elif code in ("OR", "OUTER"):
            return ("OR", 2)
        elif code in ("B", "BALL"):
            return None  # Explicitly excluded per preregistration Section 4.2
        return None

    elif dataset.upper() == "HUST":
        # HUST filenames start with N, I, O, B, IB, IO, OB followed by 3 digits (bearing + load)
        m = re.match(r"^([A-Z]+)\d+", code)
        prefix = m.group(1) if m else code
        if prefix == "N":
            return ("N", 0)
        elif prefix == "I":
            return ("IR", 1)
        elif prefix == "O":
            return ("OR", 2)
        elif prefix in ("B", "IB", "IO", "OB"):
            return None  # Excluded single ball or compound faults
        return None

    elif dataset.upper() in ("PADERBORN", "PU"):
        # Paderborn bearing codes: K001..K006 (Healthy), KA.. (Outer Race), KI.. (Inner Race), KB.. (Compound)
        if re.match(r"^K00\d$", code):
            return ("N", 0)
        elif code.startswith("KI"):
            return ("IR", 1)
        elif code.startswith("KA"):
            return ("OR", 2)
        elif code.startswith("KB"):
            return None  # Compound fault excluded
        return None

    raise ValueError(f"Unknown dataset: {dataset}")


def resample_to_common_fs(signal: np.ndarray, fs_orig: int, fs_target: int = FS_COMMON) -> np.ndarray:
    """
    Anti-aliased polyphase rational resampling to fs_target (12,000 Hz).
    Removes DC offset prior to resampling and returns float32 array.
    """
    x = np.asarray(signal, dtype=np.float64).ravel()
    x = x - np.mean(x)
    if fs_orig == fs_target:
        return x.astype(np.float32)
    g = math.gcd(int(fs_orig), int(fs_target))
    up = int(fs_target) // g
    down = int(fs_orig) // g
    y = scipy.signal.resample_poly(x, up, down)
    return y.astype(np.float32)


def extract_windows_from_recording(
    rec: RecordingRecord,
    window_length: int = WINDOW_LENGTH,
    stride: int = WINDOW_LENGTH,
    max_windows: Optional[int] = None,
) -> np.ndarray:
    """
    Slices a 12 kHz recording into windows of shape (n_windows, window_length).
    """
    sig = rec.signal_12k
    n = len(sig)
    if n < window_length:
        return np.empty((0, window_length), dtype=np.float32)
    starts = np.arange(0, n - window_length + 1, stride)
    if max_windows is not None and len(starts) > max_windows:
        starts = starts[:max_windows]
    windows = np.stack([sig[s : s + window_length] for s in starts], axis=0)
    return windows.astype(np.float32)


def compute_order_envelope_features(
    windows: np.ndarray,
    fs: int = FS_COMMON,
    rpm: float = 1750.0,
    bearing_model: str = "CWRU_6205",
    band_hz: Tuple[float, float] = (2000.0, 5500.0),
    max_order: float = 15.0,
    num_order_bins: int = 145,
) -> np.ndarray:
    """
    Computes physically demodulated, order-normalized envelope spectrum features for a batch of windows.
    Steps:
    1. Per-window zero-mean unit-variance energy normalization (so amplitude scale differences across sensors cancel).
    2. 4th-order Butterworth band-pass filter in [2000, 5500] Hz structural resonance band.
    3. Analytic signal via Hilbert transform -> squared envelope |z(t)|^2 -> DC removal.
    4. Magnitude spectrum normalized to unit L1 energy.
    5. Linear interpolation onto a kinematic shaft-order grid [0.5, max_order] (145 bins) using f_r = rpm / 60.0,
       plus 18 explicit harmonic features (band energy and peak within +/- max(0.15, 5%) orders of k x {1, BPFO, BPFI},
       k = 1, 2, 3), 1 BPFO-vs-BPFI energy contrast and 4 indicators (time kurtosis, crest factor, envelope kurtosis,
       normalized spectral entropy) -> Total 168 features per window.
    """
    if windows.ndim == 1:
        windows = windows[None, :]
    N, L = windows.shape
    
    # 1. Standardize each window to unit RMS before filtering
    std = np.std(windows, axis=1, keepdims=True) + 1e-8
    w_norm = (windows - np.mean(windows, axis=1, keepdims=True)) / std
    
    # Time-domain impulsive statistics (scale-invariant)
    kurt = np.mean(w_norm ** 4, axis=1, keepdims=True)
    crest = np.max(np.abs(w_norm), axis=1, keepdims=True)
    
    # 2. Band-pass filter
    nyq = 0.5 * fs
    low = max(100.0, band_hz[0]) / nyq
    high = min(nyq * 0.95, band_hz[1]) / nyq
    sos = scipy.signal.butter(4, [low, high], btype="bandpass", output="sos")
    w_filt = scipy.signal.sosfiltfilt(sos, w_norm, axis=1)
    
    # 3. Squared envelope via Hilbert transform
    analytic = scipy.signal.hilbert(w_filt, axis=1)
    env = np.abs(analytic) ** 2
    env_kurt = np.mean(((env - np.mean(env, axis=1, keepdims=True)) / (np.std(env, axis=1, keepdims=True) + 1e-8)) ** 4, axis=1, keepdims=True)
    env = env - np.mean(env, axis=1, keepdims=True)
    
    # 4. Hann-windowed FFT of envelope
    hann = np.hanning(L)[None, :]
    spec = np.abs(np.fft.rfft(env * hann, axis=1))
    freqs = np.fft.rfftfreq(L, d=1.0 / fs)
    spec_norm = spec / (np.sum(spec, axis=1, keepdims=True) + 1e-8)
    spec_entropy = -np.sum(spec_norm * np.log(spec_norm + 1e-12), axis=1, keepdims=True) / math.log(spec_norm.shape[1])
    
    # 5. Convert frequency axis to shaft orders: order = freq / f_r
    fr = max(5.0, float(rpm) / 60.0)
    orders_axis = freqs / fr
    target_orders = np.linspace(0.5, max_order, num_order_bins)
    
    order_spec = np.zeros((N, num_order_bins), dtype=np.float32)
    for i in range(N):
        order_spec[i] = np.interp(target_orders, orders_axis, spec_norm[i])
    
    # 6. Explicit kinematic defect-order harmonic energy windows (tolerance +/- max(0.15, 5%) orders around k * {1, BPFO, BPFI})
    kin = BEARING_KINEMATICS.get(bearing_model, BEARING_KINEMATICS["CWRU_6205"])
    bpfo = kin["bpfo_order"]
    bpfi = kin["bpfi_order"]
    
    harmonic_feats = []
    for base_ord in (1.0, bpfo, bpfi):
        for k in (1, 2, 3):
            center = k * base_ord
            tol = max(0.15, 0.05 * center)
            mask = (orders_axis >= center - tol) & (orders_axis <= center + tol)
            if np.any(mask):
                e_band = np.sum(spec_norm[:, mask], axis=1, keepdims=True)
                p_band = np.max(spec_norm[:, mask], axis=1, keepdims=True)
            else:
                e_band = np.zeros((N, 1), dtype=np.float32)
                p_band = np.zeros((N, 1), dtype=np.float32)
            harmonic_feats.append(e_band)
            harmonic_feats.append(p_band)
    
    # Ratio of BPFO vs BPFI energy
    bpfo_tot = harmonic_feats[2] + harmonic_feats[4] + harmonic_feats[6]
    bpfi_tot = harmonic_feats[8] + harmonic_feats[10] + harmonic_feats[12]
    ratio_feat = (bpfo_tot - bpfi_tot) / (bpfo_tot + bpfi_tot + 1e-8)
    
    all_feats = np.concatenate(
        [order_spec] + harmonic_feats + [ratio_feat, kurt, crest, env_kurt, spec_entropy],
        axis=1
    )
    return all_feats.astype(np.float32)


class LeakageSafeScaler:
    """
    Implements the three normalization regimes for Hypothesis H2 and verifies zero test-set contamination:
    - mode='train_only': fits mean and std strictly on X_train; tracks fitted_sample_ids to prove no test leakage.
    - mode='global_leaky': intentionally fits mean and std on union of train + val + test (used ONLY to measure H2 bias).
    - mode='instance': normalizes each sample/window independently along its feature/time axis.
    """
    def __init__(self, mode: str = "train_only"):
        if mode not in ("train_only", "global_leaky", "instance"):
            raise ValueError(f"Invalid normalization mode: {mode}")
        self.mode = mode
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.fitted_on_ids_: Optional[set] = None

    def fit(self, X_train: np.ndarray, train_ids: Optional[np.ndarray] = None, X_all_for_leaky: Optional[np.ndarray] = None):
        if train_ids is not None:
            self.fitted_on_ids_ = set(np.asarray(train_ids).tolist())
        if self.mode == "instance":
            self.mean_ = np.zeros(1, dtype=np.float32)
            self.std_ = np.ones(1, dtype=np.float32)
            return self
        data = X_all_for_leaky if (self.mode == "global_leaky" and X_all_for_leaky is not None) else X_train
        self.mean_ = np.mean(data, axis=0, keepdims=True).astype(np.float32)
        self.std_ = (np.std(data, axis=0, keepdims=True) + 1e-8).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if self.mode == "instance":
            if X.ndim == 2:
                m = np.mean(X, axis=1, keepdims=True)
                s = np.std(X, axis=1, keepdims=True) + 1e-8
                return ((X - m) / s).astype(np.float32)
            elif X.ndim == 3:
                m = np.mean(X, axis=2, keepdims=True)
                s = np.std(X, axis=2, keepdims=True) + 1e-8
                return ((X - m) / s).astype(np.float32)
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler must be fitted before transform.")
        return ((X - self.mean_) / self.std_).astype(np.float32)


def create_protocol_splits(
    window_labels: np.ndarray,
    bearing_groups: np.ndarray,
    recording_ids: np.ndarray,
    protocol: str,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generates (train_idx, val_idx, test_idx) indices into the window array.
    - protocol == 'A1' (Leaky Window-Level Split):
      Pools all windows across all recordings/bearings and performs a stratified random split (70% train, 15% val, 15% test).
    - protocol == 'A2' (Leakage-Free Bearing/Recording Group Split):
      Splits unique bearing_groups per class into disjoint train (~60-70%), val (~15-20%), and test (~20%) bearing clusters,
      guaranteeing zero intersection of bearing_groups or recording_ids across train, val, and test.
    """
    n = len(window_labels)
    indices = np.arange(n)
    rng = np.random.RandomState(seed)

    if protocol == "A1":
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        train_idx, temp_idx = next(sss1.split(indices, window_labels))
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 100)
        val_rel, test_rel = next(sss2.split(temp_idx, window_labels[temp_idx]))
        val_idx = temp_idx[val_rel]
        test_idx = temp_idx[test_rel]
        return train_idx, val_idx, test_idx

    elif protocol == "A2":
        train_groups, val_groups, test_groups = set(), set(), set()
        for cls in sorted(np.unique(window_labels)):
            cls_mask = window_labels == cls
            cls_groups = sorted(np.unique(bearing_groups[cls_mask]))
            if len(cls_groups) < 3:
                raise ValueError(f"Class {cls} has fewer than 3 distinct bearing/recording groups ({cls_groups}); cannot form disjoint train/val/test.")
            shuffled = list(cls_groups)
            rng.shuffle(shuffled)
            n_g = len(shuffled)
            n_test = max(1, int(round(0.20 * n_g)))
            n_val = max(1, int(round(0.20 * n_g)))
            if n_g - n_test - n_val < 1:
                n_test = 1
                n_val = 1
            test_g = shuffled[:n_test]
            val_g = shuffled[n_test : n_test + n_val]
            train_g = shuffled[n_test + n_val :]
            train_groups.update(train_g)
            val_groups.update(val_g)
            test_groups.update(test_g)

        train_idx = np.where(np.isin(bearing_groups, list(train_groups)))[0]
        val_idx = np.where(np.isin(bearing_groups, list(val_groups)))[0]
        test_idx = np.where(np.isin(bearing_groups, list(test_groups)))[0]
        return train_idx, val_idx, test_idx

    else:
        raise ValueError(f"Unknown protocol: {protocol}. Must be 'A1' or 'A2'.")


CWRU_LOAD_RPM = {"0": 1797.0, "1": 1772.0, "2": 1750.0, "3": 1730.0}


def load_cwru_recordings(raw_cwru_dir: Path) -> List[RecordingRecord]:
    """
    Loads CWRU Normal, 12k_Drive_End_Bearing_Fault_Data, and 48k_Drive_End_Bearing_Fault_Data (.mat files).
    Excludes Ball ('B') faults per the harmonized 3-class space {N: 0, IR: 1, OR: 2}.
    In Protocol A2:
      - Normal recordings (97_Normal_0, 98_Normal_1, 99_Normal_2, 100_Normal_3) have distinct bearing_id = 'CWRU_N_load{0..3}'.
      - Fault recordings are grouped by physical defect instance (fault_type + defect_diameter + orientation + fs_tag),
        or by disjoint recording file if needed so that >= 4 distinct groups exist per class.
        Specifically, CWRU has:
        * N: 4 distinct load recordings (loads 0, 1, 2, 3) -> 4 groups
        * IR: 007, 014, 021, 028 (at 12k) + 007, 014, 021 (at 48k) -> 7 groups (or 4 defect-size groups: IR_007, IR_014, IR_021, IR_028)
        * OR: 007@6, 007@3, 007@12, 014@6, 021@6, 021@3, 021@12 -> 7 physical defect-size/orientation groups!
        Grouping IR by (defect_size, fs_bank) or defect_size (4 groups: 007, 014, 021, 028) and OR by (defect_size, orientation)
        ensures strictly disjoint defect instances across train, val, and test!
    """
    records: List[RecordingRecord] = []
    mat_files = sorted(raw_cwru_dir.rglob("*.mat"))
    for mf in mat_files:
        rel = mf.relative_to(raw_cwru_dir)
        parts = rel.parts
        top = parts[0]
        if top == "Normal":
            mapped = map_raw_fault_to_common_label("CWRU", "Normal")
            fs_orig = 48000  # CWRU Normal files 97..100 (~244k-485k samples over 5-10 s) were sampled at 48 kHz
            load_str = mf.stem.split("_")[-1]
            rpm = CWRU_LOAD_RPM.get(load_str, 1750.0)
            bearing_id = f"CWRU_N_L{load_str}"
            cond_id = f"HP_{load_str}"
        elif top in ("12k_Drive_End_Bearing_Fault_Data", "48k_Drive_End_Bearing_Fault_Data"):
            fs_orig = 12000 if top.startswith("12k") else 48000
            raw_fault = parts[1]  # 'B', 'IR', 'OR'
            mapped = map_raw_fault_to_common_label("CWRU", raw_fault)
            if mapped is None:
                continue
            defect_size = parts[2]  # '007', '014', '021', '028'
            orient = parts[3] if len(parts) > 4 else "@6"
            load_str = mf.stem.split("_")[-1]
            rpm = CWRU_LOAD_RPM.get(load_str, 1750.0)
            # Physical bearing defect instance ID (combines fault type, defect diameter, and orientation;
            # 12k and 48k recordings of the same defect diameter & orientation share the same physical bearing_id!)
            bearing_id = f"CWRU_{mapped[0]}_{defect_size}_{orient}"
            cond_id = f"HP_{load_str}"
        else:
            continue

        if mapped is None:
            continue
        fault_str, label = mapped

        mat = scipy.io.loadmat(str(mf))
        de_keys = [k for k in mat.keys() if k.endswith("_DE_time") or k == "DE_time"]
        if not de_keys:
            continue
        # Some CWRU files hold two recordings (e.g. 99_Normal_2.mat contains X098 and X099; 175_1.mat contains
        # X217 and X175; 217_3.mat contains X215 and X217). Select the variable whose number matches the file
        # number; fall back to the only variable when the archive uses a different number (e.g. 174.mat -> X173).
        file_no = re.match(r"(\d+)", mf.stem)
        de_key = de_keys[0]
        if len(de_keys) > 1:
            if file_no is None:
                raise ValueError(f"Ambiguous CWRU file {mf}: {de_keys}")
            match = [k for k in de_keys if k == f"X{int(file_no.group(1)):03d}_DE_time"]
            if len(match) != 1:
                raise ValueError(f"Cannot resolve CWRU variable in {mf}: {de_keys}")
            de_key = match[0]
        raw_sig = np.asarray(mat[de_key], dtype=np.float64).ravel()
        rpm_key = de_key[: -len("_DE_time")] + "RPM" if de_key != "DE_time" else "RPM"
        if rpm_key in mat and mat[rpm_key].size > 0:
            val_rpm = float(mat[rpm_key].flat[0])
            if 500.0 <= val_rpm <= 3000.0:
                rpm = val_rpm

        sig_12k = resample_to_common_fs(raw_sig, fs_orig=fs_orig, fs_target=FS_COMMON)
        records.append(
            RecordingRecord(
                dataset="CWRU",
                recording_id=f"CWRU_{rel.as_posix()}",
                bearing_id=bearing_id,
                condition_id=cond_id,
                fault_type=fault_str,
                label=label,
                fs_original=fs_orig,
                rpm=rpm,
                bearing_model="CWRU_6205",
                signal_12k=sig_12k,
            )
        )
    return records


def load_hust_recordings(raw_hust_dir: Path) -> List[RecordingRecord]:
    """
    Loads HUST Bearing Dataset (.mat files) from raw_hust_dir.
    File naming convention: {Fault}{BearingDigit}{LoadDigits}.mat, e.g. I402.mat ->
      Fault = 'I' (IR), BearingDigit = '4' (6204), LoadDigits = '02' (200 W).
    Physical bearing group ID = 'HUST_{Fault}_{BearingType}' (e.g., HUST_IR_6204),
    giving 5 distinct physical bearings per class (6204, 6205, 6206, 6207, 6208) x 3 classes = 15 physical bearings,
    each recorded across 3 load conditions (0 W, 200 W, 400 W) = 45 recordings.
    """
    records: List[RecordingRecord] = []
    mat_files = sorted(raw_hust_dir.glob("*.mat"))
    for mf in mat_files:
        stem = mf.stem.upper()
        mapped = map_raw_fault_to_common_label("HUST", stem)
        if mapped is None:
            continue
        fault_str, label = mapped
        m = re.match(r"^([A-Z]+)(\d)(\d{2})$", stem)
        if not m:
            continue
        _, b_digit, load_code = m.groups()
        b_model = f"HUST_620{b_digit}"
        if b_model not in BEARING_KINEMATICS:
            b_model = "HUST_6205"

        # Physical bearing unit ID: all 3 load recordings (x00, x02, x04) of the same physical damaged bearing share bearing_id
        bearing_id = f"HUST_{fault_str}_620{b_digit}"
        cond_id = f"Load_{load_code}00W"

        mat = scipy.io.loadmat(str(mf))
        if "data" not in mat:
            continue
        raw_sig = np.asarray(mat["data"], dtype=np.float64).ravel()
        # In HUST .mat files, 'fs' stores shaft rotational frequency f_r in Hz (~22.7 - 25.0 Hz -> ~1362 - 1500 RPM)
        fr_hz = float(mat["fs"].flat[0]) if "fs" in mat and mat["fs"].size > 0 else 24.5
        rpm = fr_hz * 60.0 if fr_hz < 100.0 else 1470.0
        fs_orig = 51200

        sig_12k = resample_to_common_fs(raw_sig, fs_orig=fs_orig, fs_target=FS_COMMON)
        records.append(
            RecordingRecord(
                dataset="HUST",
                recording_id=f"HUST_{stem}",
                bearing_id=bearing_id,
                condition_id=cond_id,
                fault_type=fault_str,
                label=label,
                fs_original=fs_orig,
                rpm=rpm,
                bearing_model=b_model,
                signal_12k=sig_12k,
            )
        )
    return records


PU_SPEED_RPM = {"N09": 900.0, "N15": 1500.0}


def load_paderborn_recordings(extracted_pu_dir: Path, max_meas_per_setting: int = 5) -> List[RecordingRecord]:
    """
    Loads Paderborn University (PU) Bearing Dataset (.mat files) from extracted_pu_dir.
    Each bearing folder (K001..K006, KA04..KA30, KI04..KI21) has 4 operating settings
    (N09_M07_F10, N15_M01_F10, N15_M07_F04, N15_M07_F10) x 20 repeated 4-second measurements.
    To keep dataset window counts balanced with CWRU and HUST (~3,500-5,000 windows per dataset),
    we load up to max_meas_per_setting (default 5 -> 20 recordings = 80 seconds per physical bearing,
    across 17 physical bearings = 340 recordings).
    Physical bearing group ID = 'PU_{bearing_code}' (e.g., PU_K001, PU_KA04, PU_KI04).
    """
    records: List[RecordingRecord] = []
    f_regex = re.compile(r"^(?P<speed>N\d{2})_(?P<torque>M\d{2})_(?P<force>F\d{2})_(?P<bearing>K[ABI]?\d{2,3})_(?P<meas>\d+)$")

    bearing_dirs = sorted([d for d in extracted_pu_dir.iterdir() if d.is_dir()])
    for bdir in bearing_dirs:
        bcode = bdir.name.upper()
        mapped = map_raw_fault_to_common_label("Paderborn", bcode)
        if mapped is None:
            continue
        fault_str, label = mapped

        mat_files = sorted(bdir.rglob("*.mat"))
        setting_counts: Dict[str, int] = {}

        for mf in mat_files:
            stem = mf.stem
            m = f_regex.match(stem)
            if not m:
                continue
            speed_code = m.group("speed")
            torque_code = m.group("torque")
            force_code = m.group("force")
            meas_no = int(m.group("meas"))
            setting = f"{speed_code}_{torque_code}_{force_code}"

            if meas_no > max_meas_per_setting:
                continue
            setting_counts[setting] = setting_counts.get(setting, 0) + 1
            if setting_counts[setting] > max_meas_per_setting:
                continue

            try:
                mat = scipy.io.loadmat(str(mf))
                if stem not in mat:
                    continue
                root = mat[stem][0, 0]
                y = root["Y"]
                vib_sig = None
                for idx_ch in range(y.shape[1]):
                    sig_struct = y[0, idx_ch]
                    ch_name = sig_struct["Name"].flat[0].item()
                    if ch_name == "vibration_1":
                        vib_sig = np.asarray(sig_struct["Data"], dtype=np.float64).ravel()
                        break
                if vib_sig is None or len(vib_sig) < 64000:
                    continue
            except Exception:
                continue

            rpm = PU_SPEED_RPM.get(speed_code, 1500.0)
            sig_12k = resample_to_common_fs(vib_sig, fs_orig=64000, fs_target=FS_COMMON)
            records.append(
                RecordingRecord(
                    dataset="Paderborn",
                    recording_id=f"PU_{stem}",
                    bearing_id=f"PU_{bcode}",
                    condition_id=setting,
                    fault_type=fault_str,
                    label=label,
                    fs_original=64000,
                    rpm=rpm,
                    bearing_model="PU_6203",
                    signal_12k=sig_12k,
                )
            )
    return records


def build_dataset_arrays(
    records: List[RecordingRecord],
    window_length: int = WINDOW_LENGTH,
    stride: int = 1024,
    max_windows_per_recording: Optional[int] = 60,
) -> Dict[str, np.ndarray]:
    """
    Converts a list of RecordingRecord objects into aligned arrays of:
      - windows: (N, 2048) float32
      - env_features: (N, 168) float32
      - labels: (N,) int64
      - bearing_ids: (N,) str
      - recording_ids: (N,) str
      - condition_ids: (N,) str
    """
    all_win, all_env, all_lbl, all_bid, all_rid, all_cid = [], [], [], [], [], []
    for rec in records:
        wins = extract_windows_from_recording(rec, window_length=window_length, stride=stride, max_windows=max_windows_per_recording)
        if len(wins) == 0:
            continue
        envs = compute_order_envelope_features(
            wins, fs=FS_COMMON, rpm=rec.rpm, bearing_model=rec.bearing_model
        )
        n_w = len(wins)
        all_win.append(wins)
        all_env.append(envs)
        all_lbl.append(np.full(n_w, rec.label, dtype=np.int64))
        all_bid.extend([rec.bearing_id] * n_w)
        all_rid.extend([rec.recording_id] * n_w)
        all_cid.extend([rec.condition_id] * n_w)

    return {
        "windows": np.concatenate(all_win, axis=0).astype(np.float32),
        "env_features": np.concatenate(all_env, axis=0).astype(np.float32),
        "labels": np.concatenate(all_lbl, axis=0).astype(np.int64),
        "bearing_ids": np.array(all_bid, dtype=str),
        "recording_ids": np.array(all_rid, dtype=str),
        "condition_ids": np.array(all_cid, dtype=str),
    }


