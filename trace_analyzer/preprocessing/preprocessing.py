"""
Trace preprocessing functionality
Author: Charis Dimopoulos
Created: 2024-07-11
Modified: 2024-07-12
"""

import os
import time
import csv
import multiprocessing
from collections import Counter
from statistics import mean

import numpy as np
import scipy.io
import mat73
import h5py
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.stats import kurtosis
from scipy.fftpack import dct
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from trace_analyzer.core.logging_utils import setup_logger

logger = setup_logger(__name__)


# -----------------------------
# Feature Computation
# -----------------------------
def compute_abs_mean(trace): return mean(abs(trace))
def compute_kurtosis(trace): return kurtosis(trace)
def compute_kurtosis_freq(trace): return kurtosis(abs(np.fft.rfft(trace)))
def compute_median(trace): return np.median(trace)
def compute_median_freq(trace): return np.median(abs(np.fft.rfft(trace)))

def compute_cepstrum(trace):
    powerspectrum = np.abs(np.fft.fft(trace)) ** 2
    cepstrum = np.fft.ifft(np.log(powerspectrum))
    return dct(cepstrum, 1)


# -----------------------------
# Data Loading
# -----------------------------
def loadmat_with_progress(filepath: str):
    """Load .mat file with a progress bar (simulated based on size)."""
    file_size = os.path.getsize(filepath) / (1024 * 1024)  # MB
    start_time = time.time()

    with tqdm(total=file_size, unit="MB", desc="Loading File", leave=False) as pbar:
        traces = mat73.loadmat(filepath)
        elapsed_time = time.time() - start_time
        pbar.update(file_size)  # mark complete

    logger.info(f"Loaded {filepath} in {elapsed_time:.2f}s")
    return traces


def _load_mat_any(filepath: str) -> dict:
    """Load a .mat file using mat73 when available, fallback to scipy for v7.2 and earlier."""
    try:
        data = mat73.loadmat(filepath)
        if isinstance(data, dict):
            return data
        return {"data": data}
    except Exception:
        data = scipy.io.loadmat(filepath, squeeze_me=True, struct_as_record=False)
        # Remove MATLAB metadata keys.
        return {k: v for k, v in data.items() if not k.startswith("__")}


def _get_mat_entry(data: dict, key: str):
    if key in data:
        return data[key]
    if len(data) == 1:
        _, root = next(iter(data.items()))
        if isinstance(root, dict) and key in root:
            return root[key]
        if hasattr(root, key):
            return getattr(root, key)
    return None


def _pick_first_available(data: dict, keys: list[str]):
    for key in keys:
        value = _get_mat_entry(data, key)
        if value is not None:
            return value, key
    return None, None


def _concat_traces(a, b):
    try:
        return np.concatenate([a, b], axis=0)
    except Exception:
        try:
            return list(a) + list(b)
        except Exception:
            return [a, b]


def _normalize_scalar_bits(bits) -> np.ndarray:
    """Coerce scalar bits into a 1D numeric array of 0/1 values."""
    arr = np.asarray(bits)
    if arr.dtype == object:
        flattened = []
        for item in arr.flatten():
            if isinstance(item, (list, tuple, np.ndarray)):
                if len(item) == 0:
                    flattened.append(0)
                else:
                    flattened.append(item[0])
            else:
                flattened.append(item)
        arr = np.asarray(flattened)
    arr = np.asarray(arr).squeeze()
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    return arr


# -----------------------------
# Feature Extraction
# -----------------------------
def compute_features(feature_filepath: str, trace_file: str, scalar_key="scalar_bits", split_key="traces_fixed_split_in_bits"):
    """Compute features from split traces and save them to CSV."""

    logger.info("Loading split traces...")
    traces_data = _load_mat_any(trace_file)
    split_traces = _get_mat_entry(traces_data, split_key)
    if split_traces is None:
        raise KeyError(
            f"Missing '{split_key}' in {trace_file}. Available keys: {list(traces_data.keys())}"
        )

    scalar_bits = _get_mat_entry(traces_data, scalar_key)
    if scalar_bits is None:
        scalar_bits, _ = _pick_first_available(traces_data, ["scalar_bits", "scalar"])
    if scalar_bits is None:
        raise KeyError(
            f"Missing '{scalar_key}' in {trace_file}. Available keys: {list(traces_data.keys())}"
        )

    scalar_bits_arr = []
    for i in range(0, len(split_traces)):
        logger.info(f"Scalar bits: {scalar_bits[i]}")
        if scalar_bits[i][0]:
            logger.info(f"Scalar bit is 1")
            scalar_bits_arr.append(1) 
        else:
            logger.info(f"Scalar bit is 0")
            scalar_bits_arr.append(0)

    logger.info(f"Scalar bits array: {len(scalar_bits_arr)}")
    # ----- Compute Features -----

    logger.info("----- Computing features -----")
    group_count = min(10, len(split_traces))
    traces_mean = []
    traces_kurtosis = []
    traces_kurtosis_freq = []
    traces_median = []
    traces_median_freq = []
    traces_cepstrum = []

    p = multiprocessing.Pool(12)
    for i in tqdm(range(group_count)):
        group = split_traces[i]
        group_size = len(group)
        if group_size == 0:
            continue
        group = group[:group_size]
        traces_mean.append(p.map(compute_abs_mean, group))
        traces_kurtosis.append(p.map(compute_kurtosis, group))
        traces_kurtosis_freq.append(p.map(compute_kurtosis_freq, group))
        traces_median.append(p.map(compute_median, group))
        traces_median_freq.append(p.map(compute_median_freq, group))
        # traces_cepstrum.append(p.map(compute_cepstrum, group))
    p.close()
    p.join()

    mean_flattened = []
    kurtosis_flattened = []
    kurtosis_freq_flattened = []
    median_flattened = []
    median_freq_flattened = []
    # cepstrum_flattened = []

    labels = []

    for i in range(0, len(traces_mean)):
        mean_flattened.extend(traces_mean[i])
        kurtosis_flattened.extend(traces_kurtosis[i])
        kurtosis_freq_flattened.extend(traces_kurtosis_freq[i])
        median_flattened.extend(traces_median[i])
        median_freq_flattened.extend(traces_median_freq[i])
        # cepstrum_flattened.extend(traces_cepstrum[i])
        # labels.extend(protected_scalar_bits)
        # labels.extend(scalar_bits)
        if len(scalar_bits_arr) < len(traces_mean[i]):
            repeats = int(np.ceil(len(traces_mean[i]) / len(scalar_bits_arr)))
            expanded = np.tile(scalar_bits_arr, repeats)[:len(traces_mean[i])]
        else:
            expanded = scalar_bits_arr[:len(traces_mean[i])]
        labels.extend(expanded)


    # ----- Generate CSV File of Features -----
    logger.info("Saving features to CSV...")
    csv_data = []
    csv_data.append(labels)
    csv_data.append(mean_flattened)
    csv_data.append(kurtosis_flattened)
    csv_data.append(kurtosis_freq_flattened)
    csv_data.append(median_flattened)
    csv_data.append(median_freq_flattened)
    # csv_data.append(cepstrum_flattened)
    zipped_csv = zip(*csv_data)

    with open(feature_filepath, "w", newline="") as f:
        writer = csv.writer(f, delimiter=",", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["Label", "Mean", "Kurtosis", "Kurtosis Freq", "Median", "Median Freq"])
        writer.writerows(zipped_csv)


def compute_features_from_h5(feature_filepath: str, trace_file: str):
    """Compute the same features as compute_features(), but from a universal-schema
    H5 trace file (capture/traces + target/labels) instead of the ECC-specific .mat format."""
    from trace_analyzer.utils.file_utils import load_h5_traces

    logger.info("Loading H5 traces...")
    traces, labels, _ = load_h5_traces(trace_file, require_labels=True)

    logger.info("----- Computing features -----")
    rows = []
    for trace, label in zip(traces, labels):
        rows.append([
            int(label),
            compute_abs_mean(trace),
            compute_kurtosis(trace),
            compute_kurtosis_freq(trace),
            compute_median(trace),
            compute_median_freq(trace),
        ])

    logger.info("Saving features to CSV...")
    with open(feature_filepath, "w", newline="") as f:
        writer = csv.writer(f, delimiter=",", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["Label", "Mean", "Kurtosis", "Kurtosis Freq", "Median", "Median Freq"])
        writer.writerows(rows)


# -----------------------------
# Scaling & Balancing
# -----------------------------
def scale_by_HW(traces, labels):
    """Scale traces by Hamming weight groups, return normalized traces, labels, and scaler params."""
    scaler = StandardScaler()
    all_traces, all_labels, scaler_params = [], [], {}

    for hw in np.unique(labels):
        hw_mask = labels == hw
        current_traces, current_labels = traces[hw_mask], labels[hw_mask]

        scaled = scaler.fit_transform(current_traces)
        all_traces.extend(scaled)
        all_labels.extend(current_labels)
        scaler_params[hw] = {"mean": scaler.mean_, "std": scaler.scale_}

    normalized = np.nan_to_num(np.array(all_traces, dtype=np.float64))
    return normalized, np.array(all_labels, dtype=np.int32), scaler_params


def scale_new_traces(new_traces, scaler_params):
    """Apply saved scaler params to new traces."""
    scaled = {}
    for hw, params in scaler_params.items():
        mean, std = params["mean"], params["std"]
        scaled[hw] = np.array([(t - mean) / std for t in new_traces])
    return scaled


def class_trimming(traces, labels):
    """Balance dataset with undersampling (keeps minorities intact)."""
    rus = RandomUnderSampler(sampling_strategy="not minority", random_state=42)
    return rus.fit_resample(traces, labels)


def class_smote(traces, labels):
    """Balance dataset with oversampling (SMOTE)."""
    class_counts = Counter(labels)
    max_samples = max(class_counts.values())
    smote = SMOTE(sampling_strategy={cls: max_samples for cls in class_counts})
    return smote.fit_resample(traces, labels)


# -----------------------------
# ECC & TVLA Preprocessing
# -----------------------------
def ecc_training_preprocess(dataset):
    # Expect: first column = label, next 5 columns = features (as produced by compute_features).
    # Be robust to NaN/inf/non-numeric values to avoid numpy/sklearn runtime warnings during CV.
    df = dataset.iloc[:, 0:6].copy()
    # Coerce everything to numeric; non-numeric becomes NaN.
    df = df.apply(lambda s: np.nan if s is None else s).apply(lambda col: col if col is not None else col)
    df = df.apply(lambda col: col)  # keep as DataFrame; placeholder for readability
    for c in df.columns:
        df[c] = np.asarray(df[c])
    # Replace +/-inf with NaN then drop invalid rows.
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    labels = df.iloc[:, 0].to_numpy()
    features = df.iloc[:, 1:6].to_numpy(dtype=np.float64)
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=0)
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test), y_train, y_test


def ttest_preprocess(dataset):
    df = dataset.iloc[:, 0:6].copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    labels = df.iloc[:, 0].to_numpy()
    features = df.iloc[:, 1:6].to_numpy(dtype=np.float64)
    return labels, features


def trace_splitting(trace_file: str, bit_len=32000, num_bits=233, key="A"):
    """Split full trace into bit-level subtraces."""
    logger.info("Loading full trace file...")
    full_trace = scipy.io.loadmat(trace_file)[key]

    logger.info("Splitting trace into bit-level subtraces...")
    cut_trace = full_trace[:bit_len * num_bits, :]

    plt.figure(figsize=(10, 6))
    plt.title(f"{num_bits}-bit ECC Scalar Multiplication")
    plt.plot(cut_trace)
    plt.show()

    logger.info("Trace splitting complete.")
    return cut_trace
