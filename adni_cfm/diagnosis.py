"""Diagnosis helpers for ADNI categorical state evaluation and rollout."""

from __future__ import annotations

import numpy as np


DIAGNOSIS_FEATURE_NAME = "diagnosis"
DIAGNOSIS_CLASS_VALUES = np.asarray([0.0, 1.0, 2.0], dtype=np.float32)
DIAGNOSIS_CLASS_LABELS = ["CN/NL", "MCI", "Dementia/AD"]
DIAGNOSIS_PROB_COLS = ["p_CN_NL", "p_MCI", "p_Dementia_AD"]


def get_diagnosis_index(feature_names: list[str]) -> int:
    if DIAGNOSIS_FEATURE_NAME not in feature_names:
        raise ValueError(f"`{DIAGNOSIS_FEATURE_NAME}` is not present in {feature_names}.")
    return int(list(feature_names).index(DIAGNOSIS_FEATURE_NAME))


def coerce_diagnosis_values(values) -> np.ndarray:
    """Map ADNI diagnosis labels or numeric codes to 0, 1, 2."""

    arr = np.asarray(values)
    if np.issubdtype(arr.dtype, np.number):
        numeric = arr.astype(np.float32)
        if np.isfinite(numeric).all():
            rounded = np.rint(numeric).astype(np.int64)
            invalid = ~np.isin(rounded, [0, 1, 2])
            if invalid.any():
                raise ValueError(f"Invalid numeric diagnosis values: {numeric[invalid][:5]}.")
            return rounded.astype(np.float32)

    flat = arr.astype(str).reshape(-1)
    out = np.full(flat.shape, np.nan, dtype=np.float32)
    mapping = {
        "cn/nl": 0.0,
        "cn": 0.0,
        "nl": 0.0,
        "normal": 0.0,
        "0": 0.0,
        "0.0": 0.0,
        "mci": 1.0,
        "1": 1.0,
        "1.0": 1.0,
        "dementia": 2.0,
        "ad": 2.0,
        "dementia/ad": 2.0,
        "2": 2.0,
        "2.0": 2.0,
    }
    for i, value in enumerate(flat):
        key = str(value).strip().lower()
        if key not in mapping:
            raise ValueError(f"Invalid ADNI diagnosis value: {value!r}.")
        out[i] = mapping[key]
    return out.reshape(arr.shape).astype(np.float32)


def bin_diagnosis_values(values) -> np.ndarray:
    """Map continuous diagnosis values to class ids by fixed thresholds."""

    arr = np.asarray(values, dtype=np.float32)
    class_ids = np.full(arr.shape, -1, dtype=np.int64)
    finite = np.isfinite(arr)
    class_ids[finite & (arr < 0.5)] = 0
    class_ids[finite & (arr >= 0.5) & (arr < 1.5)] = 1
    class_ids[finite & (arr >= 1.5)] = 2
    return class_ids


def project_diagnosis_values(values) -> np.ndarray:
    """Project diagnosis values to exactly 0, 1, or 2."""

    class_ids = bin_diagnosis_values(values)
    out = np.asarray(values, dtype=np.float32).copy()
    valid = class_ids >= 0
    out[valid] = class_ids[valid].astype(np.float32)
    return out.astype(np.float32)


def diagnosis_probabilities_from_samples(sample_values) -> np.ndarray:
    """Convert generated diagnosis samples into empirical class probabilities."""

    samples = np.asarray(sample_values, dtype=np.float32)
    if samples.ndim == 1:
        samples = samples[None, :]
    if samples.ndim != 2:
        raise ValueError(f"Expected diagnosis samples with shape (n_rows, n_samples), got {samples.shape}.")

    class_ids = bin_diagnosis_values(samples)
    n_classes = len(DIAGNOSIS_CLASS_LABELS)
    probs = np.full((samples.shape[0], n_classes), np.nan, dtype=np.float32)
    for row_idx in range(samples.shape[0]):
        valid = class_ids[row_idx] >= 0
        n_valid = int(valid.sum())
        if n_valid == 0:
            continue
        counts = np.bincount(class_ids[row_idx, valid], minlength=n_classes)[:n_classes]
        probs[row_idx] = counts.astype(np.float32) / float(n_valid)
    return probs


def diagnosis_one_hot_from_value(value) -> np.ndarray:
    class_id = int(bin_diagnosis_values([value])[0])
    probs = np.full(len(DIAGNOSIS_CLASS_LABELS), np.nan, dtype=np.float32)
    if 0 <= class_id < len(DIAGNOSIS_CLASS_LABELS):
        probs[:] = 0.0
        probs[class_id] = 1.0
    return probs


def diagnosis_label_from_class(class_id) -> str:
    try:
        idx = int(class_id)
    except (TypeError, ValueError):
        return "Unknown"
    if 0 <= idx < len(DIAGNOSIS_CLASS_LABELS):
        return DIAGNOSIS_CLASS_LABELS[idx]
    return "Unknown"


def normalize_neg1_pos1_value(values, vmin, vmax):
    values = np.asarray(values, dtype=np.float32)
    denom = float(vmax) - float(vmin)
    if abs(denom) < 1e-12:
        return np.zeros_like(values, dtype=np.float32)
    return (2.0 * ((values - float(vmin)) / denom) - 1.0).astype(np.float32)


def unnormalize_neg1_pos1(values, vmin, vmax):
    values = np.asarray(values, dtype=np.float32)
    denom = float(vmax) - float(vmin)
    if abs(denom) < 1e-12:
        return np.full_like(values, fill_value=float(vmin), dtype=np.float32)
    return (((values + 1.0) / 2.0) * denom + float(vmin)).astype(np.float32)


def project_diagnosis_norm_to_classes(
    x_norm,
    feature_names: list[str],
    norm_stats: dict,
) -> np.ndarray:
    """Project normalized generated diagnosis to class-normalized values."""

    out = np.asarray(x_norm, dtype=np.float32).copy()
    idx = get_diagnosis_index(feature_names)
    fmin = float(norm_stats["x_feature_min"][DIAGNOSIS_FEATURE_NAME])
    fmax = float(norm_stats["x_feature_max"][DIAGNOSIS_FEATURE_NAME])
    diagnosis_true = unnormalize_neg1_pos1(out[..., idx], fmin, fmax)
    projected_true = project_diagnosis_values(diagnosis_true)
    out[..., idx] = normalize_neg1_pos1_value(projected_true, fmin, fmax)
    return out.astype(np.float32)
