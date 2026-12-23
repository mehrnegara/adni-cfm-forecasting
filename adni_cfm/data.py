"""Leakage-safe loaders for the ADNI cohort files written by ``adni_cfm.cohort``.

The preprocessing pipeline already froze patient membership and created the
training/validation pairs.  This module never creates or modifies a split.
All normalization parameters are estimated from training pairs only. Model
coordinates use feature-specific transforms followed by min--max scaling;
reported normalized errors instead use direct raw-value min--max scaling.
"""

from __future__ import annotations

import hashlib
import json
import random
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    from .config import (
        ADNIConfig,
        BILATERAL_VOLUME_SOURCES,
        default_artifact_paths,
        default_dataset_dir,
        x_cols_for_volume_representation,
    )
    from .diagnosis import coerce_diagnosis_values
except ImportError:  # pragma: no cover - direct script usage
    from config import (
        ADNIConfig,
        BILATERAL_VOLUME_SOURCES,
        default_artifact_paths,
        default_dataset_dir,
        x_cols_for_volume_representation,
    )
    from diagnosis import coerce_diagnosis_values


@dataclass
class RolloutData:
    split_name: str
    processed_df: pd.DataFrame
    truth_norm: torch.Tensor
    truth_true: np.ndarray
    y_context: torch.Tensor
    observed_feature_mask: np.ndarray


@dataclass
class SplitData:
    split_name: str
    norm_stats: dict
    train_processed_df: pd.DataFrame
    validation_processed_df: pd.DataFrame
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_validation: torch.Tensor
    y_validation: torch.Tensor
    rollouts: dict[str, RolloutData]

    # Compatibility with model classes that name the validation tensors x_test/y_test.
    @property
    def x_test(self) -> torch.Tensor:
        return self.x_validation

    @property
    def y_test(self) -> torch.Tensor:
        return self.y_validation


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def minmax_to_neg1_pos1(series, vmin, vmax, col_name, split_name):
    series = pd.Series(series, copy=False)
    denom = float(vmax) - float(vmin)
    if abs(denom) < 1e-12:
        warnings.warn(f"{split_name}: column `{col_name}` has near-constant train range.")
        return pd.Series(np.zeros(len(series), dtype=np.float32), index=series.index)
    finite = np.isfinite(pd.to_numeric(series, errors="coerce"))
    out_of_range = finite & ((series < vmin) | (series > vmax))
    if out_of_range.any():
        warnings.warn(
            f"{split_name}: {int(out_of_range.sum())} values in `{col_name}` are "
            f"outside train range [{vmin:.6g}, {vmax:.6g}]."
        )
    return 2.0 * ((series - float(vmin)) / denom) - 1.0


def minmax_to_0_1(series, vmin, vmax, col_name, split_name):
    series = pd.Series(series, copy=False)
    denom = float(vmax) - float(vmin)
    if abs(denom) < 1e-12:
        warnings.warn(f"{split_name}: column `{col_name}` has near-constant train range.")
        return pd.Series(np.zeros(len(series), dtype=np.float32), index=series.index)
    finite = np.isfinite(pd.to_numeric(series, errors="coerce"))
    out_of_range = finite & ((series < vmin) | (series > vmax))
    if out_of_range.any():
        warnings.warn(
            f"{split_name}: {int(out_of_range.sum())} values in `{col_name}` are "
            f"outside train range [{vmin:.6g}, {vmax:.6g}]."
        )
    return (series - float(vmin)) / denom


def normalize_neg1_pos1_value(values, vmin, vmax):
    values = np.asarray(values, dtype=np.float32)
    denom = float(vmax) - float(vmin)
    if abs(denom) < 1e-12:
        return np.zeros_like(values, dtype=np.float32)
    return (2.0 * ((values - float(vmin)) / denom) - 1.0).astype(np.float32)


def normalize_0_1_value(values, vmin, vmax):
    values = np.asarray(values, dtype=np.float32)
    denom = float(vmax) - float(vmin)
    if abs(denom) < 1e-12:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - float(vmin)) / denom).astype(np.float32)


def unnormalize_neg1_pos1(values, vmin, vmax):
    values = np.asarray(values, dtype=np.float32)
    denom = float(vmax) - float(vmin)
    if abs(denom) < 1e-12:
        return np.full_like(values, float(vmin), dtype=np.float32)
    return (((values + 1.0) / 2.0) * denom + float(vmin)).astype(np.float32)


def softplus_np(values):
    values = np.asarray(values, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(values))) + np.maximum(values, 0.0)


def softplus_inverse_np(values, context: str = "softplus inverse"):
    values = np.asarray(values, dtype=np.float64)
    out = np.full_like(values, np.nan, dtype=np.float64)
    finite = np.isfinite(values)
    invalid = finite & (values <= 0.0)
    if invalid.any():
        raise ValueError(f"{context}: expected positive values; examples={values[invalid][:5]}.")
    small = finite & (values <= 20.0)
    large = finite & (values > 20.0)
    out[small] = np.log(np.expm1(values[small]))
    out[large] = values[large] + np.log1p(-np.exp(-values[large]))
    return out


def sigmoid_np(values):
    """Numerically stable logistic sigmoid that preserves NaNs."""

    values = np.asarray(values, dtype=np.float64)
    out = np.full_like(values, np.nan, dtype=np.float64)
    finite = np.isfinite(values)
    nonnegative = finite & (values >= 0.0)
    negative = finite & (values < 0.0)
    out[nonnegative] = 1.0 / (1.0 + np.exp(-values[nonnegative]))
    exp_values = np.exp(values[negative])
    out[negative] = exp_values / (1.0 + exp_values)
    return out


def x_feature_transform_specs(config: ADNIConfig) -> dict[str, dict]:
    configured = config.x_feature_transforms or {}
    specs = {}
    for feat in config.x_cols:
        raw = configured.get(feat, {"name": "identity"})
        raw = {"name": raw} if isinstance(raw, str) else dict(raw)
        name = str(raw.get("name", "identity")).strip().lower()
        eps = float(raw.get("epsilon", 0.0))
        if name not in {
            "identity", "softplus_shift", "softplus_lower_bound", "bounded_logit"
        }:
            raise ValueError(f"Unknown transform `{name}` for `{feat}`.")
        if name in {"softplus_shift", "softplus_lower_bound"} and eps <= 0:
            raise ValueError(f"Transform for `{feat}` requires a positive epsilon.")
        if name == "bounded_logit" and not 0.0 < eps < 0.5:
            raise ValueError(
                f"Bounded-logit transform for `{feat}` requires 0 < epsilon < 0.5."
            )
        lower = raw.get("lower")
        upper = raw.get("upper")
        if name == "bounded_logit":
            try:
                lower, upper = float(lower), float(upper)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Bounded-logit transform for `{feat}` requires finite lower/upper bounds."
                ) from exc
            if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
                raise ValueError(
                    f"Invalid bounded-logit support for `{feat}`: [{lower}, {upper}]."
                )
        specs[feat] = {
            "name": name,
            "epsilon": 0.0 if name == "identity" else eps,
            "clip_min": raw.get("clip_min"),
            "lower": lower if name == "bounded_logit" else None,
            "upper": upper if name == "bounded_logit" else None,
        }
    return specs


def transform_x_feature_values(values, feature_name: str, transform_specs: dict[str, dict]):
    values = np.asarray(values, dtype=np.float64)
    spec = transform_specs.get(feature_name, {"name": "identity", "epsilon": 0.0})
    name, eps = spec["name"], float(spec.get("epsilon", 0.0))
    if name == "identity":
        return values.astype(np.float32)
    if name == "softplus_shift":
        clip_min = spec.get("clip_min")
        finite = np.isfinite(values)
        if clip_min is not None and np.any(finite & (values < float(clip_min))):
            invalid = values[finite & (values < float(clip_min))]
            raise ValueError(
                f"{feature_name} softplus_shift: values must be at least "
                f"{float(clip_min):g}; examples={invalid[:5]}."
            )
        return softplus_inverse_np(values + eps, f"{feature_name} softplus_shift").astype(np.float32)
    if name == "softplus_lower_bound":
        return softplus_inverse_np(values - eps, f"{feature_name} softplus_lower_bound").astype(np.float32)
    if name == "bounded_logit":
        lower, upper = float(spec["lower"]), float(spec["upper"])
        finite = np.isfinite(values)
        outside = finite & ((values < lower) | (values > upper))
        if outside.any():
            raise ValueError(
                f"{feature_name} bounded_logit: values must be within [{lower}, {upper}]; "
                f"examples={values[outside][:5]}."
            )
        proportion = (values - lower) / (upper - lower)
        proportion[finite] = np.clip(proportion[finite], eps, 1.0 - eps)
        return (np.log(proportion) - np.log1p(-proportion)).astype(np.float32)
    raise ValueError(f"Unknown transform `{name}` for `{feature_name}`.")


def inverse_transform_x_feature_values(values, feature_name: str, transform_specs: dict[str, dict]):
    values = np.asarray(values, dtype=np.float64)
    spec = transform_specs.get(feature_name, {"name": "identity", "epsilon": 0.0})
    name, eps = spec["name"], float(spec.get("epsilon", 0.0))
    if name == "identity":
        out = values.astype(np.float32)
    elif name == "softplus_shift":
        out = (softplus_np(values) - eps).astype(np.float32)
    elif name == "softplus_lower_bound":
        out = (softplus_np(values) + eps).astype(np.float32)
    elif name == "bounded_logit":
        lower, upper = float(spec["lower"]), float(spec["upper"])
        out = (lower + (upper - lower) * sigmoid_np(values)).astype(np.float32)
    else:
        raise ValueError(f"Unknown transform `{name}` for `{feature_name}`.")
    if spec.get("clip_min") is not None:
        out = np.maximum(out, float(spec["clip_min"])).astype(np.float32)
    return out


def unnormalize_x_array(x_norm, feat_names, stats):
    x_true = np.asarray(x_norm, dtype=np.float32).copy()
    transforms = stats.get("x_feature_transform", {})
    for j, feat in enumerate(feat_names):
        model_values = unnormalize_neg1_pos1(
            x_true[..., j], stats["x_feature_min"][feat], stats["x_feature_max"][feat]
        )
        x_true[..., j] = inverse_transform_x_feature_values(model_values, feat, transforms)
    return x_true


def normalize_raw_x_array_for_evaluation(x_true, feat_names, stats):
    """Scale native feature values to a train-defined 0--1 evaluation domain.

    This is the reported evaluation space.  It is intentionally distinct from
    the nonlinear transformed/model-normalized space used for fitting and
    autoregression.  Values outside the training range are not clipped.
    """

    values = np.asarray(x_true, dtype=np.float32)
    if values.shape[-1] != len(feat_names):
        raise ValueError(
            f"Expected final state dimension {len(feat_names)}, got {values.shape[-1]}."
        )
    raw_min = stats.get("x_raw_feature_min")
    raw_max = stats.get("x_raw_feature_max")
    if raw_min is None or raw_max is None:
        raise KeyError(
            "norm_stats is missing x_raw_feature_min/x_raw_feature_max; "
            "regenerate forecasts with the current training-only normalization."
        )
    out = np.empty_like(values, dtype=np.float32)
    for j, feat in enumerate(feat_names):
        if feat not in raw_min or feat not in raw_max:
            raise KeyError(f"Raw evaluation range is missing feature `{feat}`.")
        vmin, vmax = float(raw_min[feat]), float(raw_max[feat])
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax - vmin < 1e-12:
            raise ValueError(
                f"Raw evaluation range for `{feat}` must be finite and non-constant; "
                f"found [{vmin}, {vmax}]."
            )
        out[..., j] = normalize_0_1_value(values[..., j], vmin, vmax)
    return out


EVALUATION_NORMALIZATION_CONTRACT = {
    "space": "raw native feature values after prediction inverse transform",
    "truth_source": "original observed raw values",
    "method": "train_raw_minmax",
    "range": [0.0, 1.0],
    "clipped": False,
    "fit_split": "train_only",
}


def verify_evaluation_normalization_artifacts(
    samples_true,
    truth_true,
    samples_evaluation_norm,
    truth_evaluation_norm,
    feat_names,
    stats,
    context: str = "forecast artifacts",
) -> None:
    """Fail if reported normalized arrays are not direct raw-value scaling.

    This guard prevents a stale model-space array (inverse-softplus/logit space)
    from being used as a reported error domain. Predictions are first expressed
    in native units; predictions and observed raw targets are then scaled with
    the same raw training minimum and maximum for each feature.
    """

    if stats.get("evaluation_normalization") != EVALUATION_NORMALIZATION_CONTRACT:
        raise ValueError(
            f"{context}: evaluation_normalization does not match the required "
            "direct raw-value, training-only min--max contract. Regenerate the "
            "forecast artifacts with the current pipeline."
        )
    saved_feature_order = stats.get("x_feature_order")
    if saved_feature_order is None or list(saved_feature_order) != list(feat_names):
        raise ValueError(
            f"{context}: feature order in norm_stats does not match the loaded arrays."
        )

    samples_true = np.asarray(samples_true, dtype=np.float32)
    truth_true = np.asarray(truth_true, dtype=np.float32)
    samples_evaluation_norm = np.asarray(samples_evaluation_norm, dtype=np.float32)
    truth_evaluation_norm = np.asarray(truth_evaluation_norm, dtype=np.float32)
    if samples_true.shape != samples_evaluation_norm.shape:
        raise ValueError(f"{context}: native and evaluation-normalized sample shapes differ.")
    if truth_true.shape != truth_evaluation_norm.shape:
        raise ValueError(f"{context}: native and evaluation-normalized truth shapes differ.")

    expected_samples = normalize_raw_x_array_for_evaluation(
        samples_true, feat_names, stats
    )
    expected_truth = normalize_raw_x_array_for_evaluation(
        truth_true, feat_names, stats
    )
    for label, observed_values, expected_values in (
        ("samples_evaluation_norm", samples_evaluation_norm, expected_samples),
        ("truth_evaluation_norm", truth_evaluation_norm, expected_truth),
    ):
        if not np.allclose(
            observed_values,
            expected_values,
            rtol=1e-6,
            atol=1e-6,
            equal_nan=True,
        ):
            finite = np.isfinite(observed_values) & np.isfinite(expected_values)
            max_error = (
                float(np.max(np.abs(observed_values[finite] - expected_values[finite])))
                if finite.any()
                else float("nan")
            )
            raise ValueError(
                f"{context}: {label} is not direct raw-value normalization "
                f"(maximum finite discrepancy={max_error:.6g}). Regenerate the "
                "forecast artifacts before evaluation."
            )


def _require_columns(df: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{label}: missing required columns: {missing}")


def _sex_to_label(values: pd.Series, label: str) -> pd.Series:
    mapping = {"male": 0.0, "m": 0.0, "female": 1.0, "f": 1.0}
    clean = values.astype(str).str.strip().str.lower()
    invalid = ~clean.isin(mapping)
    if invalid.any():
        raise ValueError(f"{label}: invalid sex values: {sorted(values[invalid].unique())}")
    return clean.map(mapping).astype(np.float32)


def _numeric_complete(df: pd.DataFrame, columns: list[str], label: str) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    bad = out[columns].isna().sum()
    if (bad > 0).any():
        raise ValueError(f"{label}: missing/non-numeric required data: {bad[bad > 0].to_dict()}")
    return out


def _materialize_bilateral_sum(
    frame: pd.DataFrame,
    target: str,
    sources: tuple[str, str],
    label: str,
    prefix: str = "",
    with_observed_flags: bool = False,
) -> None:
    """Sum a left/right pair in native units and reject asymmetric availability."""

    left_col, right_col = (f"{prefix}{source}" for source in sources)
    _require_columns(frame, [left_col, right_col], label)
    left = pd.to_numeric(frame[left_col], errors="coerce")
    right = pd.to_numeric(frame[right_col], errors="coerce")
    left_available = left.notna()
    right_available = right.notna()
    one_sided = left_available ^ right_available
    if one_sided.any():
        examples = frame.index[one_sided].tolist()[:5]
        raise ValueError(
            f"{label}: one-sided data cannot define `{prefix}{target}`; row examples={examples}."
        )
    frame[f"{prefix}{target}"] = left + right

    if not with_observed_flags:
        return
    left_flag_col, right_flag_col = (f"observed_{source}" for source in sources)
    _require_columns(frame, [left_flag_col, right_flag_col], label)
    left_flag = pd.to_numeric(frame[left_flag_col], errors="coerce").fillna(0).astype(bool)
    right_flag = pd.to_numeric(frame[right_flag_col], errors="coerce").fillna(0).astype(bool)
    mismatched_flags = left_flag ^ right_flag
    if mismatched_flags.any():
        examples = frame.index[mismatched_flags].tolist()[:5]
        raise ValueError(
            f"{label}: left/right observed flags disagree for `{target}`; row examples={examples}."
        )
    observed = left_flag & right_flag
    missing_observed_value = observed & ~(left_available & right_available)
    if missing_observed_value.any():
        examples = frame.index[missing_observed_value].tolist()[:5]
        raise ValueError(
            f"{label}: `{target}` is marked observed without both source values; "
            f"row examples={examples}."
        )
    frame[f"observed_{target}"] = observed.astype(np.int8)


def materialize_model_state_features(
    frames: dict[str, pd.DataFrame],
    config: ADNIConfig,
) -> None:
    """Create derived state columns required by the selected representation in memory."""

    representation = str(config.volume_representation).strip().lower()
    expected_x_cols = x_cols_for_volume_representation(representation)
    if list(config.x_cols) != expected_x_cols:
        raise ValueError(
            "config.x_cols does not match config.volume_representation: "
            f"expected {expected_x_cols}, found {list(config.x_cols)}."
        )
    if representation == "lateralized":
        return

    for target, sources in BILATERAL_VOLUME_SOURCES.items():
        for frame_name in ("train_pairs", "validation_pairs"):
            for prefix in ("previous_", "current_"):
                _materialize_bilateral_sum(
                    frames[frame_name], target, sources, frame_name, prefix=prefix
                )
        _materialize_bilateral_sum(
            frames["manifest"], target, sources, "split_manifest"
        )
        for split in ("validation", "test"):
            frame_name = f"{split}_events"
            if frame_name not in frames:
                continue
            _materialize_bilateral_sum(
                frames[frame_name],
                target,
                sources,
                f"{split}_rollout_events",
                with_observed_flags=True,
            )


def validate_cohort_artifacts(
    train_pairs: pd.DataFrame,
    validation_pairs: pd.DataFrame,
    manifest: pd.DataFrame,
    event_frames: dict[str, pd.DataFrame],
    config: ADNIConfig,
) -> None:
    state_pair_cols = [
        col for feat in config.x_cols for col in (f"previous_{feat}", f"current_{feat}")
    ]
    condition_cols = [
        config.amyloid_condition_col,
        config.icv_condition_col,
        "sex",
        "apoe4",
        "education_years",
    ]
    pair_required = [
        "patient_id", "split", "previous_state_date", "current_state_date",
        "delta_days", "previous_age", "current_age", *state_pair_cols, *condition_cols,
    ]
    for label, frame, expected in (
        ("train_pairs", train_pairs, "train"),
        ("validation_pairs", validation_pairs, "validation"),
    ):
        _require_columns(frame, pair_required, label)
        labels = set(frame["split"].dropna().astype(str))
        if labels != {expected}:
            raise ValueError(f"{label}: expected split={expected!r}, found {sorted(labels)}")
        if frame.duplicated(["patient_id", "previous_state_date", "current_state_date"]).any():
            raise ValueError(f"{label}: duplicate patient/date transition found.")
        delta = pd.to_numeric(frame["delta_days"], errors="coerce")
        if delta.isna().any() or (delta <= 0).any():
            raise ValueError(f"{label}: delta_days must be finite and strictly positive.")

    baseline_required = [
        "patient_id", "split", "baseline_state_date", "baseline_age", *config.x_cols,
        *condition_cols,
    ]
    _require_columns(manifest, baseline_required, "split_manifest")
    if manifest["patient_id"].duplicated().any():
        raise ValueError("split_manifest: patient_id must be unique.")
    allowed = {"train", "validation", "test"}
    found = set(manifest["split"].dropna().astype(str))
    if found != allowed:
        raise ValueError(f"split_manifest: expected {sorted(allowed)}, found {sorted(found)}")

    patient_sets = {
        split: set(manifest.loc[manifest["split"].eq(split), "patient_id"])
        for split in sorted(allowed)
    }
    if any(patient_sets[a] & patient_sets[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise RuntimeError("Patient overlap detected across frozen splits.")
    if not set(train_pairs["patient_id"]).issubset(patient_sets["train"]):
        raise RuntimeError("Training pairs contain a non-training patient.")
    if not set(validation_pairs["patient_id"]).issubset(patient_sets["validation"]):
        raise RuntimeError("Validation pairs contain a non-validation patient.")

    event_required = [
        "patient_id", "split", "event_date", "age", "days_since_baseline_state",
        *config.x_cols, *condition_cols,
        *[f"observed_{feat}" for feat in config.x_cols],
    ]
    for split, frame in event_frames.items():
        label = f"{split}_rollout_events"
        _require_columns(frame, event_required, label)
        if set(frame["split"].dropna().astype(str)) != {split}:
            raise ValueError(f"{label}: split label mismatch.")
        if not set(frame["patient_id"]).issubset(patient_sets[split]):
            raise RuntimeError(f"{label}: contains a patient outside frozen {split} split.")
        dates = pd.to_datetime(frame["event_date"], errors="coerce")
        elapsed = pd.to_numeric(frame["days_since_baseline_state"], errors="coerce")
        if dates.isna().any() or elapsed.isna().any() or (elapsed <= 0).any():
            raise ValueError(f"{label}: event dates/elapsed days must be valid and post-baseline.")
        mask = np.column_stack([
            pd.to_numeric(frame[f"observed_{feat}"], errors="coerce").fillna(0).astype(bool)
            & pd.to_numeric(frame[feat], errors="coerce").notna()
            for feat in config.x_cols
        ])
        if not mask.any(axis=1).all():
            raise ValueError(f"{label}: every row must contain at least one observed state feature.")


def _normalize_rollout_splits(rollout_splits) -> tuple[str, ...]:
    requested = tuple(dict.fromkeys(rollout_splits or ("validation", "test")))
    invalid = sorted(set(requested).difference({"validation", "test"}))
    if invalid or not requested:
        raise ValueError(
            "rollout_splits must contain one or both of 'validation' and 'test'; "
            f"found {list(requested)}."
        )
    return requested


def load_cohort_artifacts(
    dataset_dir: str | Path | None = None,
    rollout_splits=None,
):
    requested_splits = _normalize_rollout_splits(rollout_splits)
    data_dir = default_dataset_dir() if dataset_dir is None else Path(dataset_dir).expanduser().resolve()
    all_paths = default_artifact_paths() if dataset_dir is None else {
        "train_pairs": data_dir / "train_consecutive_pairs.csv",
        "validation_pairs": data_dir / "validation_consecutive_pairs.csv",
        "manifest": data_dir / "split_manifest.csv",
        "validation_events": data_dir / "validation_rollout_events.csv",
        "test_events": data_dir / "test_rollout_events.csv",
    }
    paths = {
        key: path
        for key, path in all_paths.items()
        if not key.endswith("_events") or key.removesuffix("_events") in requested_splits
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing cohort file(s): {missing}")
    frames = {name: pd.read_csv(path) for name, path in paths.items()}
    return frames, data_dir, paths


def build_norm_stats_from_train_pairs(
    train_pairs: pd.DataFrame,
    config: ADNIConfig,
    dataset_dir: Path,
) -> dict:
    transforms = x_feature_transform_specs(config)
    feature_min, feature_max = {}, {}
    raw_feature_min, raw_feature_max = {}, {}
    for feat in config.x_cols:
        values = np.concatenate([
            pd.to_numeric(train_pairs[f"previous_{feat}"], errors="coerce").to_numpy(float),
            pd.to_numeric(train_pairs[f"current_{feat}"], errors="coerce").to_numpy(float),
        ])
        if feat == config.diagnosis_col:
            values = coerce_diagnosis_values(values)
        if not np.isfinite(values).all():
            raise ValueError(f"train_pairs: non-finite values in raw state feature `{feat}`.")
        raw_feature_min[feat] = float(np.min(values))
        raw_feature_max[feat] = float(np.max(values))
        if raw_feature_max[feat] - raw_feature_min[feat] < 1e-12:
            raise ValueError(
                f"train_pairs: raw state feature `{feat}` has a constant range; "
                "min--max normalization and normalized evaluation are undefined."
            )
        model_values = transform_x_feature_values(values, feat, transforms)
        if not np.isfinite(model_values).all():
            raise ValueError(f"train_pairs: non-finite values in state feature `{feat}`.")
        feature_min[feat] = float(np.min(model_values))
        feature_max[feat] = float(np.max(model_values))
        if feature_max[feat] - feature_min[feat] < 1e-12:
            raise ValueError(
                f"train_pairs: transformed state feature `{feat}` has a constant range."
            )

    ranges = {}
    for output_name, source_col in (
        ("age_prev", "previous_age"),
        ("education_years", "education_years"),
        ("baseline_amyloid", config.amyloid_condition_col),
        ("baseline_icv", config.icv_condition_col),
        ("t_days", "delta_days"),
    ):
        values = pd.to_numeric(train_pairs[source_col], errors="coerce").to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f"train_pairs: non-finite values in `{source_col}`.")
        ranges[f"{output_name}_min"] = float(np.min(values))
        ranges[f"{output_name}_max"] = float(np.max(values))
        if ranges[f"{output_name}_max"] - ranges[f"{output_name}_min"] < 1e-12:
            raise ValueError(
                f"train_pairs: conditioning variable `{source_col}` has a constant "
                "range and cannot be min--max normalized."
            )

    transform_names = {spec["name"] for spec in transforms.values()}
    if "bounded_logit" in transform_names:
        target_transform = "domain_aware"
    elif transform_names.difference({"identity"}):
        target_transform = "softplus"
    else:
        target_transform = "identity"
    return {
        "experiment_name": config.experiment_name,
        "dataset_dir": str(dataset_dir),
        "normalization_fit_split": "train_only",
        "frozen_patient_split": "70/15/15 from split_manifest.csv",
        "x_feature_min": feature_min,
        "x_feature_max": feature_max,
        "x_raw_feature_min": raw_feature_min,
        "x_raw_feature_max": raw_feature_max,
        "model_normalization": {
            "space": "featurewise nonlinear transformed values",
            "method": "train_minmax",
            "range": [-1.0, 1.0],
            "clipped": False,
        },
        "evaluation_normalization": dict(EVALUATION_NORMALIZATION_CONTRACT),
        **ranges,
        "sex_mapping": {"Male": 0, "Female": 1},
        "x_feature_order": list(config.x_cols),
        "continuous_feature_order": list(config.continuous_x_cols),
        "categorical_feature_order": [config.diagnosis_col],
        "diagnosis_class_labels": ["CN/NL", "MCI", "Dementia/AD"],
        "y_context_order": list(config.y_context_cols),
        "x_feature_transform": transforms,
        "target_transform": target_transform,
        "volume_representation": config.volume_representation,
        "bilateral_volume_sources": (
            BILATERAL_VOLUME_SOURCES
            if config.volume_representation == "bilateral_sum"
            else {}
        ),
        "amyloid_role": "baseline conditioning variable; never a predicted state",
        "icv_role": "baseline conditioning variable; never a predicted state",
        "x_structure": (
            "X = current dynamic state after feature transform and train-only model minmax"
        ),
        "y_structure": (
            "Y = [previous state in the same model space, delta time, previous age, sex, "
            "APOE4, education, baseline amyloid, baseline ICV]"
        ),
        "evaluation_structure": (
            "postprocessed raw predictions and original raw truth, each affinely normalized "
            "with train-only raw feature minima/maxima"
        ),
        "training_pair_mode": "consecutive aligned states",
    }


def _normalize_context_columns(df: pd.DataFrame, stats: dict, split_name: str) -> pd.DataFrame:
    out = df.copy()
    apoe = pd.to_numeric(out["apoe4"], errors="coerce").to_numpy(float)
    if not np.isfinite(apoe).all() or not np.isin(apoe, [0.0, 1.0, 2.0]).all():
        invalid = apoe[~np.isin(apoe, [0.0, 1.0, 2.0])][:5]
        raise ValueError(
            f"{split_name}: APOE-epsilon4 must be an allele count in {{0,1,2}}; "
            f"examples={invalid}."
        )
    for column, lower, strict in (
        ("age_prev", 0.0, True),
        ("education_years", 0.0, False),
        ("baseline_intracranial_volume", 0.0, True),
    ):
        values = pd.to_numeric(out[column], errors="coerce").to_numpy(float)
        invalid = ~np.isfinite(values) | ((values <= lower) if strict else (values < lower))
        if invalid.any():
            relation = ">" if strict else ">="
            raise ValueError(
                f"{split_name}: `{column}` must be finite and {relation} {lower:g}; "
                f"examples={values[invalid][:5]}."
            )
    out["t_norm"] = minmax_to_0_1(
        out["t_days"], stats["t_days_min"], stats["t_days_max"], "t_days", split_name
    )
    out["age_prev_norm"] = minmax_to_neg1_pos1(
        out["age_prev"], stats["age_prev_min"], stats["age_prev_max"], "age_prev", split_name
    )
    out["education_years_norm"] = minmax_to_neg1_pos1(
        out["education_years"], stats["education_years_min"], stats["education_years_max"],
        "education_years", split_name,
    )
    out["baseline_amyloid_norm"] = minmax_to_neg1_pos1(
        out["baseline_amyloid_centiloids"], stats["baseline_amyloid_min"],
        stats["baseline_amyloid_max"], "baseline_amyloid_centiloids", split_name,
    )
    out["baseline_icv_norm"] = minmax_to_neg1_pos1(
        out["baseline_intracranial_volume"], stats["baseline_icv_min"],
        stats["baseline_icv_max"], "baseline_intracranial_volume", split_name,
    )
    return out


def build_pair_xy(
    pairs: pd.DataFrame,
    stats: dict,
    config: ADNIConfig,
    split_name: str,
):
    state_cols = [
        col for feat in config.x_cols for col in (f"previous_{feat}", f"current_{feat}")
    ]
    numeric = [
        "delta_days", "previous_age", "current_age", "apoe4", "education_years",
        config.amyloid_condition_col, config.icv_condition_col, *state_cols,
    ]
    df = _numeric_complete(pairs, numeric, split_name)
    df["previous_diagnosis"] = coerce_diagnosis_values(df["previous_diagnosis"].to_numpy())
    df["current_diagnosis"] = coerce_diagnosis_values(df["current_diagnosis"].to_numpy())
    df["sex_label"] = _sex_to_label(df["sex"], split_name)
    df["t_datetime"] = pd.to_datetime(df["current_state_date"], errors="coerce")
    df["prev_t_datetime"] = pd.to_datetime(df["previous_state_date"], errors="coerce")
    if df[["t_datetime", "prev_t_datetime"]].isna().any().any():
        raise ValueError(f"{split_name}: invalid pair dates.")
    df["t_days"] = df["delta_days"].astype(float)
    df["age_prev"] = df["previous_age"].astype(float)
    df["education_years_prev"] = df["education_years"].astype(float)
    first_date = df.groupby("patient_id")["prev_t_datetime"].transform("min")
    df["t_since_baseline"] = (df["t_datetime"] - first_date).dt.total_seconds() / 86400.0

    transforms = stats["x_feature_transform"]
    for feat in config.x_cols:
        current_model = transform_x_feature_values(df[f"current_{feat}"], feat, transforms)
        previous_model = transform_x_feature_values(df[f"previous_{feat}"], feat, transforms)
        df[feat] = df[f"current_{feat}"].astype(float)
        df[f"{feat}_prev"] = df[f"previous_{feat}"].astype(float)
        df[f"{feat}_norm"] = minmax_to_neg1_pos1(
            current_model, stats["x_feature_min"][feat], stats["x_feature_max"][feat],
            feat, split_name,
        )
        df[f"{feat}_prev_norm"] = minmax_to_neg1_pos1(
            previous_model, stats["x_feature_min"][feat], stats["x_feature_max"][feat],
            f"previous_{feat}", split_name,
        )
    df = _normalize_context_columns(df, stats, split_name)
    df["_row_idx"] = np.arange(len(df), dtype=int)

    x = df[[f"{feat}_norm" for feat in config.x_cols]].to_numpy(np.float32)
    y = np.concatenate([
        df[[f"{feat}_prev_norm" for feat in config.x_cols]].to_numpy(np.float32),
        df[config.y_context_cols].to_numpy(np.float32),
    ], axis=1)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"{split_name}: non-finite model tensors after normalization.")
    return df, torch.from_numpy(x).float(), torch.from_numpy(y).float()


def build_rollout_data(
    events: pd.DataFrame,
    manifest: pd.DataFrame,
    stats: dict,
    config: ADNIConfig,
    split_name: str,
) -> RolloutData:
    baselines = manifest.loc[manifest["split"].eq(split_name)].copy()
    baseline_by_id = baselines.set_index("patient_id", verify_integrity=True)
    df = events.copy()
    df["t_datetime"] = pd.to_datetime(df["event_date"], errors="coerce")
    df = df.sort_values(["patient_id", "t_datetime", "event_index"]).reset_index(drop=True)
    df["baseline_t_datetime"] = pd.to_datetime(df["baseline_state_date"], errors="coerce")
    df["prev_t_datetime"] = df.groupby("patient_id")["t_datetime"].shift(1)
    first = df.groupby("patient_id").cumcount().eq(0)
    df.loc[first, "prev_t_datetime"] = df.loc[first, "baseline_t_datetime"]
    df["t_days"] = (df["t_datetime"] - df["prev_t_datetime"]).dt.total_seconds() / 86400.0
    if df["t_days"].isna().any() or (df["t_days"] <= 0).any():
        raise ValueError(f"{split_name}: rollout event gaps must be finite and strictly positive.")
    df["t_since_baseline"] = pd.to_numeric(df["days_since_baseline_state"], errors="coerce")
    df["visit_index"] = df.groupby("patient_id").cumcount() + 1
    previous_elapsed = df["t_since_baseline"] - df["t_days"]
    baseline_age = df["patient_id"].map(baseline_by_id["baseline_age"])
    df["age_prev"] = pd.to_numeric(baseline_age, errors="coerce") + previous_elapsed / 365.25
    df["education_years_prev"] = pd.to_numeric(df["education_years"], errors="coerce")
    df["sex_label"] = _sex_to_label(df["sex"], split_name)

    for col in ["age_prev", "apoe4", "education_years", config.amyloid_condition_col, config.icv_condition_col]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[["age_prev", "apoe4", "education_years", config.amyloid_condition_col, config.icv_condition_col]].isna().any().any():
        raise ValueError(f"{split_name}: missing rollout conditioning value.")

    transforms = stats["x_feature_transform"]
    observed_mask = np.zeros((len(df), config.n_dim_x), dtype=bool)
    truth_norm = np.full((len(df), config.n_dim_x), np.nan, dtype=np.float32)
    truth_true = np.full((len(df), config.n_dim_x), np.nan, dtype=np.float32)
    baseline_norm = np.empty((len(df), config.n_dim_x), dtype=np.float32)
    for j, feat in enumerate(config.x_cols):
        values = pd.to_numeric(df[feat], errors="coerce")
        if feat == config.diagnosis_col:
            finite = values.notna()
            if finite.any():
                values.loc[finite] = coerce_diagnosis_values(values.loc[finite].to_numpy())
            df[feat] = values
        flag = pd.to_numeric(df[f"observed_{feat}"], errors="coerce").fillna(0).astype(bool)
        observed_mask[:, j] = flag.to_numpy() & values.notna().to_numpy()
        model_values = transform_x_feature_values(values, feat, transforms)
        feature_truth_norm = normalize_neg1_pos1_value(
            model_values, stats["x_feature_min"][feat], stats["x_feature_max"][feat]
        )
        truth_norm[observed_mask[:, j], j] = feature_truth_norm[observed_mask[:, j]]
        truth_true[observed_mask[:, j], j] = values.to_numpy(np.float32)[observed_mask[:, j]]
        baseline_values = pd.to_numeric(
            df["patient_id"].map(baseline_by_id[feat]), errors="coerce"
        ).to_numpy(float)
        if feat == config.diagnosis_col:
            baseline_values = coerce_diagnosis_values(baseline_values)
        baseline_model = transform_x_feature_values(baseline_values, feat, transforms)
        baseline_norm[:, j] = normalize_neg1_pos1_value(
            baseline_model, stats["x_feature_min"][feat], stats["x_feature_max"][feat]
        )
        df[f"{feat}_norm"] = truth_norm[:, j]
        df[f"{feat}_prev"] = baseline_values
        df[f"{feat}_prev_norm"] = baseline_norm[:, j]

    if not observed_mask.any(axis=1).all():
        raise ValueError(f"{split_name}: rollout row without an observed target.")
    df = _normalize_context_columns(df, stats, split_name)
    context = df[config.y_context_cols].to_numpy(np.float32)
    y = np.concatenate([baseline_norm, context], axis=1).astype(np.float32)
    if not np.isfinite(y).all():
        raise ValueError(f"{split_name}: non-finite rollout conditioning tensor.")
    df["_row_idx"] = np.arange(len(df), dtype=int)
    df["has_ground_truth"] = observed_mask.any(axis=1)
    return RolloutData(
        split_name=split_name,
        processed_df=df,
        truth_norm=torch.from_numpy(truth_norm).float(),
        truth_true=truth_true,
        y_context=torch.from_numpy(y).float(),
        observed_feature_mask=observed_mask,
    )


def make_split_data(
    dataset_dir: str | Path | None = None,
    config: ADNIConfig | None = None,
    rollout_splits=None,
) -> SplitData:
    config = config or ADNIConfig()
    requested_splits = _normalize_rollout_splits(rollout_splits)
    frames, data_dir, artifact_paths = load_cohort_artifacts(
        dataset_dir,
        rollout_splits=requested_splits,
    )
    materialize_model_state_features(frames, config)
    validate_cohort_artifacts(
        frames["train_pairs"], frames["validation_pairs"], frames["manifest"],
        {split: frames[f"{split}_events"] for split in requested_splits},
        config,
    )
    stats = build_norm_stats_from_train_pairs(frames["train_pairs"], config, data_dir)
    stats["training_source_artifacts"] = {
        name: {"path": str(artifact_paths[name]), "sha256": _sha256_file(artifact_paths[name])}
        for name in ("train_pairs", "validation_pairs", "manifest")
    }
    stats["rollout_source_artifacts"] = {
        name: {"path": str(path), "sha256": _sha256_file(path)}
        for name, path in artifact_paths.items()
        if name.endswith("_events")
    }
    train_df, x_train, y_train = build_pair_xy(
        frames["train_pairs"], stats, config, "train"
    )
    val_df, x_val, y_val = build_pair_xy(
        frames["validation_pairs"], stats, config, "validation_aligned"
    )
    rollouts = {
        split: build_rollout_data(
            frames[f"{split}_events"], frames["manifest"], stats, config, split
        )
        for split in requested_splits
    }
    return SplitData(
        split_name="frozen_70_15_15_patient_split",
        norm_stats=stats,
        train_processed_df=train_df,
        validation_processed_df=val_df,
        x_train=x_train,
        y_train=y_train,
        x_validation=x_val,
        y_validation=y_val,
        rollouts=rollouts,
    )


def make_fixed_split_data(
    dataset_path: str | Path | None = None,
    train_split_path: str | Path | None = None,
    test_split_path: str | Path | None = None,
    config: ADNIConfig | None = None,
) -> SplitData:
    """Alias of ``make_split_data``; custom split files are rejected."""

    if train_split_path is not None or test_split_path is not None:
        raise ValueError(
            "This workflow consumes the frozen split_manifest.csv; custom train/test split "
            "files are not accepted. Pass the cohort directory with dataset_path."
        )
    return make_split_data(dataset_dir=dataset_path, config=config)


def save_norm_stats(path: str | Path, stats: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
