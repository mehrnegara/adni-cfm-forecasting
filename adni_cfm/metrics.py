"""Probabilistic, point, and ADNI diagnosis metrics for sample forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from .diagnosis import (
        DIAGNOSIS_CLASS_LABELS,
        DIAGNOSIS_FEATURE_NAME,
        DIAGNOSIS_PROB_COLS,
        bin_diagnosis_values,
        diagnosis_label_from_class,
        diagnosis_probabilities_from_samples,
        get_diagnosis_index,
    )
except ImportError:  # pragma: no cover - direct script usage
    from diagnosis import (
        DIAGNOSIS_CLASS_LABELS,
        DIAGNOSIS_FEATURE_NAME,
        DIAGNOSIS_PROB_COLS,
        bin_diagnosis_values,
        diagnosis_label_from_class,
        diagnosis_probabilities_from_samples,
        get_diagnosis_index,
    )


def _valid_mask(samples: np.ndarray, truth: np.ndarray, mask=None) -> np.ndarray:
    valid = np.isfinite(truth).all(axis=1) & np.isfinite(samples[:, :, 0]).all(axis=1)
    if mask is not None:
        valid &= np.asarray(mask).astype(bool)
    return valid


def mae_by_feature(samples: np.ndarray, truth: np.ndarray) -> np.ndarray:
    pred_mean = np.nanmean(samples, axis=1)
    return np.nanmean(np.abs(pred_mean - truth), axis=0)


def rmse_by_feature(samples: np.ndarray, truth: np.ndarray) -> np.ndarray:
    pred_mean = np.nanmean(samples, axis=1)
    return np.sqrt(np.nanmean((pred_mean - truth) ** 2, axis=0))


def sample_crps_by_feature(samples: np.ndarray, truth: np.ndarray) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    n_samples = samples.shape[1]
    term1 = np.mean(np.abs(samples - truth[:, None, :]), axis=1)
    sorted_samples = np.sort(samples, axis=1)
    coeff = 2 * np.arange(1, n_samples + 1, dtype=np.float64) - n_samples - 1
    mean_pairwise = 2.0 * np.sum(sorted_samples * coeff[None, :, None], axis=1) / (
        n_samples**2
    )
    crps = term1 - 0.5 * mean_pairwise
    return np.mean(crps, axis=0)


def sample_crps_by_row(samples: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Empirical CRPS for one scalar target per row."""

    samples = np.asarray(samples, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    if samples.ndim != 2 or samples.shape[0] != truth.shape[0]:
        raise ValueError("samples must be [rows, draws] and truth must have one value per row.")
    n_samples = samples.shape[1]
    term1 = np.mean(np.abs(samples - truth[:, None]), axis=1)
    sorted_samples = np.sort(samples, axis=1)
    coeff = 2 * np.arange(1, n_samples + 1, dtype=np.float64) - n_samples - 1
    mean_pairwise = 2.0 * np.sum(sorted_samples * coeff[None, :], axis=1) / (
        n_samples**2
    )
    return term1 - 0.5 * mean_pairwise


def evaluate_patient_balanced_normalized(
    samples_evaluation_norm: np.ndarray,
    truth_evaluation_norm: np.ndarray,
    feature_names: list[str],
    patient_ids,
    mask=None,
    observed_feature_mask=None,
    exclude_features=None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Masked sparse-rollout metrics with patients weighted equally.

    Each observed cell is scored first. Repeated observations are averaged
    within patient and feature, then patients are averaged within feature, and
    finally features are macro-averaged. This prevents patients with denser
    follow-up from dominating architecture selection. Inputs must be raw/native
    feature values scaled to the direct raw training-set [0,1] range; they must
    not be nonlinear model-space values. Held-out values are not clipped.
    """

    samples = np.asarray(samples_evaluation_norm, dtype=np.float64)
    truth = np.asarray(truth_evaluation_norm, dtype=np.float64)
    names = list(feature_names)
    patient_ids = np.asarray(patient_ids).astype(str)
    if samples.ndim != 3 or truth.shape != (samples.shape[0], samples.shape[2]):
        raise ValueError("Normalized samples/truth shapes are inconsistent.")
    if len(patient_ids) != samples.shape[0]:
        raise ValueError("patient_ids must have one entry per forecast row.")
    generated = (
        np.ones(samples.shape[0], dtype=bool)
        if mask is None
        else np.asarray(mask).astype(bool)
    )
    observed = (
        np.isfinite(truth)
        if observed_feature_mask is None
        else np.asarray(observed_feature_mask).astype(bool)
    )
    if observed.shape != truth.shape:
        raise ValueError("observed_feature_mask must match evaluation-normalized truth.")

    rows = []
    for feature_idx in _feature_indices(names, exclude_features=exclude_features):
        valid = (
            generated
            & observed[:, feature_idx]
            & np.isfinite(truth[:, feature_idx])
            & np.isfinite(samples[:, :, feature_idx]).all(axis=1)
        )
        if not np.any(valid):
            continue
        feature_samples = samples[valid, :, feature_idx]
        feature_truth = truth[valid, feature_idx]
        pred_mean = np.mean(feature_samples, axis=1)
        lo, hi = np.quantile(feature_samples, [0.05, 0.95], axis=1)
        rows.append(
            pd.DataFrame(
                {
                    "patient_id": patient_ids[valid],
                    "feature_idx": feature_idx,
                    "feature": names[feature_idx],
                    "absolute_error": np.abs(pred_mean - feature_truth),
                    "squared_error": (pred_mean - feature_truth) ** 2,
                    "crps": sample_crps_by_row(feature_samples, feature_truth),
                    "coverage_90": (
                        (feature_truth >= lo) & (feature_truth <= hi)
                    ).astype(float),
                    "width_90": hi - lo,
                }
            )
        )
    if not rows:
        raise ValueError("No observed sparse-validation cells are available.")
    cell_df = pd.concat(rows, ignore_index=True)
    patient_feature_df = (
        cell_df.groupby(["patient_id", "feature_idx", "feature"], as_index=False)
        .agg(
            n_observed_cells=("crps", "size"),
            patient_mean_normalized_mae=("absolute_error", "mean"),
            patient_mean_normalized_mse=("squared_error", "mean"),
            patient_mean_normalized_crps=("crps", "mean"),
            patient_mean_coverage_90=("coverage_90", "mean"),
            patient_mean_normalized_width_90=("width_90", "mean"),
        )
    )
    patient_feature_df["patient_normalized_rmse"] = np.sqrt(
        patient_feature_df.pop("patient_mean_normalized_mse")
    )
    feature_df = (
        patient_feature_df.groupby(["feature_idx", "feature"], as_index=False)
        .agg(
            n_patients=("patient_id", "nunique"),
            n_observed_cells=("n_observed_cells", "sum"),
            patient_mean_normalized_mae=("patient_mean_normalized_mae", "mean"),
            patient_mean_normalized_rmse=("patient_normalized_rmse", "mean"),
            patient_mean_normalized_crps=("patient_mean_normalized_crps", "mean"),
            patient_mean_coverage_90=("patient_mean_coverage_90", "mean"),
            patient_mean_normalized_width_90=(
                "patient_mean_normalized_width_90", "mean"
            ),
        )
    )
    summary_df = pd.DataFrame(
        [
            {
                "n_patients": int(patient_feature_df["patient_id"].nunique()),
                "n_observed_cells": int(cell_df.shape[0]),
                "n_features": int(feature_df.shape[0]),
                "macro_patient_normalized_mae": float(
                    feature_df["patient_mean_normalized_mae"].mean()
                ),
                "macro_patient_normalized_rmse": float(
                    feature_df["patient_mean_normalized_rmse"].mean()
                ),
                "macro_patient_normalized_crps": float(
                    feature_df["patient_mean_normalized_crps"].mean()
                ),
                "macro_patient_coverage_90": float(
                    feature_df["patient_mean_coverage_90"].mean()
                ),
                "macro_patient_normalized_width_90": float(
                    feature_df["patient_mean_normalized_width_90"].mean()
                ),
            }
        ]
    )
    return summary_df, feature_df, patient_feature_df


def energy_score(samples: np.ndarray, truth: np.ndarray) -> float:
    samples = np.asarray(samples, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    term1 = np.linalg.norm(samples - truth[:, None, :], axis=2).mean(axis=1)
    term2 = []
    for row_samples in samples:
        diffs = row_samples[:, None, :] - row_samples[None, :, :]
        term2.append(np.linalg.norm(diffs, axis=2).mean())
    return float(np.mean(term1 - 0.5 * np.asarray(term2)))


def variogram_score(samples: np.ndarray, truth: np.ndarray, p: float = 0.5) -> float:
    samples = np.asarray(samples, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    n_features = truth.shape[1]
    if n_features < 2:
        return np.nan
    scores = []
    for i in range(n_features):
        for j in range(i + 1, n_features):
            obs = np.abs(truth[:, i] - truth[:, j]) ** p
            pred = np.mean(np.abs(samples[:, :, i] - samples[:, :, j]) ** p, axis=1)
            scores.append((obs - pred) ** 2)
    return float(np.mean(np.stack(scores, axis=1)))


def coverage_width_by_feature(
    samples: np.ndarray,
    truth: np.ndarray,
    levels=(0.5, 0.8, 0.9, 0.95),
) -> list[dict]:
    rows = []
    for level in levels:
        alpha = 1.0 - float(level)
        lo = np.quantile(samples, alpha / 2.0, axis=1)
        hi = np.quantile(samples, 1.0 - alpha / 2.0, axis=1)
        covered = (truth >= lo) & (truth <= hi)
        width = hi - lo
        for j in range(truth.shape[1]):
            rows.append(
                {
                    "level": float(level),
                    "feature_idx": j,
                    "coverage": float(np.mean(covered[:, j])),
                    "width": float(np.mean(width[:, j])),
                }
            )
    return rows


def standardize_for_multivariate(samples: np.ndarray, truth: np.ndarray, eps: float = 1e-6):
    scale = np.nanstd(truth, axis=0)
    scale = np.where(scale < eps, 1.0, scale)
    center = np.nanmean(truth, axis=0)
    return (samples - center[None, None, :]) / scale[None, None, :], (truth - center) / scale


def _feature_indices(feature_names: list[str], exclude_features=None) -> list[int]:
    excluded = set(exclude_features or [])
    return [i for i, name in enumerate(feature_names) if name not in excluded]


def evaluate_samples(
    samples_true: np.ndarray,
    truth_true: np.ndarray,
    feature_names: list[str],
    mask=None,
    observed_feature_mask=None,
    samples_norm: np.ndarray | None = None,
    truth_norm: np.ndarray | None = None,
    exclude_features=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate each biomarker only where that biomarker was observed.

    Sparse test events intentionally contain MRI or cognitive observations, not
    an aligned complete state.  A row-level complete-case mask would therefore
    discard valid measurements and bias the evaluation toward aligned visits.

    ``samples_norm`` and ``truth_norm`` are used only for multivariate scores.
    When supplied by the training workflow they are direct raw-value,
    training-range [0,1]-normalized arrays, never inverse-softplus or logit values.
    """

    feature_names = list(feature_names)
    keep_idx = _feature_indices(feature_names, exclude_features=exclude_features)
    if not keep_idx:
        raise ValueError("No continuous features available for metrics.")

    samples_all = np.asarray(samples_true)
    truth_all = np.asarray(truth_true)
    samples_eval = samples_all[:, :, keep_idx]
    truth_eval = truth_all[:, keep_idx]
    eval_feature_names = [feature_names[i] for i in keep_idx]
    generated = np.ones(len(truth_eval), dtype=bool) if mask is None else np.asarray(mask).astype(bool)
    if observed_feature_mask is None:
        observed = np.isfinite(truth_all)
    else:
        observed = np.asarray(observed_feature_mask).astype(bool)
        if observed.shape != truth_all.shape:
            raise ValueError(
                f"observed_feature_mask shape {observed.shape} does not match truth {truth_all.shape}."
            )
    observed = observed[:, keep_idx]

    feature_rows = []
    coverage_records = []
    for local_j, name in enumerate(eval_feature_names):
        valid = (
            generated
            & observed[:, local_j]
            & np.isfinite(truth_eval[:, local_j])
            & np.isfinite(samples_eval[:, :, local_j]).all(axis=1)
        )
        if not np.any(valid):
            continue
        feature_samples = samples_eval[valid, :, local_j : local_j + 1]
        feature_truth = truth_eval[valid, local_j : local_j + 1]
        mae = float(mae_by_feature(feature_samples, feature_truth)[0])
        rmse = float(rmse_by_feature(feature_samples, feature_truth)[0])
        crps = float(sample_crps_by_feature(feature_samples, feature_truth)[0])
        feature_rows.append(
            {
                "feature_idx": keep_idx[local_j],
                "feature": name,
                "n_observations": int(valid.sum()),
                "mae": mae,
                "rmse": rmse,
                "crps": crps,
            }
        )
        for row in coverage_width_by_feature(feature_samples, feature_truth):
            coverage_records.append(
                {
                    "feature_idx": keep_idx[local_j],
                    "feature": name,
                    "level": row["level"],
                    "coverage": row["coverage"],
                    "width": row["width"],
                }
            )
    if not feature_rows:
        raise ValueError("No observed feature values available for continuous metrics.")
    feature_df = pd.DataFrame(feature_rows)
    coverage_df = pd.DataFrame(coverage_records)

    complete = (
        generated
        & observed.all(axis=1)
        & np.isfinite(truth_eval).all(axis=1)
        & np.isfinite(samples_eval).all(axis=(1, 2))
    )
    if np.any(complete):
        if samples_norm is not None and truth_norm is not None:
            multi_samples = np.asarray(samples_norm)[:, :, keep_idx][complete]
            multi_truth = np.asarray(truth_norm)[:, keep_idx][complete]
        else:
            multi_samples, multi_truth = standardize_for_multivariate(
                samples_eval[complete], truth_eval[complete]
            )
        energy = energy_score(multi_samples, multi_truth)
        variogram = variogram_score(multi_samples, multi_truth)
    else:
        energy = np.nan
        variogram = np.nan

    summary_df = pd.DataFrame(
        [
            {
                "n_rows_generated": int(generated.sum()),
                "n_observed_values": int(sum(row["n_observations"] for row in feature_rows)),
                "n_complete_multivariate_rows": int(complete.sum()),
                "n_features": int(len(feature_rows)),
                "mae_mean": float(feature_df["mae"].mean()),
                "rmse_mean": float(feature_df["rmse"].mean()),
                "crps_mean": float(feature_df["crps"].mean()),
                "energy_score": energy,
                "variogram_score": variogram,
            }
        ]
    )
    return summary_df, feature_df.merge(coverage_df, on=["feature_idx", "feature"], how="left")


def diagnosis_probability_frame(
    samples_true: np.ndarray,
    truth_true: np.ndarray,
    feature_names: list[str],
    metadata: pd.DataFrame,
    mask=None,
) -> pd.DataFrame:
    diagnosis_idx = get_diagnosis_index(feature_names)
    probs = diagnosis_probabilities_from_samples(samples_true[:, :, diagnosis_idx])
    true_class = bin_diagnosis_values(truth_true[:, diagnosis_idx])
    predicted_class = np.full(len(true_class), -1, dtype=np.int64)
    finite_prob_mask = np.isfinite(probs).all(axis=1)
    predicted_class[finite_prob_mask] = np.argmax(probs[finite_prob_mask], axis=1).astype(np.int64)

    generated_mask = np.ones(len(true_class), dtype=bool) if mask is None else np.asarray(mask).astype(bool)
    out = pd.DataFrame(
        {
            "row_idx": np.arange(len(true_class), dtype=int),
            "true_diagnosis_value": truth_true[:, diagnosis_idx],
            "true_diagnosis_class": true_class,
            "true_diagnosis_label": [diagnosis_label_from_class(c) for c in true_class],
            "predicted_diagnosis_class": predicted_class,
            "predicted_diagnosis_label": [diagnosis_label_from_class(c) for c in predicted_class],
            "generated": generated_mask,
        }
    )
    for j, col in enumerate(DIAGNOSIS_PROB_COLS):
        out[col] = probs[:, j]

    if metadata is not None:
        meta = metadata.reset_index(drop=True)
        for col in ["patient_id", "t_days", "t_since_baseline", "visit_index", "rollout_is_future", "has_ground_truth"]:
            if col in meta.columns and len(meta) == len(out):
                out[col] = meta[col].to_numpy()
        if "diagnosis_prev" in meta.columns and len(meta) == len(out):
            baseline_value = np.full(len(out), np.nan, dtype=np.float32)
            baseline_class = np.full(len(out), -1, dtype=np.int64)
            for _, pat in meta.assign(_row_idx=np.arange(len(meta))).groupby("patient_id", sort=False):
                pat = pat.sort_values([c for c in ["t_since_baseline", "t_datetime", "_row_idx"] if c in pat.columns])
                row_idxs = pat["_row_idx"].to_numpy(dtype=int)
                base_value = float(pat.iloc[0]["diagnosis_prev"])
                base_class = int(bin_diagnosis_values([base_value])[0])
                baseline_value[row_idxs] = base_value
                baseline_class[row_idxs] = base_class
            out["baseline_diagnosis_value"] = baseline_value
            out["baseline_diagnosis_class"] = baseline_class
            out["baseline_diagnosis_label"] = [diagnosis_label_from_class(c) for c in baseline_class]
    return out


def normalized_ranked_probability_score(
    probabilities: np.ndarray,
    true_class: np.ndarray,
) -> np.ndarray:
    """Return row-wise normalized RPS for ordered categorical forecasts.

    The score is the mean squared error between forecast and observed
    cumulative probabilities at the ``K - 1`` nontrivial class thresholds.
    Dividing by ``K - 1`` gives a score in ``[0, 1]``. Class order is the
    column order of ``probabilities`` (CU, MCI, AD dementia in this pipeline).
    """

    probabilities = np.asarray(probabilities, dtype=np.float64)
    true_class = np.asarray(true_class, dtype=np.int64)
    if probabilities.ndim != 2:
        raise ValueError(
            "probabilities must have shape (n_rows, n_ordered_classes)."
        )
    if true_class.ndim != 1 or len(true_class) != len(probabilities):
        raise ValueError("true_class must have one class id per probability row.")
    n_classes = int(probabilities.shape[1])
    if n_classes < 2:
        raise ValueError("Normalized RPS requires at least two ordered classes.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Normalized RPS requires finite probabilities.")
    if np.any(probabilities < -1e-8) or np.any(probabilities > 1.0 + 1e-8):
        raise ValueError("Probabilities must lie in [0, 1].")
    if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6):
        raise ValueError("Each probability row must sum to one.")
    if np.any((true_class < 0) | (true_class >= n_classes)):
        raise ValueError("true_class contains an invalid ordered class id.")

    thresholds = np.arange(n_classes - 1, dtype=np.int64)
    forecast_cdf = np.cumsum(probabilities, axis=1)[:, :-1]
    observed_cdf = (true_class[:, None] <= thresholds[None, :]).astype(np.float64)
    return np.mean((forecast_cdf - observed_cdf) ** 2, axis=1)


def summarize_diagnosis_probabilities(
    diagnosis_df: pd.DataFrame,
    mask=None,
    label: str = "overall",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    probs = diagnosis_df[DIAGNOSIS_PROB_COLS].to_numpy(dtype=np.float32)
    true_class = diagnosis_df["true_diagnosis_class"].to_numpy(dtype=np.int64)
    pred_class = diagnosis_df["predicted_diagnosis_class"].to_numpy(dtype=np.int64)
    valid = (
        np.isfinite(probs).all(axis=1)
        & (true_class >= 0)
        & (pred_class >= 0)
        & diagnosis_df.get("generated", pd.Series(True, index=diagnosis_df.index)).to_numpy(dtype=bool)
    )
    if mask is not None:
        valid &= np.asarray(mask).astype(bool)
    if not np.any(valid):
        return pd.DataFrame(), pd.DataFrame()

    probs_eval = probs[valid]
    true_eval = true_class[valid]
    pred_eval = pred_class[valid]
    one_hot = np.eye(len(DIAGNOSIS_CLASS_LABELS), dtype=np.float32)[true_eval]
    true_class_prob = probs_eval[np.arange(probs_eval.shape[0]), true_eval]
    nrps = normalized_ranked_probability_score(probs_eval, true_eval)
    if "baseline_diagnosis_class" in diagnosis_df.columns:
        baseline_eval = diagnosis_df.loc[
            valid, "baseline_diagnosis_class"
        ].to_numpy(dtype=np.int64)
        is_progressor = (baseline_eval >= 0) & (true_eval > baseline_eval)
        progression_recall = np.where(
            is_progressor,
            (pred_eval > baseline_eval).astype(float),
            np.nan,
        )
    else:
        is_progressor = np.zeros(len(true_eval), dtype=bool)
        progression_recall = np.full(len(true_eval), np.nan, dtype=float)
    eps = 1e-8

    summary = pd.DataFrame(
        [
            {
                "diagnosis_metric_group": label,
                "n_rows": int(valid.sum()),
                "accuracy": float(np.mean(pred_eval == true_eval)),
                "mean_true_class_prob": float(np.mean(true_class_prob)),
                "brier": float(np.mean(np.sum((probs_eval - one_hot) ** 2, axis=1))),
                "nrps": float(np.mean(nrps)),
                "nll": float(-np.mean(np.log(np.clip(true_class_prob, eps, 1.0)))),
                "n_progression_rows": int(is_progressor.sum()),
                "progression_recall": float(np.nanmean(progression_recall))
                if is_progressor.any()
                else np.nan,
            }
        ]
    )
    confusion = np.zeros((len(DIAGNOSIS_CLASS_LABELS), len(DIAGNOSIS_CLASS_LABELS)), dtype=int)
    for true_cls, pred_cls in zip(true_eval, pred_eval):
        confusion[int(true_cls), int(pred_cls)] += 1
    confusion_df = pd.DataFrame(
        confusion,
        index=[f"true_{label_name}" for label_name in DIAGNOSIS_CLASS_LABELS],
        columns=[f"pred_{label_name}" for label_name in DIAGNOSIS_CLASS_LABELS],
    ).reset_index(names="true_label")
    confusion_df.insert(0, "diagnosis_metric_group", label)
    return summary, confusion_df


def summarize_diagnosis_probabilities_patient_balanced(
    diagnosis_df: pd.DataFrame,
    mask=None,
    label: str = "overall",
) -> pd.DataFrame:
    """Average diagnosis scores within patient before averaging patients."""

    if "patient_id" not in diagnosis_df.columns:
        raise ValueError("Patient-balanced diagnosis metrics require patient_id.")
    probs = diagnosis_df[DIAGNOSIS_PROB_COLS].to_numpy(dtype=np.float64)
    true_class = diagnosis_df["true_diagnosis_class"].to_numpy(dtype=np.int64)
    pred_class = diagnosis_df["predicted_diagnosis_class"].to_numpy(dtype=np.int64)
    valid = (
        np.isfinite(probs).all(axis=1)
        & (true_class >= 0)
        & (pred_class >= 0)
        & diagnosis_df.get(
            "generated", pd.Series(True, index=diagnosis_df.index)
        ).to_numpy(dtype=bool)
    )
    if mask is not None:
        valid &= np.asarray(mask).astype(bool)
    if not np.any(valid):
        return pd.DataFrame()

    probs_eval = probs[valid]
    true_eval = true_class[valid]
    pred_eval = pred_class[valid]
    one_hot = np.eye(len(DIAGNOSIS_CLASS_LABELS), dtype=np.float64)[true_eval]
    true_class_prob = probs_eval[np.arange(probs_eval.shape[0]), true_eval]
    nrps = normalized_ranked_probability_score(probs_eval, true_eval)
    if "baseline_diagnosis_class" in diagnosis_df.columns:
        baseline_eval = diagnosis_df.loc[
            valid, "baseline_diagnosis_class"
        ].to_numpy(dtype=np.int64)
        is_progressor = (baseline_eval >= 0) & (true_eval > baseline_eval)
        progression_recall = np.where(
            is_progressor,
            (pred_eval > baseline_eval).astype(float),
            np.nan,
        )
    else:
        is_progressor = np.zeros(len(true_eval), dtype=bool)
        progression_recall = np.full(len(true_eval), np.nan, dtype=float)
    row_metrics = pd.DataFrame(
        {
            "patient_id": diagnosis_df.loc[valid, "patient_id"].astype(str).to_numpy(),
            "accuracy": (pred_eval == true_eval).astype(float),
            "mean_true_class_prob": true_class_prob,
            "brier": np.sum((probs_eval - one_hot) ** 2, axis=1),
            "nrps": nrps,
            "nll": -np.log(np.clip(true_class_prob, 1e-8, 1.0)),
            "is_progressor": is_progressor,
            "progression_recall": progression_recall,
        }
    )
    patient_metrics = row_metrics.groupby("patient_id", as_index=False).agg(
        n_rows=("accuracy", "size"),
        accuracy=("accuracy", "mean"),
        mean_true_class_prob=("mean_true_class_prob", "mean"),
        brier=("brier", "mean"),
        nrps=("nrps", "mean"),
        nll=("nll", "mean"),
        n_progression_rows=("is_progressor", "sum"),
        progression_recall=("progression_recall", "mean"),
    )
    return pd.DataFrame(
        [
            {
                "diagnosis_metric_group": label,
                "n_patients": int(len(patient_metrics)),
                "n_rows": int(len(row_metrics)),
                "accuracy": float(patient_metrics["accuracy"].mean()),
                "mean_true_class_prob": float(
                    patient_metrics["mean_true_class_prob"].mean()
                ),
                "brier": float(patient_metrics["brier"].mean()),
                "nrps": float(patient_metrics["nrps"].mean()),
                "nll": float(patient_metrics["nll"].mean()),
                "n_progression_patients": int(
                    patient_metrics["progression_recall"].notna().sum()
                ),
                "n_progression_rows": int(patient_metrics["n_progression_rows"].sum()),
                "progression_recall": float(
                    patient_metrics["progression_recall"].mean()
                ),
                "averaging": "visits_within_patient_then_patients",
            }
        ]
    )


def diagnosis_patient_balanced_summary_tables(
    diagnosis_df: pd.DataFrame,
) -> pd.DataFrame:
    """Patient-macro diagnosis metrics for overall and existing report strata."""

    frames = []
    overall = summarize_diagnosis_probabilities_patient_balanced(
        diagnosis_df, label="overall"
    )
    if not overall.empty:
        frames.append(overall)

    if "baseline_diagnosis_class" in diagnosis_df.columns:
        baseline = diagnosis_df["baseline_diagnosis_class"].to_numpy(dtype=np.int64)
        for class_id, label in enumerate(DIAGNOSIS_CLASS_LABELS):
            summary = summarize_diagnosis_probabilities_patient_balanced(
                diagnosis_df,
                mask=baseline == class_id,
                label=f"baseline_{label}",
            )
            if not summary.empty:
                frames.append(summary)

    # Select the last event at which diagnosis itself is scorable. Sparse
    # events can have another observed biomarker but no diagnosis; selecting
    # the last generic ground-truth event first would incorrectly drop that
    # patient's earlier valid diagnosis event from this subgroup.
    diagnosis_valid = (
        np.isfinite(
            diagnosis_df[DIAGNOSIS_PROB_COLS].to_numpy(dtype=np.float64)
        ).all(axis=1)
        & (diagnosis_df["true_diagnosis_class"].to_numpy(dtype=np.int64) >= 0)
        & (diagnosis_df["predicted_diagnosis_class"].to_numpy(dtype=np.int64) >= 0)
        & diagnosis_df.get(
            "generated", pd.Series(True, index=diagnosis_df.index)
        ).to_numpy(dtype=bool)
    )
    last_mask = np.zeros(len(diagnosis_df), dtype=bool)
    for _, patient in diagnosis_df.assign(
        _row_idx=np.arange(len(diagnosis_df)),
        _diagnosis_valid=diagnosis_valid,
    ).groupby("patient_id", sort=False):
        patient = patient[patient["_diagnosis_valid"]]
        if patient.empty:
            continue
        sort_cols = [
            column
            for column in ["t_since_baseline", "t_days", "_row_idx"]
            if column in patient.columns
        ]
        patient = patient.sort_values(sort_cols)
        last_mask[int(patient.iloc[-1]["_row_idx"])] = True
    last = summarize_diagnosis_probabilities_patient_balanced(
        diagnosis_df, mask=last_mask, label="last_visit"
    )
    if not last.empty:
        frames.append(last)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def diagnosis_summary_tables(diagnosis_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_frames = []
    confusion_frames = []

    base_summary, base_confusion = summarize_diagnosis_probabilities(diagnosis_df, label="overall")
    if not base_summary.empty:
        summary_frames.append(base_summary)
        confusion_frames.append(base_confusion)

    if "baseline_diagnosis_class" in diagnosis_df.columns:
        for class_id, label in enumerate(DIAGNOSIS_CLASS_LABELS):
            mask = diagnosis_df["baseline_diagnosis_class"].to_numpy(dtype=np.int64) == class_id
            summary, confusion = summarize_diagnosis_probabilities(
                diagnosis_df,
                mask=mask,
                label=f"baseline_{label}",
            )
            if not summary.empty:
                summary_frames.append(summary)
                confusion_frames.append(confusion)

    if "patient_id" in diagnosis_df.columns:
        last_mask = np.zeros(len(diagnosis_df), dtype=bool)
        for _, pat in diagnosis_df.assign(_row_idx=np.arange(len(diagnosis_df))).groupby("patient_id", sort=False):
            pat = pat[pat.get("has_ground_truth", True).astype(bool)] if "has_ground_truth" in pat.columns else pat
            if len(pat) == 0:
                continue
            sort_cols = [c for c in ["t_since_baseline", "t_days", "_row_idx"] if c in pat.columns]
            pat = pat.sort_values(sort_cols)
            last_mask[int(pat.iloc[-1]["_row_idx"])] = True
        summary, confusion = summarize_diagnosis_probabilities(
            diagnosis_df,
            mask=last_mask,
            label="last_visit",
        )
        if not summary.empty:
            summary_frames.append(summary)
            confusion_frames.append(confusion)

    summary_all = pd.concat(summary_frames, ignore_index=True) if summary_frames else pd.DataFrame()
    confusion_all = pd.concat(confusion_frames, ignore_index=True) if confusion_frames else pd.DataFrame()
    return summary_all, confusion_all
