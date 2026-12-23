"""Patient-balanced error analysis by autoregressive rollout-event horizon.

The ADNI rollout keeps sparse MRI and cognitive events separate.  Its
``visit_index`` therefore counts model transitions through the actual sparse
event sequence; it is not guaranteed to equal a clinic encounter number.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .config import ADNIConfig
    from .data import verify_evaluation_normalization_artifacts
    from .diagnosis import (
        DIAGNOSIS_CLASS_LABELS,
        bin_diagnosis_values,
        diagnosis_probabilities_from_samples,
    )
    from .metrics import normalized_ranked_probability_score
except ImportError:  # pragma: no cover - direct script usage
    from config import ADNIConfig
    from data import verify_evaluation_normalization_artifacts
    from diagnosis import (
        DIAGNOSIS_CLASS_LABELS,
        bin_diagnosis_values,
        diagnosis_probabilities_from_samples,
    )
    from metrics import normalized_ranked_probability_score


HORIZON_LABELS = ("1", "2", "3", "4+")
DEFAULT_MODEL_LABELS = {
    "linear_mixed_effects": "Linear mixed-effects",
    "deterministic_mlp": "Deterministic MLP",
    "deterministic_mlp_w16_d3": "Deterministic MLP",
    "deterministic_mlp_w64_d3": "Deterministic MLP",
    "deterministic_mlp_w128_d3": "Deterministic MLP",
    "hetero_mlp": "Gaussian MLP",
    "hetero_mlp_w16_d3": "Gaussian MLP",
    "hetero_mlp_w64_d3": "Gaussian MLP",
    "hetero_mlp_w128_d3": "Gaussian MLP",
    "flow_matching_delta": "Conditional flow matching",
    "flow_matching_delta_w16_d3": "Conditional flow matching",
    "flow_matching_delta_w64_d3": "Conditional flow matching",
    "flow_matching_delta_w128_d3": "Conditional flow matching",
    "flow_matching_delta_w128_d3_7p5k": "Conditional flow matching",
    "flow_matching_delta_15k": "Conditional flow matching",
    "diagnosis_persistence": "Diagnosis persistence",
}

DIAGNOSIS_DIRECTIONS = ("stable", "progression", "regression")
DIAGNOSIS_TRANSITIONS = tuple(
    f"{source}->{target}"
    for source in DIAGNOSIS_CLASS_LABELS
    for target in DIAGNOSIS_CLASS_LABELS
)


@dataclass
class ForecastArtifacts:
    metadata: pd.DataFrame
    samples_evaluation_norm: np.ndarray
    truth_evaluation_norm: np.ndarray
    samples_true: np.ndarray
    truth_true: np.ndarray
    prev_truth_true: np.ndarray
    generated: np.ndarray
    observed: np.ndarray


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-dir", required=True)
    parser.add_argument("--split", default="validation", choices=("validation", "test"))
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=142)
    return parser


def _load_forecast(model_dir: Path, split: str, config: ADNIConfig) -> ForecastArtifacts:
    split_dir = model_dir / split
    required = [
        "metadata.csv",
        "samples_evaluation_norm.npy",
        "truth_evaluation_norm.npy",
        "samples_true.npy",
        "truth_true.npy",
        "prev_truth_true.npy",
        "generated_mask.npy",
        "observed_feature_mask.npy",
        "norm_stats.json",
    ]
    missing = [name for name in required if not (split_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"{model_dir.name}/{split} is missing {missing}.")

    artifacts = ForecastArtifacts(
        metadata=pd.read_csv(split_dir / "metadata.csv"),
        samples_evaluation_norm=np.load(split_dir / "samples_evaluation_norm.npy"),
        truth_evaluation_norm=np.load(split_dir / "truth_evaluation_norm.npy"),
        samples_true=np.load(split_dir / "samples_true.npy"),
        truth_true=np.load(split_dir / "truth_true.npy"),
        prev_truth_true=np.load(split_dir / "prev_truth_true.npy"),
        generated=np.load(split_dir / "generated_mask.npy").astype(bool),
        observed=np.load(split_dir / "observed_feature_mask.npy").astype(bool),
    )
    n_rows = len(artifacts.metadata)
    expected_state_shape = (n_rows, len(config.x_cols))
    if (
        artifacts.samples_evaluation_norm.ndim != 3
        or artifacts.samples_evaluation_norm.shape[0] != n_rows
    ):
        raise ValueError(
            f"{model_dir.name}: invalid evaluation-normalized sample shape "
            f"{artifacts.samples_evaluation_norm.shape}."
        )
    if artifacts.samples_true.shape != artifacts.samples_evaluation_norm.shape:
        raise ValueError(f"{model_dir.name}: true- and normalized-sample shapes differ.")
    for name, values in (
        ("truth_evaluation_norm", artifacts.truth_evaluation_norm),
        ("truth_true", artifacts.truth_true),
        ("prev_truth_true", artifacts.prev_truth_true),
    ):
        if values.shape != expected_state_shape:
            raise ValueError(f"{model_dir.name}: {name} has shape {values.shape}, expected {expected_state_shape}.")
    if artifacts.observed.shape != expected_state_shape or artifacts.generated.shape != (n_rows,):
        raise ValueError(f"{model_dir.name}: mask shapes do not match the forecast rows.")
    if not np.array_equal(artifacts.observed, np.isfinite(artifacts.truth_true)):
        raise ValueError(
            f"{model_dir.name}: observed feature mask does not exactly match finite raw truth."
        )
    if (
        not np.isfinite(artifacts.samples_evaluation_norm[artifacts.generated]).all()
        or not np.isfinite(artifacts.samples_true[artifacts.generated]).all()
    ):
        raise ValueError(f"{model_dir.name}: generated forecast samples contain NaN or infinity.")
    any_finite = np.isfinite(artifacts.samples_true).any(axis=(1, 2))
    fully_finite = np.isfinite(artifacts.samples_true).all(axis=(1, 2))
    if np.any(any_finite & ~fully_finite):
        examples = np.flatnonzero(any_finite & ~fully_finite)[:5].tolist()
        raise ValueError(
            f"{model_dir.name}: partially generated sample rows are invalid; examples={examples}."
        )
    if not np.array_equal(artifacts.generated, fully_finite):
        raise ValueError(f"{model_dir.name}: generated mask disagrees with sample finiteness.")
    with (split_dir / "norm_stats.json").open("r", encoding="utf-8") as handle:
        norm_stats = json.load(handle)
    verify_evaluation_normalization_artifacts(
        artifacts.samples_true,
        artifacts.truth_true,
        artifacts.samples_evaluation_norm,
        artifacts.truth_evaluation_norm,
        config.x_cols,
        norm_stats,
        context=f"{model_dir.name}/{split}",
    )

    needed_metadata = {"patient_id", "visit_index", "t_since_baseline", "has_ground_truth"}
    missing_metadata = needed_metadata - set(artifacts.metadata.columns)
    if missing_metadata:
        raise ValueError(f"{model_dir.name}: metadata is missing {sorted(missing_metadata)}.")
    visits = pd.to_numeric(artifacts.metadata["visit_index"], errors="raise").to_numpy(dtype=int)
    if np.any(visits < 1):
        raise ValueError(f"{model_dir.name}: rollout visit_index must start at one.")
    if artifacts.metadata.duplicated(["patient_id", "visit_index"]).any():
        raise ValueError(f"{model_dir.name}: a patient has duplicate rollout event indices.")
    return artifacts


def _config_from_forecast(model_dir: Path, split: str) -> ADNIConfig:
    norm_stats_path = model_dir / split / "norm_stats.json"
    if not norm_stats_path.exists():
        raise FileNotFoundError(f"Missing feature metadata: {norm_stats_path}")
    with open(norm_stats_path, "r", encoding="utf-8") as handle:
        norm_stats = json.load(handle)
    feature_names = norm_stats.get("x_feature_order")
    if not feature_names:
        raise ValueError(f"{norm_stats_path}: x_feature_order is missing or empty.")
    return ADNIConfig(
        x_cols=list(feature_names),
        volume_representation=norm_stats.get("volume_representation", "lateralized"),
    )


def _assert_aligned(reference: ForecastArtifacts, candidate: ForecastArtifacts, model: str) -> None:
    key_cols = ["patient_id", "visit_index", "t_since_baseline", "has_ground_truth"]
    if not reference.metadata[key_cols].equals(candidate.metadata[key_cols]):
        raise ValueError(f"{model}: rollout rows do not align with the reference model.")
    for name in ("truth_evaluation_norm", "truth_true", "prev_truth_true"):
        if not np.array_equal(getattr(reference, name), getattr(candidate, name), equal_nan=True):
            raise ValueError(f"{model}: {name} differs from the reference model.")
    if not np.array_equal(reference.generated, candidate.generated):
        raise ValueError(f"{model}: generated masks differ from the reference model.")
    if not np.array_equal(reference.observed, candidate.observed):
        raise ValueError(f"{model}: observed-feature masks differ from the reference model.")


def _horizon_values(metadata: pd.DataFrame) -> np.ndarray:
    visit_index = metadata["visit_index"].to_numpy(dtype=int)
    return np.where(visit_index >= 4, "4+", visit_index.astype(str))


def _sample_crps_rows(samples: np.ndarray, truth: np.ndarray) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if samples.ndim != 2 or truth.shape != (samples.shape[0],):
        raise ValueError("Row-wise CRPS expects samples (rows, draws) and truth (rows,).")
    n_samples = samples.shape[1]
    term1 = np.mean(np.abs(samples - truth[:, None]), axis=1)
    sorted_samples = np.sort(samples, axis=1)
    coeff = 2.0 * np.arange(1, n_samples + 1, dtype=np.float64) - n_samples - 1.0
    mean_pairwise = 2.0 * np.sum(sorted_samples * coeff[None, :], axis=1) / (n_samples**2)
    return term1 - 0.5 * mean_pairwise


def _bootstrap_macro(
    patient_feature: pd.DataFrame,
    metric: str,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    matrix = patient_feature.pivot(index="patient_id", columns="feature", values=metric).to_numpy(dtype=float)
    if matrix.size == 0:
        return np.nan, np.nan, np.nan
    feature_means = np.nanmean(matrix, axis=0)
    estimate = float(np.nanmean(feature_means))
    if n_bootstrap <= 0 or matrix.shape[0] < 2:
        return estimate, np.nan, np.nan
    sampled = rng.integers(0, matrix.shape[0], size=(n_bootstrap, matrix.shape[0]))
    boot_feature_means = np.nanmean(matrix[sampled], axis=1)
    boot_macro = np.nanmean(boot_feature_means, axis=1)
    low, high = np.quantile(boot_macro[np.isfinite(boot_macro)], [0.025, 0.975])
    return estimate, float(low), float(high)


def _bootstrap_patient_mean(
    values: pd.Series,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    array = values.to_numpy(dtype=float)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return np.nan, np.nan, np.nan
    estimate = float(np.mean(array))
    if n_bootstrap <= 0 or len(array) < 2:
        return estimate, np.nan, np.nan
    sampled = rng.integers(0, len(array), size=(n_bootstrap, len(array)))
    boot = np.mean(array[sampled], axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return estimate, float(low), float(high)


def _continuous_horizon_metrics(
    model: str,
    artifacts: ForecastArtifacts,
    config: ADNIConfig,
    n_bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata = artifacts.metadata.reset_index(drop=True)
    horizons = _horizon_values(metadata)
    patient_ids = metadata["patient_id"].astype(str).to_numpy()
    has_ground_truth = metadata["has_ground_truth"].astype(bool).to_numpy()
    continuous_idx = [i for i, feature in enumerate(config.x_cols) if feature != config.diagnosis_col]
    continuous_features = [config.x_cols[i] for i in continuous_idx]
    # Repeated float32 point forecasts can acquire a nonzero ``np.std`` from
    # cancellation even when every stored draw is exactly equal.  Peak-to-peak
    # range identifies actual sample variation without that numerical artifact.
    sample_range = np.ptp(
        artifacts.samples_evaluation_norm[:, :, continuous_idx], axis=1
    )
    is_probabilistic = bool(np.nanmax(sample_range) > 1e-7)
    row_records: list[pd.DataFrame] = []

    for local_idx, (feature_idx, feature) in enumerate(zip(continuous_idx, continuous_features)):
        valid = (
            artifacts.generated
            & has_ground_truth
            & artifacts.observed[:, feature_idx]
            & np.isfinite(artifacts.truth_evaluation_norm[:, feature_idx])
            & np.isfinite(
                artifacts.samples_evaluation_norm[:, :, feature_idx]
            ).all(axis=1)
        )
        if not np.any(valid):
            continue
        samples = artifacts.samples_evaluation_norm[valid, :, feature_idx]
        truth = artifacts.truth_evaluation_norm[valid, feature_idx]
        pred_mean = np.mean(samples, axis=1)
        lo, hi = np.quantile(samples, [0.05, 0.95], axis=1)
        row_records.append(
            pd.DataFrame(
                {
                    "patient_id": patient_ids[valid],
                    "horizon": horizons[valid],
                    "feature": feature,
                    "mae": np.abs(pred_mean - truth),
                    "crps": _sample_crps_rows(samples, truth),
                    "coverage_90": ((truth >= lo) & (truth <= hi)).astype(float),
                    "width_90": hi - lo,
                    "feature_order": local_idx,
                }
            )
        )
    if not row_records:
        raise ValueError(f"{model}: no observed continuous targets are available.")
    rows = pd.concat(row_records, ignore_index=True)
    patient_feature = (
        rows.groupby(["horizon", "patient_id", "feature", "feature_order"], as_index=False)
        [["mae", "crps", "coverage_90", "width_90"]]
        .mean()
    )
    feature_summary = (
        patient_feature.groupby(["horizon", "feature", "feature_order"], as_index=False)
        .agg(
            n_patients=("patient_id", "nunique"),
            patient_mean_normalized_mae=("mae", "mean"),
            patient_mean_normalized_crps=("crps", "mean"),
            patient_mean_coverage_90=("coverage_90", "mean"),
            patient_mean_normalized_width_90=("width_90", "mean"),
        )
    )
    feature_summary.insert(0, "model", model)
    feature_summary["normalization_space"] = (
        "raw_native_train_minmax_0_1_no_clipping"
    )

    summary_records = []
    for horizon_order, horizon in enumerate(HORIZON_LABELS, start=1):
        horizon_pf = patient_feature[patient_feature["horizon"].eq(horizon)]
        horizon_rows = rows[rows["horizon"].eq(horizon)]
        if horizon_pf.empty:
            continue
        record = {
            "model": model,
            "horizon": horizon,
            "horizon_order": horizon_order,
            "n_patients": int(horizon_pf["patient_id"].nunique()),
            "n_observed_cells": int(len(horizon_rows)),
            "is_probabilistic": is_probabilistic,
            "normalization_space": (
                "raw_native_train_minmax_0_1_no_clipping"
            ),
        }
        for metric in ("mae", "crps", "coverage_90", "width_90"):
            estimate, low, high = _bootstrap_macro(
                horizon_pf,
                metric,
                n_bootstrap,
                np.random.default_rng(seed + 1000 * horizon_order + 31 * (continuous_features.index(horizon_pf.iloc[0]["feature"]) + 1) + len(metric)),
            )
            output_name = {
                "mae": "macro_patient_normalized_mae",
                "crps": "macro_patient_normalized_crps",
                "coverage_90": "macro_patient_coverage_90",
                "width_90": "macro_patient_normalized_width_90",
            }[metric]
            if metric in {"coverage_90", "width_90"} and not is_probabilistic:
                estimate = low = high = np.nan
            record[output_name] = estimate
            record[f"{output_name}_ci_low"] = low
            record[f"{output_name}_ci_high"] = high
        horizon_mask = horizons == horizon
        record["median_elapsed_years"] = float(
            np.median(metadata.loc[horizon_mask, "t_since_baseline"].to_numpy(dtype=float)) / 365.25
        )
        summary_records.append(record)
    return pd.DataFrame(summary_records), feature_summary


def _diagnosis_direction(source_class: np.ndarray, target_class: np.ndarray) -> np.ndarray:
    direction = np.full(source_class.shape, "regression", dtype=object)
    direction[target_class == source_class] = "stable"
    direction[target_class > source_class] = "progression"
    return direction


def _baseline_diagnosis_classes(
    artifacts: ForecastArtifacts,
    diagnosis_idx: int,
) -> np.ndarray:
    """Broadcast the observed baseline diagnosis available to an open-loop rollout."""

    patient_ids = artifacts.metadata["patient_id"].astype(str)
    first_event = ~patient_ids.duplicated()
    baseline_at_first = bin_diagnosis_values(
        artifacts.prev_truth_true[first_event.to_numpy(), diagnosis_idx]
    )
    if np.any(baseline_at_first < 0):
        bad = patient_ids[first_event].to_numpy()[baseline_at_first < 0][:5]
        raise ValueError(f"Missing baseline diagnosis for patient examples {bad.tolist()}.")
    baseline_by_patient = dict(zip(patient_ids[first_event], baseline_at_first))
    return patient_ids.map(baseline_by_patient).to_numpy(dtype=np.int64)


def _transition_confusion_table(
    model: str,
    rows: pd.DataFrame,
    actual_col: str,
    predicted_col: str,
) -> pd.DataFrame:
    """Return raw and patient-balanced row-normalized transition confusion entries."""

    work = rows[["patient_id", "horizon", actual_col, predicted_col]].copy()
    work["patient_weight"] = 1.0 / work.groupby(
        ["horizon", "patient_id"]
    )["patient_id"].transform("size")
    grouped = work.groupby(["horizon", actual_col, predicted_col], as_index=False).agg(
        count=("patient_id", "size"),
        n_patients=("patient_id", "nunique"),
        patient_weighted_count=("patient_weight", "sum"),
    )
    grouped["row_fraction"] = grouped["count"] / grouped.groupby(
        ["horizon", actual_col]
    )["count"].transform("sum")
    grouped["patient_weighted_fraction"] = grouped["patient_weighted_count"] / grouped.groupby(
        ["horizon", actual_col]
    )["patient_weighted_count"].transform("sum")
    grouped.insert(0, "model", model)
    grouped.insert(
        2,
        "horizon_order",
        grouped["horizon"].map({label: i for i, label in enumerate(HORIZON_LABELS, start=1)}),
    )
    return grouped


def _diagnosis_horizon_metrics(
    model: str,
    artifacts: ForecastArtifacts,
    config: ADNIConfig,
    n_bootstrap: int,
    seed: int,
    persistence: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Patient-balanced diagnosis metrics and baseline-to-target transition tables."""

    diagnosis_idx = config.x_cols.index(config.diagnosis_col)
    metadata = artifacts.metadata.reset_index(drop=True)
    horizons = _horizon_values(metadata)
    has_ground_truth = metadata["has_ground_truth"].astype(bool).to_numpy()
    baseline_class = _baseline_diagnosis_classes(artifacts, diagnosis_idx)
    true_class = bin_diagnosis_values(artifacts.truth_true[:, diagnosis_idx])
    if persistence:
        probs = np.eye(len(DIAGNOSIS_CLASS_LABELS), dtype=np.float32)[baseline_class]
    else:
        probs = diagnosis_probabilities_from_samples(
            artifacts.samples_true[:, :, diagnosis_idx]
        )
    predicted_class = np.argmax(probs, axis=1)
    valid = (
        artifacts.generated
        & has_ground_truth
        & artifacts.observed[:, diagnosis_idx]
        & (baseline_class >= 0)
        & (true_class >= 0)
        & np.isfinite(probs).all(axis=1)
    )
    valid_idx = np.flatnonzero(valid)
    baseline_valid = baseline_class[valid]
    true_valid = true_class[valid]
    predicted_valid = predicted_class[valid]
    probs_valid = probs[valid]
    one_hot = np.eye(len(DIAGNOSIS_CLASS_LABELS), dtype=float)[true_valid]
    true_prob = probs_valid[np.arange(len(valid_idx)), true_valid]
    nrps = normalized_ranked_probability_score(probs_valid, true_valid)
    accuracy = (predicted_valid == true_valid).astype(float)
    actual_direction = _diagnosis_direction(baseline_valid, true_valid)
    predicted_direction = _diagnosis_direction(baseline_valid, predicted_valid)
    actual_transition = np.asarray(
        [
            f"{DIAGNOSIS_CLASS_LABELS[source]}->{DIAGNOSIS_CLASS_LABELS[target]}"
            for source, target in zip(baseline_valid, true_valid)
        ],
        dtype=object,
    )
    predicted_transition = np.asarray(
        [
            f"{DIAGNOSIS_CLASS_LABELS[source]}->{DIAGNOSIS_CLASS_LABELS[target]}"
            for source, target in zip(baseline_valid, predicted_valid)
        ],
        dtype=object,
    )
    is_stable = actual_direction == "stable"
    is_progressor = actual_direction == "progression"
    is_regressor = actual_direction == "regression"
    rows = pd.DataFrame(
        {
            "patient_id": metadata.loc[valid, "patient_id"].astype(str).to_numpy(),
            "horizon": horizons[valid],
            "baseline_class": baseline_valid,
            "true_class": true_valid,
            "predicted_class": predicted_valid,
            "actual_transition": actual_transition,
            "predicted_transition": predicted_transition,
            "actual_direction": actual_direction,
            "predicted_direction": predicted_direction,
            "brier": np.sum((probs_valid - one_hot) ** 2, axis=1),
            "nrps": nrps,
            "nll": -np.log(np.clip(true_prob, 1e-8, 1.0)),
            "mean_true_class_prob": true_prob,
            "accuracy": accuracy,
            "stable_accuracy": np.where(is_stable, accuracy, np.nan),
            "progressor_accuracy": np.where(is_progressor, accuracy, np.nan),
            "regressor_accuracy": np.where(is_regressor, accuracy, np.nan),
            "progression_recall": np.where(
                is_progressor,
                (predicted_valid > baseline_valid).astype(float),
                np.nan,
            ),
        }
    )
    metric_cols = [
        "brier",
        "nrps",
        "nll",
        "mean_true_class_prob",
        "accuracy",
        "stable_accuracy",
        "progressor_accuracy",
        "regressor_accuracy",
        "progression_recall",
    ]
    patient_rows = rows.groupby(["horizon", "patient_id"], as_index=False)[metric_cols].mean()
    records = []
    for horizon_order, horizon in enumerate(HORIZON_LABELS, start=1):
        horizon_rows = rows[rows["horizon"].eq(horizon)]
        horizon_patients = patient_rows[patient_rows["horizon"].eq(horizon)]
        if horizon_patients.empty:
            continue
        record = {
            "model": model,
            "model_role": "persistence_baseline" if persistence else "learned_model",
            "horizon": horizon,
            "horizon_order": horizon_order,
            "n_patients": int(horizon_patients["patient_id"].nunique()),
            "n_observed_rows": int(len(horizon_rows)),
            "n_stable_rows": int(horizon_rows["actual_direction"].eq("stable").sum()),
            "n_progressor_rows": int(horizon_rows["actual_direction"].eq("progression").sum()),
            "n_regressor_rows": int(horizon_rows["actual_direction"].eq("regression").sum()),
            "n_stable_patients": int(
                horizon_rows.loc[horizon_rows["actual_direction"].eq("stable"), "patient_id"].nunique()
            ),
            "n_progressor_patients": int(
                horizon_rows.loc[horizon_rows["actual_direction"].eq("progression"), "patient_id"].nunique()
            ),
            "n_regressor_patients": int(
                horizon_rows.loc[horizon_rows["actual_direction"].eq("regression"), "patient_id"].nunique()
            ),
        }
        for metric_idx, metric in enumerate(metric_cols):
            estimate, low, high = _bootstrap_patient_mean(
                horizon_patients[metric],
                n_bootstrap,
                np.random.default_rng(seed + 5000 * horizon_order + 101 * metric_idx),
            )
            record[metric] = estimate
            record[f"{metric}_ci_low"] = low
            record[f"{metric}_ci_high"] = high
        records.append(record)

    transition_confusion = _transition_confusion_table(
        model, rows, "actual_transition", "predicted_transition"
    )
    direction_confusion = _transition_confusion_table(
        model, rows, "actual_direction", "predicted_direction"
    )
    return pd.DataFrame(records), transition_confusion, direction_confusion


def _plot_metric_panels(
    frame: pd.DataFrame,
    metric_specs: list[tuple[str, str]],
    models: list[str],
    output_path: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(1, len(metric_specs), figsize=(5.0 * len(metric_specs), 4.3), squeeze=False)
    x = np.arange(len(HORIZON_LABELS))
    colors = plt.get_cmap("tab10")
    for ax, (metric, ylabel) in zip(axes.ravel(), metric_specs):
        for model_idx, model in enumerate(models):
            subset = frame[frame["model"].eq(model)].sort_values("horizon_order")
            if subset.empty or subset[metric].isna().all():
                continue
            y = subset.set_index("horizon").reindex(HORIZON_LABELS)[metric].to_numpy(dtype=float)
            low = subset.set_index("horizon").reindex(HORIZON_LABELS)[f"{metric}_ci_low"].to_numpy(dtype=float)
            high = subset.set_index("horizon").reindex(HORIZON_LABELS)[f"{metric}_ci_high"].to_numpy(dtype=float)
            label = DEFAULT_MODEL_LABELS.get(model, model)
            ax.plot(x, y, marker="o", linewidth=1.8, color=colors(model_idx), label=label)
            if np.isfinite(low).any() and np.isfinite(high).any():
                ax.fill_between(x, low, high, color=colors(model_idx), alpha=0.12)
        if metric.endswith("coverage_90"):
            ax.axhline(0.9, color="#555555", linestyle="--", linewidth=1.2, label="Nominal 90%")
            ax.set_ylim(0.0, 1.02)
        if metric == "nll":
            ax.set_yscale("log")
        ax.set_xticks(x, HORIZON_LABELS)
        ax.set_xlabel("Autoregressive rollout-event horizon k")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.suptitle(title, y=0.985)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=min(5, len(labels)),
        frameon=True,
    )
    legend_columns = min(5, max(1, len(labels)))
    legend_rows = int(np.ceil(len(labels) / legend_columns))
    # ``tight_layout`` can collapse the log-NLL panel when a two-row figure
    # legend is present. Fixed margins keep every horizon panel the same width.
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.18,
        top=0.76 if legend_rows == 1 else 0.68,
        wspace=0.30,
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _safe_filename(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in str(value))


def _save_transition_confusion_matrices(
    frame: pd.DataFrame,
    output_dir: Path,
    split: str,
    kind: str,
    actual_col: str,
    predicted_col: str,
    labels: tuple[str, ...],
) -> None:
    matrix_dir = output_dir / f"diagnosis_{kind}_confusion_matrices_{split}"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    for (model, horizon), subset in frame.groupby(["model", "horizon"], sort=False):
        matrix = subset.pivot(
            index=actual_col,
            columns=predicted_col,
            values="patient_weighted_fraction",
        ).reindex(index=labels, columns=labels)
        matrix.index.name = f"actual_{kind}"
        matrix.columns.name = f"predicted_{kind}"
        matrix.to_csv(
            matrix_dir
            / f"{_safe_filename(model)}_horizon_{_safe_filename(horizon)}_patient_weighted.csv"
        )


def _plot_direction_confusion_panels(
    frame: pd.DataFrame,
    models: list[str],
    output_dir: Path,
    split: str,
) -> None:
    for model in models:
        fig, axes = plt.subplots(1, len(HORIZON_LABELS), figsize=(15.0, 3.9), squeeze=False)
        image = None
        for ax, horizon in zip(axes.ravel(), HORIZON_LABELS):
            subset = frame[frame["model"].eq(model) & frame["horizon"].eq(horizon)]
            matrix = subset.pivot(
                index="actual_direction",
                columns="predicted_direction",
                values="patient_weighted_fraction",
            ).reindex(index=DIAGNOSIS_DIRECTIONS, columns=DIAGNOSIS_DIRECTIONS)
            values = matrix.to_numpy(dtype=float)
            image = ax.imshow(values, vmin=0.0, vmax=1.0, cmap="Blues")
            for row_idx in range(values.shape[0]):
                for col_idx in range(values.shape[1]):
                    value = values[row_idx, col_idx]
                    if np.isfinite(value):
                        ax.text(
                            col_idx,
                            row_idx,
                            f"{value:.2f}",
                            ha="center",
                            va="center",
                            color="white" if value >= 0.55 else "black",
                            fontsize=9,
                        )
            ax.set_title(f"k={horizon}")
            ax.set_xticks(range(len(DIAGNOSIS_DIRECTIONS)), DIAGNOSIS_DIRECTIONS, rotation=35, ha="right")
            ax.set_yticks(range(len(DIAGNOSIS_DIRECTIONS)), DIAGNOSIS_DIRECTIONS)
            ax.set_xlabel("Predicted transition direction")
            if horizon == HORIZON_LABELS[0]:
                ax.set_ylabel("Actual transition direction")
        if image is not None:
            fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02, label="Patient-weighted row fraction")
        fig.suptitle(
            f"{DEFAULT_MODEL_LABELS.get(model, model)}: diagnosis transition direction",
            y=1.01,
        )
        fig.savefig(
            output_dir / f"diagnosis_direction_confusion_{split}_{_safe_filename(model)}.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)


def analyze_rollout_horizons(
    exp_dir: str | Path,
    split: str,
    models: list[str],
    output_dir: str | Path,
    n_bootstrap: int = 2000,
    seed: int = 142,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    exp_dir = Path(exp_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not models:
        raise ValueError("At least one model is required for rollout-horizon analysis.")
    config = _config_from_forecast(exp_dir / models[0], split)
    continuous_frames = []
    feature_frames = []
    diagnosis_frames = []
    transition_confusion_frames = []
    direction_confusion_frames = []
    reference = None
    for model_idx, model in enumerate(models):
        artifacts = _load_forecast(exp_dir / model, split, config)
        if reference is None:
            reference = artifacts
        else:
            _assert_aligned(reference, artifacts, model)
        continuous, features = _continuous_horizon_metrics(
            model, artifacts, config, n_bootstrap, seed + 100_000 * model_idx
        )
        diagnosis, transition_confusion, direction_confusion = _diagnosis_horizon_metrics(
            model, artifacts, config, n_bootstrap, seed + 100_000 * model_idx
        )
        continuous_frames.append(continuous)
        feature_frames.append(features)
        diagnosis_frames.append(diagnosis)
        transition_confusion_frames.append(transition_confusion)
        direction_confusion_frames.append(direction_confusion)

    persistence_model = "diagnosis_persistence"
    persistence, persistence_transitions, persistence_directions = _diagnosis_horizon_metrics(
        persistence_model,
        reference,
        config,
        n_bootstrap,
        seed + 100_000 * len(models),
        persistence=True,
    )
    diagnosis_frames.append(persistence)
    transition_confusion_frames.append(persistence_transitions)
    direction_confusion_frames.append(persistence_directions)
    diagnosis_models = [*models, persistence_model]

    continuous_all = pd.concat(continuous_frames, ignore_index=True)
    feature_all = pd.concat(feature_frames, ignore_index=True)
    diagnosis_all = pd.concat(diagnosis_frames, ignore_index=True)
    transition_confusion_all = pd.concat(transition_confusion_frames, ignore_index=True)
    direction_confusion_all = pd.concat(direction_confusion_frames, ignore_index=True)
    continuous_all.to_csv(output_dir / f"rollout_horizon_continuous_{split}.csv", index=False)
    feature_all.to_csv(output_dir / f"rollout_horizon_features_{split}.csv", index=False)
    diagnosis_all.to_csv(output_dir / f"rollout_horizon_diagnosis_{split}.csv", index=False)
    transition_confusion_all.to_csv(
        output_dir / f"rollout_horizon_diagnosis_transition_confusion_{split}.csv",
        index=False,
    )
    direction_confusion_all.to_csv(
        output_dir / f"rollout_horizon_diagnosis_direction_confusion_{split}.csv",
        index=False,
    )
    _plot_metric_panels(
        continuous_all,
        [
            (
                "macro_patient_normalized_mae",
                "Patient-macro raw-value train-normalized MAE",
            ),
            (
                "macro_patient_normalized_crps",
                "Patient-macro raw-value train-normalized CRPS",
            ),
            ("macro_patient_coverage_90", "Patient-balanced 90% coverage"),
            (
                "macro_patient_normalized_width_90",
                "Patient-macro normalized 90% interval width",
            ),
        ],
        models,
        output_dir / f"rollout_horizon_continuous_{split}.png",
        "Continuous biomarkers vs autoregressive rollout-event horizon",
    )
    _plot_metric_panels(
        diagnosis_all,
        [
            ("nrps", "Diagnosis normalized ranked probability score"),
            ("nll", "Diagnosis NLL (log scale)"),
        ],
        diagnosis_models,
        output_dir / f"rollout_horizon_diagnosis_{split}.png",
        "Primary probabilistic diagnosis metrics vs rollout-event horizon",
    )
    _plot_metric_panels(
        diagnosis_all,
        [
            ("accuracy", "Overall diagnosis accuracy"),
            ("stable_accuracy", "Stable-case accuracy"),
            ("progressor_accuracy", "Progressor exact-class accuracy"),
            ("progression_recall", "Progression recall"),
        ],
        diagnosis_models,
        output_dir / f"rollout_horizon_diagnosis_stratified_{split}.png",
        "Diagnosis discrimination by baseline-to-target status",
    )
    _save_transition_confusion_matrices(
        transition_confusion_all,
        output_dir,
        split,
        "transition",
        "actual_transition",
        "predicted_transition",
        DIAGNOSIS_TRANSITIONS,
    )
    _save_transition_confusion_matrices(
        direction_confusion_all,
        output_dir,
        split,
        "direction",
        "actual_direction",
        "predicted_direction",
        DIAGNOSIS_DIRECTIONS,
    )
    _plot_direction_confusion_panels(
        direction_confusion_all,
        diagnosis_models,
        output_dir,
        split,
    )
    return continuous_all, feature_all, diagnosis_all


def main(argv=None):
    args = build_parser().parse_args(argv)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(args.exp_dir) / f"rollout_horizon_{args.split}_primary_models"
    )
    continuous, _, diagnosis = analyze_rollout_horizons(
        args.exp_dir,
        args.split,
        args.models,
        output_dir,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    print(continuous.to_string(index=False))
    print(diagnosis.to_string(index=False))
    print(f"Saved rollout-horizon analysis to: {output_dir}")


if __name__ == "__main__":
    main()
