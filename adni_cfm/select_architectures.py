"""Select model architectures from masked sparse-validation rollouts only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .evaluate import load_model_arrays
    from .metrics import (
        diagnosis_probability_frame,
        evaluate_patient_balanced_normalized,
        evaluate_samples,
        summarize_diagnosis_probabilities_patient_balanced,
    )
except ImportError:  # pragma: no cover - direct script usage
    from evaluate import load_model_arrays
    from metrics import (
        diagnosis_probability_frame,
        evaluate_patient_balanced_normalized,
        evaluate_samples,
        summarize_diagnosis_probabilities_patient_balanced,
    )


COMPOSITE_CRITERION = "macro_patient_composite_proper_score"


def composite_crps_brier_score(
    continuous_macro_crps: float,
    diagnosis_normalized_brier: float,
    n_continuous_features: int,
) -> float:
    """Equal-state-dimension proper score for architecture selection.

    Continuous CRPS is already macro-averaged over continuous features after
    scaling raw values with their training ranges. The multiclass Brier score
    is divided by two so that its three-class range [0, 2] maps to [0, 1].
    Unlike nRPS, normalized Brier does not reduce the penalty for confusing
    adjacent ordered classes. The final weighted mean treats diagnosis as one
    additional state dimension.
    """

    continuous_macro_crps = float(continuous_macro_crps)
    diagnosis_normalized_brier = float(diagnosis_normalized_brier)
    n_continuous_features = int(n_continuous_features)
    if n_continuous_features <= 0:
        raise ValueError("n_continuous_features must be positive.")
    if not np.isfinite(continuous_macro_crps) or continuous_macro_crps < 0.0:
        raise ValueError("continuous_macro_crps must be finite and nonnegative.")
    if (
        not np.isfinite(diagnosis_normalized_brier)
        or not 0.0 <= diagnosis_normalized_brier <= 1.0 + 1e-8
    ):
        raise ValueError("diagnosis_normalized_brier must lie in [0, 1].")
    return float(
        (
            n_continuous_features * continuous_macro_crps
            + diagnosis_normalized_brier
        )
        / (n_continuous_features + 1)
    )


def evaluation_target_signature(
    metadata: pd.DataFrame,
    truth_true: np.ndarray,
    generated: np.ndarray,
    observed: np.ndarray,
) -> str:
    """Hash the ordered sparse targets/masks used by every candidate."""

    digest = hashlib.sha256()
    digest.update(metadata.to_csv(index=False).encode("utf-8"))
    truth = np.asarray(truth_true, dtype=np.float32)
    truth_finite = np.isfinite(truth)
    digest.update(np.asarray(truth.shape, dtype=np.int64).tobytes())
    digest.update(truth_finite.astype(np.uint8).tobytes())
    digest.update(np.where(truth_finite, truth, 0.0).astype(np.float32).tobytes())
    digest.update(np.asarray(generated, dtype=np.uint8).tobytes())
    digest.update(np.asarray(observed, dtype=np.uint8).tobytes())
    return digest.hexdigest()


def _family(name: str) -> str:
    if name.startswith("flow_matching_delta"):
        return "flow_matching_delta"
    if name.startswith("deterministic_mlp"):
        return "deterministic_mlp"
    if name.startswith("hetero_mlp"):
        return "hetero_mlp"
    return name


def _one_row(run_dir: Path, expected_samples: int, expected_seed: int) -> dict:
    split_dir = run_dir / "validation"
    evaluation_dir = run_dir / "evaluation" / "validation"
    provenance_path = split_dir / "inference_provenance.json"
    patient_path = evaluation_dir / "normalized_patient_balanced_summary_metrics.csv"
    cell_path = evaluation_dir / "normalized_summary_metrics.csv"
    diagnosis_patient_path = (
        evaluation_dir / "diagnosis_patient_balanced_summary_metrics.csv"
    )
    required = [
        provenance_path,
        patient_path,
        cell_path,
        diagnosis_patient_path,
        split_dir / "observed_feature_mask.npy",
        split_dir / "generated_mask.npy",
        split_dir / "samples_evaluation_norm.npy",
        split_dir / "truth_evaluation_norm.npy",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{run_dir.name}: missing sparse-validation artifacts: {missing}")
    with provenance_path.open("r", encoding="utf-8") as handle:
        provenance = json.load(handle)
    if provenance.get("fit_called") is not False:
        raise ValueError(f"{run_dir.name}: validation forecast was not checkpoint-only.")
    if provenance.get("rollout_split") != "validation":
        raise ValueError(f"{run_dir.name}: provenance is not validation-only.")
    if provenance.get("test_artifacts_opened", False) is not False:
        raise ValueError(f"{run_dir.name}: test artifact was opened during selection.")
    if int(provenance.get("n_samples", -1)) != int(expected_samples):
        raise ValueError(
            f"{run_dir.name}: expected {expected_samples} samples, found "
            f"{provenance.get('n_samples')}."
        )
    if int(provenance.get("seed", -1)) != int(expected_seed):
        raise ValueError(
            f"{run_dir.name}: expected seed {expected_seed}, found {provenance.get('seed')}."
        )

    patient = pd.read_csv(patient_path).iloc[0].to_dict()
    cell = pd.read_csv(cell_path).iloc[0].to_dict()
    with (split_dir / "norm_stats.json").open("r", encoding="utf-8") as handle:
        norm_stats = json.load(handle)
    feature_order = norm_stats["x_feature_order"]
    expected_normalization = {
        "space": "raw native feature values after prediction inverse transform",
        "truth_source": "original observed raw values",
        "method": "train_raw_minmax",
        "range": [0.0, 1.0],
        "clipped": False,
        "fit_split": "train_only",
    }
    if norm_stats.get("evaluation_normalization") != expected_normalization:
        raise ValueError(
            f"{run_dir.name}: unexpected evaluation normalization contract: "
            f"{norm_stats.get('evaluation_normalization')}."
        )
    (
        samples_true, truth_true, generated, observed,
        samples_evaluation_norm, truth_evaluation_norm,
        metadata, _,
    ) = load_model_arrays(
        run_dir, split_name="validation", feature_names=list(feature_order)
    )
    continuous_indices = [
        idx for idx, feature in enumerate(feature_order) if feature != "diagnosis"
    ]
    if "diagnosis" not in feature_order:
        raise ValueError(
            f"{run_dir.name}: diagnosis is required by {COMPOSITE_CRITERION}."
        )
    diagnosis_idx = feature_order.index("diagnosis")
    if int(patient["n_observed_cells"]) != int(
        observed[generated][:, continuous_indices].sum()
    ):
        raise ValueError(
            f"{run_dir.name}: masked continuous-cell count does not match saved metrics."
        )
    recomputed_patient, _, _ = evaluate_patient_balanced_normalized(
        samples_evaluation_norm,
        truth_evaluation_norm,
        feature_order,
        patient_ids=metadata["patient_id"],
        mask=generated,
        observed_feature_mask=observed,
        exclude_features=["diagnosis"],
    )
    recomputed_patient = recomputed_patient.iloc[0]
    patient_metric_names = [
        "n_patients",
        "n_observed_cells",
        "n_features",
        "macro_patient_normalized_mae",
        "macro_patient_normalized_rmse",
        "macro_patient_normalized_crps",
        "macro_patient_coverage_90",
        "macro_patient_normalized_width_90",
    ]
    for metric in patient_metric_names:
        if not np.isclose(float(patient[metric]), float(recomputed_patient[metric])):
            raise ValueError(
                f"{run_dir.name}: saved patient metric `{metric}` is stale or inconsistent."
            )
    if int(patient["n_features"]) != len(continuous_indices):
        raise ValueError(
            f"{run_dir.name}: continuous metric contains {patient['n_features']} features, "
            f"but {len(continuous_indices)} are expected from the saved feature order."
        )
    if len(continuous_indices) != 6:
        raise ValueError(
            f"{run_dir.name}: the prespecified composite requires six continuous state "
            f"variables, found {len(continuous_indices)}."
        )

    recomputed_cell_summary, recomputed_cell_detail = evaluate_samples(
        samples_evaluation_norm,
        truth_evaluation_norm,
        feature_order,
        mask=generated,
        observed_feature_mask=observed,
        samples_norm=samples_evaluation_norm,
        truth_norm=truth_evaluation_norm,
        exclude_features=["diagnosis"],
    )
    recomputed_cell_summary = recomputed_cell_summary.iloc[0]
    coverage_90 = recomputed_cell_detail.loc[
        recomputed_cell_detail["level"].eq(0.9)
    ]
    recomputed_cell = {
        "macro_normalized_mae": recomputed_cell_summary["mae_mean"],
        "macro_normalized_rmse": recomputed_cell_summary["rmse_mean"],
        "macro_normalized_crps": recomputed_cell_summary["crps_mean"],
        "macro_coverage_90": coverage_90["coverage"].mean(),
        "macro_normalized_width_90": coverage_90["width"].mean(),
    }
    for metric, value in recomputed_cell.items():
        if not np.isclose(float(cell[metric]), float(value)):
            raise ValueError(
                f"{run_dir.name}: saved observed-cell metric `{metric}` is stale or inconsistent."
            )

    diagnosis_mask = generated & observed[:, diagnosis_idx]
    diagnosis_frame = diagnosis_probability_frame(
        samples_true,
        truth_true,
        feature_order,
        metadata,
        mask=diagnosis_mask,
    )
    recomputed_diagnosis = summarize_diagnosis_probabilities_patient_balanced(
        diagnosis_frame,
        label="overall",
    )
    if len(recomputed_diagnosis) != 1:
        raise ValueError(
            f"{run_dir.name}: no patient-macro diagnosis score is available."
        )
    recomputed_diagnosis = recomputed_diagnosis.iloc[0]
    saved_diagnosis = pd.read_csv(diagnosis_patient_path)
    saved_diagnosis = saved_diagnosis.loc[
        saved_diagnosis["diagnosis_metric_group"].eq("overall")
    ]
    if len(saved_diagnosis) != 1:
        raise ValueError(
            f"{run_dir.name}: expected one saved overall patient-macro diagnosis row."
        )
    saved_diagnosis = saved_diagnosis.iloc[0]
    diagnosis_metric_names = [
        "n_patients",
        "n_rows",
        "accuracy",
        "mean_true_class_prob",
        "brier",
        "nrps",
        "nll",
    ]
    for metric in diagnosis_metric_names:
        if not np.isclose(
            float(saved_diagnosis[metric]),
            float(recomputed_diagnosis[metric]),
        ):
            raise ValueError(
                f"{run_dir.name}: saved patient-macro diagnosis `{metric}` is stale "
                "or inconsistent."
            )

    diagnosis_brier = float(recomputed_diagnosis["brier"])
    diagnosis_normalized_brier = diagnosis_brier / 2.0
    diagnosis_nrps = float(recomputed_diagnosis["nrps"])
    n_continuous_features = len(continuous_indices)
    composite_score = composite_crps_brier_score(
        patient["macro_patient_normalized_crps"],
        diagnosis_normalized_brier,
        n_continuous_features,
    )
    return {
        "model": run_dir.name,
        "architecture_family": _family(run_dir.name),
        "selection_split": "sparse_validation",
        "rollout_mode": "autoregressive_open_loop",
        "masking": (
            "observed_feature_mask; continuous and diagnosis scores use only their "
            "respective observed sparse targets"
        ),
        "normalization_domain": (
            "raw native values affinely normalized by train-only feature extrema; "
            "the training range maps to [0,1], while held-out values are not clipped "
            "and may lie outside that interval"
        ),
        "n_patients": int(patient["n_patients"]),
        "n_observed_cells": int(patient["n_observed_cells"]),
        "macro_patient_normalized_mae": patient["macro_patient_normalized_mae"],
        "macro_patient_normalized_rmse": patient["macro_patient_normalized_rmse"],
        "macro_patient_normalized_crps": patient["macro_patient_normalized_crps"],
        "macro_patient_coverage_90": patient["macro_patient_coverage_90"],
        "macro_patient_normalized_width_90": patient[
            "macro_patient_normalized_width_90"
        ],
        "diagnosis_n_patients": int(recomputed_diagnosis["n_patients"]),
        "diagnosis_n_rows": int(recomputed_diagnosis["n_rows"]),
        "macro_patient_diagnosis_accuracy": recomputed_diagnosis["accuracy"],
        "macro_patient_diagnosis_mean_true_class_probability": recomputed_diagnosis[
            "mean_true_class_prob"
        ],
        "macro_patient_diagnosis_brier": diagnosis_brier,
        "macro_patient_diagnosis_normalized_brier": diagnosis_normalized_brier,
        "macro_patient_diagnosis_nrps": diagnosis_nrps,
        "macro_patient_diagnosis_nll": recomputed_diagnosis["nll"],
        "n_continuous_features_in_composite_score": n_continuous_features,
        COMPOSITE_CRITERION: composite_score,
        "observed_cell_macro_normalized_mae": cell["macro_normalized_mae"],
        "observed_cell_macro_normalized_rmse": cell["macro_normalized_rmse"],
        "observed_cell_macro_normalized_crps": cell["macro_normalized_crps"],
        "observed_cell_macro_coverage_90": cell["macro_coverage_90"],
        "observed_cell_macro_normalized_width_90": cell[
            "macro_normalized_width_90"
        ],
        "checkpoint_run_config_sha256": provenance.get("checkpoint_run_config_sha256"),
        "evaluation_target_signature": evaluation_target_signature(
            metadata, truth_true, generated, observed
        ),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument(
        "--criterion",
        default=COMPOSITE_CRITERION,
        choices=[
            COMPOSITE_CRITERION,
            "macro_patient_normalized_crps",
            "observed_cell_macro_normalized_crps",
        ],
    )
    parser.add_argument("--expected-samples", type=int, default=200)
    parser.add_argument("--expected-seed", type=int, default=142)
    args = parser.parse_args(argv)
    root = Path(args.output_root).expanduser().resolve()
    rows = pd.DataFrame(
        [
            _one_row(root / name, args.expected_samples, args.expected_seed)
            for name in args.models
        ]
    )
    invariant_count_columns = [
        "n_patients",
        "n_observed_cells",
        "diagnosis_n_patients",
        "diagnosis_n_rows",
        "n_continuous_features_in_composite_score",
        "evaluation_target_signature",
    ]
    inconsistent_counts = {
        column: rows[column].tolist()
        for column in invariant_count_columns
        if rows[column].nunique(dropna=False) != 1
    }
    if inconsistent_counts:
        raise ValueError(
            "Architecture candidates were not scored on identical sparse-validation "
            f"targets: {inconsistent_counts}"
        )
    rows["selected_within_architecture_family"] = False
    rows["selected_continuous_crps_sensitivity"] = False
    for _, group in rows.groupby("architecture_family"):
        winner_idx = group[args.criterion].astype(float).idxmin()
        rows.loc[winner_idx, "selected_within_architecture_family"] = True
        continuous_winner_idx = group["macro_patient_normalized_crps"].astype(float).idxmin()
        rows.loc[
            continuous_winner_idx, "selected_continuous_crps_sensitivity"
        ] = True
    rows = rows.sort_values(
        ["architecture_family", args.criterion, "model"], ignore_index=True
    )
    output_path = root / "sparse_validation_architecture_selection.csv"
    rows.to_csv(output_path, index=False)
    protocol = {
        "selection_split": "validation sparse-event rollout only",
        "checkpoint_training_monitor": "model-specific aligned-validation objective only",
        "rollout": "checkpoint-only autoregressive open-loop from observed baseline",
        "mask": (
            "score each continuous feature and diagnosis only where that target is observed"
        ),
        "patient_weighting": (
            "continuous: average visits within patient-feature, patients within feature, "
            "then macro features; diagnosis: average visits within patient, then patients"
        ),
        "composite_score_formula": (
            "(n_continuous_features * macro_patient_normalized_crps + "
            "macro_patient_diagnosis_normalized_brier) / "
            "(n_continuous_features + 1)"
        ),
        "composite_score_weighting": (
            "equal state-dimension weighting; six continuous features and diagnosis each "
            "receive weight 1/7"
        ),
        "diagnosis_selection_metric": (
            "patient-macro multiclass Brier score divided by two to map its [0,2] "
            "range to [0,1]; it treats all completely wrong hard-class forecasts "
            "equally rather than discounting adjacent-class errors; accuracy, nRPS, "
            "and NLL are reported but do not select architectures"
        ),
        "normalization_domain": (
            "raw native values affinely normalized by train-only feature extrema; "
            "the training range maps to [0,1], while held-out values are not clipped "
            "and may lie outside that interval"
        ),
        "primary_criterion": args.criterion,
        "sensitivity_analysis": (
            "selected_continuous_crps_sensitivity reports whether continuous-only "
            "nCRPS would select a different architecture"
        ),
        "n_samples": int(args.expected_samples),
        "seed": int(args.expected_seed),
        "test_targets_read": False,
        "test_artifacts_opened": False,
        "results": str(output_path),
    }
    with (root / "sparse_validation_architecture_selection_protocol.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(protocol, handle, indent=2)
    print(rows.to_string(index=False))


if __name__ == "__main__":
    main()
