"""Evaluate validation or test sparse-event rollouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .config import ADNIConfig, DIAGNOSIS_COL, default_comparison_root, discover_project_root
    from .data import verify_evaluation_normalization_artifacts
    from .metrics import (
        diagnosis_patient_balanced_summary_tables,
        diagnosis_probability_frame,
        diagnosis_summary_tables,
        evaluate_patient_balanced_normalized,
        evaluate_samples,
    )
except ImportError:  # pragma: no cover - direct script usage
    from config import ADNIConfig, DIAGNOSIS_COL, default_comparison_root, discover_project_root
    from data import verify_evaluation_normalization_artifacts
    from metrics import (
        diagnosis_patient_balanced_summary_tables,
        diagnosis_probability_frame,
        diagnosis_summary_tables,
        evaluate_patient_balanced_normalized,
        evaluate_samples,
    )


def load_model_arrays(
    model_dir: str | Path,
    split_name: str = "validation",
    feature_names: list[str] | None = None,
):
    split_name = str(split_name).strip().lower()
    if split_name not in {"validation", "test"}:
        raise ValueError("split_name must be 'validation' or 'test'.")
    model_dir = Path(model_dir)
    split_dir = model_dir / split_name
    required = [
        "samples_true.npy", "truth_true.npy", "generated_mask.npy",
        "samples_evaluation_norm.npy", "truth_evaluation_norm.npy",
        "observed_feature_mask.npy", "metadata.csv", "norm_stats.json",
    ]
    missing = [name for name in required if not (split_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"{split_dir} is missing: {', '.join(missing)}")

    samples_true = np.load(split_dir / "samples_true.npy").astype(np.float32)
    truth_true = np.load(split_dir / "truth_true.npy").astype(np.float32)
    generated = np.load(split_dir / "generated_mask.npy").astype(bool)
    observed = np.load(split_dir / "observed_feature_mask.npy").astype(bool)
    metadata = pd.read_csv(split_dir / "metadata.csv").reset_index(drop=True)
    samples_evaluation_norm = np.load(
        split_dir / "samples_evaluation_norm.npy"
    ).astype(np.float32)
    truth_evaluation_norm = np.load(
        split_dir / "truth_evaluation_norm.npy"
    ).astype(np.float32)
    with (split_dir / "norm_stats.json").open("r", encoding="utf-8") as handle:
        norm_stats = json.load(handle)
    saved_feature_names = norm_stats.get("x_feature_order")
    if not saved_feature_names:
        raise ValueError(f"{split_dir}: norm_stats is missing x_feature_order.")
    if feature_names is not None and list(feature_names) != list(saved_feature_names):
        raise ValueError(f"{split_dir}: requested and saved feature orders differ.")
    feature_names = list(saved_feature_names)

    if samples_true.ndim != 3:
        raise ValueError(
            f"{split_dir}: samples_true must have shape (rows, draws, features)."
        )
    if truth_true.ndim != 2:
        raise ValueError(f"{split_dir}: truth_true must have shape (rows, features).")
    n_rows = samples_true.shape[0]
    if truth_true.shape[0] != n_rows or len(metadata) != n_rows:
        raise ValueError(f"{split_dir}: forecast arrays and metadata have inconsistent rows.")
    if observed.shape != truth_true.shape:
        raise ValueError(f"{split_dir}: observed feature mask does not match truth shape.")
    if not np.array_equal(observed, np.isfinite(truth_true)):
        raise ValueError(
            f"{split_dir}: observed feature mask must exactly identify finite raw targets."
        )
    if samples_evaluation_norm.shape != samples_true.shape:
        raise ValueError(
            f"{split_dir}: evaluation-normalized samples do not match native sample shape."
        )
    if truth_evaluation_norm.shape != truth_true.shape:
        raise ValueError(
            f"{split_dir}: evaluation-normalized truth does not match native truth shape."
        )
    if generated.shape != (n_rows,):
        raise ValueError(f"{split_dir}: generated mask does not match forecast rows.")
    any_finite = np.isfinite(samples_true).any(axis=(1, 2))
    fully_finite = np.isfinite(samples_true).all(axis=(1, 2))
    if np.any(any_finite & ~fully_finite):
        examples = np.flatnonzero(any_finite & ~fully_finite)[:5].tolist()
        raise ValueError(
            f"{split_dir}: partially generated sample rows are invalid; examples={examples}."
        )
    if not np.array_equal(generated, fully_finite):
        raise ValueError(f"{split_dir}: generated mask disagrees with sample finiteness.")
    verify_evaluation_normalization_artifacts(
        samples_true,
        truth_true,
        samples_evaluation_norm,
        truth_evaluation_norm,
        feature_names,
        norm_stats,
        context=str(split_dir),
    )
    return (
        samples_true,
        truth_true,
        generated,
        observed,
        samples_evaluation_norm,
        truth_evaluation_norm,
        metadata,
        split_dir,
    )


def infer_feature_names(model_dir: str | Path, fallback_feature_names: list[str], split_name="validation"):
    norm_stats_path = Path(model_dir) / split_name / "norm_stats.json"
    if norm_stats_path.exists():
        with open(norm_stats_path, "r", encoding="utf-8") as handle:
            feature_names = json.load(handle).get("x_feature_order")
        if feature_names:
            return list(feature_names)
    return list(fallback_feature_names)


def evaluate_model_dir(
    model_dir: str | Path,
    feature_names: list[str] | None = None,
    exclude_diagnosis_from_continuous: bool = True,
    split_name: str = "validation",
):
    """Evaluate exactly one split; validation and test are never pooled."""

    model_dir = Path(model_dir)
    config = ADNIConfig()
    feature_names = infer_feature_names(
        model_dir,
        feature_names if feature_names is not None else config.x_cols,
        split_name=split_name,
    )
    (
        samples_true, truth_true, generated, observed,
        samples_evaluation_norm, truth_evaluation_norm,
        metadata, split_dir,
    ) = load_model_arrays(
        model_dir, split_name=split_name, feature_names=feature_names
    )

    exclude = (
        [DIAGNOSIS_COL]
        if exclude_diagnosis_from_continuous and DIAGNOSIS_COL in feature_names
        else []
    )
    summary_df, detail_df = evaluate_samples(
        samples_true,
        truth_true,
        feature_names,
        mask=generated,
        observed_feature_mask=observed,
        samples_norm=samples_evaluation_norm,
        truth_norm=truth_evaluation_norm,
        exclude_features=exclude,
    )
    for frame in (summary_df, detail_df):
        frame.insert(0, "model", model_dir.name)
        frame.insert(1, "split", split_name)

    out_dir = model_dir / "evaluation" / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_dir / "summary_metrics.csv", index=False)
    detail_df.to_csv(out_dir / "feature_metrics.csv", index=False)

    # Native-unit and observed-cell-weighted feature metrics remain useful
    # secondary audits. Primary cross-feature reporting is patient-balanced and
    # train-normalized so dense follow-up and large measurement units cannot
    # dominate the comparison. These values are normalized directly from raw
    # native measurements with raw training ranges; nonlinear model/logit space
    # is never used for reported normalized error.
    normalized_summary_df, normalized_detail_df = evaluate_samples(
        samples_evaluation_norm,
        truth_evaluation_norm,
        feature_names,
        mask=generated,
        observed_feature_mask=observed,
        samples_norm=samples_evaluation_norm,
        truth_norm=truth_evaluation_norm,
        exclude_features=exclude,
    )
    normalized_summary_df = normalized_summary_df.rename(
        columns={
            "mae_mean": "macro_normalized_mae",
            "rmse_mean": "macro_normalized_rmse",
            "crps_mean": "macro_normalized_crps",
        }
    )
    normalized_detail_df = normalized_detail_df.rename(
        columns={
            "mae": "normalized_mae",
            "rmse": "normalized_rmse",
            "crps": "normalized_crps",
            "width": "normalized_width",
        }
    )
    coverage_90 = normalized_detail_df.loc[
        normalized_detail_df["level"].eq(0.9)
    ]
    normalized_summary_df["macro_coverage_90"] = float(
        coverage_90["coverage"].mean()
    )
    normalized_summary_df["macro_normalized_width_90"] = float(
        coverage_90["normalized_width"].mean()
    )
    for frame in (normalized_summary_df, normalized_detail_df):
        frame["normalization_space"] = (
            "raw_native_train_minmax_0_1_no_clipping"
        )
        frame.insert(0, "model", model_dir.name)
        frame.insert(1, "split", split_name)
    normalized_summary_df.to_csv(
        out_dir / "normalized_summary_metrics.csv", index=False
    )
    normalized_detail_df.to_csv(
        out_dir / "normalized_feature_metrics.csv", index=False
    )
    patient_summary_df, patient_feature_df, patient_level_df = (
        evaluate_patient_balanced_normalized(
            samples_evaluation_norm,
            truth_evaluation_norm,
            feature_names,
            patient_ids=metadata["patient_id"],
            mask=generated,
            observed_feature_mask=observed,
            exclude_features=exclude,
        )
    )
    for frame in (patient_summary_df, patient_feature_df, patient_level_df):
        frame["normalization_space"] = (
            "raw_native_train_minmax_0_1_no_clipping"
        )
        frame.insert(0, "model", model_dir.name)
        frame.insert(1, "split", split_name)
    patient_summary_df.to_csv(
        out_dir / "normalized_patient_balanced_summary_metrics.csv", index=False
    )
    patient_feature_df.to_csv(
        out_dir / "normalized_patient_balanced_feature_metrics.csv", index=False
    )
    patient_level_df.to_csv(
        out_dir / "normalized_patient_feature_metrics.csv", index=False
    )

    diagnosis_df = pd.DataFrame()
    diagnosis_summary_df = pd.DataFrame()
    diagnosis_patient_balanced_df = pd.DataFrame()
    diagnosis_confusion_df = pd.DataFrame()
    if DIAGNOSIS_COL in feature_names:
        diagnosis_idx = feature_names.index(DIAGNOSIS_COL)
        diagnosis_mask = generated & observed[:, diagnosis_idx]
        diagnosis_df = diagnosis_probability_frame(
            samples_true, truth_true, feature_names, metadata, mask=diagnosis_mask
        )
        diagnosis_summary_df, diagnosis_confusion_df = diagnosis_summary_tables(diagnosis_df)
        diagnosis_patient_balanced_df = diagnosis_patient_balanced_summary_tables(
            diagnosis_df
        )
        for frame in (diagnosis_df, diagnosis_summary_df, diagnosis_confusion_df):
            if not frame.empty:
                frame.insert(0, "model", model_dir.name)
                frame.insert(1, "split", split_name)
        if not diagnosis_patient_balanced_df.empty:
            diagnosis_patient_balanced_df.insert(0, "model", model_dir.name)
            diagnosis_patient_balanced_df.insert(1, "split", split_name)
        diagnosis_df.to_csv(out_dir / "diagnosis_probabilities.csv", index=False)
        diagnosis_summary_df.to_csv(out_dir / "diagnosis_summary_metrics.csv", index=False)
        diagnosis_patient_balanced_df.to_csv(
            out_dir / "diagnosis_patient_balanced_summary_metrics.csv", index=False
        )
        diagnosis_confusion_df.to_csv(out_dir / "diagnosis_confusion_matrices.csv", index=False)

    return summary_df, detail_df, diagnosis_summary_df, diagnosis_confusion_df, diagnosis_df


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-root", default=None)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args(argv)

    config = ADNIConfig()
    if args.model_dir:
        model_dirs = [Path(args.model_dir)]
        root = model_dirs[0].parent
    else:
        root = Path(args.models_root) if args.models_root else default_comparison_root(discover_project_root())
        model_dirs = sorted(
            p for p in root.iterdir() if p.is_dir() and (p / args.split).is_dir()
        )
    if not model_dirs:
        raise FileNotFoundError(
            f"No model directories containing a {args.split!r} forecast were found."
        )

    summaries, details, diagnosis_summaries, diagnosis_confusions = [], [], [], []
    for model_dir in model_dirs:
        summary, detail, diag_summary, diag_confusion, _ = evaluate_model_dir(
            model_dir, config.x_cols, split_name=args.split
        )
        summaries.append(summary)
        details.append(detail)
        if not diag_summary.empty:
            diagnosis_summaries.append(diag_summary)
        if not diag_confusion.empty:
            diagnosis_confusions.append(diag_confusion)
        print(summary.to_string(index=False))

    if summaries and not args.model_dir:
        pd.concat(summaries, ignore_index=True).to_csv(
            root / f"all_model_{args.split}_summary_metrics.csv", index=False
        )
        pd.concat(details, ignore_index=True).to_csv(
            root / f"all_model_{args.split}_feature_metrics.csv", index=False
        )
        if diagnosis_summaries:
            pd.concat(diagnosis_summaries, ignore_index=True).to_csv(
                root / f"all_model_{args.split}_diagnosis_summary_metrics.csv", index=False
            )
        if diagnosis_confusions:
            pd.concat(diagnosis_confusions, ignore_index=True).to_csv(
                root / f"all_model_{args.split}_diagnosis_confusion_matrices.csv", index=False
            )


if __name__ == "__main__":
    main()
