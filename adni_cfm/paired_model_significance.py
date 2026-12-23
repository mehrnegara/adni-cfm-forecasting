"""Paired patient-level significance tests for two ADNI model rollouts."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .config import ADNIConfig, DIAGNOSIS_COL, default_comparison_root, discover_project_root
    from .data import verify_evaluation_normalization_artifacts
except ImportError:  # pragma: no cover - direct script usage
    from config import ADNIConfig, DIAGNOSIS_COL, default_comparison_root, discover_project_root
    from data import verify_evaluation_normalization_artifacts


@dataclass
class Forecast:
    model: str
    split: str
    samples_evaluation_norm: np.ndarray
    truth_evaluation_norm: np.ndarray
    mask: np.ndarray
    observed_feature_mask: np.ndarray
    metadata: pd.DataFrame
    feature_names: list[str]


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", default=None)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--model-a", default="flow_matching_delta")
    parser.add_argument("--model-b", default="linear_mixed_effects")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--features", nargs="+", default=None)
    parser.add_argument("--interval-level", type=float, default=0.90)
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--n-permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=142)
    return parser.parse_args(argv)


def safe_name(value: str) -> str:
    return str(value).replace("/", "_").replace(" ", "_")


def forecast_dirs(model_dir: Path) -> list[Path]:
    return [p for p in (model_dir / "validation", model_dir / "test") if p.is_dir()]


def infer_feature_names(split_dir: Path, config: ADNIConfig) -> list[str]:
    norm_stats_path = split_dir / "norm_stats.json"
    if not norm_stats_path.exists():
        return list(config.x_cols)
    with open(norm_stats_path, "r", encoding="utf-8") as handle:
        norm_stats = json.load(handle)
    return list(norm_stats.get("x_feature_order", config.x_cols))


def load_forecast(model_dir: Path, split_name: str, config: ADNIConfig) -> Forecast:
    split_dir = model_dir / split_name
    required = [
        "samples_evaluation_norm.npy", "truth_evaluation_norm.npy", "generated_mask.npy",
        "samples_true.npy", "truth_true.npy", "observed_feature_mask.npy",
        "metadata.csv", "norm_stats.json",
    ]
    missing = [name for name in required if not (split_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"{split_dir} is missing: {', '.join(missing)}")
    samples_evaluation_norm = np.load(
        split_dir / "samples_evaluation_norm.npy"
    ).astype(np.float32)
    truth_evaluation_norm = np.load(
        split_dir / "truth_evaluation_norm.npy"
    ).astype(np.float32)
    samples_true = np.load(split_dir / "samples_true.npy").astype(np.float32)
    truth_true = np.load(split_dir / "truth_true.npy").astype(np.float32)
    mask = np.load(split_dir / "generated_mask.npy").astype(bool)
    observed_feature_mask = np.load(split_dir / "observed_feature_mask.npy").astype(bool)
    metadata = pd.read_csv(split_dir / "metadata.csv").reset_index(drop=True)
    feature_names = infer_feature_names(split_dir, config)
    if (
        len(metadata) != samples_evaluation_norm.shape[0]
        or truth_evaluation_norm.shape[0] != samples_evaluation_norm.shape[0]
    ):
        raise ValueError(f"{split_dir}: arrays and metadata have inconsistent row counts.")
    if samples_true.shape != samples_evaluation_norm.shape:
        raise ValueError(f"{split_dir}: native and normalized sample shapes differ.")
    if truth_true.shape != truth_evaluation_norm.shape:
        raise ValueError(f"{split_dir}: native and normalized truth shapes differ.")
    if observed_feature_mask.shape != truth_true.shape:
        raise ValueError(f"{split_dir}: observed feature mask has the wrong shape.")
    if not np.array_equal(observed_feature_mask, np.isfinite(truth_true)):
        raise ValueError(
            f"{split_dir}: observed feature mask does not exactly match finite raw truth."
        )
    any_finite = np.isfinite(samples_true).any(axis=(1, 2))
    fully_finite = np.isfinite(samples_true).all(axis=(1, 2))
    if np.any(any_finite & ~fully_finite):
        examples = np.flatnonzero(any_finite & ~fully_finite)[:5].tolist()
        raise ValueError(
            f"{split_dir}: partially generated sample rows are invalid; examples={examples}."
        )
    if not np.array_equal(mask, fully_finite):
        raise ValueError(f"{split_dir}: generated mask disagrees with sample finiteness.")
    with (split_dir / "norm_stats.json").open("r", encoding="utf-8") as handle:
        norm_stats = json.load(handle)
    verify_evaluation_normalization_artifacts(
        samples_true,
        truth_true,
        samples_evaluation_norm,
        truth_evaluation_norm,
        feature_names,
        norm_stats,
        context=str(split_dir),
    )
    return Forecast(
        model=model_dir.name,
        split=split_name,
        samples_evaluation_norm=samples_evaluation_norm,
        truth_evaluation_norm=truth_evaluation_norm,
        mask=mask,
        observed_feature_mask=observed_feature_mask,
        metadata=metadata,
        feature_names=feature_names,
    )


def common_valid_rows(a: Forecast, b: Forecast, feature_idx: int) -> np.ndarray:
    if a.feature_names != b.feature_names:
        raise ValueError(f"{a.split}: feature orders differ between models.")
    alignment_columns = [
        name
        for name in ("patient_id", "visit_index", "t_since_baseline", "has_ground_truth")
        if name in a.metadata.columns and name in b.metadata.columns
    ]
    if "patient_id" not in alignment_columns or len(alignment_columns) < 3:
        raise ValueError(
            f"{a.split}: metadata lacks patient/event keys required for paired testing."
        )
    if not a.metadata[alignment_columns].equals(b.metadata[alignment_columns]):
        raise ValueError(
            f"{a.split}: forecast rows are not aligned by patient and event between models."
        )
    if not np.allclose(
        a.truth_evaluation_norm, b.truth_evaluation_norm, equal_nan=True
    ):
        raise ValueError(f"{a.split}: truth arrays differ between models.")
    return (
        a.mask
        & b.mask
        & a.observed_feature_mask[:, feature_idx]
        & b.observed_feature_mask[:, feature_idx]
        & np.isfinite(a.truth_evaluation_norm[:, feature_idx])
        & np.isfinite(a.samples_evaluation_norm[:, :, feature_idx]).all(axis=1)
        & np.isfinite(b.samples_evaluation_norm[:, :, feature_idx]).all(axis=1)
    )


def rowwise_mae(samples: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.abs(np.nanmean(samples, axis=1) - truth)


def rowwise_crps_by_feature(samples: np.ndarray, truth: np.ndarray) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    n_samples = samples.shape[1]
    term1 = np.mean(np.abs(samples - truth[:, None, :]), axis=1)
    sorted_samples = np.sort(samples, axis=1)
    coeff = 2 * np.arange(1, n_samples + 1, dtype=np.float64) - n_samples - 1
    mean_pairwise = 2.0 * np.sum(sorted_samples * coeff[None, :, None], axis=1) / (n_samples**2)
    return term1 - 0.5 * mean_pairwise


def rowwise_coverage_width(samples: np.ndarray, truth: np.ndarray, level: float):
    alpha = 1.0 - float(level)
    lo = np.quantile(samples, alpha / 2.0, axis=1)
    hi = np.quantile(samples, 1.0 - alpha / 2.0, axis=1)
    covered = ((truth >= lo) & (truth <= hi)).astype(np.float64)
    return covered, hi - lo


def patient_metric_rows(
    a: Forecast,
    b: Forecast,
    feature_indices: list[int],
    interval_level: float,
) -> list[dict]:
    rows = []
    for feature_idx in feature_indices:
        valid = common_valid_rows(a, b, feature_idx)
        if not np.any(valid):
            continue
        a_samples = a.samples_evaluation_norm[valid, :, feature_idx : feature_idx + 1]
        b_samples = b.samples_evaluation_norm[valid, :, feature_idx : feature_idx + 1]
        truth = a.truth_evaluation_norm[valid, feature_idx : feature_idx + 1]
        valid_metadata = a.metadata.loc[valid].copy()
        patient_ids = (
            valid_metadata["patient_id"].to_numpy()
            if "patient_id" in valid_metadata.columns
            else np.arange(len(valid_metadata))
        )
        metric_arrays = {
            "mae": (rowwise_mae(a_samples, truth), rowwise_mae(b_samples, truth)),
            "crps": (
                rowwise_crps_by_feature(a_samples, truth),
                rowwise_crps_by_feature(b_samples, truth),
            ),
        }
        a_cov, a_width = rowwise_coverage_width(a_samples, truth, interval_level)
        b_cov, b_width = rowwise_coverage_width(b_samples, truth, interval_level)
        metric_arrays[f"coverage_{interval_level:.2f}"] = (a_cov, b_cov)
        metric_arrays[f"width_{interval_level:.2f}"] = (a_width, b_width)

        for patient_id in pd.unique(patient_ids):
            patient_mask = patient_ids == patient_id
            for metric, (a_values, b_values) in metric_arrays.items():
                a_value = float(np.mean(a_values[patient_mask, 0]))
                b_value = float(np.mean(b_values[patient_mask, 0]))
                rows.append(
                    {
                        "split": a.split,
                        "patient_id": patient_id,
                        "feature": a.feature_names[feature_idx],
                        "metric": metric,
                        "normalization_space": (
                            "raw native value affinely normalized by train-only extrema; "
                            "the training range maps to [0,1] and held-out values are not clipped"
                        ),
                        "model_a": a.model,
                        "model_b": b.model,
                        "value_a": a_value,
                        "value_b": b_value,
                        "diff_a_minus_b": a_value - b_value,
                        "n_visits": int(patient_mask.sum()),
                    }
                )
    return rows


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n_bootstrap: int):
    if values.size == 0:
        return np.nan, np.nan
    boot = np.empty(int(n_bootstrap), dtype=np.float64)
    for i in range(int(n_bootstrap)):
        sample = rng.choice(values, size=values.size, replace=True)
        boot[i] = np.mean(sample)
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def sign_flip_pvalue(values: np.ndarray, rng: np.random.Generator, n_permutations: int) -> float:
    if values.size == 0:
        return np.nan
    observed = abs(float(np.mean(values)))
    count = 0
    for _ in range(int(n_permutations)):
        signs = rng.choice([-1.0, 1.0], size=values.size, replace=True)
        if abs(float(np.mean(values * signs))) >= observed:
            count += 1
    return float((count + 1) / (int(n_permutations) + 1))


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted q-values, preserving NaNs and order."""

    values = np.asarray(pvalues, dtype=np.float64)
    adjusted = np.full(values.shape, np.nan, dtype=np.float64)
    finite_idx = np.flatnonzero(np.isfinite(values))
    if finite_idx.size == 0:
        return adjusted
    finite = values[finite_idx]
    order = np.argsort(finite)
    ranked = finite[order]
    n_tests = float(len(ranked))
    ranked_q = ranked * n_tests / np.arange(1, len(ranked) + 1, dtype=np.float64)
    ranked_q = np.minimum.accumulate(ranked_q[::-1])[::-1]
    ranked_q = np.clip(ranked_q, 0.0, 1.0)
    finite_adjusted = np.empty_like(ranked_q)
    finite_adjusted[order] = ranked_q
    adjusted[finite_idx] = finite_adjusted
    return adjusted


def summarize_patient_differences(rows: pd.DataFrame, args) -> pd.DataFrame:
    rng = np.random.default_rng(args.seed)
    summaries = []
    for (feature, metric), group in rows.groupby(["feature", "metric"], sort=False):
        diffs = group["diff_a_minus_b"].to_numpy(dtype=np.float64)
        ci_low, ci_high = bootstrap_ci(diffs, rng, args.n_bootstrap)
        summaries.append(
            {
                "feature": feature,
                "metric": metric,
                "n_patients": int(diffs.size),
                "mean_diff_a_minus_b": float(np.mean(diffs)),
                "median_diff_a_minus_b": float(np.median(diffs)),
                "bootstrap_ci_low": ci_low,
                "bootstrap_ci_high": ci_high,
                "sign_flip_pvalue": sign_flip_pvalue(diffs, rng, args.n_permutations),
            }
        )
    summary = pd.DataFrame(summaries)
    summary["fdr_bh_qvalue_global"] = benjamini_hochberg(
        summary["sign_flip_pvalue"].to_numpy()
    )
    summary["fdr_bh_qvalue_within_metric"] = np.nan
    for _, idx in summary.groupby("metric", sort=False).groups.items():
        summary.loc[idx, "fdr_bh_qvalue_within_metric"] = benjamini_hochberg(
            summary.loc[idx, "sign_flip_pvalue"].to_numpy()
        )
    return summary


def main(argv=None):
    args = parse_args(argv)
    config = ADNIConfig()
    exp_dir = Path(args.exp_dir) if args.exp_dir else default_comparison_root(discover_project_root())
    model_a_dir = exp_dir / args.model_a
    model_b_dir = exp_dir / args.model_b
    available = {p.name for p in forecast_dirs(model_a_dir)} & {p.name for p in forecast_dirs(model_b_dir)}
    if args.split not in available:
        raise FileNotFoundError(
            f"No common {args.split} forecast under {model_a_dir} and {model_b_dir}."
        )

    all_rows = []
    for split_name in [args.split]:
        a = load_forecast(model_a_dir, split_name, config)
        b = load_forecast(model_b_dir, split_name, config)
        if args.features:
            feature_indices = [a.feature_names.index(name) for name in args.features]
        else:
            feature_indices = [
                i for i, name in enumerate(a.feature_names)
                if name != DIAGNOSIS_COL
            ]
        all_rows.extend(patient_metric_rows(a, b, feature_indices, args.interval_level))

    if not all_rows:
        raise RuntimeError("No paired patient metric rows were produced.")
    rows_df = pd.DataFrame(all_rows)
    summary_df = summarize_patient_differences(rows_df, args)

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else exp_dir / f"paired_significance_{args.split}_{safe_name(args.model_a)}_vs_{safe_name(args.model_b)}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_df.to_csv(output_dir / "paired_patient_metric_rows.csv", index=False)
    summary_df.to_csv(output_dir / "paired_significance_summary.csv", index=False)
    print(summary_df.to_string(index=False))
    print(f"Saved paired significance outputs to: {output_dir}")


if __name__ == "__main__":
    main()
