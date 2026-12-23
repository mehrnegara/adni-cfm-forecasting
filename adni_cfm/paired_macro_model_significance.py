"""Aggregate patient-paired inference for selected ADNI forecasting models.

The estimand matches the reported continuous patient-macro metrics: visits are
averaged within each participant--feature pair, participants are averaged
within feature, and the six continuous features are then weighted equally.
Participant-cluster bootstrap and sign-flip replicates recompute that complete
estimand instead of averaging feature-level confidence intervals or p-values.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .config import ADNIConfig, DIAGNOSIS_COL, default_comparison_root, discover_project_root
    from .paired_model_significance import (
        benjamini_hochberg,
        load_forecast,
        patient_metric_rows,
    )
except ImportError:  # pragma: no cover - direct script usage
    from config import ADNIConfig, DIAGNOSIS_COL, default_comparison_root, discover_project_root
    from paired_model_significance import (
        benjamini_hochberg,
        load_forecast,
        patient_metric_rows,
    )


METRICS = ("mae", "crps")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", default=None)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--model-a", required=True)
    parser.add_argument("--model-bs", nargs="+", required=True)
    parser.add_argument("--output-file", default=None)
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--n-permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=142)
    return parser.parse_args(argv)


def patient_feature_matrix(rows: pd.DataFrame, metric: str) -> pd.DataFrame:
    selected = rows.loc[rows["metric"].eq(metric)]
    matrix = selected.pivot(
        index="patient_id", columns="feature", values="diff_a_minus_b"
    ).sort_index(axis=0).sort_index(axis=1)
    if matrix.empty:
        raise ValueError(f"No patient-feature rows are available for metric={metric!r}.")
    if matrix.notna().sum(axis=0).eq(0).any():
        raise ValueError(f"At least one feature has no paired observations for {metric!r}.")
    return matrix


def feature_macro_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    feature_counts = np.isfinite(values).sum(axis=0)
    if np.any(feature_counts == 0):
        return np.nan
    return float(np.nanmean(values, axis=0).mean())


def bootstrap_interval(
    values: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int,
) -> tuple[float, float]:
    n_patients = values.shape[0]
    replicates = np.empty(int(n_bootstrap), dtype=np.float64)
    for index in range(int(n_bootstrap)):
        sampled = rng.integers(0, n_patients, size=n_patients)
        replicates[index] = feature_macro_mean(values[sampled])
    if not np.isfinite(replicates).all():
        raise RuntimeError("A bootstrap replicate lacked observations for a feature.")
    low, high = np.quantile(replicates, [0.025, 0.975])
    return float(low), float(high)


def sign_flip_pvalue(
    values: np.ndarray,
    rng: np.random.Generator,
    n_permutations: int,
) -> float:
    observed = abs(feature_macro_mean(values))
    n_patients = values.shape[0]
    exceedances = 0
    for _ in range(int(n_permutations)):
        # One sign per participant preserves dependence among that participant's
        # available features.
        signs = rng.choice((-1.0, 1.0), size=n_patients)[:, None]
        permuted = abs(feature_macro_mean(values * signs))
        exceedances += permuted >= observed
    return float((exceedances + 1) / (int(n_permutations) + 1))


def main(argv=None):
    args = parse_args(argv)
    config = ADNIConfig()
    exp_dir = (
        Path(args.exp_dir)
        if args.exp_dir
        else default_comparison_root(discover_project_root())
    )
    model_a = load_forecast(exp_dir / args.model_a, args.split, config)
    continuous_indices = [
        index
        for index, name in enumerate(model_a.feature_names)
        if name != DIAGNOSIS_COL
    ]
    rng = np.random.default_rng(args.seed)
    summaries = []

    for model_b_name in args.model_bs:
        model_b = load_forecast(exp_dir / model_b_name, args.split, config)
        paired_rows = pd.DataFrame(
            patient_metric_rows(model_a, model_b, continuous_indices, 0.90)
        )
        for metric in METRICS:
            matrix_df = patient_feature_matrix(paired_rows, metric)
            values = matrix_df.to_numpy(dtype=np.float64)
            ci_low, ci_high = bootstrap_interval(values, rng, args.n_bootstrap)
            summaries.append(
                {
                    "split": args.split,
                    "model_a": args.model_a,
                    "model_b": model_b_name,
                    "metric": f"patient_macro_normalized_{metric}",
                    "n_patients": int(matrix_df.shape[0]),
                    "n_features": int(matrix_df.shape[1]),
                    "macro_diff_a_minus_b": feature_macro_mean(values),
                    "bootstrap_ci_low": ci_low,
                    "bootstrap_ci_high": ci_high,
                    "patient_sign_flip_pvalue": sign_flip_pvalue(
                        values, rng, args.n_permutations
                    ),
                    "n_bootstrap": int(args.n_bootstrap),
                    "n_permutations": int(args.n_permutations),
                    "seed": int(args.seed),
                }
            )

    summary = pd.DataFrame(summaries)
    summary["fdr_bh_qvalue_global"] = benjamini_hochberg(
        summary["patient_sign_flip_pvalue"].to_numpy(dtype=np.float64)
    )
    output_file = (
        Path(args.output_file)
        if args.output_file
        else exp_dir / f"paired_macro_{args.split}_selected_models.csv"
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_file, index=False)
    print(summary.to_string(index=False))
    print(f"Saved aggregate paired inference to: {output_file}")


if __name__ == "__main__":
    main()
