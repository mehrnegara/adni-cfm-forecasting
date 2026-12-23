"""Paired patient-level inference for selected ADNI diagnosis forecasts.

The generated trajectories are treated as fixed model forecasts. For each
observed diagnosis event, this script computes accuracy, normalized ranked
probability score (nRPS), negative log-likelihood (NLL), or progression-recall
indicators. Event scores are averaged within participant before comparing
models. Participant-level paired differences are then used for percentile
bootstrap confidence intervals and two-sided sign-flip permutation tests.

NLL is compared only between the two probabilistic models. A deterministic
point-mass forecast has infinite NLL whenever its selected class is incorrect;
replacing zero probabilities by an arbitrary numerical floor would make a
finite comparison floor-dependent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .config import default_comparison_root, discover_project_root
    from .diagnosis import DIAGNOSIS_PROB_COLS
    from .metrics import normalized_ranked_probability_score
except ImportError:  # pragma: no cover - direct script execution
    from config import default_comparison_root, discover_project_root
    from diagnosis import DIAGNOSIS_PROB_COLS
    from metrics import normalized_ranked_probability_score


DEFAULT_FLOW_MODEL = "flow_matching_delta_w128_d3"
DEFAULT_GAUSSIAN_MODEL = "hetero_mlp_w64_d3"
DEFAULT_DETERMINISTIC_MODEL = "deterministic_mlp"
NLL_PROBABILITY_FLOOR = 1e-8

COMPARISON_METRICS = {
    "gaussian_mlp": ("accuracy", "nrps", "nll", "progression_recall"),
    "deterministic_mlp": ("accuracy", "nrps", "progression_recall"),
}

LOWER_IS_BETTER = {"nrps", "nll"}


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """Return Benjamini--Hochberg adjusted p-values in input order."""

    values = np.asarray(pvalues, dtype=np.float64)
    if values.ndim != 1 or np.any(~np.isfinite(values)):
        raise ValueError("BH adjustment requires a finite one-dimensional p-value array.")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("p-values must lie in [0, 1].")
    order = np.argsort(values)
    ranked = values[order]
    adjusted_ranked = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.minimum(adjusted_ranked, 1.0)
    return adjusted


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Paired diagnosis inference for the selected ADNI models."
    )
    parser.add_argument("--exp-dir", default=None)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--flow-model", default=DEFAULT_FLOW_MODEL)
    parser.add_argument("--gaussian-model", default=DEFAULT_GAUSSIAN_MODEL)
    parser.add_argument("--deterministic-model", default=DEFAULT_DETERMINISTIC_MODEL)
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    parser.add_argument("--n-permutations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--output-summary", default=None)
    parser.add_argument("--output-patient-rows", default=None)
    parser.add_argument("--output-protocol", default=None)
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bool_series(series: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    valid = normalized.isin(("true", "false"))
    if not bool(valid.all()):
        bad = sorted(normalized.loc[~valid].unique().tolist())
        raise ValueError(f"{name} contains invalid Boolean values: {bad}")
    return normalized.eq("true")


def load_diagnosis_frame(exp_dir: Path, model: str, split: str) -> tuple[pd.DataFrame, Path]:
    path = exp_dir / model / "evaluation" / split / "diagnosis_probabilities.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing diagnosis forecast file: {path}")
    frame = pd.read_csv(path)
    required = {
        "row_idx",
        "patient_id",
        "true_diagnosis_class",
        "baseline_diagnosis_class",
        "predicted_diagnosis_class",
        "generated",
        *DIAGNOSIS_PROB_COLS,
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    if frame["row_idx"].duplicated().any():
        duplicate = frame.loc[frame["row_idx"].duplicated(), "row_idx"].iloc[0]
        raise ValueError(f"{path} contains duplicate row_idx={duplicate!r}")
    if "split" in frame.columns and not frame["split"].astype(str).eq(split).all():
        raise ValueError(f"{path} contains rows outside split={split!r}")
    frame = frame.copy()
    frame["patient_id"] = frame["patient_id"].astype(str)
    frame["generated"] = _bool_series(frame["generated"], "generated")
    frame = frame.sort_values("row_idx").reset_index(drop=True)
    return frame, path


def validate_alignment(reference: pd.DataFrame, candidate: pd.DataFrame, model: str) -> None:
    if len(reference) != len(candidate):
        raise ValueError(
            f"Row-count mismatch for {model}: {len(candidate)} versus {len(reference)}."
        )
    exact_columns = [
        "row_idx",
        "patient_id",
        "true_diagnosis_class",
        "baseline_diagnosis_class",
        "generated",
    ]
    for column in exact_columns:
        left = reference[column].reset_index(drop=True)
        right = candidate[column].reset_index(drop=True)
        equal = left.eq(right) | (left.isna() & right.isna())
        if not bool(equal.all()):
            mismatch = int(np.flatnonzero(~equal.to_numpy())[0])
            raise ValueError(
                f"Forecast rows for {model} are misaligned in {column!r} "
                f"at sorted position {mismatch}."
            )
    for column in ("t_since_baseline", "visit_index"):
        if column in reference.columns and column in candidate.columns:
            left = reference[column].to_numpy(dtype=np.float64)
            right = candidate[column].to_numpy(dtype=np.float64)
            if not np.allclose(left, right, equal_nan=True):
                raise ValueError(f"Forecast rows for {model} differ in {column!r}.")


def event_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    probabilities = frame[DIAGNOSIS_PROB_COLS].to_numpy(dtype=np.float64)
    true_class = frame["true_diagnosis_class"].to_numpy(dtype=np.int64)
    baseline_class = frame["baseline_diagnosis_class"].to_numpy(dtype=np.int64)
    generated = frame["generated"].to_numpy(dtype=bool)

    finite_probabilities = np.isfinite(probabilities).all(axis=1)
    valid = generated & (true_class >= 0) & finite_probabilities
    if not np.any(valid):
        raise ValueError("No generated rows with observed diagnosis are available.")

    valid_probabilities = probabilities[valid]
    if np.any(valid_probabilities < -1e-8) or np.any(valid_probabilities > 1.0 + 1e-8):
        raise ValueError("Diagnosis probabilities fall outside [0, 1].")
    if not np.allclose(valid_probabilities.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6):
        raise ValueError("Diagnosis probability rows do not sum to one.")

    true_valid = true_class[valid]
    baseline_valid = baseline_class[valid]
    predicted_valid = np.argmax(valid_probabilities, axis=1).astype(np.int64)
    recorded_prediction = frame.loc[valid, "predicted_diagnosis_class"].to_numpy(dtype=np.int64)
    if not np.array_equal(predicted_valid, recorded_prediction):
        raise ValueError("Recorded predicted classes do not match probability argmax values.")

    row = pd.DataFrame(
        {
            "row_idx": frame.loc[valid, "row_idx"].to_numpy(dtype=np.int64),
            "patient_id": frame.loc[valid, "patient_id"].astype(str).to_numpy(),
            "true_class": true_valid,
            "baseline_class": baseline_valid,
            "predicted_class": predicted_valid,
            "accuracy": (predicted_valid == true_valid).astype(np.float64),
            "nrps": normalized_ranked_probability_score(valid_probabilities, true_valid),
        }
    )
    true_probability = valid_probabilities[np.arange(len(true_valid)), true_valid]
    row["nll"] = -np.log(np.clip(true_probability, NLL_PROBABILITY_FLOOR, 1.0))
    progression = (baseline_valid >= 0) & (true_valid > baseline_valid)
    row["is_progression_event"] = progression
    row["progression_recall"] = np.where(
        progression,
        (predicted_valid > baseline_valid).astype(np.float64),
        np.nan,
    )
    return row


def true_class_probability_diagnostics(frame: pd.DataFrame) -> dict:
    """Summarize empirical true-class probabilities used by diagnosis NLL."""

    probabilities = frame[DIAGNOSIS_PROB_COLS].to_numpy(dtype=np.float64)
    true_class = frame["true_diagnosis_class"].to_numpy(dtype=np.int64)
    valid = (
        frame["generated"].to_numpy(dtype=bool)
        & (true_class >= 0)
        & np.isfinite(probabilities).all(axis=1)
    )
    selected = probabilities[valid]
    selected_truth = true_class[valid]
    true_probability = selected[np.arange(len(selected_truth)), selected_truth]
    positive = true_probability[true_probability > 0.0]
    return {
        "n_events": int(len(true_probability)),
        "n_zero_true_class_probabilities": int(np.count_nonzero(true_probability == 0.0)),
        "minimum_true_class_probability": float(np.min(true_probability)),
        "minimum_positive_true_class_probability": (
            float(np.min(positive)) if len(positive) else None
        ),
    }


def patient_metric_table(events: pd.DataFrame, metric: str) -> pd.DataFrame:
    selected = events.loc[np.isfinite(events[metric]), ["patient_id", metric]].copy()
    if selected.empty:
        raise ValueError(f"No finite event scores are available for metric={metric!r}.")
    patients = selected.groupby("patient_id", as_index=False).agg(
        value=(metric, "mean"),
        n_events=(metric, "size"),
    )
    if patients["patient_id"].duplicated().any():
        raise AssertionError("Patient aggregation unexpectedly produced duplicate IDs.")
    return patients


def paired_patient_rows(
    flow_events: pd.DataFrame,
    comparator_events: pd.DataFrame,
    metric: str,
    comparator_label: str,
) -> pd.DataFrame:
    flow = patient_metric_table(flow_events, metric).rename(
        columns={"value": "flow_value", "n_events": "flow_n_events"}
    )
    comparator = patient_metric_table(comparator_events, metric).rename(
        columns={"value": "comparator_value", "n_events": "comparator_n_events"}
    )
    paired = flow.merge(comparator, on="patient_id", how="outer", validate="one_to_one", indicator=True)
    if not paired["_merge"].eq("both").all():
        counts = paired["_merge"].value_counts().to_dict()
        raise ValueError(
            f"Patient support differs for comparator={comparator_label!r}, "
            f"metric={metric!r}: {counts}"
        )
    paired = paired.drop(columns="_merge")
    if not np.array_equal(
        paired["flow_n_events"].to_numpy(), paired["comparator_n_events"].to_numpy()
    ):
        raise ValueError(
            f"Event support differs by patient for comparator={comparator_label!r}, "
            f"metric={metric!r}."
        )
    paired["difference_flow_minus_comparator"] = (
        paired["flow_value"] - paired["comparator_value"]
    )
    paired.insert(0, "metric", metric)
    paired.insert(0, "comparator", comparator_label)
    return paired.sort_values("patient_id").reset_index(drop=True)


def bootstrap_ci(
    differences: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int,
) -> tuple[float, float]:
    if n_bootstrap <= 0:
        return np.nan, np.nan
    n_patients = len(differences)
    sampled = rng.integers(0, n_patients, size=(int(n_bootstrap), n_patients))
    replicates = differences[sampled].mean(axis=1)
    low, high = np.quantile(replicates, (0.025, 0.975))
    return float(low), float(high)


def sign_flip_pvalue(
    differences: np.ndarray,
    rng: np.random.Generator,
    n_permutations: int,
) -> float:
    if n_permutations <= 0:
        return np.nan
    observed = abs(float(np.mean(differences)))
    signs = rng.choice(
        np.array((-1.0, 1.0), dtype=np.float64),
        size=(int(n_permutations), len(differences)),
    )
    permuted = np.abs(np.mean(signs * differences[None, :], axis=1))
    return float((np.count_nonzero(permuted >= observed) + 1) / (int(n_permutations) + 1))


def summarize_pair(
    paired: pd.DataFrame,
    flow_model: str,
    comparator_model: str,
    split: str,
    rng: np.random.Generator,
    n_bootstrap: int,
    n_permutations: int,
) -> dict:
    differences = paired["difference_flow_minus_comparator"].to_numpy(dtype=np.float64)
    if len(differences) < 2 or not np.isfinite(differences).all():
        raise ValueError("Paired inference requires at least two finite patient differences.")
    metric = str(paired["metric"].iloc[0])
    ci_low, ci_high = bootstrap_ci(differences, rng, n_bootstrap)
    difference = float(np.mean(differences))
    favorable = "negative" if metric in LOWER_IS_BETTER else "positive"
    return {
        "split": split,
        "flow_model": flow_model,
        "comparator_model": comparator_model,
        "metric": metric,
        "n_paired_patients": int(len(paired)),
        "n_paired_events": int(paired["flow_n_events"].sum()),
        "flow_patient_macro": float(paired["flow_value"].mean()),
        "comparator_patient_macro": float(paired["comparator_value"].mean()),
        "difference_flow_minus_comparator": difference,
        "bootstrap_ci_low": ci_low,
        "bootstrap_ci_high": ci_high,
        "favorable_direction": favorable,
        "two_sided_sign_flip_pvalue": sign_flip_pvalue(
            differences, rng, n_permutations
        ),
    }


def main(argv=None):
    args = parse_args(argv)
    if args.n_bootstrap < 0 or args.n_permutations < 0:
        raise ValueError("Resample counts must be nonnegative.")
    exp_dir = (
        Path(args.exp_dir).expanduser().resolve()
        if args.exp_dir
        else default_comparison_root(discover_project_root()).resolve()
    )
    models = {
        "flow": args.flow_model,
        "gaussian_mlp": args.gaussian_model,
        "deterministic_mlp": args.deterministic_model,
    }
    frames = {}
    input_paths = {}
    for role, model in models.items():
        frames[role], input_paths[role] = load_diagnosis_frame(exp_dir, model, args.split)
    for role in ("gaussian_mlp", "deterministic_mlp"):
        validate_alignment(frames["flow"], frames[role], models[role])

    event_tables = {role: event_metrics(frame) for role, frame in frames.items()}
    probability_diagnostics = {
        role: true_class_probability_diagnostics(frames[role])
        for role in ("flow", "gaussian_mlp")
    }
    for role, diagnostics in probability_diagnostics.items():
        if diagnostics["n_zero_true_class_probabilities"]:
            warnings.warn(
                f"{models[role]} has "
                f"{diagnostics['n_zero_true_class_probabilities']} observed event(s) "
                "with zero empirical true-class probability; NLL uses the recorded "
                f"floor {NLL_PROBABILITY_FLOOR:g}.",
                stacklevel=2,
            )
    for role in ("gaussian_mlp", "deterministic_mlp"):
        reference = event_tables["flow"][["row_idx", "patient_id", "true_class", "baseline_class"]]
        candidate = event_tables[role][["row_idx", "patient_id", "true_class", "baseline_class"]]
        if not reference.equals(candidate):
            raise ValueError(f"Valid diagnosis event support differs for {models[role]!r}.")

    rng = np.random.default_rng(args.seed)
    summaries = []
    patient_rows = []
    for comparator_role in ("gaussian_mlp", "deterministic_mlp"):
        comparator_model = models[comparator_role]
        for metric in COMPARISON_METRICS[comparator_role]:
            paired = paired_patient_rows(
                event_tables["flow"],
                event_tables[comparator_role],
                metric,
                comparator_model,
            )
            patient_rows.append(paired)
            summaries.append(
                summarize_pair(
                    paired,
                    models["flow"],
                    comparator_model,
                    args.split,
                    rng,
                    args.n_bootstrap,
                    args.n_permutations,
                )
            )

    summary = pd.DataFrame(summaries)
    summary["fdr_bh_qvalue_global"] = benjamini_hochberg(
        summary["two_sided_sign_flip_pvalue"].to_numpy(dtype=np.float64)
    )
    detail = pd.concat(patient_rows, ignore_index=True)

    summary_path = (
        Path(args.output_summary).expanduser().resolve()
        if args.output_summary
        else exp_dir / f"paired_diagnosis_{args.split}_selected_models.csv"
    )
    detail_path = (
        Path(args.output_patient_rows).expanduser().resolve()
        if args.output_patient_rows
        else exp_dir / f"paired_diagnosis_{args.split}_patient_metrics.csv"
    )
    protocol_path = (
        Path(args.output_protocol).expanduser().resolve()
        if args.output_protocol
        else exp_dir / f"paired_diagnosis_{args.split}_protocol.json"
    )
    for output in (summary_path, detail_path, protocol_path):
        output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    detail.to_csv(detail_path, index=False)

    protocol = {
        "analysis": "paired_patient_macro_diagnosis_inference",
        "split": args.split,
        "models": models,
        "comparisons": {
            models["gaussian_mlp"]: list(COMPARISON_METRICS["gaussian_mlp"]),
            models["deterministic_mlp"]: list(COMPARISON_METRICS["deterministic_mlp"]),
        },
        "difference": "flow_minus_comparator",
        "event_scoring": "score_each_observed_diagnosis_event_before_aggregation",
        "aggregation": "events_within_patient_then_equal_mean_across_patients",
        "bootstrap": {
            "unit": "paired_patient_metric",
            "n_resamples": int(args.n_bootstrap),
            "interval": "percentile_95",
        },
        "permutation_test": {
            "unit": "paired_patient_difference",
            "method": "two_sided_sign_flip",
            "n_permutations": int(args.n_permutations),
        },
        "multiplicity": "Benjamini-Hochberg across all reported diagnosis comparisons",
        "seed": int(args.seed),
        "nll_probability_floor_probabilistic_models": NLL_PROBABILITY_FLOOR,
        "nll_empirical_probability_diagnostics": probability_diagnostics,
        "deterministic_nll": "excluded",
        "predictive_trajectories": "fixed; not resampled or regenerated",
        "inputs": {
            role: {
                "path": str(path),
                "sha256": _sha256(path),
            }
            for role, path in input_paths.items()
        },
        "outputs": {
            "summary": str(summary_path),
            "patient_metrics": str(detail_path),
        },
    }
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    with pd.option_context("display.max_columns", None, "display.width", 240):
        print(summary.to_string(index=False))
    print(f"Saved summary: {summary_path}")
    print(f"Saved patient metrics: {detail_path}")
    print(f"Saved protocol: {protocol_path}")


if __name__ == "__main__":
    main()
