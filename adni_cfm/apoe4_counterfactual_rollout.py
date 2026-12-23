"""Draw APOE-ε4 allele-count conditioning-sensitivity rollouts.

This script loads the frozen, validation-selected conditional flow-matching
checkpoint (``flow_matching_delta_w128_d3`` in the experiment folder) that
produced the two-model patient panels and draws NEW
predictive samples for a set of held-out test patients at APOE-ε4 allele
counts other than each patient's own observed count. Every other conditioning
input -- baseline age, sex, education, baseline amyloid, baseline ICV, and the
patient's true visit-timing sequence -- is held fixed at its observed value,
using ``rollout.sequential_rollout``'s existing ``apoe_override`` argument.
This is the identical checkpoint-only autoregressive sampling procedure used
to build the production test rollout; only the conditioning APOE-ε4 value
changes, so the two counterfactual draws follow exactly the same pipeline
(normalization, transforms, autoregressive stepping, diagnosis-feedback
projection) as the saved test rollout.

No model is retrained and no checkpoint weights are modified. Unlike
``export_patient_panels.py`` (which is read-only with respect to
generated samples), this script DOES draw new predictive samples -- that is
its purpose -- but it draws them from the same frozen checkpoint.

This is a conditioning-sensitivity analysis ("what does the trained model
predict for a different observed allele count"), not a causal treatment-effect
estimate: the model is not causal and is not conditioned on interventions.

For each requested patient, the allele count matching that patient's
own observed APOE-ε4 count is NOT regenerated here; the existing frozen
rollout under the real experiment root already contains it, and the plotting
script reuses it directly so the "actual" arm of every panel is pixel-for-
pixel the same distribution shown in the two-model patient panels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

try:
    from .config import (
        ADNIConfig,
        discover_project_root,
        default_dataset_dir,
        comparison_root_for_settings,
        x_cols_for_volume_representation,
        x_feature_transforms_for_preset,
    )
    from .data import make_split_data, set_all_seeds
    from .flow_matching_model import FlowMatchingDeltaModel
    from .rollout import save_forecast_split, sequential_rollout
except ImportError:  # pragma: no cover - direct script usage
    from config import (
        ADNIConfig,
        discover_project_root,
        default_dataset_dir,
        comparison_root_for_settings,
        x_cols_for_volume_representation,
        x_feature_transforms_for_preset,
    )
    from data import make_split_data, set_all_seeds
    from flow_matching_model import FlowMatchingDeltaModel
    from rollout import save_forecast_split, sequential_rollout


DEFAULT_FLOW_MODEL_NAME = "flow_matching_delta_w128_d3"
DEFAULT_SPLIT = "test"
ALLELE_COUNTS = (0, 1, 2)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def build_config() -> ADNIConfig:
    """Reconstruct the exact ADNIConfig used to train/select the frozen flow model.

    Mirrors ``notebooks/2_train_and_evaluate.ipynb``'s
    configuration cell: bilateral-sum volumes and the domain-aware feature
    transform (softplus for volumes, bounded logits for cortical thickness
    and the cognitive scores).
    """

    active_x_cols = x_cols_for_volume_representation("bilateral_sum")
    return ADNIConfig(
        x_cols=active_x_cols,
        volume_representation="bilateral_sum",
        x_feature_transforms=x_feature_transforms_for_preset(
            "domain_aware",
            epsilon=1e-3,
            bounded_epsilon=1e-4,
            x_cols=active_x_cols,
        ),
    )


def default_flow_run_dir(project_root: Path) -> Path:
    output_root = comparison_root_for_settings(
        project_root,
        training_pair_mode="consecutive",
        rollout_conditioning_mode="autoregressive",
        split_long_rollout_gaps=False,
        future_rollout_steps=0,
        target_transform="domain_aware",
        volume_representation="bilateral_sum",
    )
    return output_root / DEFAULT_FLOW_MODEL_NAME


def default_counterfactual_root(flow_run_dir: Path) -> Path:
    return flow_run_dir.parent / "apoe4_counterfactual"


def _validate_frozen_checkpoint_contract(
    *, run_config: dict, saved_norm_stats: dict, current_norm_stats: dict, config: ADNIConfig
) -> None:
    """Refuse to sample if the data/config pipeline has drifted from training.

    Checks the same run-contract fields ``run_comparison.py`` enforces before
    checkpoint-only inference, plus exact equality of the full normalization
    statistics (feature transforms, train-only min/max ranges, conditioning
    ranges) so the counterfactual draws use the identical model-space
    coordinates as the frozen checkpoint was trained and selected under.
    """

    expected = {
        "model": "flow_matching_delta",
        "state_features": list(config.x_cols),
        "conditioning_variables": list(config.y_context_cols),
        "volume_representation": config.volume_representation,
        "target_transform": "domain_aware",
        "rollout_conditioning_mode": "autoregressive",
        "diagnosis_projection": bool(config.project_diagnosis_feedback),
        "nominal_rollout_step_days": float(config.nominal_rollout_step_days),
        "future_rollout_steps": 0,
    }
    mismatches = {
        key: {"saved": run_config.get(key), "expected": value}
        for key, value in expected.items()
        if run_config.get(key) != value
    }
    if mismatches:
        raise ValueError(
            f"Frozen checkpoint run_config.json does not match the expected "
            f"rollout contract: {mismatches}"
        )
    current_stats_json = json.loads(json.dumps(current_norm_stats))
    if current_stats_json != saved_norm_stats:
        raise ValueError(
            "Current cohort normalization statistics do not exactly match "
            "the frozen checkpoint's saved norm_stats.json. Refusing to draw "
            "counterfactual samples against a mismatched normalization; "
            "regenerate or investigate before proceeding."
        )


def load_frozen_flow_model(flow_run_dir: Path, config: ADNIConfig) -> tuple[FlowMatchingDeltaModel, dict]:
    run_config = json.loads((flow_run_dir / "run_config.json").read_text())
    if run_config["model"] != "flow_matching_delta":
        raise ValueError(f"{flow_run_dir} is not a flow_matching_delta run.")
    architecture = run_config["architecture"]
    optimization = run_config["optimization"]
    model = FlowMatchingDeltaModel(
        config.n_dim_x,
        config.n_dim_y,
        width=int(architecture["width"]),
        depth=int(architecture["depth"]),
        n_iters=int(optimization["maximum_updates"]),
        batch_size=int(optimization["batch_size"]),
        lr=float(optimization["learning_rate"]),
        activation=str(architecture["activation"]),
        model_type=str(architecture["flow_model_type"]),
        ema=bool(architecture["flow_ema_inference"]),
        n_ode_steps=int(run_config["n_ode_steps"]),
    )
    model.load_checkpoint(flow_run_dir / "training_diagnostics")
    return model, run_config


def true_apoe4_by_patient(processed_df: pd.DataFrame, patient_ids: list[str]) -> dict[str, int]:
    out = {}
    for patient_id in patient_ids:
        values = processed_df.loc[processed_df["patient_id"] == patient_id, "apoe4"]
        if values.empty:
            raise ValueError(f"Patient {patient_id} is absent from the rollout events table.")
        unique_values = values.unique()
        if len(unique_values) != 1:
            raise ValueError(f"Patient {patient_id} has inconsistent apoe4 values: {unique_values}.")
        allele_count = unique_values[0]
        if float(allele_count) not in (0.0, 1.0, 2.0):
            raise ValueError(f"Patient {patient_id} has an invalid apoe4 value: {allele_count}.")
        out[patient_id] = int(round(float(allele_count)))
    return out


def parse_args(argv=None):
    root = discover_project_root()
    flow_run_dir = default_flow_run_dir(root)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow-run-dir", default=str(flow_run_dir))
    parser.add_argument("--split", choices=["validation", "test"], default=DEFAULT_SPLIT)
    parser.add_argument(
        "--patient-index",
        default=str(
            root
            / "outputs/experiments/patient_panels/patient_panel_index.csv"
        ),
    )
    parser.add_argument("--patient-ids", nargs="+", default=None)
    parser.add_argument(
        "--output-root",
        default=None,
        help="Defaults to apoe4_counterfactual/ inside the experiment folder.",
    )
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=142)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    flow_run_dir = Path(args.flow_run_dir)
    flow_model_name = flow_run_dir.name
    project_root = discover_project_root()
    dataset_dir = default_dataset_dir(project_root)
    output_root = (
        Path(args.output_root)
        if args.output_root
        else default_counterfactual_root(flow_run_dir)
    )

    if args.patient_ids:
        patient_ids = [str(value) for value in args.patient_ids]
    else:
        index = pd.read_csv(args.patient_index)
        patient_ids = index["patient_id"].dropna().astype(str).tolist()
    if len(set(patient_ids)) != len(patient_ids):
        raise ValueError("Requested patient list contains duplicates.")

    config = build_config()
    set_all_seeds(args.seed)
    split_data = make_split_data(
        dataset_dir=dataset_dir, config=config, rollout_splits=[args.split]
    )
    rollout_data = split_data.rollouts[args.split]

    missing = sorted(set(patient_ids) - set(rollout_data.processed_df["patient_id"].astype(str)))
    if missing:
        raise ValueError(f"Requested patients are absent from the {args.split} rollout events: {missing}")

    saved_norm_stats = json.loads((flow_run_dir / args.split / "norm_stats.json").read_text())
    run_config = json.loads((flow_run_dir / "run_config.json").read_text())
    _validate_frozen_checkpoint_contract(
        run_config=run_config,
        saved_norm_stats=saved_norm_stats,
        current_norm_stats=split_data.norm_stats,
        config=config,
    )

    model, run_config = load_frozen_flow_model(flow_run_dir, config)
    checkpoint_files = [Path(path) for path in model.loaded_checkpoint_paths_]

    true_apoe = true_apoe4_by_patient(rollout_data.processed_df, patient_ids)
    print("Observed APOE-ε4 allele count per patient:", true_apoe)

    override_to_patients: dict[int, list[str]] = {count: [] for count in ALLELE_COUNTS}
    for patient_id, observed in true_apoe.items():
        for count in ALLELE_COUNTS:
            if count != observed:
                override_to_patients[count].append(patient_id)

    generated_dirs = {}
    for count, subset in override_to_patients.items():
        if not subset:
            continue
        run_name = f"{flow_model_name}_apoe{count}"
        print(
            f"Generating apoe4_override={count} for {len(subset)} patient(s): {subset} "
            f"(n_samples={args.n_samples}, seed={args.seed})"
        )
        rollout_result = sequential_rollout(
            model,
            rollout_data.processed_df,
            rollout_data.y_context,
            split_data.norm_stats,
            config=config,
            n_samples=args.n_samples,
            seed=args.seed,
            patient_ids=subset,
            split_long_gaps=False,
            nominal_step_days=config.nominal_rollout_step_days,
            rollout_conditioning_mode="autoregressive",
            future_rollout_steps=0,
            future_step_days=None,
            apoe_override=float(count),
        )
        split_out_dir = output_root / run_name / args.split
        save_forecast_split(split_out_dir, split_data, rollout_result, rollout_data, config=config)
        generated_dirs[count] = str(split_out_dir)
        print(f"  Saved: {split_out_dir}")

    provenance = {
        "purpose": "APOE-ε4 allele-count conditioning-sensitivity rollout (not a causal counterfactual)",
        "source_flow_run_dir": str(flow_run_dir),
        "source_checkpoint_files": [
            {"path": str(path), "sha256": _sha256(path)} for path in checkpoint_files
        ],
        "source_run_config_sha256": _sha256(flow_run_dir / "run_config.json"),
        "split": args.split,
        "n_samples": int(args.n_samples),
        "seed": int(args.seed),
        "patient_ids": patient_ids,
        "true_apoe4_by_patient": true_apoe,
        "generated_override_directories": generated_dirs,
        "rollout_conditioning_mode": "autoregressive",
        "note": (
            "The allele count equal to a patient's own observed apoe4 is not "
            "regenerated here; use the frozen rollout at "
            f"{flow_run_dir / args.split} for that arm."
        ),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    provenance_path = output_root / "counterfactual_provenance.json"
    with provenance_path.open("w", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2)
    print(f"Provenance: {provenance_path}")


if __name__ == "__main__":
    main()
