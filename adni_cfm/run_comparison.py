"""Train a model on the aligned cohort pairs and roll it out on sparse ADNI events."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

try:
    from .config import (
        ADNIConfig,
        BOUNDED_LOGIT_TRANSFORM_EPSILON,
        SOFTPLUS_TRANSFORM_EPSILON,
        comparison_root_for_settings,
        discover_project_root,
        x_cols_for_volume_representation,
        x_feature_transforms_for_preset,
    )
except ImportError:  # pragma: no cover - direct script usage
    from config import (
        ADNIConfig,
        BOUNDED_LOGIT_TRANSFORM_EPSILON,
        SOFTPLUS_TRANSFORM_EPSILON,
        comparison_root_for_settings,
        discover_project_root,
        x_cols_for_volume_representation,
        x_feature_transforms_for_preset,
    )


def _training_imports():
    try:
        from .data import make_split_data, set_all_seeds
        from .rollout import save_forecast_split, sequential_rollout
    except ImportError:  # pragma: no cover - direct script usage
        from data import make_split_data, set_all_seeds
        from rollout import save_forecast_split, sequential_rollout
    return make_split_data, set_all_seeds, save_forecast_split, sequential_rollout


def build_model(args, config: ADNIConfig):
    selection_feature_indices = [
        i for i, name in enumerate(config.x_cols) if name != config.diagnosis_col
    ]
    if args.model == "linear_mixed_effects":
        try:
            from .mixed_effects import MixedEffectsBaseline
        except ImportError:  # pragma: no cover
            from mixed_effects import MixedEffectsBaseline
        return MixedEffectsBaseline(config.n_dim_x, residual_scale=0.0)
    if args.model == "deterministic_mlp":
        try:
            from .deterministic_mlp import DeterministicMLP
        except ImportError:  # pragma: no cover
            from deterministic_mlp import DeterministicMLP
        return DeterministicMLP(
            config.n_dim_x,
            config.n_dim_y,
            width=args.width,
            depth=args.depth,
            n_epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            early_stopping=args.early_stopping,
            early_stopping_patience=args.early_stopping_patience or 200,
            early_stopping_min_delta_relative=args.early_stopping_min_delta_relative,
            early_stopping_min_updates=args.early_stopping_min_updates or 500,
            selection_feature_indices=selection_feature_indices,
            verbose=args.verbose,
        )
    if args.model == "hetero_mlp":
        try:
            from .heteroscedastic_mlp import HeteroscedasticGaussianMLP
        except ImportError:  # pragma: no cover
            from heteroscedastic_mlp import HeteroscedasticGaussianMLP
        return HeteroscedasticGaussianMLP(
            config.n_dim_x, config.n_dim_y, width=args.width, depth=args.depth,
            n_epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, verbose=args.verbose,
            early_stopping=args.early_stopping,
            early_stopping_patience=args.early_stopping_patience or 300,
            early_stopping_min_delta_relative=args.early_stopping_min_delta_relative,
            early_stopping_min_updates=args.early_stopping_min_updates or 1000,
            selection_feature_indices=selection_feature_indices,
        )
    if args.model == "flow_matching_delta":
        try:
            from .flow_matching_model import FlowMatchingDeltaModel
        except ImportError:  # pragma: no cover
            from flow_matching_model import FlowMatchingDeltaModel
        return FlowMatchingDeltaModel(
            config.n_dim_x, config.n_dim_y, width=args.width, depth=args.depth,
            n_iters=args.flow_iters, batch_size=args.flow_batch_size, lr=args.lr,
            activation=args.activation, model_type=args.flow_model_type,
            prior_to_posterior=False,
            ema=not args.no_ema, n_ode_steps=args.n_ode_steps,
            early_stopping=args.early_stopping,
            early_stopping_patience=args.early_stopping_patience or 5,
            early_stopping_min_delta_relative=args.early_stopping_min_delta_relative,
            early_stopping_min_updates=args.early_stopping_min_updates or 10000,
            selection_eval_interval=args.selection_eval_interval or 1000,
            selection_n_samples=args.selection_samples,
            selection_seed=args.seed,
            selection_feature_indices=selection_feature_indices,
        )
    raise ValueError(f"Unsupported model: {args.model}")


def _values_match(saved, requested) -> bool:
    if isinstance(saved, dict) and isinstance(requested, dict):
        return set(saved) == set(requested) and all(
            _values_match(saved[key], requested[key]) for key in saved
        )
    if isinstance(saved, list) and isinstance(requested, list):
        return len(saved) == len(requested) and all(
            _values_match(left, right) for left, right in zip(saved, requested)
        )
    if isinstance(saved, (int, float)) and isinstance(requested, (int, float)):
        return bool(abs(float(saved) - float(requested)) <= 1e-10)
    return saved == requested


def _validate_checkpoint_only_run_config(saved: dict, requested: dict) -> None:
    """Reject a checkpoint if its model or rollout contract has changed."""

    required_keys = [
        "model",
        "transition_target_space",
        "state_features",
        "volume_representation",
        "conditioning_variables",
        "target_transform",
        "target_transform_epsilon",
        "rollout_conditioning_mode",
        "auxiliary_rollout",
        "future_rollout_steps",
        "future_step_days",
        "nominal_rollout_step_days",
        "training_pair_mode",
        "diagnosis_projection",
        "n_samples",
        "n_ode_steps",
        "seed",
        "architecture",
        "optimization",
        "early_stopping",
        "early_stopping_patience",
        "early_stopping_min_delta_relative",
        "early_stopping_min_updates",
        "selection_eval_interval",
        "selection_samples",
    ]
    if str(requested.get("target_transform", "")).lower() in {"domain_aware", "bounded"}:
        required_keys.append("bounded_logit_epsilon")
    mismatches = {}
    for key in required_keys:
        if key not in saved or not _values_match(saved.get(key), requested.get(key)):
            mismatches[key] = {
                "saved": saved.get(key, "<missing>"),
                "requested": requested.get(key),
            }
    if mismatches:
        raise ValueError(
            "Checkpoint-only inference configuration does not match the frozen training run: "
            f"{mismatches}"
        )


def _validate_checkpoint_only_norm_stats(checkpoint_run_dir: Path, current_stats: dict) -> Path:
    candidates = [
        checkpoint_run_dir / "validation" / "norm_stats.json",
        checkpoint_run_dir / "test" / "norm_stats.json",
    ]
    stats_path = next((path for path in candidates if path.exists()), None)
    if stats_path is None:
        raise FileNotFoundError(
            "Checkpoint-only inference requires saved normalization statistics under the "
            f"checkpoint run: {[str(path) for path in candidates]}"
        )
    with stats_path.open("r", encoding="utf-8") as handle:
        saved_stats = json.load(handle)
    keys = [
        "normalization_fit_split",
        "x_feature_min",
        "x_feature_max",
        "x_raw_feature_min",
        "x_raw_feature_max",
        "model_normalization",
        "evaluation_normalization",
        "x_structure",
        "y_structure",
        "evaluation_structure",
        "training_source_artifacts",
        "age_prev_min",
        "age_prev_max",
        "education_years_min",
        "education_years_max",
        "baseline_amyloid_min",
        "baseline_amyloid_max",
        "baseline_icv_min",
        "baseline_icv_max",
        "t_days_min",
        "t_days_max",
        "x_feature_order",
        "y_context_order",
        "x_feature_transform",
        "target_transform",
        "volume_representation",
    ]
    mismatches = {
        key: {"saved": saved_stats.get(key), "current": current_stats.get(key)}
        for key in keys
        if key not in saved_stats
        or key not in current_stats
        or not _values_match(saved_stats[key], current_stats[key])
    }
    if mismatches:
        raise ValueError(
            "Current cohort data/normalization does not match the checkpoint run: "
            f"{mismatches}"
        )
    return stats_path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", required=True,
        choices=[
            "linear_mixed_effects",
            "deterministic_mlp",
            "hetero_mlp",
            "flow_matching_delta",
        ],
    )
    parser.add_argument(
        "--dataset-dir", default=None,
        help="Cohort folder written by adni_cfm.cohort (default: outputs/cohort).",
    )
    parser.add_argument("--output-root", default=None)
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional output-directory label for a model ablation; does not change model type.",
    )
    parser.add_argument(
        "--rollout-splits", nargs="+", choices=["validation", "test"],
        default=["validation"],
        help="Default is validation only. Run test only after model selection is frozen.",
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help=(
            "Load the frozen aligned-objective-selected checkpoint and generate test rollouts "
            "without calling fit or modifying training diagnostics."
        ),
    )
    parser.add_argument(
        "--checkpoint-only",
        action="store_true",
        help=(
            "Load a frozen checkpoint and generate only the requested validation or test "
            "rollout(s), without calling fit or modifying training diagnostics."
        ),
    )
    parser.add_argument(
        "--checkpoint-run-dir",
        default=None,
        help=(
            "Optional source run directory for checkpoint-only inference. By default, checkpoints are "
            "loaded from OUTPUT_ROOT/RUN_NAME."
        ),
    )
    parser.add_argument(
        "--max-patients", type=int, default=None,
        help="Debug-only rollout patient limit; training always uses all training pairs.",
    )
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--n-ode-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--nominal-rollout-step-days", type=float, default=365.25)
    parser.add_argument(
        "--target-transform",
        choices=["domain_aware", "bounded", "softplus", "identity"],
        default="identity",
        help=(
            "domain_aware uses softplus support for volumes and bounded logits for "
            "cortical thickness and cognitive scores; diagnosis remains categorical."
        ),
    )
    parser.add_argument(
        "--target-transform-epsilon",
        type=float,
        default=SOFTPLUS_TRANSFORM_EPSILON,
        help="Native-unit positive offset used by softplus volume transforms.",
    )
    parser.add_argument(
        "--bounded-logit-epsilon",
        type=float,
        default=BOUNDED_LOGIT_TRANSFORM_EPSILON,
        help="Unitless endpoint proportion used only by bounded-logit state transforms.",
    )
    parser.add_argument(
        "--volume-representation",
        choices=["lateralized", "bilateral_sum"],
        default="lateralized",
        help="Use separate hemispheres or native-unit left+right volume totals.",
    )
    parser.add_argument("--future-rollout-steps", type=int, default=0)
    parser.add_argument("--future-step-days", type=float, default=None)
    parser.add_argument("--training-pair-mode", choices=["consecutive"], default="consecutive")
    parser.add_argument(
        "--rollout-conditioning-mode", choices=["autoregressive", "baseline"],
        default="autoregressive",
    )
    auxiliary = parser.add_mutually_exclusive_group()
    auxiliary.add_argument("--use-auxiliary-rollout", dest="auxiliary_rollout", action="store_true", default=None)
    auxiliary.add_argument("--no-auxiliary-rollout", dest="auxiliary_rollout", action="store_false")
    parser.add_argument("--no-diagnosis-projection", action="store_true")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--flow-batch-size", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--flow-iters", type=int, default=1500)
    stopping = parser.add_mutually_exclusive_group()
    stopping.add_argument(
        "--early-stopping", dest="early_stopping", action="store_true", default=True
    )
    stopping.add_argument(
        "--no-early-stopping", dest="early_stopping", action="store_false"
    )
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--early-stopping-min-delta-relative", type=float, default=1e-3)
    parser.add_argument("--early-stopping-min-updates", type=int, default=None)
    parser.add_argument("--selection-eval-interval", type=int, default=None)
    parser.add_argument("--selection-samples", type=int, default=200)
    parser.add_argument("--flow-model-type", default="modelNN2")
    parser.add_argument("--activation", default="ReLU")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    checkpoint_only = bool(args.checkpoint_only or args.test_only)
    project_root = discover_project_root()
    auxiliary_rollout = (
        ADNIConfig().split_long_rollout_gaps
        if args.auxiliary_rollout is None
        else bool(args.auxiliary_rollout)
    )
    output_root = Path(args.output_root) if args.output_root else comparison_root_for_settings(
        project_root,
        training_pair_mode=args.training_pair_mode,
        rollout_conditioning_mode=args.rollout_conditioning_mode,
        split_long_rollout_gaps=auxiliary_rollout,
        future_rollout_steps=args.future_rollout_steps,
        target_transform=args.target_transform,
        volume_representation=args.volume_representation,
    )
    run_name = args.run_name or args.model
    if Path(run_name).name != run_name or run_name in {".", ".."}:
        raise ValueError("run_name must be a single safe directory name.")
    model_out_dir = output_root / run_name
    if args.checkpoint_run_dir is not None and not checkpoint_only:
        raise ValueError(
            "--checkpoint-run-dir is valid only together with --checkpoint-only or --test-only."
        )
    if args.test_only and set(args.rollout_splits) != {"test"}:
        raise ValueError("--test-only requires --rollout-splits test and no other split.")
    checkpoint_run_dir = (
        Path(args.checkpoint_run_dir).expanduser().resolve()
        if args.checkpoint_run_dir is not None
        else model_out_dir.resolve()
    )
    if checkpoint_only and not checkpoint_run_dir.is_dir():
        raise FileNotFoundError(
            f"Checkpoint-only run directory does not exist: {checkpoint_run_dir}"
        )
    model_out_dir.mkdir(parents=True, exist_ok=True)

    active_x_cols = x_cols_for_volume_representation(args.volume_representation)
    config = ADNIConfig(
        x_cols=active_x_cols,
        volume_representation=args.volume_representation,
        n_samples=args.n_samples,
        seed=args.seed,
        split_long_rollout_gaps=auxiliary_rollout,
        nominal_rollout_step_days=args.nominal_rollout_step_days,
        rollout_conditioning_mode=args.rollout_conditioning_mode,
        future_rollout_steps=args.future_rollout_steps,
        future_step_days=args.future_step_days,
        training_pair_mode=args.training_pair_mode,
        project_diagnosis_feedback=not args.no_diagnosis_projection,
        x_feature_transforms=x_feature_transforms_for_preset(
            args.target_transform,
            epsilon=args.target_transform_epsilon,
            bounded_epsilon=args.bounded_logit_epsilon,
            x_cols=active_x_cols,
        ),
    )
    trainable_model = args.model in {
        "deterministic_mlp", "hetero_mlp", "flow_matching_delta"
    }
    effective_patience = (
        args.early_stopping_patience
        if args.early_stopping_patience is not None
        else {
            "deterministic_mlp": 200,
            "hetero_mlp": 300,
            "flow_matching_delta": 5,
        }.get(args.model)
    )
    effective_min_updates = (
        args.early_stopping_min_updates
        if args.early_stopping_min_updates is not None
        else {
            "deterministic_mlp": 500,
            "hetero_mlp": 1000,
            "flow_matching_delta": 10000,
        }.get(args.model)
    )
    effective_selection_interval = (
        (args.selection_eval_interval or 1000)
        if args.model == "flow_matching_delta"
        else None
    )
    run_config = {
        "run_name": run_name,
        "model": args.model,
        "model_role": {
            "linear_mixed_effects": "linear deterministic mean",
            "deterministic_mlp": "nonlinear deterministic mean",
            "hetero_mlp": "nonlinear diagonal Gaussian distribution",
            "flow_matching_delta": "nonlinear flexible transition distribution",
        }.get(args.model, "additional baseline"),
        # Every model predicts the normalized transition delta.
        "transition_target_space": "feature_transformed_train_minmax_delta",
        "dataset_dir": args.dataset_dir,
        "split_source": "outputs/cohort/split_manifest.csv",
        "normalization_fit_split": "train_only",
        "validation_role": (
            "aligned pairs monitor the model-specific optimization objective; masked sparse "
            "autoregressive rollouts provide predictive architecture-selection metrics"
        ),
        "test_role": "sparse rollout only; no test values used in fitting or normalization",
        "rollout_splits": list(dict.fromkeys(args.rollout_splits)),
        "state_features": config.x_cols,
        "volume_representation": config.volume_representation,
        "conditioning_variables": config.y_context_cols,
        "target_transform": args.target_transform,
        "target_transform_epsilon": float(args.target_transform_epsilon),
        "bounded_logit_epsilon": float(args.bounded_logit_epsilon),
        "evaluation_normalization": (
            "raw native state values scaled featurewise to [0,1] with train-only "
            "raw minima/maxima; no clipping"
        ),
        "rollout_conditioning_mode": args.rollout_conditioning_mode,
        "auxiliary_rollout": auxiliary_rollout,
        "future_rollout_steps": int(args.future_rollout_steps),
        "future_step_days": args.future_step_days,
        "nominal_rollout_step_days": float(args.nominal_rollout_step_days),
        "training_pair_mode": args.training_pair_mode,
        "diagnosis_projection": not args.no_diagnosis_projection,
        "max_patients": args.max_patients,
        "n_samples": int(args.n_samples),
        "n_ode_steps": (
            int(args.n_ode_steps)
            if args.model in {"flow_matching", "flow_matching_delta"}
            else None
        ),
        "seed": int(args.seed),
        "architecture": {
            "width": int(args.width) if trainable_model else None,
            "depth": int(args.depth) if trainable_model else None,
            "activation": (
                args.activation
                if args.model in {"flow_matching", "flow_matching_delta"}
                else ("ReLU" if trainable_model else None)
            ),
            "flow_model_type": (
                args.flow_model_type
                if args.model in {"flow_matching", "flow_matching_delta"}
                else None
            ),
            "flow_ema_inference": (
                not args.no_ema
                if args.model in {"flow_matching", "flow_matching_delta"}
                else None
            ),
        },
        "optimization": {
            "maximum_updates": (
                int(args.flow_iters)
                if args.model in {"flow_matching", "flow_matching_delta"}
                else (int(args.epochs) if trainable_model else None)
            ),
            "batch_size": (
                int(args.flow_batch_size)
                if args.model in {"flow_matching", "flow_matching_delta"}
                else (int(args.batch_size) if trainable_model else None)
            ),
            "learning_rate": float(args.lr) if trainable_model else None,
        },
        "early_stopping": bool(args.early_stopping) and trainable_model,
        "early_stopping_patience": effective_patience if trainable_model else None,
        "early_stopping_min_delta_relative": (
            float(args.early_stopping_min_delta_relative) if trainable_model else None
        ),
        "early_stopping_min_updates": effective_min_updates if trainable_model else None,
        "aligned_validation_checkpoint_monitor": {
            "deterministic_mlp": "normalized delta MSE",
            "hetero_mlp": "normalized Gaussian NLL",
            "flow_matching_delta": "EMA velocity-matching MSE moving average",
        }.get(args.model),
        "predictive_architecture_selection": (
            "masked sparse-validation autoregressive rollout metrics"
            if trainable_model else None
        ),
        "selection_eval_interval": effective_selection_interval,
        "selection_samples": (
            int(args.selection_samples)
            if args.model in {"flow_matching", "flow_matching_delta"}
            else None
        ),
    }
    checkpoint_run_config_path = checkpoint_run_dir / "run_config.json"
    if checkpoint_only:
        if not checkpoint_run_config_path.exists():
            raise FileNotFoundError(
                f"Checkpoint-only inference requires the frozen {checkpoint_run_config_path}."
            )
        with checkpoint_run_config_path.open("r", encoding="utf-8") as handle:
            saved_run_config = json.load(handle)
        _validate_checkpoint_only_run_config(saved_run_config, run_config)
    else:
        run_config_path = model_out_dir / "run_config.json"
        if run_config_path.exists():
            with run_config_path.open("r", encoding="utf-8") as handle:
                existing_run_config = json.load(handle)
            if not _values_match(existing_run_config, run_config):
                raise ValueError(
                    "Refusing to train a different configuration into an existing run "
                    f"directory ({model_out_dir}). Use a new run name so stale "
                    "checkpoints cannot be mixed with the requested experiment."
                )
        else:
            with run_config_path.open("w", encoding="utf-8") as handle:
                json.dump(run_config, handle, indent=2)

    make_data, set_all_seeds, save_forecast, sequential_rollout = _training_imports()
    set_all_seeds(args.seed)
    split_data = make_data(
        dataset_dir=args.dataset_dir,
        config=config,
        rollout_splits=args.rollout_splits,
    )
    model = build_model(args, config)
    diagnostics_dir = model_out_dir / "training_diagnostics"
    checkpoint_paths = []
    normalization_stats_path = None
    if checkpoint_only:
        normalization_stats_path = _validate_checkpoint_only_norm_stats(
            checkpoint_run_dir, split_data.norm_stats
        )
        checkpoint_diagnostics_dir = checkpoint_run_dir / "training_diagnostics"
        if not hasattr(model, "load_checkpoint"):
            raise TypeError(
                f"Model {args.model!r} does not implement checkpoint-only inference."
            )
        model.load_checkpoint(checkpoint_diagnostics_dir)
        checkpoint_paths = [Path(path) for path in model.loaded_checkpoint_paths_]
        print(
            "CHECKPOINT-ONLY MODE: loaded frozen checkpoint(s): "
            + ", ".join(str(path) for path in checkpoint_paths)
        )
    else:
        diagnostics_dir.mkdir(parents=True, exist_ok=True)
        model.fit(
            split_data.x_train,
            split_data.y_train,
            x_test=split_data.x_validation,
            y_test=split_data.y_validation,
            train_processed_df=split_data.train_processed_df,
            save_path=(
                diagnostics_dir
                if args.model in {"deterministic_mlp", "hetero_mlp"}
                or args.model == "flow_matching_delta"
                else None
            ),
        )
        if hasattr(model, "save_diagnostics"):
            model.save_diagnostics(diagnostics_dir / "model_diagnostics.json")
        if hasattr(model, "save_checkpoint"):
            model.save_checkpoint(diagnostics_dir)

    summary_rows = []
    for split_name in dict.fromkeys(args.rollout_splits):
        rollout_data = split_data.rollouts[split_name]
        patient_ids = None
        if args.max_patients is not None:
            patient_ids = (
                rollout_data.processed_df["patient_id"].drop_duplicates().tolist()[: args.max_patients]
            )
        rollout = sequential_rollout(
            model,
            rollout_data.processed_df,
            rollout_data.y_context,
            split_data.norm_stats,
            config=config,
            n_samples=args.n_samples,
            seed=args.seed,
            patient_ids=patient_ids,
            split_long_gaps=auxiliary_rollout,
            nominal_step_days=args.nominal_rollout_step_days,
            rollout_conditioning_mode=args.rollout_conditioning_mode,
            future_rollout_steps=args.future_rollout_steps,
            future_step_days=args.future_step_days,
        )
        split_out_dir = model_out_dir / split_name
        save_forecast(split_out_dir, split_data, rollout, rollout_data, config=config)
        if checkpoint_only:
            provenance = {
                "execution_mode": "checkpoint_only_inference",
                "fit_called": False,
                "test_targets_read": split_name == "test",
                "test_artifacts_opened": split_name == "test",
                "checkpoint_run_dir": str(checkpoint_run_dir),
                "checkpoint_run_config": str(checkpoint_run_config_path),
                "checkpoint_run_config_sha256": _sha256(checkpoint_run_config_path),
                "normalization_stats_source": str(normalization_stats_path),
                "normalization_stats_sha256": _sha256(normalization_stats_path),
                "checkpoint_files": [
                    {"path": str(path), "sha256": _sha256(path)}
                    for path in checkpoint_paths
                ],
                "checkpoint_selection_manifest": (
                    {
                        "path": str(model.loaded_checkpoint_selection_manifest_),
                        "sha256": _sha256(model.loaded_checkpoint_selection_manifest_),
                    }
                    if getattr(model, "loaded_checkpoint_selection_manifest_", None)
                    is not None
                    else None
                ),
                "rollout_split": split_name,
                "n_samples": int(args.n_samples),
                "seed": int(args.seed),
            }
            with (split_out_dir / "inference_provenance.json").open(
                "w", encoding="utf-8"
            ) as handle:
                json.dump(provenance, handle, indent=2)
        summary_rows.append(
            {
                "split": split_name,
                "status": (
                    "checkpoint_loaded_and_rolled"
                    if checkpoint_only
                    else "trained_and_rolled"
                ),
                "n_train_pairs": int(split_data.x_train.shape[0]),
                "n_validation_aligned_pairs": int(split_data.x_validation.shape[0]),
                "n_rollout_event_rows": int(rollout_data.truth_norm.shape[0]),
                "n_rollout_patients": int(len(rollout["patient_ids"])),
                "n_generated_rows": int(rollout["generated_mask"].sum()),
                "n_observed_biomarker_values": int(rollout_data.observed_feature_mask.sum()),
                "rollout_conditioning_mode": args.rollout_conditioning_mode,
                "auxiliary_rollout": auxiliary_rollout,
                "n_rollout_substeps": int(rollout["n_rollout_substeps"]),
                "n_auxiliary_steps": int(rollout["n_auxiliary_steps"]),
                "n_future_rows": int(rollout["n_future_rows"]),
                "save_path": str(split_out_dir),
            }
        )
        print(f"Saved {split_name} forecasts to: {split_out_dir}")
    summary_filename = (
        "checkpoint_only_split_summary.csv" if checkpoint_only else "split_summary.csv"
    )
    pd.DataFrame(summary_rows).to_csv(model_out_dir / summary_filename, index=False)


if __name__ == "__main__":
    main()
