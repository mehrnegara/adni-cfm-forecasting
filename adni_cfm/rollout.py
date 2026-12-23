"""Sequential long-term rollout helpers for ADNI fixed-split models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .config import ADNIConfig
    from .data import (
        normalize_0_1_value,
        normalize_neg1_pos1_value,
        normalize_raw_x_array_for_evaluation,
        unnormalize_x_array,
    )
    from .diagnosis import project_diagnosis_norm_to_classes
except ImportError:  # pragma: no cover - direct script usage
    from config import ADNIConfig
    from data import (
        normalize_0_1_value,
        normalize_neg1_pos1_value,
        normalize_raw_x_array_for_evaluation,
        unnormalize_x_array,
    )
    from diagnosis import project_diagnosis_norm_to_classes


def sort_patient_visits(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    sort_cols = []
    for col in ("t_since_baseline", "t_datetime", "visit_index", "_row_idx"):
        if col in out.columns:
            sort_cols.append(col)
    if not sort_cols:
        sort_cols = ["t_days"]
    return out.sort_values(sort_cols).reset_index(drop=True)


def _row_float(row: pd.Series, col: str, default=np.nan) -> float:
    if col not in row.index:
        return default
    try:
        return float(row[col])
    except (TypeError, ValueError):
        return default


def split_gap_days(
    t_days: float,
    nominal_step_days: float = 365.25,
    enabled: bool = True,
) -> np.ndarray:
    t_days = float(t_days)
    if not np.isfinite(t_days):
        raise ValueError(f"Invalid t_days={t_days}.")
    if not enabled:
        return np.asarray([t_days], dtype=np.float32)
    nominal_step_days = float(nominal_step_days)
    if nominal_step_days <= 0:
        raise ValueError("nominal_step_days must be positive.")
    n_substeps = max(1, int(np.floor(t_days / nominal_step_days + 0.5)))
    return np.full(n_substeps, t_days / n_substeps, dtype=np.float32)


def validate_rollout_conditioning_mode(mode: str) -> str:
    mode = str(mode).strip().lower()
    if mode not in {"autoregressive", "baseline"}:
        raise ValueError("rollout_conditioning_mode must be 'autoregressive' or 'baseline'.")
    return mode


def generated_mask_from_expected_rows(
    generated_samples: np.ndarray,
    expected_row_indices,
) -> np.ndarray:
    """Validate complete generation and return the explicit expected-row mask."""

    generated_samples = np.asarray(generated_samples)
    if generated_samples.ndim != 3:
        raise ValueError(
            "Generated rollout samples must have shape (rows, draws, state features)."
        )
    n_rows = generated_samples.shape[0]
    expected_generated = np.zeros(n_rows, dtype=bool)
    expected_indices = np.asarray(list(expected_row_indices), dtype=int)
    if expected_indices.size:
        if np.any(expected_indices < 0) or np.any(expected_indices >= n_rows):
            raise ValueError("Expected generated-row index is outside the rollout table.")
        if np.unique(expected_indices).size != expected_indices.size:
            raise ValueError("Expected generated-row indices contain duplicates.")
        expected_generated[expected_indices] = True

    any_finite = np.isfinite(generated_samples).any(axis=(1, 2))
    fully_finite = np.isfinite(generated_samples).all(axis=(1, 2))
    invalid_expected = expected_generated & ~fully_finite
    finite_unexpected = ~expected_generated & any_finite
    if invalid_expected.any() or finite_unexpected.any():
        examples = np.flatnonzero(invalid_expected | finite_unexpected)[:5].tolist()
        raise ValueError(
            "Expected rollout rows must contain finite values for every draw and "
            "state feature, and unrequested rows must remain empty; invalid row "
            f"examples={examples}."
        )
    return expected_generated


def sequential_rollout(
    model,
    df_eval: pd.DataFrame,
    y_tensor,
    norm_stats: dict,
    config: ADNIConfig | None = None,
    n_samples: int = 200,
    seed: int = 142,
    patient_ids: list | None = None,
    split_long_gaps: bool | None = None,
    nominal_step_days: float | None = None,
    rollout_conditioning_mode: str | None = None,
    future_rollout_steps: int | None = None,
    future_step_days: float | None = None,
    apoe_override: float | None = None,
) -> dict:
    """Roll a fitted model forward from each held-out patient's first visit."""

    config = config or ADNIConfig()
    if split_long_gaps is None:
        split_long_gaps = bool(config.split_long_rollout_gaps)
    if nominal_step_days is None:
        nominal_step_days = float(config.nominal_rollout_step_days)
    if future_rollout_steps is None:
        future_rollout_steps = int(config.future_rollout_steps)
    future_rollout_steps = int(future_rollout_steps)
    if future_rollout_steps < 0:
        raise ValueError("future_rollout_steps must be non-negative.")
    if future_step_days is None:
        future_step_days = float(nominal_step_days)
    future_step_days = float(future_step_days)
    if future_step_days <= 0:
        raise ValueError("future_step_days must be positive.")
    rollout_conditioning_mode = validate_rollout_conditioning_mode(
        rollout_conditioning_mode or config.rollout_conditioning_mode
    )

    df_eval = df_eval.copy().reset_index(drop=True)
    if "_row_idx" not in df_eval.columns:
        df_eval["_row_idx"] = df_eval.index
    df_eval["rollout_is_future"] = False
    df_eval["has_ground_truth"] = True
    df_eval["future_step_index"] = 0
    df_eval["future_step_days"] = np.nan
    if len(df_eval) == 0:
        raise ValueError("df_eval is empty; no follow-up rows to roll out.")
    if "visit_index" in df_eval.columns and (df_eval["visit_index"] == 0).any():
        raise RuntimeError("First-visit rows cannot be targets for rollout.")

    y_cpu = np.asarray(y_tensor.detach().cpu().numpy(), dtype=np.float32)
    if len(df_eval) != y_cpu.shape[0]:
        raise ValueError("Row mismatch: df_eval and y_tensor have different lengths.")
    if y_cpu.shape[1] != config.n_dim_y:
        raise ValueError(f"Expected Y dim {config.n_dim_y}, got {y_cpu.shape[1]}.")

    context_index = {name: config.n_dim_x + i for i, name in enumerate(config.y_context_cols)}
    rng = np.random.default_rng(seed)
    selected_patient_ids = (
        df_eval["patient_id"].drop_duplicates().tolist() if patient_ids is None else list(patient_ids)
    )

    original_n_rows = len(df_eval)
    next_future_row_idx = original_n_rows
    future_rows = []
    generated_norm_by_row = {}
    prev_norm_by_row = {}
    n_substeps_by_row = {}
    substep_days_by_row = {}
    condition_t_days_by_row = {}
    by_patient = {}

    for pid in selected_patient_ids:
        pat = sort_patient_visits(df_eval[df_eval["patient_id"] == pid].copy())
        if len(pat) == 0:
            continue
        row_idxs = pat["_row_idx"].to_numpy(dtype=int)
        first_idx = int(row_idxs[0])
        first_row = pat.iloc[0]

        initial_state_norm = y_cpu[first_idx, : config.n_dim_x].astype(np.float32)
        baseline_states_norm = np.repeat(initial_state_norm[None, :], int(n_samples), axis=0)
        current_states_norm = baseline_states_norm.copy()
        baseline_age = _row_float(first_row, "age_prev", np.nan)

        static_context_values = {}
        for name in config.y_context_cols:
            if name in {"t_norm", "age_prev_norm"}:
                continue
            default_val = float(y_cpu[first_idx, context_index[name]])
            if name == "apoe4" and apoe_override is not None:
                static_context_values[name] = float(apoe_override)
            elif name in first_row.index:
                static_context_values[name] = _row_float(first_row, name, default_val)
            else:
                static_context_values[name] = default_val

        patient_generated = []
        patient_prev = []
        patient_t_days = []
        patient_t_since_baseline = []
        patient_n_substeps = []
        patient_substep_days = []
        patient_condition_t_days = []
        elapsed_days = 0.0

        for local_k, idx in enumerate(row_idxs):
            row = pat.iloc[local_k]
            idx = int(idx)
            t_days = _row_float(row, "t_days", np.nan)
            if not np.isfinite(t_days):
                raise ValueError(f"Patient {pid}, row {idx}: invalid t_days={t_days}")

            if rollout_conditioning_mode == "baseline":
                target_t_since_baseline = _row_float(row, "t_since_baseline", np.nan)
                if not np.isfinite(target_t_since_baseline):
                    target_t_since_baseline = elapsed_days + float(t_days)
                current_states_norm = baseline_states_norm.copy()
                observed_gap_start_norm = baseline_states_norm.copy()
                substep_days = np.asarray([float(target_t_since_baseline)], dtype=np.float32)
                step_elapsed_days = 0.0
            else:
                observed_gap_start_norm = current_states_norm.copy()
                substep_days = split_gap_days(
                    t_days,
                    nominal_step_days=float(nominal_step_days),
                    enabled=bool(split_long_gaps),
                )
                step_elapsed_days = elapsed_days

            for sub_t_days in substep_days:
                t_norm = float(
                    normalize_0_1_value(
                        float(sub_t_days),
                        norm_stats["t_days_min"],
                        norm_stats["t_days_max"],
                    )
                )
                if np.isfinite(baseline_age):
                    age_prev_true = baseline_age + step_elapsed_days / 365.25
                    age_prev_norm = float(
                        normalize_neg1_pos1_value(
                            age_prev_true,
                            norm_stats["age_prev_min"],
                            norm_stats["age_prev_max"],
                        )
                    )
                else:
                    age_prev_norm = float(y_cpu[idx, context_index["age_prev_norm"]])

                context_blocks = []
                for name in config.y_context_cols:
                    if name == "t_norm":
                        value = t_norm
                    elif name == "age_prev_norm":
                        value = age_prev_norm
                    elif name in static_context_values:
                        value = static_context_values[name]
                    else:
                        value = float(y_cpu[idx, context_index[name]])
                    context_blocks.append(
                        np.full((int(n_samples), 1), float(value), dtype=np.float32)
                    )

                y_cond_np = np.concatenate(
                    [current_states_norm.astype(np.float32)] + context_blocks,
                    axis=1,
                ).astype(np.float32)
                next_states_norm = np.asarray(model.sample(y_cond_np, rng=rng), dtype=np.float32)
                if next_states_norm.shape != (int(n_samples), config.n_dim_x):
                    raise ValueError(
                        f"Model returned {next_states_norm.shape}; expected "
                        f"{(int(n_samples), config.n_dim_x)}."
                    )
                if config.project_diagnosis_feedback and config.diagnosis_col in config.x_cols:
                    next_states_norm = project_diagnosis_norm_to_classes(
                        next_states_norm,
                        config.x_cols,
                        norm_stats,
                    )
                current_states_norm = next_states_norm
                if rollout_conditioning_mode == "autoregressive":
                    elapsed_days += float(sub_t_days)
                    step_elapsed_days = elapsed_days

            prev_norm_by_row[idx] = observed_gap_start_norm
            generated_norm_by_row[idx] = current_states_norm.copy()
            n_substeps_by_row[idx] = int(len(substep_days))
            substep_days_by_row[idx] = [float(v) for v in substep_days]
            condition_t_days_by_row[idx] = float(np.sum(substep_days))
            patient_prev.append(observed_gap_start_norm)
            patient_generated.append(current_states_norm.copy())
            patient_t_days.append(float(t_days))
            if rollout_conditioning_mode == "baseline":
                elapsed_days = float(_row_float(row, "t_since_baseline", elapsed_days + t_days))
            patient_t_since_baseline.append(float(_row_float(row, "t_since_baseline", elapsed_days)))
            patient_n_substeps.append(int(len(substep_days)))
            patient_substep_days.append([float(v) for v in substep_days])
            patient_condition_t_days.append(float(np.sum(substep_days)))

        if future_rollout_steps > 0:
            last_row = pat.iloc[-1]
            last_visit_index = _row_float(last_row, "visit_index", len(pat))
            last_t_datetime = (
                pd.to_datetime(last_row["t_datetime"], errors="coerce")
                if "t_datetime" in last_row.index
                else pd.NaT
            )
            for future_step_idx in range(1, future_rollout_steps + 1):
                idx = int(next_future_row_idx)
                next_future_row_idx += 1
                observed_gap_start_norm = current_states_norm.copy()
                substep_days = split_gap_days(
                    future_step_days,
                    nominal_step_days=float(nominal_step_days),
                    enabled=bool(split_long_gaps),
                )
                step_elapsed_days = elapsed_days

                for sub_t_days in substep_days:
                    t_norm = float(
                        normalize_0_1_value(
                            float(sub_t_days),
                            norm_stats["t_days_min"],
                            norm_stats["t_days_max"],
                        )
                    )
                    age_prev_norm = float(y_cpu[first_idx, context_index["age_prev_norm"]])
                    if np.isfinite(baseline_age):
                        age_prev_norm = float(
                            normalize_neg1_pos1_value(
                                baseline_age + step_elapsed_days / 365.25,
                                norm_stats["age_prev_min"],
                                norm_stats["age_prev_max"],
                            )
                        )
                    context_blocks = []
                    for name in config.y_context_cols:
                        if name == "t_norm":
                            value = t_norm
                        elif name == "age_prev_norm":
                            value = age_prev_norm
                        else:
                            value = static_context_values.get(name, float(y_cpu[first_idx, context_index[name]]))
                        context_blocks.append(np.full((int(n_samples), 1), float(value), dtype=np.float32))
                    y_cond_np = np.concatenate([current_states_norm] + context_blocks, axis=1).astype(np.float32)
                    next_states_norm = np.asarray(model.sample(y_cond_np, rng=rng), dtype=np.float32)
                    if config.project_diagnosis_feedback and config.diagnosis_col in config.x_cols:
                        next_states_norm = project_diagnosis_norm_to_classes(
                            next_states_norm,
                            config.x_cols,
                            norm_stats,
                        )
                    current_states_norm = next_states_norm
                    elapsed_days += float(sub_t_days)
                    step_elapsed_days = elapsed_days

                prev_norm_by_row[idx] = observed_gap_start_norm
                generated_norm_by_row[idx] = current_states_norm.copy()
                n_substeps_by_row[idx] = int(len(substep_days))
                substep_days_by_row[idx] = [float(v) for v in substep_days]
                condition_t_days_by_row[idx] = float(np.sum(substep_days))
                patient_prev.append(observed_gap_start_norm)
                patient_generated.append(current_states_norm.copy())
                patient_t_days.append(float(future_step_days))
                patient_t_since_baseline.append(float(elapsed_days))
                patient_n_substeps.append(int(len(substep_days)))
                patient_substep_days.append([float(v) for v in substep_days])
                patient_condition_t_days.append(float(np.sum(substep_days)))

                future_row = last_row.copy()
                future_row["_row_idx"] = idx
                future_row["patient_id"] = pid
                future_row["t_days"] = float(future_step_days)
                future_row["t_since_baseline"] = float(elapsed_days)
                future_row["visit_index"] = int(last_visit_index + future_step_idx)
                future_row["prev_visit_index"] = int(last_visit_index + future_step_idx - 1)
                future_row["pair_lag_visits"] = 1
                future_row["pair_mode"] = "future_forecast"
                future_row["rollout_is_future"] = True
                future_row["has_ground_truth"] = False
                future_row["future_step_index"] = int(future_step_idx)
                future_row["future_step_days"] = float(future_step_days)
                if pd.notna(last_t_datetime):
                    future_row["t_datetime"] = last_t_datetime + pd.to_timedelta(
                        float(future_step_idx) * float(future_step_days),
                        unit="D",
                    )
                if np.isfinite(baseline_age):
                    future_row["age_prev"] = baseline_age + (
                        float(elapsed_days) - float(future_step_days)
                    ) / 365.25
                    if "age" in future_row.index:
                        future_row["age"] = baseline_age + float(elapsed_days) / 365.25
                for col in config.x_cols:
                    for target_col in [col, f"{col}_prev", f"{col}_norm", f"{col}_prev_norm"]:
                        if target_col in future_row.index:
                            future_row[target_col] = np.nan
                future_rows.append(future_row)

        future_idx_start = next_future_row_idx - future_rollout_steps if future_rollout_steps > 0 else next_future_row_idx
        by_patient[pid] = {
            "row_idxs": (
                np.asarray([*row_idxs, *range(future_idx_start, next_future_row_idx)], dtype=int)
                if future_rollout_steps > 0
                else row_idxs
            ),
            "generated_norm": np.stack(patient_generated, axis=0),
            "prev_norm": np.stack(patient_prev, axis=0),
            "t_days": np.asarray(patient_t_days, dtype=np.float32),
            "t_since_baseline": np.asarray(patient_t_since_baseline, dtype=np.float32),
            "n_substeps": np.asarray(patient_n_substeps, dtype=np.int32),
            "substep_days": patient_substep_days,
            "condition_t_days": np.asarray(patient_condition_t_days, dtype=np.float32),
            "initial_state_norm": initial_state_norm,
        }

    if future_rows:
        future_df = pd.DataFrame(future_rows)
        df_eval = pd.concat([df_eval, future_df], ignore_index=True, sort=False)

    df_eval["rollout_n_substeps"] = df_eval["_row_idx"].map(n_substeps_by_row).astype("Int64")
    df_eval["rollout_uses_auxiliary"] = df_eval["rollout_n_substeps"].fillna(1).astype(int) > 1
    df_eval["rollout_substep_days"] = df_eval["_row_idx"].map(
        lambda idx: "|".join(f"{v:.6g}" for v in substep_days_by_row.get(int(idx), []))
    )
    df_eval["rollout_nominal_step_days"] = float(nominal_step_days)
    df_eval["rollout_condition_t_days"] = df_eval["_row_idx"].map(condition_t_days_by_row)
    df_eval["rollout_conditioning_mode"] = rollout_conditioning_mode
    df_eval["rollout_projects_diagnosis_feedback"] = bool(config.project_diagnosis_feedback)

    all_generated_norm = np.full(
        (len(df_eval), int(n_samples), config.n_dim_x),
        np.nan,
        dtype=np.float32,
    )
    all_prev_norm = np.full_like(all_generated_norm, np.nan)
    for idx, arr in generated_norm_by_row.items():
        all_generated_norm[int(idx)] = arr
        all_prev_norm[int(idx)] = prev_norm_by_row[int(idx)]
    generated_mask = generated_mask_from_expected_rows(
        all_generated_norm, generated_norm_by_row
    )
    return {
        "df_eval": df_eval,
        "patient_ids": selected_patient_ids,
        "by_patient": by_patient,
        "all_generated_norm": all_generated_norm,
        "all_prev_norm": all_prev_norm,
        "generated_mask": generated_mask,
        "n_samples": int(n_samples),
        "split_long_gaps": bool(split_long_gaps),
        "nominal_step_days": float(nominal_step_days),
        "rollout_conditioning_mode": rollout_conditioning_mode,
        "future_rollout_steps": int(future_rollout_steps),
        "future_step_days": float(future_step_days),
        "n_rollout_substeps": int(sum(n_substeps_by_row.values())),
        "n_auxiliary_steps": int(sum(max(v - 1, 0) for v in n_substeps_by_row.values())),
        "n_future_rows": int(len(future_rows)),
        "apoe_override": apoe_override,
    }


def save_forecast_split(
    output_dir: str | Path,
    split_data,
    rollout_result: dict,
    rollout_data,
    config: ADNIConfig | None = None,
) -> None:
    """Save a sparse-event forecast without inventing unobserved ground truth."""

    config = config or ADNIConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    generated_norm = rollout_result["all_generated_norm"]
    prev_norm = rollout_result["all_prev_norm"]
    mask = rollout_result["generated_mask"]
    n_rows = int(generated_norm.shape[0])
    n_observed_rows = int(rollout_data.truth_norm.shape[0])
    observed_gt_norm = rollout_data.truth_norm.detach().cpu().numpy().astype(np.float32)
    observed_gt_true = np.asarray(rollout_data.truth_true, dtype=np.float32)
    baseline_norm = rollout_data.y_context[:, : config.n_dim_x].detach().cpu().numpy().astype(np.float32)
    gt_norm = np.full((n_rows, config.n_dim_x), np.nan, dtype=np.float32)
    gt_true = np.full((n_rows, config.n_dim_x), np.nan, dtype=np.float32)
    actual_prev_norm = np.full((n_rows, config.n_dim_x), np.nan, dtype=np.float32)
    actual_prev_true = np.full((n_rows, config.n_dim_x), np.nan, dtype=np.float32)
    gt_norm[:n_observed_rows] = observed_gt_norm
    gt_true[:n_observed_rows] = observed_gt_true
    # Only the baseline is a complete observed previous state in sparse rollout
    # data.  Later generated states must not be mislabeled as ground truth.
    metadata_observed = rollout_data.processed_df.reset_index(drop=True)
    first_event = metadata_observed.groupby("patient_id").cumcount().eq(0).to_numpy()
    actual_prev_norm[np.flatnonzero(first_event)] = baseline_norm[first_event]
    exact_baseline_true = metadata_observed[
        [f"{feat}_prev" for feat in config.x_cols]
    ].to_numpy(np.float32)
    actual_prev_true[np.flatnonzero(first_event)] = exact_baseline_true[first_event]

    observed_feature_mask = np.zeros((n_rows, config.n_dim_x), dtype=bool)
    observed_feature_mask[:n_observed_rows] = rollout_data.observed_feature_mask

    rollout_mode = validate_rollout_conditioning_mode(
        rollout_result.get("rollout_conditioning_mode", config.rollout_conditioning_mode)
    )
    if rollout_mode == "baseline":
        actual_prev_norm = prev_norm[:, 0, :].astype(np.float32)
        metadata_all = rollout_result.get("df_eval", metadata_observed).reset_index(drop=True)
        baseline_by_patient = {
            patient_id: exact_baseline_true[row_idx]
            for row_idx, patient_id in enumerate(metadata_observed["patient_id"])
            if first_event[row_idx]
        }
        for row_idx, patient_id in enumerate(metadata_all["patient_id"]):
            if patient_id in baseline_by_patient:
                actual_prev_true[row_idx] = baseline_by_patient[patient_id]

    generated_true = unnormalize_x_array(generated_norm, config.x_cols, split_data.norm_stats)
    prev_true = unnormalize_x_array(prev_norm, config.x_cols, split_data.norm_stats)
    generated_evaluation_norm = normalize_raw_x_array_for_evaluation(
        generated_true, config.x_cols, split_data.norm_stats
    )
    prev_evaluation_norm = normalize_raw_x_array_for_evaluation(
        prev_true, config.x_cols, split_data.norm_stats
    )
    gt_evaluation_norm = normalize_raw_x_array_for_evaluation(
        gt_true, config.x_cols, split_data.norm_stats
    )
    actual_prev_evaluation_norm = normalize_raw_x_array_for_evaluation(
        actual_prev_true, config.x_cols, split_data.norm_stats
    )

    np.save(output_dir / "samples_norm.npy", generated_norm)
    np.save(output_dir / "samples_true.npy", generated_true)
    np.save(output_dir / "samples_evaluation_norm.npy", generated_evaluation_norm)
    np.save(output_dir / "prev_samples_norm.npy", prev_norm)
    np.save(output_dir / "prev_samples_true.npy", prev_true)
    np.save(output_dir / "prev_samples_evaluation_norm.npy", prev_evaluation_norm)
    np.save(output_dir / "truth_norm.npy", gt_norm)
    np.save(output_dir / "truth_true.npy", gt_true)
    np.save(output_dir / "truth_evaluation_norm.npy", gt_evaluation_norm)
    np.save(output_dir / "prev_truth_norm.npy", actual_prev_norm)
    np.save(output_dir / "prev_truth_true.npy", actual_prev_true)
    np.save(output_dir / "prev_truth_evaluation_norm.npy", actual_prev_evaluation_norm)
    np.save(output_dir / "delta_samples_true.npy", generated_true - prev_true)
    np.save(output_dir / "delta_truth_true.npy", gt_true - actual_prev_true)
    np.save(output_dir / "generated_mask.npy", mask)
    np.save(output_dir / "observed_feature_mask.npy", observed_feature_mask)

    split_data.train_processed_df.to_csv(output_dir / "train_processed.csv", index=False)
    split_data.validation_processed_df.to_csv(
        output_dir / "validation_aligned_processed.csv", index=False
    )
    rollout_data.processed_df.to_csv(output_dir / "rollout_events_processed.csv", index=False)
    metadata_df = rollout_result.get("df_eval", rollout_data.processed_df)
    metadata_df.to_csv(output_dir / "metadata.csv", index=False)
    with open(output_dir / "norm_stats.json", "w", encoding="utf-8") as handle:
        json.dump(split_data.norm_stats, handle, indent=2)


save_forecast_fold = save_forecast_split
