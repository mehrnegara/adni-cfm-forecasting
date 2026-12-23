"""Plot ADNI per-patient disease-progression rollouts from saved model samples."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

try:
    from .config import ADNIConfig, DIAGNOSIS_COL, default_comparison_root, discover_project_root
    from .diagnosis import (
        DIAGNOSIS_CLASS_LABELS,
        DIAGNOSIS_PROB_COLS,
        bin_diagnosis_values,
        diagnosis_probabilities_from_samples,
    )
except ImportError:  # pragma: no cover - direct script usage
    from config import ADNIConfig, DIAGNOSIS_COL, default_comparison_root, discover_project_root
    from diagnosis import (
        DIAGNOSIS_CLASS_LABELS,
        DIAGNOSIS_PROB_COLS,
        bin_diagnosis_values,
        diagnosis_probabilities_from_samples,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", default=None)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--models", nargs="+", default=["flow_matching_delta"])
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--patient-ids", nargs="+", default=None)
    parser.add_argument("--max-patients", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--x-axis",
        choices=["compact", "days"],
        default="compact",
        help=(
            "compact uses equally spaced visit positions with day labels; "
            "days uses the actual elapsed-day scale."
        ),
    )
    parser.add_argument("--hide-y-axis-labels", action="store_true")
    parser.add_argument("--scatter-alpha", type=float, default=0.30)
    parser.add_argument("--n-scatter-max", type=int, default=100)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument(
        "--diagnosis-only",
        action="store_true",
        help="Render only the compact diagnosis heatmap for each patient.",
    )
    parser.add_argument(
        "--diagnosis-pdf",
        default=None,
        help="Optional path for a multi-page PDF containing all diagnosis panels.",
    )
    parser.add_argument(
        "--skip-diagnosis-pngs",
        action="store_true",
        help="Write diagnosis panels only to --diagnosis-pdf, without per-patient PNG copies.",
    )
    return parser.parse_args(argv)


MODEL_DISPLAY_NAMES = {
    "flow_matching_delta": "Flow matching",
    "flow_matching_delta_w16_d3": "Flow matching (16x3)",
    "flow_matching_delta_w64_d3": "Flow matching",
    "flow_matching_delta_w128_d3": "Flow matching (128x3)",
    "flow_matching_delta_w128_d3_7p5k": "Flow matching (128x3, 7.5k)",
    "linear_mixed_effects": "Linear mixed-effects mean",
    "deterministic_mlp": "Deterministic MLP",
    "deterministic_mlp_w16_d3": "Deterministic MLP (16x3)",
    "deterministic_mlp_w64_d3": "Deterministic MLP (64x3)",
    "deterministic_mlp_w128_d3": "Deterministic MLP (128x3)",
    "hetero_mlp": "Gaussian MLP",
    "hetero_mlp_w16_d3": "Gaussian MLP (16x3)",
    "hetero_mlp_w64_d3": "Gaussian MLP (64x3)",
    "hetero_mlp_w128_d3": "Gaussian MLP (128x3)",
}

MODEL_COLORS = {
    "flow_matching_delta": "#0072B2",
    "flow_matching_delta_w16_d3": "#0072B2",
    "flow_matching_delta_w64_d3": "#56B4E9",
    "flow_matching_delta_w128_d3": "#CC79A7",
    "flow_matching_delta_w128_d3_7p5k": "#8C564B",
    "linear_mixed_effects": "#6C757D",
    "deterministic_mlp": "#E69F00",
    "deterministic_mlp_w16_d3": "#E69F00",
    "deterministic_mlp_w64_d3": "#E69F00",
    "deterministic_mlp_w128_d3": "#E69F00",
    "hetero_mlp": "#009E73",
    "hetero_mlp_w16_d3": "#009E73",
    "hetero_mlp_w64_d3": "#009E73",
    "hetero_mlp_w128_d3": "#009E73",
}

GROUND_TRUTH_COLOR = "#222222"

# Display labels for the three diagnosis classes; saved outputs keep the
# labels in ``diagnosis.DIAGNOSIS_CLASS_LABELS``.
PLOT_DIAGNOSIS_CLASS_LABELS = ["CU", "MCI", "AD dementia"]

FEATURE_DISPLAY_NAMES = {
    "bilateral_hippocampal_volume": "Bilateral hippocampal volume",
    "bilateral_lateral_ventricle_volume": "Bilateral lateral ventricle volume",
    "hippocampal_volume_left": "Left hippocampal volume",
    "hippocampal_volume_right": "Right hippocampal volume",
    "left_lateral_ventricle": "Left lateral ventricle",
    "right_lateral_ventricle": "Right lateral ventricle",
    "weighted_cortical_thickness": "Weighted cortical thickness",
    "mmse": "MMSE",
    "adas13": "ADAS13",
    "cdr_sb": "CDR-SB",
}


def safe_name(value) -> str:
    return str(value).replace("/", "_").replace(" ", "_")


def display_model_name(model_name: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_name, str(model_name).replace("_", " ").title())


def model_color(model_name: str, fallback_index: int) -> str:
    fallback_colors = [
        "#0072B2",
        "#D55E00",
        "#009E73",
        "#CC79A7",
        "#56B4E9",
        "#6C757D",
        "#E69F00",
    ]
    return MODEL_COLORS.get(model_name, fallback_colors[fallback_index % len(fallback_colors)])


def model_probability_cmap(model_name: str, fallback_index: int) -> LinearSegmentedColormap:
    color = model_color(model_name, fallback_index)
    cmap = LinearSegmentedColormap.from_list(
        f"{safe_name(model_name)}_probability",
        ["#ffffff", color],
    )
    cmap.set_bad("#f5f5f5")
    return cmap


def feature_axis_label(feature_name: str) -> str:
    return FEATURE_DISPLAY_NAMES.get(feature_name, feature_name)


def load_payload(model_name: str, exp_dir: Path, config: ADNIConfig, split_name: str) -> dict:
    split_dir = exp_dir / model_name / split_name
    if not split_dir.exists():
        raise FileNotFoundError(f"Missing {split_name} forecast directory: {split_dir}")
    samples_true = np.load(split_dir / "samples_true.npy").astype(np.float32)
    truth_true = np.load(split_dir / "truth_true.npy").astype(np.float32)
    prev_truth_true = np.load(split_dir / "prev_truth_true.npy").astype(np.float32)
    mask = np.load(split_dir / "generated_mask.npy").astype(bool)
    metadata = pd.read_csv(split_dir / "metadata.csv").reset_index(drop=True)
    feature_names = list(config.x_cols)
    norm_stats_path = split_dir / "norm_stats.json"
    if norm_stats_path.exists():
        import json

        with open(norm_stats_path, "r", encoding="utf-8") as handle:
            feature_names = list(json.load(handle).get("x_feature_order", feature_names))
    return {
        "model_name": model_name,
        "samples_true": samples_true,
        "truth_true": truth_true,
        "prev_truth_true": prev_truth_true,
        "mask": mask,
        "metadata": metadata,
        "feature_names": feature_names,
    }


def patient_time_values(pat: pd.DataFrame) -> np.ndarray:
    if "t_since_baseline" in pat.columns and pd.to_numeric(pat["t_since_baseline"], errors="coerce").notna().all():
        return pd.to_numeric(pat["t_since_baseline"], errors="coerce").to_numpy(dtype=float)
    return np.cumsum(pd.to_numeric(pat["t_days"], errors="coerce").to_numpy(dtype=float))


def violin_width(time_values: np.ndarray) -> float:
    if len(time_values) > 1:
        gaps = np.diff(np.sort(np.unique(time_values.astype(float))))
        positive_gaps = gaps[gaps > 0]
        min_gap = float(positive_gaps.min()) if len(positive_gaps) else max(float(np.nanmax(time_values)), 1.0)
        total_span = max(float(np.nanmax(time_values) - np.nanmin(time_values)), 1.0)
        return max(min(min_gap * 0.35, total_span * 0.12), 20.0)
    return 40.0


def readable_time_ticks(time_values: np.ndarray, max_ticks: int = 8) -> np.ndarray:
    values = np.asarray(time_values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.asarray([0.0], dtype=float)
    values = np.unique(np.sort(values))
    span = max(float(values[-1] - values[0]), 1.0)
    min_gap = max(30.0, span * 0.035)

    selected = [float(values[0])]
    for value in values[1:]:
        value = float(value)
        if value - selected[-1] >= min_gap:
            selected.append(value)

    last_value = float(values[-1])
    if not np.isclose(selected[-1], last_value):
        if last_value - selected[-1] < min_gap and len(selected) > 1:
            selected[-1] = last_value
        else:
            selected.append(last_value)

    if len(selected) > max_ticks:
        keep = np.unique(np.round(np.linspace(0, len(selected) - 1, max_ticks)).astype(int))
        selected = [selected[i] for i in keep]
    return np.asarray(selected, dtype=float)


def build_plot_x_axis(all_t: np.ndarray, mode: str, include_baseline: bool = True) -> dict:
    all_t = np.asarray(all_t, dtype=float)
    all_t = all_t[np.isfinite(all_t)]
    if len(all_t) == 0:
        all_t = np.asarray([0.0], dtype=float)

    rounded_t = np.unique(np.round(all_t, decimals=6))
    if mode == "compact":
        start = 1 if include_baseline else 0
        time_to_x = {float(t): float(i + start) for i, t in enumerate(rounded_t)}
        x_ticks = np.asarray(
            [0.0, *[time_to_x[float(t)] for t in rounded_t]]
            if include_baseline
            else [time_to_x[float(t)] for t in rounded_t],
            dtype=float,
        )
        x_tick_labels = [
            *(["0 d"] if include_baseline else []),
            *[f"{int(round(t))} d" for t in rounded_t],
        ]
        x_lims = [-0.55, float(len(rounded_t) - 1 + start) + 0.55]
        return {
            "mode": mode,
            "time_to_x": time_to_x,
            "x_ticks": x_ticks,
            "x_tick_labels": x_tick_labels,
            "x_lims": x_lims,
            "violin_width": 0.62,
            "x_label": "Visit time after baseline",
        }

    baseline_times = [0.0] if include_baseline else []
    x_ticks = np.unique(np.round(np.asarray([*baseline_times, *rounded_t], dtype=float), decimals=6))
    vw = violin_width(rounded_t)
    x_span = max(float(np.nanmax(x_ticks) - np.nanmin(x_ticks)), 1.0)
    x_pad = max(x_span * 0.06, vw * 0.80, 20.0)
    x_lims = [float(np.nanmin(x_ticks) - x_pad), float(np.nanmax(x_ticks) + x_pad)]
    return {
        "mode": mode,
        "time_to_x": None,
        "x_ticks": x_ticks,
        "x_tick_labels": [f"{int(round(t))} d" for t in x_ticks],
        "x_lims": x_lims,
        "violin_width": vw,
        "x_label": "Days after baseline",
    }


def x_positions_for_times(t_vals: np.ndarray, x_axis: dict) -> np.ndarray:
    t_vals = np.asarray(t_vals, dtype=float)
    if x_axis["mode"] == "compact":
        time_to_x = x_axis["time_to_x"]
        known_times = np.asarray(list(time_to_x), dtype=float)
        positions = []
        for t_val in t_vals:
            if np.isclose(float(t_val), 0.0):
                positions.append(0.0)
            else:
                key = float(np.round(t_val, decimals=6))
                if key not in time_to_x:
                    if len(known_times) == 0:
                        raise KeyError(key)
                    nearest_idx = int(np.argmin(np.abs(known_times - key)))
                    nearest_key = float(known_times[nearest_idx])
                    if not np.isclose(nearest_key, key, rtol=1e-6, atol=1e-3):
                        raise KeyError(key)
                    key = nearest_key
                positions.append(time_to_x[key])
        return np.asarray(positions, dtype=float)
    return t_vals


def patient_metadata_title(pat: pd.DataFrame) -> str:
    first = pat.iloc[0]
    baseline_age = float(first["age_prev"]) if "age_prev" in pat.columns and pd.notna(first["age_prev"]) else np.nan
    baseline_apoe4 = float(first["apoe4"]) if "apoe4" in pat.columns and pd.notna(first["apoe4"]) else np.nan
    baseline_sex_val = float(first["sex_label"]) if "sex_label" in pat.columns and pd.notna(first["sex_label"]) else np.nan
    baseline_sex = "Female" if np.isfinite(baseline_sex_val) and baseline_sex_val >= 0.5 else (
        "Male" if np.isfinite(baseline_sex_val) else "Unknown"
    )
    if "education_years_prev" in pat.columns and pd.notna(first["education_years_prev"]):
        baseline_education = float(first["education_years_prev"])
    elif "education_years" in pat.columns and pd.notna(first["education_years"]):
        baseline_education = float(first["education_years"])
    else:
        baseline_education = np.nan

    parts = [
        f"Age0={baseline_age:.1f}" if np.isfinite(baseline_age) else f"Age0={baseline_age}",
        f"APOE4={baseline_apoe4:.0f}" if np.isfinite(baseline_apoe4) else f"APOE4={baseline_apoe4}",
        f"Sex={baseline_sex}",
        f"Education={baseline_education:.0f}y" if np.isfinite(baseline_education) else f"Education={baseline_education}",
    ]
    return ", ".join(parts)


def finite_distribution(values: np.ndarray) -> np.ndarray | None:
    values = np.asarray(values, dtype=np.float32)
    values = values[np.isfinite(values)]
    return values if len(values) else None


def patient_series_for_payload(
    pid,
    payload: dict,
    config: ADNIConfig,
) -> dict | None:
    feature_names = payload["feature_names"]
    metadata = payload["metadata"].assign(_row_idx=np.arange(len(payload["metadata"])))
    pat_all = metadata[metadata["patient_id"].astype(str).eq(str(pid))].copy()
    if pat_all.empty:
        return None

    sort_cols = [c for c in ["t_since_baseline", "t_datetime", "_row_idx"] if c in pat_all.columns]
    pat_all = pat_all.sort_values(sort_cols)
    row_idxs_all = pat_all["_row_idx"].to_numpy(dtype=int)
    row_idxs = row_idxs_all[payload["mask"][row_idxs_all]]
    if len(row_idxs) == 0:
        return None

    pat = pat_all[pat_all["_row_idx"].isin(row_idxs)].copy()
    t_vals = patient_time_values(pat)
    if len(t_vals) != len(row_idxs):
        raise ValueError(f"Patient {pid}: metadata time rows do not match generated rows.")

    features = {}
    for feat_idx, feature_name in enumerate(feature_names):
        if feature_name == DIAGNOSIS_COL:
            continue
        dists = []
        feature_t_vals = []
        gt_followup = []
        for local_idx, row_idx in enumerate(row_idxs):
            dist = finite_distribution(payload["samples_true"][int(row_idx), :, feat_idx])
            if dist is None:
                continue
            dists.append(dist)
            feature_t_vals.append(float(t_vals[local_idx]))
            gt_followup.append(float(payload["truth_true"][int(row_idx), feat_idx]))
        if not dists:
            continue
        features[feature_name] = {
            "dists": dists,
            "t_vals": np.asarray(feature_t_vals, dtype=np.float32),
            "gt_followup": np.asarray(gt_followup, dtype=np.float32),
            "baseline_gt": float(payload["prev_truth_true"][int(row_idxs[0]), feat_idx]),
            "pred_mean": np.asarray([np.mean(values) for values in dists], dtype=np.float32),
            "axis_label": feature_axis_label(feature_name),
        }

    diagnosis = None
    if DIAGNOSIS_COL in feature_names:
        diag_idx = feature_names.index(DIAGNOSIS_COL)
        probs = diagnosis_probabilities_from_samples(payload["samples_true"][row_idxs, :, diag_idx])
        baseline_diag = float(payload["prev_truth_true"][int(row_idxs[0]), diag_idx])
        gt_diag_values = np.concatenate([[baseline_diag], payload["truth_true"][row_idxs, diag_idx]])
        diagnosis = {
            "t_vals": np.asarray(t_vals, dtype=np.float32),
            "probs": probs,
            "gt_times": np.concatenate([[0.0], t_vals]).astype(np.float32),
            "gt_classes": bin_diagnosis_values(gt_diag_values),
        }

    if not features and diagnosis is None:
        return None

    return {
        "model_name": payload["model_name"],
        "pat_all": pat_all,
        "pat": pat,
        "row_idxs": row_idxs,
        "t_vals": np.asarray(t_vals, dtype=np.float32),
        "features": features,
        "diagnosis": diagnosis,
        "condition_title": patient_metadata_title(pat),
    }


def ground_truth_series_from_model_series(
    series_list: list[dict],
    feature_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    baseline_values = [
        float(series["features"][feature_name]["baseline_gt"])
        for series in series_list
        if feature_name in series["features"]
        and np.isfinite(series["features"][feature_name]["baseline_gt"])
    ]
    gt_by_time: dict[float, float] = {}
    if baseline_values:
        baseline_gt = baseline_values[0]
        if not np.allclose(baseline_values, baseline_gt, rtol=1e-4, atol=1e-4):
            print(
                f"Warning: baseline ground truth for {feature_name} differs across models; "
                "using first value."
            )
        gt_by_time[0.0] = float(baseline_gt)

    for series in series_list:
        if feature_name not in series["features"]:
            continue
        feature = series["features"][feature_name]
        for t_val, gt_val in zip(feature["t_vals"], feature["gt_followup"]):
            if not np.isfinite(gt_val):
                continue
            key = float(np.round(t_val, decimals=6))
            value = float(gt_val)
            if key in gt_by_time and not np.isclose(gt_by_time[key], value, rtol=1e-4, atol=1e-4):
                print(
                    f"Warning: ground truth for {feature_name} at day {key:g} "
                    "differs across models; using first value."
                )
                continue
            gt_by_time[key] = value

    if not gt_by_time:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    times = np.asarray(sorted(gt_by_time), dtype=float)
    values = np.asarray([gt_by_time[float(t)] for t in times], dtype=float)
    return times, values


def diagnosis_ground_truth_from_series(series_list: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    gt_by_time: dict[float, int] = {}
    for series in series_list:
        diagnosis = series.get("diagnosis")
        if diagnosis is None:
            continue
        for t_val, class_id in zip(diagnosis["gt_times"], diagnosis["gt_classes"]):
            class_id = int(class_id)
            if class_id < 0:
                continue
            key = float(np.round(t_val, decimals=6))
            if key in gt_by_time and gt_by_time[key] != class_id:
                print(
                    f"Warning: diagnosis ground truth at day {key:g} differs across models; "
                    "using first value."
                )
                continue
            gt_by_time[key] = class_id
    if not gt_by_time:
        return np.asarray([], dtype=float), np.asarray([], dtype=int)
    times = np.asarray(sorted(gt_by_time), dtype=float)
    classes = np.asarray([gt_by_time[float(t)] for t in times], dtype=int)
    return times, classes


def plot_combined_patient(
    *,
    pid,
    series_list: list[dict],
    config: ADNIConfig,
    output_dir: Path,
    rng: np.random.Generator,
    n_scatter_max: int,
    scatter_alpha: float,
    dpi: int,
    x_axis_mode: str,
    hide_y_axis_labels: bool = False,
) -> Path:
    if len(series_list) == 0:
        raise ValueError("series_list is empty")

    all_t = np.unique(np.round(np.concatenate([series["t_vals"] for series in series_list]), decimals=6))
    x_axis = build_plot_x_axis(all_t, x_axis_mode)
    vw = float(x_axis["violin_width"])
    n_models = len(series_list)
    if n_models == 1:
        offsets = np.asarray([0.0], dtype=float)
    else:
        offset_step = vw * (0.30 if x_axis["mode"] == "compact" else 0.22)
        offsets = (np.arange(n_models, dtype=float) - (n_models - 1) / 2.0) * offset_step
    raw_model_vw = vw * (0.34 if n_models <= 2 else 0.26)
    model_vw = raw_model_vw if x_axis["mode"] == "compact" else max(raw_model_vw, 8.0)
    box_w = model_vw * 0.35

    common_feature_names = []
    for feature_name in config.x_cols:
        if feature_name == DIAGNOSIS_COL:
            continue
        if all(feature_name in series["features"] for series in series_list):
            common_feature_names.append(feature_name)
    if not common_feature_names:
        raise ValueError("no common plottable continuous features across models")

    model_colors = {
        series["model_name"]: model_color(series["model_name"], i)
        for i, series in enumerate(series_list)
    }

    n_features = len(common_feature_names)
    n_cols = min(3, n_features)
    n_rows = int(np.ceil(n_features / n_cols))
    fig_w = max(4.75 * n_cols, 10.5)
    fig_h = 3.35 * n_rows + 2.0
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
    axes_flat = axes.ravel()
    fig.subplots_adjust(
        left=0.06 if hide_y_axis_labels else 0.075,
        right=0.985,
        bottom=0.13,
        top=0.90,
        hspace=0.46,
        wspace=0.18 if hide_y_axis_labels else 0.24,
    )

    legend_elements = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color=GROUND_TRUTH_COLOR,
            markersize=7,
            linewidth=1.2,
            label="Ground truth",
        )
    ]
    for series in series_list:
        model_name = series["model_name"]
        display_name = display_model_name(model_name)
        color = model_colors[model_name]
        legend_elements.append(
            mpatches.Patch(facecolor=color, alpha=0.32, label=f"{display_name} samples")
        )
        legend_elements.append(
            plt.Line2D(
                [0],
                [0],
                marker="x",
                color=color,
                markersize=8,
                linewidth=0,
                markeredgewidth=1.9,
                label=f"{display_name} mean",
            )
        )

    for feature_i, feature_name in enumerate(common_feature_names):
        ax = axes_flat[feature_i]
        for t_pos in x_positions_for_times(np.asarray([0.0, *all_t], dtype=float), x_axis):
            ax.axvline(t_pos, color="0.82", linewidth=0.9, linestyle="--", zorder=0)

        for model_i, series in enumerate(series_list):
            model_name = series["model_name"]
            color = model_colors[model_name]
            feature = series["features"][feature_name]
            positions = x_positions_for_times(feature["t_vals"], x_axis) + offsets[model_i]

            vp = ax.violinplot(
                feature["dists"],
                positions=positions,
                widths=model_vw,
                showmeans=False,
                showmedians=False,
                showextrema=False,
            )
            for body in vp["bodies"]:
                body.set_facecolor(color)
                body.set_edgecolor("none")
                body.set_alpha(0.28)

            ax.boxplot(
                feature["dists"],
                positions=positions,
                widths=box_w,
                patch_artist=True,
                showfliers=False,
                boxprops=dict(facecolor="white", edgecolor=color, linewidth=1.0),
                medianprops=dict(color=color, linewidth=1.8),
                whiskerprops=dict(color=color, linewidth=0.9, linestyle="--"),
                capprops=dict(color=color, linewidth=0.9),
            )

            for t_pos, values in zip(positions, feature["dists"]):
                n_show = min(int(n_scatter_max), len(values))
                if n_show <= 0:
                    continue
                pick = rng.choice(len(values), n_show, replace=False)
                jitter = rng.uniform(-model_vw * 0.12, model_vw * 0.12, size=n_show)
                ax.scatter(
                    t_pos + jitter,
                    np.asarray(values)[pick],
                    color=color,
                    alpha=float(scatter_alpha),
                    s=7,
                    zorder=2,
                    linewidths=0,
                )

            ax.plot(
                positions,
                feature["pred_mean"],
                color=color,
                alpha=0.70,
                linewidth=1.1,
                linestyle=":",
                zorder=7,
            )
            ax.scatter(
                positions,
                feature["pred_mean"],
                color=color,
                s=58,
                marker="x",
                linewidths=1.8,
                zorder=8,
            )

        gt_t, gt_vals = ground_truth_series_from_model_series(series_list, feature_name)
        if len(gt_t) > 0:
            gt_x = x_positions_for_times(gt_t, x_axis)
            ax.plot(
                gt_x,
                gt_vals,
                color=GROUND_TRUTH_COLOR,
                alpha=0.75,
                linewidth=1.2,
                zorder=9,
            )
            ax.scatter(
                gt_x,
                gt_vals,
                color=GROUND_TRUTH_COLOR,
                s=54,
                marker="o",
                zorder=10,
            )

        axis_label = feature_axis_label(feature_name)
        ax.set_title(axis_label, fontsize=10)
        ax.set_xlabel(x_axis["x_label"])
        ax.set_ylabel("" if hide_y_axis_labels else axis_label)
        ax.set_xlim(x_axis["x_lims"])
        ax.set_xticks(x_axis["x_ticks"])
        ax.set_xticklabels(x_axis["x_tick_labels"], rotation=30, ha="right")
        ax.grid(alpha=0.30)

    for ax in axes_flat[n_features:]:
        ax.set_visible(False)

    model_label = " vs ".join([display_model_name(series["model_name"]) for series in series_list])
    fig.suptitle(
        f"Patient {pid} | {model_label} disease progression\n{series_list[0]['condition_title']}",
        y=0.985,
        fontsize=10.5,
    )
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=min(len(legend_elements), 5),
        fontsize=8,
        framealpha=0.90,
        bbox_to_anchor=(0.5, 0.02),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fig_path = output_dir / f"patient_{safe_name(pid)}_model_comparison_all_features.png"
    fig.savefig(fig_path, dpi=int(dpi), bbox_inches="tight")
    plt.close(fig)
    return fig_path


def plot_combined_diagnosis(
    *,
    pid,
    series_list: list[dict],
    output_dir: Path,
    dpi: int,
    x_axis_mode: str,
    pdf_pages: PdfPages | None = None,
    save_png: bool = True,
) -> Path | None:
    diagnosis_series = [series for series in series_list if series.get("diagnosis") is not None]
    if len(diagnosis_series) == 0:
        return None

    followup_times = np.unique(
        np.round(
            np.concatenate([series["diagnosis"]["t_vals"] for series in diagnosis_series]),
            decimals=6,
        )
    )
    heat_times = np.asarray([0.0, *followup_times], dtype=float)
    n_classes = len(DIAGNOSIS_CLASS_LABELS)
    n_models = len(diagnosis_series)
    # Compact enough for small figures while keeping visit and class labels legible.
    fig_w = max(4.8, min(7.0, 3.5 + 0.34 * len(heat_times)))
    fig_h = 1.22 * n_models + 0.95
    fig, axes = plt.subplots(
        n_models,
        1,
        figsize=(fig_w, fig_h),
        squeeze=False,
        sharex=True,
    )
    axes_flat = axes.ravel()

    time_to_col = {float(np.round(t, decimals=6)): i for i, t in enumerate(heat_times)}
    gt_t, gt_classes = diagnosis_ground_truth_from_series(diagnosis_series)
    gt_cols = []
    gt_valid_classes = []
    for t_val, class_id in zip(gt_t, gt_classes):
        key = float(np.round(t_val, decimals=6))
        if key not in time_to_col:
            nearest_idx = int(np.argmin(np.abs(heat_times - key)))
            if not np.isclose(float(heat_times[nearest_idx]), key, rtol=1e-6, atol=1e-3):
                continue
            key = float(np.round(heat_times[nearest_idx], decimals=6))
        gt_cols.append(time_to_col[key])
        gt_valid_classes.append(int(class_id))
    gt_cols = np.asarray(gt_cols, dtype=float)
    gt_valid_classes = np.asarray(gt_valid_classes, dtype=float)

    for model_i, (ax, series) in enumerate(zip(axes_flat, diagnosis_series)):
        model_name = series["model_name"]
        display_name = display_model_name(model_name)
        diagnosis = series["diagnosis"]
        probs = np.asarray(diagnosis["probs"], dtype=np.float32)
        heatmap = np.full((n_classes, len(heat_times)), np.nan, dtype=np.float32)
        for row_idx, t_val in enumerate(diagnosis["t_vals"]):
            key = float(np.round(t_val, decimals=6))
            if key not in time_to_col:
                nearest_idx = int(np.argmin(np.abs(heat_times - key)))
                if not np.isclose(float(heat_times[nearest_idx]), key, rtol=1e-6, atol=1e-3):
                    continue
                key = float(np.round(heat_times[nearest_idx], decimals=6))
            heatmap[:, time_to_col[key]] = probs[row_idx]

        masked_heatmap = np.ma.masked_invalid(heatmap)
        im = ax.imshow(
            masked_heatmap,
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
        )

        for gt_col, gt_class in zip(gt_cols, gt_valid_classes):
            rect = mpatches.Rectangle(
                (float(gt_col) - 0.5, float(gt_class) - 0.5),
                1.0,
                1.0,
                fill=False,
                edgecolor=GROUND_TRUTH_COLOR,
                linewidth=1.4,
                zorder=9,
            )
            ax.add_patch(rect)

        ax.set_title(display_name, fontsize=8.5, pad=2.0)
        ax.set_ylim(-0.5, n_classes - 0.5)
        ax.set_yticks(np.arange(n_classes))
        ax.set_yticklabels(PLOT_DIAGNOSIS_CLASS_LABELS, fontsize=7)
        ax.set_xticks(np.arange(len(heat_times)))
        ax.set_xticklabels(
            [f"{int(round(v))} d" for v in heat_times],
            rotation=30,
            ha="right",
            fontsize=6.5,
        )
        ax.tick_params(axis="both", length=2, width=0.6, pad=1.5)
        ax.grid(False)

    axes_flat[-1].set_xlabel("Days after baseline", fontsize=7.5, labelpad=1.5)
    fig.suptitle(
        f"Patient {pid}",
        y=0.985,
        fontsize=9.5,
    )
    cbar = fig.colorbar(im, ax=axes_flat.tolist(), fraction=0.024, pad=0.018)
    cbar.set_label("Probability", fontsize=7)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.ax.tick_params(labelsize=6.5, length=2, width=0.6)
    fig.subplots_adjust(
        left=0.09,
        right=0.89,
        bottom=0.19 if n_models == 1 else 0.14,
        top=0.87,
        hspace=0.42,
    )
    if len(heat_times) == 1:
        for ax in axes_flat:
            ax.set_xlim(-0.5, 0.5)
    else:
        for ax in axes_flat:
            ax.set_xlim(-0.5, len(heat_times) - 0.5)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig_path = output_dir / f"patient_{safe_name(pid)}_diagnosis_probability_heatmap_compact.png"
    if save_png:
        fig.savefig(fig_path, dpi=int(dpi), bbox_inches="tight")
    if pdf_pages is not None:
        pdf_pages.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    return fig_path if save_png else None


def main(argv=None):
    args = parse_args(argv)
    config = ADNIConfig()
    exp_dir = Path(args.exp_dir) if args.exp_dir else default_comparison_root(discover_project_root())
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else exp_dir / "patient_rollout_model_comparison_all_features"
    )
    payloads = [load_payload(model_name, exp_dir, config, args.split) for model_name in args.models]
    feature_orders = [payload["feature_names"] for payload in payloads]
    if any(features != feature_orders[0] for features in feature_orders[1:]):
        raise ValueError("All plotted models must use the same state-feature representation.")
    config.x_cols = list(feature_orders[0])
    metadata = payloads[0]["metadata"]
    if args.patient_ids:
        patient_ids = args.patient_ids
    else:
        patient_ids = metadata["patient_id"].drop_duplicates().astype(str).tolist()
        if args.max_patients is not None:
            patient_ids = patient_ids[: int(args.max_patients)]

    rng = np.random.default_rng(args.seed)
    rows = []
    n_requested_patients = len(patient_ids)
    pdf_pages = None
    if args.diagnosis_pdf:
        diagnosis_pdf_path = Path(args.diagnosis_pdf)
        diagnosis_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        pdf_pages = PdfPages(diagnosis_pdf_path)
    try:
        for patient_index, pid in enumerate(patient_ids, start=1):
            series_list = []
            for payload in payloads:
                series = patient_series_for_payload(pid, payload, config)
                if series is not None:
                    series_list.append(series)
            if not series_list:
                continue

            continuous_path = None
            if not args.diagnosis_only:
                continuous_path = plot_combined_patient(
                    pid=pid,
                    series_list=series_list,
                    config=config,
                    output_dir=output_dir,
                    rng=rng,
                    n_scatter_max=args.n_scatter_max,
                    scatter_alpha=args.scatter_alpha,
                    dpi=args.dpi,
                    x_axis_mode=args.x_axis,
                    hide_y_axis_labels=args.hide_y_axis_labels,
                )
            diagnosis_path = plot_combined_diagnosis(
                pid=pid,
                series_list=series_list,
                output_dir=output_dir,
                dpi=args.dpi,
                x_axis_mode=args.x_axis,
                pdf_pages=pdf_pages,
                save_png=not args.skip_diagnosis_pngs,
            )
            rows.append(
                {
                    "patient_id": pid,
                    "models": ",".join([series["model_name"] for series in series_list]),
                    "n_models": int(len(series_list)),
                    "n_generated_rows": int(max(len(series["row_idxs"]) for series in series_list)),
                    "continuous_plot_path": str(continuous_path) if continuous_path is not None else "",
                    "diagnosis_probability_plot_path": str(diagnosis_path) if diagnosis_path is not None else "",
                }
            )
            if patient_index % 10 == 0 or patient_index == n_requested_patients:
                print(
                    f"Rendered {patient_index}/{n_requested_patients} patients "
                    f"({len(rows)} complete plot sets).",
                    flush=True,
                )
    finally:
        if pdf_pages is not None:
            pdf_pages.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "patient_disease_progression_plot_index.csv", index=False)
    print(f"Saved {len(rows)} patient model-comparison plot set(s) to: {output_dir}")


if __name__ == "__main__":
    main()
