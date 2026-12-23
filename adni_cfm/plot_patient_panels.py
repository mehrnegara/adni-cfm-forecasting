"""Create compact patient panels combining continuous violins and diagnosis probabilities."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_rgb
import numpy as np
import pandas as pd
from PIL import Image

try:
    from .config import ADNIConfig, DIAGNOSIS_COL, default_comparison_root, discover_project_root
    from .diagnosis import DIAGNOSIS_CLASS_LABELS
    from .plot_patient_rollouts import (
        GROUND_TRUTH_COLOR,
        build_plot_x_axis,
        diagnosis_ground_truth_from_series,
        display_model_name,
        feature_axis_label,
        ground_truth_series_from_model_series,
        load_payload,
        model_color,
        patient_series_for_payload,
        safe_name,
        x_positions_for_times,
    )
except ImportError:  # pragma: no cover - direct script usage
    from config import ADNIConfig, DIAGNOSIS_COL, default_comparison_root, discover_project_root
    from diagnosis import DIAGNOSIS_CLASS_LABELS
    from plot_patient_rollouts import (
        GROUND_TRUTH_COLOR,
        build_plot_x_axis,
        diagnosis_ground_truth_from_series,
        display_model_name,
        feature_axis_label,
        ground_truth_series_from_model_series,
        load_payload,
        model_color,
        patient_series_for_payload,
        safe_name,
        x_positions_for_times,
    )


DEFAULT_MAIN_FEATURES = [
    "bilateral_hippocampal_volume",
    "mmse",
    "cdr_sb",
]

PANEL_FEATURE_LABELS = {
    "bilateral_hippocampal_volume": "Hippocampal volume",
    "bilateral_lateral_ventricle_volume": "Lateral ventricle volume",
    "weighted_cortical_thickness": "Cortical thickness",
    "mmse": "MMSE",
    "adas13": "ADAS13",
    "cdr_sb": "CDR-SB",
}

PANEL_MODEL_COLORS = {
    "linear_mixed_effects": "#6C757D",
    "deterministic_mlp": "#E69F00",
    "deterministic_mlp_w128_d3": "#E69F00",
    "hetero_mlp": "#004488",
    # High-contrast, color-blind-safe publication colors for the two
    # probabilistic models shown in the compact patient panels.
    "hetero_mlp_w64_d3": "#004488",
    "flow_matching_delta": "#E66101",
    "flow_matching_delta_w64_d3": "#E66101",
    "flow_matching_delta_w128_d3": "#E66101",
}

PANEL_MODEL_LABELS = {
    "linear_mixed_effects": "Linear mixed-effects",
    "deterministic_mlp": "Deterministic MLP",
    "deterministic_mlp_w128_d3": "Deterministic MLP",
    "hetero_mlp": "Gaussian MLP",
    "hetero_mlp_w64_d3": "Gaussian MLP",
    "flow_matching_delta_w64_d3": "Conditional flow matching",
    "flow_matching_delta_w128_d3": "Conditional flow matching",
}

PANEL_MODEL_SHORT_LABELS = {
    "linear_mixed_effects": "LME",
    "deterministic_mlp": "Det. MLP",
    "deterministic_mlp_w128_d3": "Det. MLP",
    "hetero_mlp": "Gaussian",
    "hetero_mlp_w64_d3": "Gaussian",
    "flow_matching_delta_w64_d3": "Flow",
    "flow_matching_delta_w128_d3": "Flow",
}

PANEL_DIAGNOSIS_LABELS = {
    "CN/NL": "CU",
    "Dementia/AD": "AD dementia",
}

# Optional fixed y-axis limits for individual panels, keyed by
# (patient_id, feature), e.g. {("<PTID>", "mmse"): (18.0, 31.0)}. Panels not
# listed here use Matplotlib's automatic limits.
PANEL_Y_LIMITS: dict[tuple[str, str], tuple[float, float]] = {}

DIAGNOSIS_MARKERS = ["o", "^", "s"]
DIAGNOSIS_LINESTYLES = ["-", "--", ":"]


class RasterPdfCollector:
    """Stream figure pages through compressed in-memory JPEGs into one PDF."""

    def __init__(self, path: Path, *, dpi: int = 150, quality: int = 78):
        self.path = Path(path)
        self.dpi = int(dpi)
        self.quality = int(quality)
        self._buffers: list[BytesIO] = []

    def savefig(self, fig, **_kwargs):
        buffer = BytesIO()
        fig.savefig(
            buffer,
            format="jpeg",
            dpi=self.dpi,
            bbox_inches="tight",
            facecolor="white",
            pil_kwargs={"quality": self.quality, "optimize": True},
        )
        buffer.seek(0)
        self._buffers.append(buffer)

    def close(self):
        if not self._buffers:
            return
        images = [Image.open(buffer) for buffer in self._buffers]
        try:
            images[0].save(
                self.path,
                format="PDF",
                save_all=True,
                append_images=images[1:],
                resolution=float(self.dpi),
            )
        finally:
            for image in images:
                image.close()
            for buffer in self._buffers:
                buffer.close()
            self._buffers.clear()


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    default_exp_dir = discover_project_root() / (
        "outputs/experiments"
    )
    parser.add_argument("--exp-dir", default=str(default_exp_dir))
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "hetero_mlp_w64_d3",
            "flow_matching_delta_w128_d3",
        ],
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--patient-ids", nargs="+", default=None)
    parser.add_argument("--max-patients", type=int, default=None)
    parser.add_argument("--main-features", nargs="+", default=DEFAULT_MAIN_FEATURES)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument(
        "--write-png",
        action="store_true",
        help="Also save a PNG beside each per-patient PDF.",
    )
    parser.add_argument(
        "--combined-pdf",
        default=None,
        help="Optional multi-page PDF; the three-feature and all-feature pages are saved consecutively per patient.",
    )
    parser.add_argument(
        "--combined-only",
        action="store_true",
        help="Do not duplicate the combined pages as per-patient PDF files.",
    )
    parser.add_argument(
        "--raster-combined-dpi",
        type=int,
        default=None,
        help="Rasterize combined-PDF pages at this DPI to reduce file size.",
    )
    parser.add_argument("--raster-jpeg-quality", type=int, default=78)
    parser.add_argument(
        "--all-features-only",
        action="store_true",
        help="Generate only the all-feature panel for each patient.",
    )
    return parser.parse_args(argv)


def panel_feature_label(feature_name: str) -> str:
    return PANEL_FEATURE_LABELS.get(feature_name, feature_axis_label(feature_name))


def panel_model_label(model_name: str) -> str:
    return PANEL_MODEL_LABELS.get(model_name, display_model_name(model_name))


def panel_model_short_label(model_name: str) -> str:
    return PANEL_MODEL_SHORT_LABELS.get(model_name, panel_model_label(model_name))


def sparse_visit_ticks(heat_times: np.ndarray, max_ticks: int = 8):
    n_visits = len(heat_times)
    if n_visits <= max_ticks:
        indices = np.arange(n_visits, dtype=int)
    else:
        indices = np.unique(np.round(np.linspace(0, n_visits - 1, max_ticks)).astype(int))
    return indices.astype(float), [f"{int(round(heat_times[idx]))} d" for idx in indices]


def common_continuous_features(series_list: list[dict], feature_order: list[str]) -> list[str]:
    return [
        feature_name
        for feature_name in feature_order
        if feature_name != DIAGNOSIS_COL
        and all(feature_name in series["features"] for series in series_list)
    ]


def compact_model_geometry(series_list: list[dict], x_axis: dict) -> tuple[np.ndarray, float, float]:
    n_models = len(series_list)
    violin_width = float(x_axis["violin_width"])
    if x_axis["mode"] == "days":
        visit_days = np.asarray(x_axis["x_ticks"], dtype=float)
        displayed_span = max(float(np.ptp(visit_days)), 1.0)
        # Scale body width and center spacing independently. The spacing is
        # deliberately wider than each violin so the two probabilistic models
        # remain visually distinct on the small fixed-size panels.
        model_width = max(violin_width * 0.24, displayed_span * 0.038)
        model_spacing = max(violin_width * 0.48, displayed_span * 0.055)
        if n_models == 1:
            offsets = np.asarray([0.0], dtype=float)
        else:
            offsets = (
                np.arange(n_models, dtype=float) - (n_models - 1) / 2.0
            ) * model_spacing
        return offsets, model_width, model_width * 0.32

    if n_models == 1:
        offsets = np.asarray([0.0], dtype=float)
    else:
        offsets = (
            np.arange(n_models, dtype=float) - (n_models - 1) / 2.0
        ) * violin_width * 0.50
    model_width = violin_width * (0.37 if n_models <= 2 else 0.25)
    return offsets, model_width, model_width * 0.32


def predictive_distributions_have_spread(distributions) -> bool:
    """Return whether at least one saved predictive distribution is nondegenerate."""
    for values in distributions:
        finite_values = np.asarray(values, dtype=float)
        finite_values = finite_values[np.isfinite(finite_values)]
        if len(finite_values) < 2:
            continue
        scale = max(1.0, float(np.max(np.abs(finite_values))))
        if float(np.ptp(finite_values)) > 1e-8 * scale:
            return True
    return False


def plot_continuous_axis(
    *,
    ax,
    feature_name: str,
    series_list: list[dict],
    x_axis: dict,
    offsets: np.ndarray,
    model_width: float,
    box_width: float,
    model_colors: dict[str, str],
    tick_positions: np.ndarray,
    tick_labels: list[str],
    show_x_labels: bool,
    suppress_overlapping_unobserved: bool = False,
    patient_id: str | None = None,
    show_ground_truth: bool = True,
):
    if x_axis["mode"] == "compact":
        all_t = np.asarray(list(x_axis["time_to_x"].keys()), dtype=float)
        visit_times = np.asarray([0.0, *all_t], dtype=float)
    else:
        visit_times = np.asarray(x_axis["x_ticks"], dtype=float)
    for x_pos in x_positions_for_times(visit_times, x_axis):
        ax.axvline(x_pos, color="0.88", linewidth=0.45, linestyle="--", zorder=0)

    overlapping_times: set[float] = set()
    if suppress_overlapping_unobserved and x_axis["mode"] == "days":
        feature_times = np.unique(
            np.round(
                np.concatenate(
                    [
                        np.asarray(series["features"][feature_name]["t_vals"], dtype=float)
                        for series in series_list
                        if feature_name in series["features"]
                    ]
                ),
                decimals=6,
            )
        )
        # Detect overlap from the actual probabilistic violin bodies. This
        # avoids suppressing visits merely because deterministic point markers
        # are offset from the visit center.
        spread_model_indices = [
            model_i
            for model_i, series in enumerate(series_list)
            if predictive_distributions_have_spread(
                series["features"][feature_name]["dists"]
            )
        ]
        if spread_model_indices:
            body_left = (
                min(float(offsets[i]) for i in spread_model_indices)
                - model_width / 2.0
            )
            body_right = (
                max(float(offsets[i]) for i in spread_model_indices)
                + model_width / 2.0
            )
            group_width = body_right - body_left
        else:
            group_width = 0.0
        for left_time, right_time in zip(feature_times[:-1], feature_times[1:]):
            if float(right_time - left_time) < group_width:
                overlapping_times.add(float(left_time))
                overlapping_times.add(float(right_time))

    for model_i, series in enumerate(series_list):
        feature = series["features"][feature_name]
        model_name = series["model_name"]
        color = model_colors[model_name]
        feature_times = np.asarray(feature["t_vals"], dtype=float)
        feature_dists = list(feature["dists"])
        draw_mask = np.ones(len(feature_times), dtype=bool)
        if overlapping_times:
            feature_gt = np.asarray(feature["gt_followup"], dtype=float)
            draw_mask = np.asarray(
                [
                    not (
                        float(np.round(time, decimals=6)) in overlapping_times
                        and not np.isfinite(gt_value)
                    )
                    for time, gt_value in zip(feature_times, feature_gt)
                ],
                dtype=bool,
            )
        feature_times = feature_times[draw_mask]
        feature_dists = [
            values for values, keep in zip(feature_dists, draw_mask) if keep
        ]
        if not feature_dists:
            continue

        positions = x_positions_for_times(feature_times, x_axis) + offsets[model_i]
        has_predictive_spread = predictive_distributions_have_spread(feature_dists)
        if has_predictive_spread:
            violins = ax.violinplot(
                feature_dists,
                positions=positions,
                widths=model_width,
                points=50,
                showmeans=False,
                showmedians=False,
                showextrema=False,
            )
            for body in violins["bodies"]:
                body.set_facecolor(color)
                body.set_edgecolor(color)
                body.set_linewidth(0.50)
                body.set_alpha(0.50)

            ax.boxplot(
                feature_dists,
                positions=positions,
                widths=box_width,
                patch_artist=True,
                showfliers=False,
                boxprops=dict(facecolor="white", edgecolor=color, linewidth=0.70),
                medianprops=dict(color=color, linewidth=1.00),
                whiskerprops=dict(color=color, linewidth=0.60),
                capprops=dict(color=color, linewidth=0.60),
            )

        # Mirror the current patient-rollout style without adding the dense
        # sample scatter that would obscure a compact panel.
        predictive_means = np.asarray(
            [np.mean(values) for values in feature_dists], dtype=float
        )
        ax.plot(
            positions,
            predictive_means,
            color=color,
            alpha=0.90,
            linewidth=0.80,
            linestyle=":",
            zorder=6,
        )
        ax.scatter(
            positions,
            predictive_means,
            color=color,
            s=12,
            marker="x",
            linewidths=0.90,
            zorder=7,
        )

    if show_ground_truth:
        gt_t, gt_values = ground_truth_series_from_model_series(series_list, feature_name)
        if len(gt_t):
            gt_x = x_positions_for_times(gt_t, x_axis)
            ax.plot(gt_x, gt_values, color=GROUND_TRUTH_COLOR, linewidth=0.95, zorder=8)
            ax.scatter(
                gt_x,
                gt_values,
                color=GROUND_TRUTH_COLOR,
                s=14,
                marker="o",
                linewidths=0,
                zorder=9,
            )

    ax.set_title(panel_feature_label(feature_name), fontsize=7.2, pad=2.0)
    ax.set_xlim(x_axis["x_lims"])
    y_limits = PANEL_Y_LIMITS.get((str(patient_id), feature_name))
    if y_limits is not None:
        ax.set_ylim(y_limits)
    ax.set_xticks(tick_positions)
    if show_x_labels:
        ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=5.4)
    else:
        ax.set_xticklabels([])
    ax.tick_params(axis="x", length=1.8, width=0.4, pad=1.0)
    ax.tick_params(axis="y", labelsize=5.6, length=1.8, width=0.45, pad=1.5)
    ax.grid(axis="y", color="0.88", linewidth=0.50)
    for spine in ax.spines.values():
        spine.set_linewidth(0.55)


def plot_diagnosis_probability_axis(
    *,
    ax,
    series_list: list[dict],
    x_axis: dict,
    tick_positions: np.ndarray,
    tick_labels: list[str],
    model_colors: dict[str, str],
    show_x_labels: bool,
    displayed_followup_times: np.ndarray | None = None,
    show_ground_truth: bool = True,
):
    gt_times, gt_classes = diagnosis_ground_truth_from_series(series_list)
    displayed_times = None
    if displayed_followup_times is not None:
        displayed_times = np.asarray(displayed_followup_times, dtype=float)
        displayed_times = displayed_times[np.isfinite(displayed_times)]

        def is_displayed(time: float) -> bool:
            return bool(
                np.any(
                    np.isclose(
                        displayed_times,
                        float(time),
                        rtol=1e-6,
                        atol=1e-3,
                    )
                )
            )

        gt_mask = np.asarray(
            [
                np.isclose(float(time), 0.0)
                or is_displayed(float(time))
                for time in gt_times
            ],
            dtype=bool,
        )
        gt_times = gt_times[gt_mask]
        gt_classes = gt_classes[gt_mask]

    n_models = len(series_list)
    n_classes = len(DIAGNOSIS_CLASS_LABELS)
    n_visits = len(x_axis["x_ticks"])
    probabilities = np.full((n_models * n_classes, n_visits), np.nan, dtype=np.float32)
    for model_i, series in enumerate(series_list):
        diagnosis = series["diagnosis"]
        diagnosis_times = np.asarray(diagnosis["t_vals"], dtype=float)
        diagnosis_probabilities = np.asarray(diagnosis["probs"], dtype=np.float32)
        if displayed_times is not None:
            display_mask = np.asarray(
                [is_displayed(float(time)) for time in diagnosis_times],
                dtype=bool,
            )
            diagnosis_times = diagnosis_times[display_mask]
            diagnosis_probabilities = diagnosis_probabilities[display_mask]
        columns = np.rint(x_positions_for_times(diagnosis_times, x_axis)).astype(int)
        probabilities[
            model_i * n_classes : (model_i + 1) * n_classes,
            columns,
        ] = diagnosis_probabilities.T

    heatmap_rgba = np.ones((*probabilities.shape, 4), dtype=np.float32)
    heatmap_rgba[..., :3] = np.asarray(to_rgb("#F0F0F0"), dtype=np.float32)
    for model_i, series in enumerate(series_list):
        base_color = np.asarray(
            to_rgb(model_colors[series["model_name"]]),
            dtype=np.float32,
        )
        row_slice = slice(model_i * n_classes, (model_i + 1) * n_classes)
        model_probabilities = probabilities[row_slice]
        valid = np.isfinite(model_probabilities)
        blended = 1.0 - model_probabilities[..., None] * (1.0 - base_color)
        heatmap_rgba[row_slice, :, :3][valid] = blended[valid]
    ax.imshow(
        heatmap_rgba,
        aspect="auto",
        origin="upper",
        interpolation="nearest",
    )

    tag_fontsize = max(2.5, min(5.2, 31.0 / max(n_visits, 1)))
    for row_idx in range(probabilities.shape[0]):
        for column_idx in range(probabilities.shape[1]):
            probability = float(probabilities[row_idx, column_idx])
            if not np.isfinite(probability):
                continue
            model_i = row_idx // n_classes
            base_color = np.asarray(
                to_rgb(model_colors[series_list[model_i]["model_name"]]),
                dtype=float,
            )
            cell_color = 1.0 - probability * (1.0 - base_color)
            luminance = float(np.dot(cell_color, [0.2126, 0.7152, 0.0722]))
            ax.text(
                column_idx,
                row_idx,
                f"{probability:.2f}",
                ha="center",
                va="center",
                fontsize=tag_fontsize,
                color="white" if luminance < 0.55 else "#202020",
                zorder=5,
            )

    if show_ground_truth and len(gt_times):
        gt_columns = np.rint(x_positions_for_times(gt_times, x_axis)).astype(int)
        for model_i in range(n_models):
            for column_idx, class_id in zip(gt_columns, gt_classes):
                if class_id < 0 or class_id >= n_classes:
                    continue
                row_idx = model_i * n_classes + int(class_id)
                ax.add_patch(
                    mpatches.Rectangle(
                        (column_idx - 0.5, row_idx - 0.5),
                        1.0,
                        1.0,
                        fill=False,
                        edgecolor="white",
                        linewidth=1.35,
                        zorder=7,
                    )
                )
                ax.add_patch(
                    mpatches.Rectangle(
                        (column_idx - 0.5, row_idx - 0.5),
                        1.0,
                        1.0,
                        fill=False,
                        edgecolor=GROUND_TRUTH_COLOR,
                        linewidth=0.55,
                        zorder=8,
                    )
                )

    for model_i, series in enumerate(series_list):
        group_center = 1.0 - (model_i + 0.5) / n_models
        ax.text(
            -0.22,
            group_center,
            panel_model_short_label(series["model_name"]),
            transform=ax.transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=4.5,
            fontweight="bold",
            color=model_colors[series["model_name"]],
        )

    class_labels = ["CU", "MCI", "AD"]
    ax.set_title("Diagnosis probabilities", fontsize=7.2, pad=2.0)
    ax.set_xlim(-0.5, n_visits - 0.5)
    ax.set_ylim(n_models * n_classes - 0.5, -0.5)
    ax.set_yticks(np.arange(n_models * n_classes))
    ax.set_yticklabels(class_labels * n_models, fontsize=4.6)
    ax.set_xticks(tick_positions)
    if show_x_labels:
        ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=5.4)
    else:
        ax.set_xticklabels([])
    ax.set_xticks(np.arange(-0.5, n_visits, 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, n_models * n_classes, 1.0), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.35)
    for divider_idx in range(1, n_models):
        ax.axhline(divider_idx * n_classes - 0.5, color="#202020", linewidth=0.7)
    ax.tick_params(axis="x", length=1.8, width=0.4, pad=1.0)
    ax.tick_params(axis="y", labelsize=5.6, length=1.8, width=0.45, pad=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_linewidth(0.55)


def plot_patient_panel(
    *,
    pid: str,
    series_list: list[dict],
    feature_names: list[str],
    output_path: Path | None,
    png_output_path: Path | None,
    dpi: int,
    combined_pdf: PdfPages | None = None,
):
    if not feature_names:
        raise ValueError(f"Patient {pid}: no continuous features available for plotting.")
    diagnosis_series = [series for series in series_list if series.get("diagnosis") is not None]
    if len(diagnosis_series) != len(series_list):
        raise ValueError(f"Patient {pid}: diagnosis predictions are missing for at least one model.")

    all_followup_times = np.unique(
        np.round(np.concatenate([series["t_vals"] for series in series_list]), decimals=6)
    )
    x_axis = build_plot_x_axis(all_followup_times, "compact")
    heat_times = np.asarray([0.0, *all_followup_times], dtype=float)
    tick_positions, tick_labels = sparse_visit_ticks(heat_times)
    offsets, model_width, box_width = compact_model_geometry(series_list, x_axis)
    model_colors = {
        series["model_name"]: PANEL_MODEL_COLORS.get(
            series["model_name"], model_color(series["model_name"], model_i)
        )
        for model_i, series in enumerate(series_list)
    }

    n_columns = 4
    panel_items = [*feature_names[:3], "__diagnosis__", *feature_names[3:]]
    n_rows = int(np.ceil(len(panel_items) / n_columns))
    # The one-row three-feature panel needs a dedicated legend band; otherwise a
    # four-model legend collides with the patient title at this narrow width.
    figure_height = 2.55 if n_rows == 1 else 1.62 * n_rows + 0.45

    with plt.rc_context(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    ):
        fig = plt.figure(figsize=(7.0, figure_height))
        grid = fig.add_gridspec(
            n_rows,
            n_columns,
            hspace=0.36,
            wspace=0.31,
        )

        for panel_idx, panel_item in enumerate(panel_items):
            row_idx, column_idx = divmod(panel_idx, n_columns)
            ax = fig.add_subplot(grid[row_idx, column_idx])
            show_x_labels = row_idx == n_rows - 1
            if panel_item == "__diagnosis__":
                plot_diagnosis_probability_axis(
                    ax=ax,
                    series_list=diagnosis_series,
                    x_axis=x_axis,
                    tick_positions=tick_positions,
                    tick_labels=tick_labels,
                    model_colors=model_colors,
                    show_x_labels=show_x_labels,
                )
            else:
                plot_continuous_axis(
                    ax=ax,
                    feature_name=panel_item,
                    series_list=series_list,
                    x_axis=x_axis,
                    offsets=offsets,
                    model_width=model_width,
                    box_width=box_width,
                    model_colors=model_colors,
                    tick_positions=tick_positions,
                    tick_labels=tick_labels,
                    show_x_labels=show_x_labels,
                )

        empty_axes = []
        for empty_idx in range(len(panel_items), n_rows * n_columns):
            row_idx, column_idx = divmod(empty_idx, n_columns)
            ax = fig.add_subplot(grid[row_idx, column_idx])
            ax.axis("off")
            empty_axes.append(ax)

        legend_handles = [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color=GROUND_TRUTH_COLOR,
                markerfacecolor=GROUND_TRUTH_COLOR,
                markersize=3.2,
                linewidth=0.7,
                label="Observed value",
            )
        ]
        legend_handles.extend(
            plt.Line2D(
                [0],
                [0],
                color=model_colors[series["model_name"]],
                linewidth=1.2,
                marker="x",
                markersize=3.5,
                linestyle=":",
                label=panel_model_label(series["model_name"]),
            )
            for series in series_list
        )
        legend_handles.append(
            mpatches.Patch(
                facecolor="none",
                edgecolor=GROUND_TRUTH_COLOR,
                linewidth=0.8,
                label="Observed diagnosis",
            )
        )
        if empty_axes:
            empty_axes[0].legend(
                handles=legend_handles,
                loc="center",
                ncol=2,
                fontsize=5.8,
                frameon=False,
                handlelength=1.5,
                columnspacing=0.9,
                labelspacing=0.7,
                title="Encoding",
                title_fontsize=6.3,
            )
            top = 0.93
        else:
            fig.legend(
                handles=legend_handles,
                loc="lower center",
                bbox_to_anchor=(0.54, 0.012),
                ncol=3,
                fontsize=5.1,
                frameon=False,
                handlelength=1.25,
                columnspacing=0.9,
            )
            top = 0.78
        first_diagnosis, last_diagnosis = diagnosis_summary(series_list)
        first_diagnosis = PANEL_DIAGNOSIS_LABELS.get(first_diagnosis, first_diagnosis)
        last_diagnosis = PANEL_DIAGNOSIS_LABELS.get(last_diagnosis, last_diagnosis)
        if first_diagnosis and last_diagnosis:
            progression_label = (
                f": Stable {first_diagnosis}"
                if first_diagnosis == last_diagnosis
                else f": {first_diagnosis} $\\rightarrow$ {last_diagnosis}"
            )
        else:
            progression_label = ""
        fig.suptitle(
            f"Patient {pid}{progression_label}",
            fontsize=8.0,
            x=0.075,
            y=0.982,
            ha="left",
        )
        fig.subplots_adjust(
            left=0.075,
            right=0.985,
            bottom=0.30 if n_rows == 1 else 0.10,
            top=top,
        )

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(
                output_path,
                dpi=int(dpi),
                bbox_inches="tight",
                metadata={"Title": f"Patient {pid} probabilistic disease trajectory"},
            )
        if png_output_path is not None:
            png_output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(png_output_path, dpi=int(dpi), bbox_inches="tight")
        if combined_pdf is not None:
            combined_pdf.savefig(fig, dpi=int(dpi), bbox_inches="tight")
        plt.close(fig)


def diagnosis_summary(series_list: list[dict]) -> tuple[str, str]:
    _, classes = diagnosis_ground_truth_from_series(series_list)
    valid = classes[(classes >= 0) & (classes < len(DIAGNOSIS_CLASS_LABELS))]
    if len(valid) == 0:
        return "", ""
    return DIAGNOSIS_CLASS_LABELS[int(valid[0])], DIAGNOSIS_CLASS_LABELS[int(valid[-1])]


def main(argv=None):
    args = parse_args(argv)
    config = ADNIConfig()
    exp_dir = Path(args.exp_dir) if args.exp_dir else default_comparison_root(discover_project_root())
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else exp_dir / "patient_panels"
    )
    main_dir = output_dir / "three_features"
    all_features_dir = output_dir / "all_features"

    payloads = [load_payload(model_name, exp_dir, config, args.split) for model_name in args.models]
    feature_orders = [payload["feature_names"] for payload in payloads]
    if any(feature_order != feature_orders[0] for feature_order in feature_orders[1:]):
        raise ValueError("All plotted models must use the same state-feature representation.")
    config.x_cols = list(feature_orders[0])

    metadata = payloads[0]["metadata"]
    patient_ids = (
        list(args.patient_ids)
        if args.patient_ids
        else metadata["patient_id"].drop_duplicates().astype(str).tolist()
    )
    if args.max_patients is not None:
        patient_ids = patient_ids[: int(args.max_patients)]

    missing_main_features = [
        feature_name for feature_name in args.main_features if feature_name not in config.x_cols
    ]
    if missing_main_features:
        raise ValueError(f"Requested panel features are unavailable: {missing_main_features}")

    output_dir.mkdir(parents=True, exist_ok=True)
    combined_pdf_path = Path(args.combined_pdf) if args.combined_pdf else None
    if args.combined_only and combined_pdf_path is None:
        raise ValueError("--combined-only requires --combined-pdf.")
    if combined_pdf_path is not None:
        combined_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    if combined_pdf_path is None:
        combined_pdf = None
    elif args.raster_combined_dpi is not None:
        combined_pdf = RasterPdfCollector(
            combined_pdf_path,
            dpi=args.raster_combined_dpi,
            quality=args.raster_jpeg_quality,
        )
    else:
        combined_pdf = PdfPages(combined_pdf_path)

    rows = []
    page_number = 0
    try:
        for patient_index, pid in enumerate(patient_ids, start=1):
            series_list = []
            for payload in payloads:
                series = patient_series_for_payload(pid, payload, config)
                if series is not None:
                    series_list.append(series)
            if len(series_list) != len(payloads):
                print(
                    f"Skipping patient {pid}: expected {len(payloads)} model series, found {len(series_list)}.",
                    flush=True,
                )
                continue

            all_feature_names = common_continuous_features(series_list, config.x_cols)
            main_features = [
                feature_name for feature_name in args.main_features if feature_name in all_feature_names
            ]
            if len(main_features) != len(args.main_features):
                print(f"Skipping patient {pid}: at least one requested feature is unavailable.", flush=True)
                continue

            main_path = None if (args.combined_only or args.all_features_only) else (
                main_dir / f"patient_{safe_name(pid)}_three_features.pdf"
            )
            main_png_path = None if main_path is None or not args.write_png else main_path.with_suffix(".png")
            all_features_path = None if args.combined_only else (
                all_features_dir / f"patient_{safe_name(pid)}_all_features.pdf"
            )
            all_features_png_path = (
                None
                if all_features_path is None or not args.write_png
                else all_features_path.with_suffix(".png")
            )
            main_page = ""
            if not args.all_features_only:
                main_page = page_number + 1 if combined_pdf is not None else ""
                plot_patient_panel(
                    pid=pid,
                    series_list=series_list,
                    feature_names=main_features,
                    output_path=main_path,
                    png_output_path=main_png_path,
                    dpi=args.dpi,
                    combined_pdf=combined_pdf,
                )
                if combined_pdf is not None:
                    page_number += 1
            all_features_page = page_number + 1 if combined_pdf is not None else ""
            plot_patient_panel(
                pid=pid,
                series_list=series_list,
                feature_names=all_feature_names,
                output_path=all_features_path,
                png_output_path=all_features_png_path,
                dpi=args.dpi,
                combined_pdf=combined_pdf,
            )
            if combined_pdf is not None:
                page_number += 1
            first_diagnosis, last_diagnosis = diagnosis_summary(series_list)
            first_diagnosis = PANEL_DIAGNOSIS_LABELS.get(first_diagnosis, first_diagnosis)
            last_diagnosis = PANEL_DIAGNOSIS_LABELS.get(last_diagnosis, last_diagnosis)
            rows.append(
                {
                    "patient_id": pid,
                    "n_followup_events": int(max(len(series["row_idxs"]) for series in series_list)),
                    "first_observed_diagnosis": first_diagnosis,
                    "last_observed_diagnosis": last_diagnosis,
                    "diagnosis_changed": bool(
                        first_diagnosis and last_diagnosis and first_diagnosis != last_diagnosis
                    ),
                    "combined_pdf": str(combined_pdf_path.resolve()) if combined_pdf_path else "",
                    "three_feature_page": main_page,
                    "all_feature_page": all_features_page,
                    "three_feature_figure": str(main_path.resolve()) if main_path else "",
                    "all_feature_figure": str(all_features_path.resolve()) if all_features_path else "",
                    "three_feature_png": str(main_png_path.resolve()) if main_png_path else "",
                    "all_feature_png": str(all_features_png_path.resolve()) if all_features_png_path else "",
                }
            )
            if patient_index % 10 == 0 or patient_index == len(patient_ids):
                print(
                    f"Rendered {patient_index}/{len(patient_ids)} patients ({len(rows)} complete sets).",
                    flush=True,
                )
    finally:
        if combined_pdf is not None:
            combined_pdf.close()

    index_path = output_dir / "patient_panel_index.csv"
    pd.DataFrame(rows).to_csv(index_path, index=False)
    print(f"Saved {len(rows)} paired patient figure sets to: {output_dir}")


if __name__ == "__main__":
    main()
