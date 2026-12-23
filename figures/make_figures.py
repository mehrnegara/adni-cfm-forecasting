"""Generate result figures from the frozen held-out test results.

This script reads only saved CSV summaries. It never retrains a model, selects
a checkpoint, or recomputes test predictions. Every figure is written as both
a vector PDF and a 600-dpi PNG under ``<exp-dir>/figures`` by default.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

try:
    import scienceplots  # noqa: F401 - registers the ``science`` Matplotlib style
except ImportError as exc:  # pragma: no cover - environment-specific dependency
    raise ImportError(
        "SciencePlots is required for these figures. Install the "
        "repository requirements: pip install -r requirements.txt"
    ) from exc


MODEL_ORDER = (
    "linear_mixed_effects",
    "deterministic_mlp",
    "hetero_mlp_w64_d3",
    "flow_matching_delta_w128_d3",
)
PROBABILISTIC_MODEL_ORDER = ("hetero_mlp_w64_d3", "flow_matching_delta_w128_d3")
DIAGNOSIS_MODEL_ORDER = (*MODEL_ORDER, "diagnosis_persistence")
MODEL_LABELS = {
    "linear_mixed_effects": "Linear mixed-effects",
    "deterministic_mlp": "Deterministic MLP",
    "hetero_mlp_w64_d3": "Gaussian MLP",
    "flow_matching_delta_w128_d3": "Conditional flow matching",
    "diagnosis_persistence": "Diagnosis persistence",
}
MODEL_STYLES = {
    "linear_mixed_effects": dict(color="#0072B2", marker="o", linestyle="--"),
    "deterministic_mlp": dict(color="#E69F00", marker="s", linestyle="-."),
    "hetero_mlp_w64_d3": dict(color="#009E73", marker="^", linestyle=":"),
    "flow_matching_delta_w128_d3": dict(color="#CC3311", marker="D", linestyle="-"),
    "diagnosis_persistence": dict(color="#666666", marker="x", linestyle="--"),
}
HORIZONS = ("1", "2", "3", "4+")
FEATURE_ORDER = (
    "bilateral_hippocampal_volume",
    "bilateral_lateral_ventricle_volume",
    "weighted_cortical_thickness",
    "mmse",
    "adas13",
    "cdr_sb",
)
FEATURE_LABELS = {
    "bilateral_hippocampal_volume": "Hippocampal\nvol.",
    "bilateral_lateral_ventricle_volume": "Ventricular\nvol.",
    "weighted_cortical_thickness": "Cortical\nthickness",
    "mmse": "MMSE",
    "adas13": "ADAS13",
    "cdr_sb": "CDR-SB",
}
DIRECTIONS = ("stable", "progression", "regression")
DIRECTION_LABELS = ("Stable", "Progression", "Regression")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    exp_dir = root / (
        "outputs/experiments"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-dir", type=Path, default=exp_dir)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = args.exp_dir / "figures"
    return args


def configure_style() -> None:
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            # NeurIPS uses a Times-family text font. SciencePlots otherwise
            # defaults to Computer Modern, so explicitly use the system Times
            # font and matching STIX mathematics in its supported no-LaTeX mode.
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman No9 L", "serif"],
            "text.usetex": False,
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.0,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.top": False,
            "ytick.right": False,
            "xtick.minor.top": False,
            "ytick.minor.right": False,
            "axes.linewidth": 0.8,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.8,
            "lines.markersize": 4.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def require_columns(frame: pd.DataFrame, columns: set[str], source: Path) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def require_models(frame: pd.DataFrame, models: tuple[str, ...], source: Path) -> None:
    available = set(frame["model"].astype(str))
    missing = [model for model in models if model not in available]
    if missing:
        raise ValueError(f"{source} is missing expected models: {missing}")


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / f"{stem}.pdf", output_dir / f"{stem}.png"]
    fig.savefig(outputs[0], bbox_inches="tight")
    fig.savefig(outputs[1], dpi=600, bbox_inches="tight")
    plt.close(fig)
    return outputs


def save_fixed_canvas_figure(
    fig: plt.Figure,
    output_dir: Path,
    stem: str,
) -> list[Path]:
    """Save a panel without tight cropping so independently exported axes align."""

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / f"{stem}.pdf", output_dir / f"{stem}.png"]
    fixed_bbox = fig.bbox_inches
    fig.savefig(outputs[0], bbox_inches=fixed_bbox, pad_inches=0)
    fig.savefig(outputs[1], dpi=600, bbox_inches=fixed_bbox, pad_inches=0)
    plt.close(fig)
    return outputs


def save_horizon_legend(
    models: tuple[str, ...],
    output_dir: Path,
    stem: str,
    *,
    figsize: tuple[float, float],
    ncol: int,
    fontsize: float,
) -> list[Path]:
    handles = [
        Line2D(
            [0],
            [0],
            linewidth=1.4,
            markersize=3.8,
            label=MODEL_LABELS[model],
            **MODEL_STYLES[model],
        )
        for model in models
    ]
    fig = plt.figure(figsize=figsize)
    legend = fig.legend(
        handles=handles,
        labels=[MODEL_LABELS[model] for model in models],
        loc="center",
        ncol=ncol,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
        fontsize=fontsize,
        columnspacing=1.0,
        handlelength=2.2,
        handletextpad=0.5,
    )
    legend.get_frame().set_linewidth(0)
    return save_fixed_canvas_figure(fig, output_dir, stem)


def rollout_csv(exp_dir: Path, filename: str) -> Path:
    """Return the first saved copy of a rollout summary."""

    candidates = (
        exp_dir / "rollout_horizon_test_frozen_primary_models" / filename,
        exp_dir / "rollout_horizon_test_selected_models" / filename,
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No saved copy of {filename}. Expected one of: "
        + ", ".join(str(path) for path in candidates)
    )


def ordered_subset(
    frame: pd.DataFrame,
    model: str,
    source: Path,
) -> pd.DataFrame:
    subset = frame.loc[frame["model"].eq(model)].copy()
    if subset["horizon"].duplicated().any():
        raise ValueError(f"{source} has duplicate horizon rows for {model}")
    subset["horizon"] = subset["horizon"].astype(str)
    subset = subset.set_index("horizon").reindex(HORIZONS)
    if subset.index[subset["model"].isna()].tolist():
        missing = subset.index[subset["model"].isna()].tolist()
        raise ValueError(f"{source} is missing horizons {missing} for {model}")
    return subset


def plot_horizon_metric(
    ax: plt.Axes,
    frame: pd.DataFrame,
    source: Path,
    models: tuple[str, ...],
    metric: str,
    ylabel: str,
    title: str,
    line_width: float = 1.8,
    marker_size: float = 4.5,
    band_alpha: float = 0.12,
) -> None:
    x = np.arange(len(HORIZONS))
    for model in models:
        subset = ordered_subset(frame, model, source)
        y = subset[metric].to_numpy(dtype=float)
        if np.isnan(y).all():
            continue
        low = subset[f"{metric}_ci_low"].to_numpy(dtype=float)
        high = subset[f"{metric}_ci_high"].to_numpy(dtype=float)
        style = MODEL_STYLES[model]
        ax.plot(
            x,
            y,
            label=MODEL_LABELS[model],
            linewidth=line_width,
            markersize=marker_size,
            **style,
        )
        valid = np.isfinite(low) & np.isfinite(high)
        if valid.any():
            ax.fill_between(
                x[valid],
                low[valid],
                high[valid],
                color=style["color"],
                alpha=band_alpha,
                linewidth=0,
            )
    ax.set_xticks(x, HORIZONS)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="semibold")
    ax.grid(axis="y")


def save_horizon_panel(
    frame: pd.DataFrame,
    source: Path,
    models: tuple[str, ...],
    metric: str,
    ylabel: str,
    title: str,
    output_dir: Path,
    stem: str,
    *,
    figsize: tuple[float, float],
    margins: tuple[float, float, float, float],
    font_size: float,
    line_width: float,
    marker_size: float,
    reference_y: float | None = None,
    ylim: tuple[float, float] | None = None,
) -> list[Path]:
    fig, ax = plt.subplots(figsize=figsize)
    plot_horizon_metric(
        ax,
        frame,
        source,
        models,
        metric,
        ylabel,
        title,
        line_width=line_width,
        marker_size=marker_size,
        band_alpha=0.18,
    )
    if reference_y is not None:
        ax.axhline(
            reference_y,
            color="#333333",
            linestyle="--",
            linewidth=0.8,
            zorder=0,
        )
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Horizon $k$", fontsize=font_size)
    ax.set_ylabel(ylabel, fontsize=font_size)
    ax.set_title(
        title,
        fontsize=font_size + 0.4,
        pad=3,
        loc="left",
        fontweight="semibold",
    )
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=font_size - 0.4,
        width=0.7,
        length=3.0,
    )
    ax.tick_params(axis="both", which="minor", width=0.55, length=1.8)
    left, right, bottom, top = margins
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    return save_fixed_canvas_figure(fig, output_dir, stem)


def rollout_horizon_panel_figures(exp_dir: Path, output_dir: Path) -> list[Path]:
    """Export aligned panels for the main and supplementary horizon figures."""

    continuous_source = rollout_csv(exp_dir, "rollout_horizon_continuous_test.csv")
    continuous = pd.read_csv(continuous_source, dtype={"horizon": str})
    continuous_metrics = (
        "macro_patient_normalized_mae",
        "macro_patient_normalized_crps",
        "macro_patient_coverage_90",
        "macro_patient_normalized_width_90",
    )
    require_columns(
        continuous,
        {"model", "horizon"}
        | {
            item
            for metric in continuous_metrics
            for item in (metric, f"{metric}_ci_low", f"{metric}_ci_high")
        },
        continuous_source,
    )
    require_models(continuous, MODEL_ORDER, continuous_source)

    diagnosis_source = rollout_csv(exp_dir, "rollout_horizon_diagnosis_test.csv")
    diagnosis = pd.read_csv(diagnosis_source, dtype={"horizon": str})
    diagnosis_metrics = ("nrps", "nll")
    require_columns(
        diagnosis,
        {"model", "horizon"}
        | {
            item
            for metric in diagnosis_metrics
            for item in (metric, f"{metric}_ci_low", f"{metric}_ci_high")
        },
        diagnosis_source,
    )
    require_models(diagnosis, DIAGNOSIS_MODEL_ORDER, diagnosis_source)

    panel_dir = output_dir / "horizon_panels"
    outputs: list[Path] = []
    compact = {
        "figsize": (1.84, 2.10),
        "margins": (0.29, 0.97, 0.25, 0.82),
        "font_size": 7.0,
        "line_width": 1.25,
        "marker_size": 3.4,
    }
    main_specs = (
        (
            continuous,
            continuous_source,
            MODEL_ORDER,
            "macro_patient_normalized_mae",
            "Patient-macro nMAE",
            "(a) Continuous nMAE",
            "continuous_nmae",
        ),
        (
            continuous,
            continuous_source,
            MODEL_ORDER,
            "macro_patient_normalized_crps",
            "Patient-macro nCRPS",
            "(b) Continuous nCRPS",
            "continuous_ncrps",
        ),
        (
            diagnosis,
            diagnosis_source,
            MODEL_ORDER,
            "nrps",
            "Patient-macro nRPS",
            "(c) Diagnosis nRPS",
            "diagnosis_nrps",
        ),
        (
            diagnosis,
            diagnosis_source,
            PROBABILISTIC_MODEL_ORDER,
            "nll",
            "Patient-macro NLL",
            "(d) Diagnosis NLL",
            "diagnosis_nll",
        ),
    )
    for frame, source, models, metric, ylabel, title, stem in main_specs:
        outputs.extend(
            save_horizon_panel(
                frame,
                source,
                models,
                metric,
                ylabel,
                title,
                panel_dir,
                stem,
                **compact,
            )
        )

    supplementary = {
        "figsize": (3.62, 2.30),
        "margins": (0.18, 0.98, 0.23, 0.82),
        "font_size": 8.2,
        "line_width": 1.6,
        "marker_size": 4.2,
    }
    outputs.extend(
        save_horizon_panel(
            continuous,
            continuous_source,
            PROBABILISTIC_MODEL_ORDER,
            "macro_patient_coverage_90",
            "Coverage",
            "(a) 90% coverage",
            panel_dir,
            "continuous_coverage90",
            reference_y=0.90,
            ylim=(0.74, 1.0),
            **supplementary,
        )
    )
    outputs.extend(
        save_horizon_panel(
            continuous,
            continuous_source,
            PROBABILISTIC_MODEL_ORDER,
            "macro_patient_normalized_width_90",
            "Normalized width",
            "(b) 90% interval width",
            panel_dir,
            "continuous_width90",
            **supplementary,
        )
    )
    outputs.extend(
        save_horizon_legend(
            MODEL_ORDER,
            panel_dir,
            "shared_model_legend",
            figsize=(7.35, 0.32),
            ncol=4,
            fontsize=6.8,
        )
    )
    outputs.extend(
        save_horizon_legend(
            PROBABILISTIC_MODEL_ORDER,
            panel_dir,
            "shared_probabilistic_legend",
            figsize=(3.62, 0.32),
            ncol=2,
            fontsize=8.0,
        )
    )
    return outputs


def continuous_rollout_figure(exp_dir: Path, output_dir: Path) -> list[Path]:
    source = rollout_csv(exp_dir, "rollout_horizon_continuous_test.csv")
    frame = pd.read_csv(source, dtype={"horizon": str})
    metrics = (
        "macro_patient_normalized_mae",
        "macro_patient_normalized_crps",
        "macro_patient_coverage_90",
        "macro_patient_normalized_width_90",
    )
    require_columns(
        frame,
        {"model", "horizon"}
        | {item for metric in metrics for item in (metric, f"{metric}_ci_low", f"{metric}_ci_high")},
        source,
    )
    require_models(frame, MODEL_ORDER, source)

    fig, axes = plt.subplots(1, 4, figsize=(7.35, 2.15))
    compact_style = dict(line_width=1.25, marker_size=3.4, band_alpha=0.18)
    plot_horizon_metric(
        axes[0], frame, source, MODEL_ORDER,
        "macro_patient_normalized_mae", "Patient-macro nMAE", "(a) nMAE",
        **compact_style,
    )
    plot_horizon_metric(
        axes[1], frame, source, MODEL_ORDER,
        "macro_patient_normalized_crps", "Patient-macro nCRPS", "(b) nCRPS",
        **compact_style,
    )
    plot_horizon_metric(
        axes[2], frame, source, PROBABILISTIC_MODEL_ORDER,
        "macro_patient_coverage_90", "Coverage", "(c) 90% coverage",
        **compact_style,
    )
    plot_horizon_metric(
        axes[3], frame, source, PROBABILISTIC_MODEL_ORDER,
        "macro_patient_normalized_width_90", "Normalized width", "(d) 90% width",
        **compact_style,
    )
    axes[2].axhline(0.90, color="#333333", linestyle="--", linewidth=0.8, zorder=0)
    # Keep the nominal line prominent while retaining every estimate and CI
    # from the currently selected test models.
    axes[2].set_ylim(0.74, 1.0)
    compact_titles = ("(a) nMAE", "(b) nCRPS", "(c) 90% coverage", "(d) 90% width")
    for ax, title in zip(axes, compact_titles):
        ax.set_xlabel("Horizon $k$", fontsize=7.0)
        ax.set_ylabel(ax.get_ylabel(), fontsize=7.0)
        ax.set_title(title, fontsize=7.4, pad=3, loc="left", fontweight="semibold")
        ax.tick_params(axis="both", which="major", labelsize=6.6, width=0.7, length=3.0)
        ax.tick_params(axis="both", which="minor", width=0.55, length=1.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=6.8,
        columnspacing=1.0,
        handlelength=2.2,
        handletextpad=0.5,
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.subplots_adjust(left=0.07, right=0.998, bottom=0.24, top=0.73, wspace=0.48)
    return save_figure(fig, output_dir, "continuous_rollout_horizon")


def feature_figure(exp_dir: Path, output_dir: Path) -> list[Path]:
    source = exp_dir / "main_model_test_patient_macro_normalized_feature_metrics.csv"
    frame = pd.read_csv(source)
    require_columns(
        frame,
        {
            "model", "feature", "patient_mean_normalized_mae",
            "patient_mean_normalized_crps",
        },
        source,
    )
    require_models(frame, MODEL_ORDER, source)
    expected = set(FEATURE_ORDER)
    for model in MODEL_ORDER:
        actual = set(frame.loc[frame["model"].eq(model), "feature"])
        if actual != expected:
            raise ValueError(
                f"{source} has unexpected features for {model}; "
                f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
            )

    fig, axes = plt.subplots(1, 2, figsize=(7.35, 3.15), sharey=True)
    y = np.arange(len(FEATURE_ORDER))
    height = 0.19
    specs = (
        ("patient_mean_normalized_mae", "Patient-macro nMAE", "(a) Point error"),
        ("patient_mean_normalized_crps", "Patient-macro nCRPS", "(b) Distributional error"),
    )
    for ax, (metric, ylabel, title) in zip(axes, specs):
        for model_idx, model in enumerate(MODEL_ORDER):
            subset = frame.loc[frame["model"].eq(model)].set_index("feature").reindex(FEATURE_ORDER)
            if subset[metric].isna().any():
                raise ValueError(f"{source} contains missing {metric} values for {model}")
            offset = (model_idx - (len(MODEL_ORDER) - 1) / 2) * height
            ax.barh(
                y + offset,
                subset[metric].to_numpy(float),
                height=height,
                color=MODEL_STYLES[model]["color"],
                edgecolor="white",
                linewidth=0.35,
                label=MODEL_LABELS[model],
            )
        ax.set_xlabel(ylabel)
        ax.set_title(title, loc="left", fontweight="semibold")
        ax.set_yticks(y, [FEATURE_LABELS[feature].replace("\n", " ") for feature in FEATURE_ORDER])
        ax.grid(axis="x")
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(left=0.18, right=0.995, bottom=0.15, top=0.78, wspace=0.22)
    return save_figure(fig, output_dir, "continuous_feature_metrics")


def diagnosis_probabilistic_figure(exp_dir: Path, output_dir: Path) -> list[Path]:
    source = rollout_csv(exp_dir, "rollout_horizon_diagnosis_test.csv")
    frame = pd.read_csv(source, dtype={"horizon": str})
    metrics = ("nrps", "nll")
    require_columns(
        frame,
        {"model", "horizon"}
        | {item for metric in metrics for item in (metric, f"{metric}_ci_low", f"{metric}_ci_high")},
        source,
    )
    require_models(frame, DIAGNOSIS_MODEL_ORDER, source)

    fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.75))
    specs = (
        ("nrps", "Patient-macro nRPS", "(a) Normalized RPS", DIAGNOSIS_MODEL_ORDER),
        (
            "nll",
            "Patient-macro NLL",
            "(b) Negative log-likelihood",
            PROBABILISTIC_MODEL_ORDER,
        ),
    )
    for ax, (metric, ylabel, title, models) in zip(axes, specs):
        plot_horizon_metric(ax, frame, source, models, metric, ylabel, title)
        ax.set_xlabel("Rollout-event horizon $k$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.035))
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.20, top=0.70, wspace=0.44)
    return save_figure(fig, output_dir, "diagnosis_probabilistic_horizon")


def diagnosis_classification_figure(exp_dir: Path, output_dir: Path) -> list[Path]:
    source = rollout_csv(exp_dir, "rollout_horizon_diagnosis_test.csv")
    frame = pd.read_csv(source, dtype={"horizon": str})
    metrics = ("accuracy", "stable_accuracy", "progressor_accuracy", "progression_recall")
    require_columns(
        frame,
        {"model", "horizon"}
        | {item for metric in metrics for item in (metric, f"{metric}_ci_low", f"{metric}_ci_high")},
        source,
    )
    require_models(frame, DIAGNOSIS_MODEL_ORDER, source)

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.75), sharex=True)
    specs = (
        ("accuracy", "Patient-macro accuracy", "(a) Overall accuracy"),
        ("stable_accuracy", "Patient-macro accuracy", "(b) Stable-case accuracy"),
        ("progressor_accuracy", "Patient-macro accuracy", "(c) Progressor exact-class accuracy"),
        ("progression_recall", "Patient-macro recall", "(d) Progression recall"),
    )
    for panel_idx, (ax, (metric, ylabel, title)) in enumerate(zip(axes.ravel(), specs)):
        plot_horizon_metric(ax, frame, source, DIAGNOSIS_MODEL_ORDER, metric, ylabel, title)
        ax.set_ylim(-0.03, 1.03)
        if panel_idx >= 2:
            ax.set_xlabel("Rollout-event horizon $k$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.015))
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.11, top=0.82, hspace=0.48, wspace=0.30)
    return save_figure(fig, output_dir, "diagnosis_classification_horizon")


def diagnosis_direction_confusion_figure(exp_dir: Path, output_dir: Path) -> list[Path]:
    source = rollout_csv(exp_dir, "rollout_horizon_diagnosis_direction_confusion_test.csv")
    frame = pd.read_csv(source, dtype={"horizon": str})
    require_columns(
        frame,
        {
            "model", "horizon", "actual_direction", "predicted_direction",
            "patient_weighted_fraction",
        },
        source,
    )
    require_models(frame, DIAGNOSIS_MODEL_ORDER, source)

    fig, axes = plt.subplots(2, 3, figsize=(7.1, 5.0))
    image = None
    title_labels = {
        "linear_mixed_effects": "Linear mixed-effects",
        "deterministic_mlp": "Deterministic MLP",
        "hetero_mlp_w64_d3": "Gaussian MLP",
        "flow_matching_delta_w128_d3": "Conditional flow matching",
        "diagnosis_persistence": "Diagnosis persistence",
    }
    for panel_idx, (ax, model) in enumerate(zip(axes.ravel(), DIAGNOSIS_MODEL_ORDER)):
        subset = frame.loc[frame["model"].eq(model) & frame["horizon"].eq("4+")]
        matrix = (
            subset.pivot(
                index="actual_direction",
                columns="predicted_direction",
                values="patient_weighted_fraction",
            )
            .reindex(index=DIRECTIONS, columns=DIRECTIONS)
            .fillna(0.0)
        )
        values = matrix.to_numpy(float)
        image = ax.imshow(values, vmin=0.0, vmax=1.0, cmap="Blues", aspect="equal")
        for row in range(len(DIRECTIONS)):
            for column in range(len(DIRECTIONS)):
                value = values[row, column]
                ax.text(
                    column, row, f"{value:.2f}", ha="center", va="center",
                    fontsize=7.0, color="white" if value >= 0.55 else "black",
                )
        ax.set_title(title_labels[model], fontsize=8.5)
        ax.set_xticks(range(len(DIRECTIONS)), DIRECTION_LABELS, rotation=40, ha="right")
        ax.set_yticks(range(len(DIRECTIONS)), DIRECTION_LABELS)
        if panel_idx >= 3:
            ax.set_xlabel("Predicted")
    axes[0, 0].set_ylabel("Actual")
    axes[1, 0].set_ylabel("Actual")
    axes[1, 2].axis("off")
    if image is not None:
        colorbar_axis = axes[1, 2].inset_axes([0.08, 0.46, 0.84, 0.12])
        colorbar = fig.colorbar(image, cax=colorbar_axis, orientation="horizontal")
        colorbar.set_label("Patient-weighted row fraction")
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.12, top=0.96, hspace=0.88, wspace=0.16)
    return save_figure(fig, output_dir, "diagnosis_direction_confusion_horizon_4plus")


def main() -> None:
    args = parse_args()
    configure_style()
    generators = (
        rollout_horizon_panel_figures,
        feature_figure,
        diagnosis_classification_figure,
        diagnosis_direction_confusion_figure,
    )
    outputs: list[Path] = []
    for generator in generators:
        outputs.extend(generator(args.exp_dir, args.output_dir))
    print("Generated publication figures:")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
