"""Export fixed-canvas patient-panel subplots for assembly in LaTeX/TikZ.

The export is read-only with respect to trained models. It loads the frozen
test rollouts for the validation-selected models, writes one vector PDF for
each patient--feature combination, and writes one legend shared by every
panel. Titles and patient labels are intentionally omitted from the PDFs so
that they can be added once when the panels are assembled in LaTeX.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .config import ADNIConfig, DIAGNOSIS_COL, discover_project_root
    from .plot_patient_panels import (
        PANEL_MODEL_COLORS,
        compact_model_geometry,
        common_continuous_features,
        diagnosis_summary,
        panel_model_label,
        plot_continuous_axis,
        plot_diagnosis_probability_axis,
    )
    from .plot_patient_rollouts import (
        GROUND_TRUTH_COLOR,
        build_plot_x_axis,
        diagnosis_ground_truth_from_series,
        ground_truth_series_from_model_series,
        load_payload,
        model_color,
        patient_series_for_payload,
        safe_name,
        x_positions_for_times,
    )
except ImportError:  # pragma: no cover - direct script usage
    from config import ADNIConfig, DIAGNOSIS_COL, discover_project_root
    from plot_patient_panels import (
        PANEL_MODEL_COLORS,
        compact_model_geometry,
        common_continuous_features,
        diagnosis_summary,
        panel_model_label,
        plot_continuous_axis,
        plot_diagnosis_probability_axis,
    )
    from plot_patient_rollouts import (
        GROUND_TRUTH_COLOR,
        build_plot_x_axis,
        diagnosis_ground_truth_from_series,
        ground_truth_series_from_model_series,
        load_payload,
        model_color,
        patient_series_for_payload,
        safe_name,
        x_positions_for_times,
    )


DEFAULT_MODELS = [
    "hetero_mlp_w64_d3",
    "flow_matching_delta_w128_d3",
]

FEATURE_FILE_STEMS = {
    "bilateral_hippocampal_volume": "hippocampal_volume",
    "bilateral_lateral_ventricle_volume": "lateral_ventricle_volume",
    "weighted_cortical_thickness": "cortical_thickness",
    "mmse": "mmse",
    "adas13": "adas13",
    "cdr_sb": "cdr_sb",
    DIAGNOSIS_COL: "diagnosis",
}

DIAGNOSIS_DISPLAY = {
    "CN/NL": "CU",
    "Dementia/AD": "AD dementia",
}

PANEL_FIGSIZE = (1.82, 1.55)
PANEL_AX_BOUNDS = (0.225, 0.285, 0.755, 0.685)
PANEL_RC = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
}


def parse_args(argv=None):
    root = discover_project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exp-dir",
        default=str(
            root
            / "outputs/experiments"
        ),
    )
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument(
        "--patient-index",
        default=str(
            root
            / "outputs/experiments/patient_panels/patient_panel_index.csv"
        ),
        help=(
            "CSV whose patient_id column defines the default export set. "
            "Ignored when --patient-ids is supplied."
        ),
    )
    parser.add_argument("--patient-ids", nargs="+", default=None)
    parser.add_argument(
        "--output-dir",
        default=str(
            root
            / "outputs/experiments/patient_panels/panels"
        ),
    )
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--write-png", action="store_true")
    return parser.parse_args(argv)


def patient_ids_from_args(args, metadata: pd.DataFrame) -> list[str]:
    if args.patient_ids:
        patient_ids = [str(value) for value in args.patient_ids]
    else:
        index_path = Path(args.patient_index)
        if not index_path.exists():
            raise FileNotFoundError(
                f"Patient index not found: {index_path}. "
                "Pass --patient-ids explicitly."
            )
        index = pd.read_csv(index_path)
        if "patient_id" not in index.columns:
            raise ValueError(f"{index_path} has no patient_id column.")
        patient_ids = index["patient_id"].dropna().astype(str).tolist()

    available = set(metadata["patient_id"].dropna().astype(str))
    missing = [patient_id for patient_id in patient_ids if patient_id not in available]
    if missing:
        raise ValueError(f"Requested patients are absent from saved rollouts: {missing}")
    if len(set(patient_ids)) != len(patient_ids):
        raise ValueError("The requested patient list contains duplicates.")
    return patient_ids


def model_colors_for_series(series_list: list[dict]) -> dict[str, str]:
    return {
        series["model_name"]: PANEL_MODEL_COLORS.get(
            series["model_name"],
            model_color(series["model_name"], model_index),
        )
        for model_index, series in enumerate(series_list)
    }


def nonoverlapping_day_ticks(
    all_days: np.ndarray,
    preferred_days: np.ndarray | None = None,
) -> np.ndarray:
    """Keep one informative day label from each cluster of nearby visits."""
    days = np.unique(np.asarray(all_days, dtype=float))
    days = days[np.isfinite(days)]
    if len(days) <= 1:
        return days

    span = max(float(days[-1] - days[0]), 1.0)
    minimum_gap = max(30.0, span * 0.035)
    clusters: list[list[float]] = [[float(days[0])]]
    for day in days[1:]:
        day = float(day)
        if day - clusters[-1][-1] < minimum_gap:
            clusters[-1].append(day)
        else:
            clusters.append([day])

    preferred = np.asarray(
        [] if preferred_days is None else preferred_days,
        dtype=float,
    )
    preferred = preferred[np.isfinite(preferred)]
    selected = []
    for cluster in clusters:
        preferred_in_cluster = [
            day
            for day in cluster
            if np.any(np.isclose(preferred, day, rtol=1e-6, atol=1e-3))
        ]
        if preferred_in_cluster:
            selected.append(preferred_in_cluster[0])
        elif np.isclose(cluster[-1], days[-1]):
            selected.append(cluster[-1])
        else:
            selected.append(cluster[0])
    return np.asarray(selected, dtype=float)


def diagnosis_followups_for_display(
    all_followup_times: np.ndarray,
    observed_diagnosis_times: np.ndarray,
    minimum_gap: float,
) -> np.ndarray:
    """Consolidate close diagnosis visits while preserving observed dates."""
    days = np.unique(np.round(np.asarray(all_followup_times, dtype=float), decimals=6))
    days = days[np.isfinite(days)]
    if len(days) <= 1:
        return days

    observed = np.unique(
        np.round(np.asarray(observed_diagnosis_times, dtype=float), decimals=6)
    )
    observed = observed[np.isfinite(observed)]
    clusters: list[list[float]] = [[float(days[0])]]
    for day in days[1:]:
        day = float(day)
        if day - clusters[-1][-1] < float(minimum_gap):
            clusters[-1].append(day)
        else:
            clusters.append([day])

    selected: list[float] = []
    for cluster in clusters:
        observed_in_cluster = [
            day
            for day in cluster
            if np.any(np.isclose(observed, day, rtol=1e-6, atol=1e-3))
        ]
        if observed_in_cluster:
            # Never discard an observed diagnosis merely to compact the plot.
            selected.extend(observed_in_cluster)
        else:
            # An isolated unobserved follow-up remains informative. If several
            # unobserved dates are too close, retain only the latest one.
            selected.append(cluster[-1])
    return np.asarray(selected, dtype=float)


def patient_plot_context(series_list: list[dict], show_ground_truth: bool = True):
    all_followup_times = np.unique(
        np.round(
            np.concatenate([series["t_vals"] for series in series_list]),
            decimals=6,
        )
    )
    continuous_x_axis = build_plot_x_axis(
        all_followup_times, "days", include_baseline=show_ground_truth
    )
    heat_times = continuous_x_axis["x_ticks"]
    offsets, model_width, box_width = compact_model_geometry(
        series_list,
        continuous_x_axis,
    )
    if len(offsets) and continuous_x_axis["mode"] == "days":
        # build_plot_x_axis pads around the visit ticks only; with more than
        # two series the outermost offset group can still extend past that
        # pad, so widen the limits (never shrink them) to fit every violin.
        half_group_extent = float(np.max(np.abs(offsets))) + model_width / 2.0
        margin = half_group_extent * 1.15
        tick_min = float(np.nanmin(heat_times))
        tick_max = float(np.nanmax(heat_times))
        current_x_lims = continuous_x_axis["x_lims"]
        continuous_x_axis["x_lims"] = [
            min(current_x_lims[0], tick_min - margin),
            max(current_x_lims[1], tick_max + margin),
        ]
    diagnosis_gt_times, _ = diagnosis_ground_truth_from_series(series_list)
    diagnosis_followup_times = diagnosis_followups_for_display(
        all_followup_times,
        diagnosis_gt_times,
        minimum_gap=float(np.ptp(offsets)) + model_width,
    )
    diagnosis_x_axis = build_plot_x_axis(
        diagnosis_followup_times, "compact", include_baseline=show_ground_truth
    )
    diagnosis_tick_positions = diagnosis_x_axis["x_ticks"]
    diagnosis_tick_labels = diagnosis_x_axis["x_tick_labels"]
    return (
        continuous_x_axis,
        heat_times,
        diagnosis_x_axis,
        diagnosis_followup_times,
        diagnosis_tick_positions,
        diagnosis_tick_labels,
        offsets,
        model_width,
        box_width,
        model_colors_for_series(series_list),
    )


def patient_axis_drawers(
    patient_id: str,
    series_list: list[dict],
    feature_names: list[str],
    show_ground_truth: bool = True,
):
    """Return subplot drawing functions keyed by their exported file stem."""
    (
        continuous_x_axis,
        heat_times,
        diagnosis_x_axis,
        diagnosis_followup_times,
        diagnosis_tick_positions,
        diagnosis_tick_labels,
        offsets,
        model_width,
        box_width,
        model_colors,
    ) = patient_plot_context(series_list, show_ground_truth=show_ground_truth)
    drawers = {}

    for feature_name in feature_names:
        stem = FEATURE_FILE_STEMS[feature_name]
        observed_times, _ = ground_truth_series_from_model_series(
            series_list,
            feature_name,
        )
        feature_tick_positions = nonoverlapping_day_ticks(
            heat_times,
            preferred_days=observed_times,
        )
        feature_tick_labels = [
            f"{int(round(day))} d" for day in feature_tick_positions
        ]

        def draw_continuous(
            ax,
            feature_name=feature_name,
            feature_tick_positions=feature_tick_positions,
            feature_tick_labels=feature_tick_labels,
        ):
            plot_continuous_axis(
                ax=ax,
                feature_name=feature_name,
                series_list=series_list,
                x_axis=continuous_x_axis,
                offsets=offsets,
                model_width=model_width,
                box_width=box_width,
                model_colors=model_colors,
                tick_positions=feature_tick_positions,
                tick_labels=feature_tick_labels,
                show_x_labels=True,
                suppress_overlapping_unobserved=True,
                patient_id=patient_id,
                show_ground_truth=show_ground_truth,
            )

        drawers[stem] = draw_continuous

    def draw_diagnosis(ax):
        plot_diagnosis_probability_axis(
            ax=ax,
            series_list=series_list,
            x_axis=diagnosis_x_axis,
            tick_positions=diagnosis_tick_positions,
            tick_labels=diagnosis_tick_labels,
            model_colors=model_colors,
            show_x_labels=True,
            displayed_followup_times=diagnosis_followup_times,
            show_ground_truth=show_ground_truth,
        )

    drawers[FEATURE_FILE_STEMS[DIAGNOSIS_COL]] = draw_diagnosis
    return drawers


def make_individual_axis(*, dpi: int, draw_axis):
    """Draw one subplot on the common temporary canvas."""
    fig = plt.figure(figsize=PANEL_FIGSIZE, dpi=int(dpi))
    ax = fig.add_axes(PANEL_AX_BOUNDS)
    draw_axis(ax)
    # Column headings are added once by TikZ, not repeated in every row.
    ax.set_title("")
    return fig, ax


def save_individual_axis(
    *,
    output_path: Path,
    png_output_path: Path | None,
    dpi: int,
    draw_axis,
) -> None:
    """Save one vector plot directly on the common fixed-size canvas."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PANEL_RC):
        fig, _ = make_individual_axis(dpi=dpi, draw_axis=draw_axis)
        fig.savefig(
            output_path,
            dpi=int(dpi),
            bbox_inches=None,
            pad_inches=0,
            metadata={"Title": output_path.stem},
        )
        if png_output_path is not None:
            fig.savefig(
                png_output_path,
                dpi=int(dpi),
                bbox_inches=None,
                pad_inches=0,
            )
        plt.close(fig)


def export_patient(
    *,
    patient_id: str,
    series_list: list[dict],
    feature_names: list[str],
    output_dir: Path,
    dpi: int,
    write_png: bool,
    show_ground_truth: bool = True,
) -> list[dict]:
    patient_dir = output_dir / f"patient_{safe_name(patient_id)}"
    rows: list[dict] = []
    drawers = patient_axis_drawers(
        patient_id, series_list, feature_names, show_ground_truth=show_ground_truth
    )

    for feature_name in feature_names:
        stem = FEATURE_FILE_STEMS[feature_name]
        pdf_path = patient_dir / f"{stem}.pdf"
        png_path = patient_dir / f"{stem}.png" if write_png else None

        save_individual_axis(
            output_path=pdf_path,
            png_output_path=png_path,
            dpi=dpi,
            draw_axis=drawers[stem],
        )
        rows.append(
            {
                "patient_id": patient_id,
                "feature": feature_name,
                "file_stem": stem,
                "pdf": str(pdf_path.resolve()),
                "png": str(png_path.resolve()) if png_path else "",
            }
        )

    diagnosis_path = patient_dir / f"{FEATURE_FILE_STEMS[DIAGNOSIS_COL]}.pdf"
    diagnosis_png = (
        patient_dir / f"{FEATURE_FILE_STEMS[DIAGNOSIS_COL]}.png"
        if write_png
        else None
    )

    save_individual_axis(
        output_path=diagnosis_path,
        png_output_path=diagnosis_png,
        dpi=dpi,
        draw_axis=drawers[FEATURE_FILE_STEMS[DIAGNOSIS_COL]],
    )
    rows.append(
        {
            "patient_id": patient_id,
            "feature": DIAGNOSIS_COL,
            "file_stem": FEATURE_FILE_STEMS[DIAGNOSIS_COL],
            "pdf": str(diagnosis_path.resolve()),
            "png": str(diagnosis_png.resolve()) if diagnosis_png else "",
        }
    )
    return rows


def legend_handles(
    series_list: list[dict],
    model_colors: dict[str, str],
    show_ground_truth: bool = True,
):
    handles = []
    if show_ground_truth:
        handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color=GROUND_TRUTH_COLOR,
                markerfacecolor=GROUND_TRUTH_COLOR,
                markersize=4.5,
                linewidth=1.1,
                label="Observed value",
            )
        )
    handles.extend(
        plt.Line2D(
            [0],
            [0],
            color=model_colors[series["model_name"]],
            linewidth=1.35,
            marker="x",
            markersize=4.5,
            linestyle=":",
            label=panel_model_label(series["model_name"]),
        )
        for series in series_list
    )
    if show_ground_truth:
        handles.append(
            mpatches.Patch(
                facecolor="none",
                edgecolor=GROUND_TRUTH_COLOR,
                linewidth=0.9,
                label="Observed diagnosis",
            )
        )
    return handles


def export_shared_legend(
    *,
    series_list: list[dict],
    output_dir: Path,
    dpi: int,
    write_png: bool,
    show_ground_truth: bool = True,
) -> tuple[Path, Path | None]:
    model_colors = model_colors_for_series(series_list)
    output_path = output_dir / "shared_legend.pdf"
    png_output_path = output_dir / "shared_legend.png" if write_png else None
    with plt.rc_context(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    ):
        fig = plt.figure(figsize=(7.0, 0.34))
        handles = legend_handles(series_list, model_colors, show_ground_truth=show_ground_truth)
        fig.legend(
            handles=handles,
            loc="center",
            ncol=len(handles),
            fontsize=7.5,
            frameon=False,
            handlelength=1.55,
            columnspacing=1.15,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches=None, pad_inches=0)
        if png_output_path is not None:
            fig.savefig(png_output_path, dpi=dpi, bbox_inches=None, pad_inches=0)
        plt.close(fig)
    return output_path, png_output_path


def main(argv=None):
    args = parse_args(argv)
    exp_dir = Path(args.exp_dir)
    output_dir = Path(args.output_dir)
    config = ADNIConfig()
    payloads = [
        load_payload(model_name, exp_dir, config, args.split)
        for model_name in args.models
    ]
    feature_orders = [payload["feature_names"] for payload in payloads]
    if any(order != feature_orders[0] for order in feature_orders[1:]):
        raise ValueError("All models must use the same state-feature representation.")
    config.x_cols = list(feature_orders[0])
    patient_ids = patient_ids_from_args(args, payloads[0]["metadata"])

    patient_jobs: list[dict] = []
    for patient_id in patient_ids:
        series_list = [
            patient_series_for_payload(patient_id, payload, config)
            for payload in payloads
        ]
        if any(series is None for series in series_list):
            raise ValueError(
                f"Patient {patient_id} is missing generated rows for at least one model."
            )
        complete_series = [series for series in series_list if series is not None]
        continuous_features = common_continuous_features(
            complete_series,
            list(config.x_cols),
        )
        expected_features = [
            feature_name
            for feature_name in config.x_cols
            if feature_name != DIAGNOSIS_COL
        ]
        if continuous_features != expected_features:
            raise ValueError(
                f"Patient {patient_id}: expected {expected_features}, "
                f"found {continuous_features}."
            )
        if any(series.get("diagnosis") is None for series in complete_series):
            raise ValueError(f"Patient {patient_id}: diagnosis predictions are missing.")

        patient_jobs.append(
            {
                "patient_id": patient_id,
                "series_list": complete_series,
                "feature_names": continuous_features,
            }
        )

    if not patient_jobs:
        raise RuntimeError("No patient subplots were available to export.")

    manifest_rows: list[dict] = []
    for job in patient_jobs:
        patient_id = job["patient_id"]
        complete_series = job["series_list"]
        continuous_features = job["feature_names"]

        rows = export_patient(
            patient_id=patient_id,
            series_list=complete_series,
            feature_names=continuous_features,
            output_dir=output_dir,
            dpi=args.dpi,
            write_png=args.write_png,
        )
        first_diagnosis, last_diagnosis = diagnosis_summary(complete_series)
        first_diagnosis = DIAGNOSIS_DISPLAY.get(first_diagnosis, first_diagnosis)
        last_diagnosis = DIAGNOSIS_DISPLAY.get(last_diagnosis, last_diagnosis)
        for row in rows:
            row.update(
                {
                    "first_observed_diagnosis": first_diagnosis,
                    "last_observed_diagnosis": last_diagnosis,
                    "n_followup_events": int(
                        max(len(series["row_idxs"]) for series in complete_series)
                    ),
                }
            )
        manifest_rows.extend(rows)
        print(f"Exported {len(rows)} subplots for patient {patient_id}.", flush=True)

    legend_pdf, legend_png = export_shared_legend(
        series_list=patient_jobs[0]["series_list"],
        output_dir=output_dir,
        dpi=args.dpi,
        write_png=args.write_png,
    )
    manifest = pd.DataFrame(manifest_rows)
    manifest.insert(0, "split", args.split)
    manifest.to_csv(output_dir / "subplot_manifest.csv", index=False)
    print(f"Manifest: {output_dir / 'subplot_manifest.csv'}")
    print(f"Shared legend: {legend_pdf}")
    if legend_png is not None:
        print(f"Shared legend PNG: {legend_png}")


if __name__ == "__main__":
    main()
