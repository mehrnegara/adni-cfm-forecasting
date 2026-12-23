"""Export APOE-ε4 allele-count subplots, mirroring export_patient_panels.py.

Each output PDF uses the same fixed-canvas panel style as the PDFs written by
``export_patient_panels.py``, drawn with the same
``plot_patient_panels.py`` / ``export_patient_panels.py`` helpers, but the two
series compared there (Gaussian MLP vs. conditional flow matching) are
replaced here by three series from the single selected flow-matching model,
one per APOE-ε4 allele count (0, 1, or 2). For each patient, the arm matching
that patient's own observed allele count is loaded from the frozen production
rollout (the same samples shown in the patient panels); the
other two arms are loaded from the counterfactual rollout written by
``apoe4_counterfactual_rollout.py``.
All three arms share the identical observed baseline state and visit-timing
sequence for a given patient -- only the conditioning APOE-ε4 value differs --
so every subplot shows three predictive distributions per visit for the same
underlying trajectory.

This script itself is read-only: it does not draw new samples. Run
``apoe4_counterfactual_rollout.py`` first to populate the counterfactual
rollout directories it reads. Run it from the repository root, the same way
as ``export_patient_panels.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from . import plot_patient_panels as ppp
    from .apoe4_counterfactual_rollout import (
        ALLELE_COUNTS,
        default_counterfactual_root,
        default_flow_run_dir,
        true_apoe4_by_patient,
    )
    from .config import ADNIConfig, DIAGNOSIS_COL, discover_project_root
    from .export_patient_panels import DIAGNOSIS_DISPLAY, export_patient, export_shared_legend
    from .plot_patient_panels import common_continuous_features, diagnosis_summary
    from .plot_patient_rollouts import load_payload, patient_series_for_payload
except ImportError:  # pragma: no cover - direct script usage
    import plot_patient_panels as ppp
    from apoe4_counterfactual_rollout import (
        ALLELE_COUNTS,
        default_counterfactual_root,
        default_flow_run_dir,
        true_apoe4_by_patient,
    )
    from config import ADNIConfig, DIAGNOSIS_COL, discover_project_root
    from export_patient_panels import DIAGNOSIS_DISPLAY, export_patient, export_shared_legend
    from plot_patient_panels import common_continuous_features, diagnosis_summary
    from plot_patient_rollouts import load_payload, patient_series_for_payload

_PROJECT_ROOT = discover_project_root()


APOE_MODEL_NAMES = {count: f"apoe4_allele_count_{count}" for count in ALLELE_COUNTS}

# A single-hue, light-to-dark ordinal ramp in the same orange the patient panels use
# for conditional flow matching, since allele count is an ordered dose rather
# than a nominal category. The middle step is the flow-matching color itself
# (#E66101) so these panels read as the same model family as the two-model
# comparison figure. All three steps clear 2:1 contrast on white (2.20, 3.46,
# 9.57) and adjacent steps stay above 12 OKLab dE under normal, deuteranope,
# and protanope simulation.
APOE_COLORS = {0: "#FD9542", 1: "#E66101", 2: "#7F2704"}
APOE_LABELS = {
    0: "APOE ε4 = 0 alleles",
    1: "APOE ε4 = 1 allele",
    2: "APOE ε4 = 2 alleles",
}
APOE_SHORT_LABELS = {0: "ε4=0", 1: "ε4=1", 2: "ε4=2"}


def register_apoe_display() -> None:
    """Extend the shared plotting-module label/color dictionaries in place.

    ``export_patient_panels`` imports ``PANEL_MODEL_COLORS`` (and
    the panel-drawing axes call ``panel_model_label``/``panel_model_short_label``)
    from ``plot_patient_panels`` by reference, so updating the
    dictionaries here is visible everywhere without editing either module's
    source or duplicating their panel-drawing code.
    """

    ppp.PANEL_MODEL_COLORS.update(
        {name: APOE_COLORS[count] for count, name in APOE_MODEL_NAMES.items()}
    )
    ppp.PANEL_MODEL_LABELS.update(
        {name: APOE_LABELS[count] for count, name in APOE_MODEL_NAMES.items()}
    )
    ppp.PANEL_MODEL_SHORT_LABELS.update(
        {name: APOE_SHORT_LABELS[count] for count, name in APOE_MODEL_NAMES.items()}
    )


def parse_args(argv=None):
    root = _PROJECT_ROOT
    flow_run_dir = default_flow_run_dir(root)
    counterfactual_root = default_counterfactual_root(flow_run_dir)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow-run-dir", default=str(flow_run_dir))
    parser.add_argument("--counterfactual-root", default=str(counterfactual_root))
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument(
        "--patient-index",
        default=str(
            root
            / "outputs/experiments/patient_panels/patient_panel_index.csv"
        ),
    )
    parser.add_argument("--patient-ids", nargs="+", default=None)
    parser.add_argument(
        "--output-dir",
        default=str(
            root
            / "outputs/experiments/patient_panels/apoe4_panels"
        ),
    )
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--write-png", action="store_true")
    parser.add_argument(
        "--legend-allele-counts",
        nargs="+",
        type=int,
        default=None,
        help=(
            "Allele counts to list in the shared legend. Defaults to the union "
            "of the counts actually plotted across the exported patients; pin it "
            "when the assembled figure uses a subset, so the legend never "
            "advertises a count no panel draws."
        ),
    )
    parser.add_argument(
        "--show-ground-truth",
        action="store_true",
        help=(
            "Overlay the observed trajectory/diagnosis, as in the two-model "
            "comparison panels. Omitted by default: two of the three arms in "
            "every counterfactual panel are hypothetical, so the observed "
            "value is not a meaningful reference for the group."
        ),
    )
    return parser.parse_args(argv)


def patient_ids_from_args(args) -> list[str]:
    if args.patient_ids:
        return [str(value) for value in args.patient_ids]
    index = pd.read_csv(args.patient_index)
    if "patient_id" not in index.columns:
        raise ValueError(f"{args.patient_index} has no patient_id column.")
    return index["patient_id"].dropna().astype(str).tolist()


def main(argv=None):
    args = parse_args(argv)
    flow_run_dir = Path(args.flow_run_dir)
    flow_model_name = flow_run_dir.name
    counterfactual_root = Path(args.counterfactual_root)
    output_dir = Path(args.output_dir)
    config = ADNIConfig()

    register_apoe_display()

    # Only the counts a participant does not have are plotted, so the frozen
    # production rollout is never read for its samples; its event table is
    # still the source of each participant's own allele count.
    patient_ids = patient_ids_from_args(args)
    rollout_metadata = pd.read_csv(flow_run_dir / args.split / "metadata.csv")
    true_apoe = true_apoe4_by_patient(rollout_metadata, patient_ids)

    needed_overrides = {
        count for count in ALLELE_COUNTS if any(true_apoe[p] != count for p in patient_ids)
    }
    counterfactual_payloads = {}
    for count in sorted(needed_overrides):
        run_name = f"{flow_model_name}_apoe{count}"
        counterfactual_payloads[count] = load_payload(
            run_name, counterfactual_root, config, args.split
        )
    feature_orders = [p["feature_names"] for p in counterfactual_payloads.values()]
    if any(order != feature_orders[0] for order in feature_orders[1:]):
        raise ValueError("Counterfactual rollouts use different state-feature representations.")
    config.x_cols = list(feature_orders[0])

    patient_jobs: list[dict] = []
    for patient_id in patient_ids:
        observed_count = true_apoe[patient_id]
        series_list = []
        for count in ALLELE_COUNTS:
            if count == observed_count:
                continue
            payload = counterfactual_payloads[count]
            series = patient_series_for_payload(patient_id, payload, config)
            if series is None:
                raise ValueError(
                    f"Patient {patient_id} is missing generated rows for apoe4={count} "
                    f"(payload model_name={payload['model_name']!r})."
                )
            series = dict(series)
            series["model_name"] = APOE_MODEL_NAMES[count]
            series["apoe4_allele_count"] = count
            series_list.append(series)

        continuous_features = common_continuous_features(series_list, list(config.x_cols))
        expected_features = [name for name in config.x_cols if name != DIAGNOSIS_COL]
        if continuous_features != expected_features:
            raise ValueError(
                f"Patient {patient_id}: expected {expected_features}, found {continuous_features}."
            )
        if any(series.get("diagnosis") is None for series in series_list):
            raise ValueError(f"Patient {patient_id}: diagnosis predictions are missing.")

        patient_jobs.append(
            {
                "patient_id": patient_id,
                "series_list": series_list,
                "feature_names": continuous_features,
                "observed_apoe4_allele_count": observed_count,
            }
        )

    if not patient_jobs:
        raise RuntimeError("No patient subplots were available to export.")

    manifest_rows: list[dict] = []
    for job in patient_jobs:
        patient_id = job["patient_id"]
        series_list = job["series_list"]
        rows = export_patient(
            patient_id=patient_id,
            series_list=series_list,
            feature_names=job["feature_names"],
            output_dir=output_dir,
            dpi=args.dpi,
            write_png=args.write_png,
            show_ground_truth=args.show_ground_truth,
        )
        first_diagnosis, last_diagnosis = diagnosis_summary(series_list)
        first_diagnosis = DIAGNOSIS_DISPLAY.get(first_diagnosis, first_diagnosis)
        last_diagnosis = DIAGNOSIS_DISPLAY.get(last_diagnosis, last_diagnosis)
        for row in rows:
            row.update(
                {
                    "observed_apoe4_allele_count": job["observed_apoe4_allele_count"],
                    "plotted_apoe4_allele_counts": ";".join(
                        str(series["apoe4_allele_count"]) for series in series_list
                    ),
                    "first_observed_diagnosis": first_diagnosis,
                    "last_observed_diagnosis": last_diagnosis,
                    "n_followup_events": int(
                        max(len(series["row_idxs"]) for series in series_list)
                    ),
                }
            )
        manifest_rows.extend(rows)
        print(
            f"Exported {len(rows)} subplots for patient {patient_id} "
            f"(allele counts {row['plotted_apoe4_allele_counts']}; "
            f"own count {job['observed_apoe4_allele_count']} omitted).",
            flush=True,
        )

    # Each participant contributes only the two counts they do not have, so the
    # legend is built from the union of what was drawn rather than from one
    # participant's pair.
    plotted_counts = sorted(
        {series["apoe4_allele_count"] for job in patient_jobs for series in job["series_list"]}
    )
    legend_counts = plotted_counts
    if args.legend_allele_counts is not None:
        legend_counts = sorted(set(args.legend_allele_counts))
        unknown = [count for count in legend_counts if count not in ALLELE_COUNTS]
        if unknown:
            raise ValueError(f"--legend-allele-counts must be within {ALLELE_COUNTS}; got {unknown}.")
    legend_pdf, legend_png = export_shared_legend(
        series_list=[{"model_name": APOE_MODEL_NAMES[count]} for count in legend_counts],
        output_dir=output_dir,
        dpi=args.dpi,
        write_png=args.write_png,
        show_ground_truth=args.show_ground_truth,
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
