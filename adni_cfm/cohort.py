"""Leakage-aware longitudinal ADNI preprocessing.

The pipeline uses one complete baseline episode per participant, MRI-anchored
complete states for training, and sparse unaligned future observations for
rollout validation and testing. Amyloid PET and intracranial volume are
baseline conditioning variables rather than longitudinal state targets.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import json
import re
from typing import Iterable

import numpy as np
import pandas as pd


STATE_FEATURES = [
    "hippocampal_volume_left",
    "hippocampal_volume_right",
    "left_lateral_ventricle",
    "right_lateral_ventricle",
    "weighted_cortical_thickness",
    "mmse",
    "adas13",
    "cdr_sb",
    "diagnosis",
]

MRI_STATE_FEATURES = STATE_FEATURES[:5]
COGNITIVE_STATE_FEATURES = STATE_FEATURES[5:]

AMYLOID_CONDITIONING_FEATURES = [
    "baseline_amyloid_centiloids",
]

NON_AMYLOID_CONDITIONING_FEATURES = [
    "baseline_intracranial_volume",
    "sex",
    "apoe4",
    "education_years",
]

# Conditioning features of the default (amyloid-conditioned) cohort.
CONDITIONING_FEATURES = AMYLOID_CONDITIONING_FEATURES + NON_AMYLOID_CONDITIONING_FEATURES


@dataclass(frozen=True)
class PipelineConfig:
    project_root: Path
    output_dir: Path
    split_seed: int = 142
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    cognitive_window_days: int = 60
    pet_window_days: int = 365
    repeat_mri_window_days: int = 7
    pet_qc_allowed: tuple[int, ...] = (2,)
    minimum_cortical_regions: int = 68
    icv_min_mm3: float = 700_000.0
    icv_max_mm3: float = 2_500_000.0
    cortical_thickness_min_mm: float = 0.5
    cortical_thickness_max_mm: float = 5.0
    minimum_age_years: float = 18.0
    maximum_age_years: float = 120.0
    regenerate_split: bool = False
    include_amyloid: bool = True

    @property
    def conditioning_features(self) -> list[str]:
        if self.include_amyloid:
            return CONDITIONING_FEATURES.copy()
        return NON_AMYLOID_CONDITIONING_FEATURES.copy()

    @property
    def fractions(self) -> dict[str, float]:
        return {
            "train": self.train_fraction,
            "validation": self.validation_fraction,
            "test": self.test_fraction,
        }

    @property
    def source_paths(self) -> dict[str, Path]:
        data = self.project_root / "data"
        paths = {
            "adnimerge": data / "KeyADNItablesMerged" / "ADNIMERGE_14Apr2026.csv",
            "dxsum": data / "DiagnosisSummary" / "DXSUM_14Apr2026.csv",
            "freesurfer": data / "UCSF-Cross-SectionFreeSurfer" / "UCSFFSX7_14Apr2026.csv",
            "mriqc": data / "MRIQC_07May2026.csv",
        }
        if self.include_amyloid:
            paths["amyloid_pet"] = data / "UCBERKELEY_AMY_6MM_07May2026.csv"
        return paths


def discover_project_root(start: str | Path | None = None) -> Path:
    current = Path.cwd().resolve() if start is None else Path(start).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "data" / "KeyADNItablesMerged").exists() and (
            candidate / "adni_cfm"
        ).exists():
            return candidate
    raise FileNotFoundError(f"Could not discover the ADNI project root from {current}")


def default_config(
    project_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    **overrides,
) -> PipelineConfig:
    root = discover_project_root(project_root)
    out = root / "outputs" / "cohort" if output_dir is None else Path(output_dir)
    return PipelineConfig(project_root=root, output_dir=out, **overrides)


def require_columns(df: pd.DataFrame, required: Iterable[str], table_name: str) -> None:
    missing = sorted(set(required).difference(df.columns))
    if missing:
        raise KeyError(f"{table_name} is missing required columns: {missing}")


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _source_inventory(paths: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for source, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing required source file: {path}")
        header = pd.read_csv(path, nrows=0)
        with path.open("rb") as handle:
            n_rows = sum(1 for _ in handle) - 1
        rows.append(
            {
                "source": source,
                "path": str(path.resolve()),
                "size_bytes": path.stat().st_size,
                "rows": n_rows,
                "columns": len(header.columns),
                "sha256": file_sha256(path),
            }
        )
    return pd.DataFrame(rows)


def _normalize_sex(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.lower()
    return text.map({"male": "Male", "m": "Male", "female": "Female", "f": "Female"})


def _first_nonmissing(series: pd.Series):
    values = series.dropna()
    return values.iloc[0] if len(values) else pd.NA


def _mode_nonmissing(series: pd.Series):
    values = series.dropna()
    if values.empty:
        return pd.NA
    counts = values.value_counts(dropna=True)
    return sorted(counts[counts == counts.max()].index.astype(str))[0] if values.dtype == object else counts.index[0]


def _diagnosis_from_adnimerge(series: pd.Series) -> pd.Series:
    normalized = series.astype("string").str.strip().str.lower()
    mapping = {
        "cn": 0,
        "nl": 0,
        "normal": 0,
        "mci": 1,
        "emci": 1,
        "lmci": 1,
        "dementia": 2,
        "ad": 2,
    }
    return normalized.map(mapping).astype("Float64")


def _exclusion_rows(
    df: pd.DataFrame,
    stage: str,
    record_id_col: str,
    reason_masks: dict[str, pd.Series],
) -> pd.DataFrame:
    parts = []
    for reason, mask in reason_masks.items():
        mask = mask.fillna(False).astype(bool)
        if not mask.any():
            continue
        cols = [c for c in [record_id_col, "patient_id", "PTID", "EXAMDATE", "event_date"] if c in df]
        part = df.loc[mask, cols].copy()
        if "PTID" in part and "patient_id" not in part:
            part = part.rename(columns={"PTID": "patient_id"})
        part["stage"] = stage
        part["reason"] = reason
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=[record_id_col, "patient_id", "stage", "reason"])
    return pd.concat(parts, ignore_index=True)


def load_sources(config: PipelineConfig) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    paths = config.source_paths
    inventory = _source_inventory(paths)

    adnimerge_cols = [
        "PTID", "VISCODE", "COLPROT", "EXAMDATE", "EXAMDATE_bl", "AGE",
        "PTGENDER", "PTEDUCAT", "APOE4", "MMSE", "ADAS11", "ADAS13",
        "CDRSB", "DX", "ICV",
    ]
    adnimerge = pd.read_csv(paths["adnimerge"], usecols=adnimerge_cols, low_memory=False)

    dxsum_cols = ["PTID", "PHASE", "VISCODE", "VISCODE2", "EXAMDATE", "DIAGNOSIS"]
    dxsum = pd.read_csv(paths["dxsum"], usecols=dxsum_cols, low_memory=False)

    fs_header = list(pd.read_csv(paths["freesurfer"], nrows=0).columns)
    thickness_cols = [c for c in fs_header if re.fullmatch(r"ST\d+TA", c)]
    area_lookup = {c.upper(): c for c in fs_header if re.fullmatch(r"ST\d+SA", c, flags=re.I)}
    thickness_pairs = []
    for thickness_col in thickness_cols:
        area_col = area_lookup.get(f"{thickness_col[:-2]}SA".upper())
        if area_col is not None:
            thickness_pairs.append((thickness_col, area_col))
    if len(thickness_pairs) < config.minimum_cortical_regions:
        raise ValueError(
            f"Only {len(thickness_pairs)} cortical thickness/surface-area pairs were found; "
            f"expected at least {config.minimum_cortical_regions}."
        )

    fs_meta_cols = [
        "PHASE", "PTID", "RID", "VISCODE", "VISCODE2", "IMAGEUID",
        "FIELD_STRENGTH", "EXAMDATE", "RUNDATE", "STATUS", "FSVER",
        "OVERALLQC", "TEMPQC", "FRONTQC", "PARQC", "INSULAQC",
        "OCCQC", "VENTQC", "HIPPOQC", "ST10CV", "ST29SV", "ST88SV",
        "ST37SV", "ST96SV",
    ]
    fs_usecols = list(dict.fromkeys(fs_meta_cols + [x for pair in thickness_pairs for x in pair]))
    freesurfer = pd.read_csv(paths["freesurfer"], usecols=fs_usecols, low_memory=False)
    freesurfer.attrs["thickness_pairs"] = thickness_pairs

    mriqc_cols = [
        "ParticipantID", "VISCODE2", "StudyDate", "ScannerManufacturer",
        "ScannerModel", "MagneticFieldStrength",
    ]
    mriqc = pd.read_csv(paths["mriqc"], usecols=mriqc_cols, low_memory=False)

    sources = {
        "adnimerge": adnimerge,
        "dxsum": dxsum,
        "freesurfer": freesurfer,
        "mriqc": mriqc,
    }
    if config.include_amyloid:
        pet_cols = [
            "PTID", "RID", "VISCODE", "VISCODE2", "LONIUID", "SCANDATE",
            "PROCESSDATE", "qc_flag", "TRACER", "CENTILOIDS", "AMYLOID_STATUS",
        ]
        sources["amyloid_pet"] = pd.read_csv(
            paths["amyloid_pet"], usecols=pet_cols, low_memory=False
        )
    return sources, inventory


def build_participants(adnimerge: pd.DataFrame, config: PipelineConfig):
    required = [
        "PTID", "EXAMDATE_bl", "AGE", "PTGENDER", "PTEDUCAT", "APOE4"
    ]
    require_columns(adnimerge, required, "ADNIMERGE")
    df = adnimerge[required].copy()
    df["baseline_date"] = pd.to_datetime(df["EXAMDATE_bl"], errors="coerce")
    df["baseline_age"] = pd.to_numeric(df["AGE"], errors="coerce")
    df["sex"] = _normalize_sex(df["PTGENDER"])
    df["education_years"] = pd.to_numeric(df["PTEDUCAT"], errors="coerce")
    df["apoe4"] = pd.to_numeric(df["APOE4"], errors="coerce")

    value_cols = ["baseline_date", "baseline_age", "sex", "education_years", "apoe4"]
    conflict_rows = []
    for patient_id, group in df.groupby("PTID", sort=False):
        for col in value_cols:
            values = group[col].dropna().drop_duplicates()
            if len(values) > 1:
                conflict_rows.append(
                    {
                        "patient_id": patient_id,
                        "field": col,
                        "n_distinct": len(values),
                        "values": " | ".join(map(str, values.tolist())),
                    }
                )

    participants = (
        df.sort_values(["PTID", "baseline_date"])
        .groupby("PTID", as_index=False)
        .agg(
            baseline_date=("baseline_date", _first_nonmissing),
            baseline_age=("baseline_age", _first_nonmissing),
            sex=("sex", _first_nonmissing),
            education_years=("education_years", _first_nonmissing),
            apoe4=("apoe4", _first_nonmissing),
        )
        .rename(columns={"PTID": "patient_id"})
    )

    bad_apoe = participants["apoe4"].notna() & ~participants["apoe4"].isin([0, 1, 2])
    bad_education = participants["education_years"].notna() & ~participants[
        "education_years"
    ].between(0, 30)
    bad_age = participants["baseline_age"].notna() & ~participants["baseline_age"].between(
        config.minimum_age_years, config.maximum_age_years
    )
    if bad_apoe.any() or bad_education.any() or bad_age.any():
        raise ValueError(
            "Static covariate range validation failed: "
            f"APOE4={int(bad_apoe.sum())}, education={int(bad_education.sum())}, "
            f"baseline age={int(bad_age.sum())}"
        )
    return participants, pd.DataFrame(conflict_rows)


def _collapse_dxsum(dxsum: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = dxsum.copy()
    df["event_date"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
    df["diagnosis_dxsum"] = pd.to_numeric(df["DIAGNOSIS"], errors="coerce") - 1
    df.loc[~df["diagnosis_dxsum"].isin([0, 1, 2]), "diagnosis_dxsum"] = np.nan
    conflict_rows = []
    for (patient_id, event_date), group in df.groupby(["PTID", "event_date"], dropna=False):
        values = group["diagnosis_dxsum"].dropna().drop_duplicates()
        if len(values) > 1:
            conflict_rows.append(
                {
                    "patient_id": patient_id,
                    "event_date": event_date,
                    "field": "diagnosis",
                    "values": " | ".join(map(str, values.tolist())),
                }
            )
    collapsed = (
        df.dropna(subset=["PTID", "event_date"])
        .sort_values(["PTID", "event_date"])
        .groupby(["PTID", "event_date"], as_index=False)["diagnosis_dxsum"]
        .agg(_first_nonmissing)
    )
    return collapsed, pd.DataFrame(conflict_rows)


def build_cognitive_events(adnimerge: pd.DataFrame, dxsum: pd.DataFrame):
    columns = [
        "PTID", "VISCODE", "COLPROT", "EXAMDATE", "MMSE", "ADAS11",
        "ADAS13", "CDRSB", "DX",
    ]
    require_columns(adnimerge, columns, "ADNIMERGE")
    df = adnimerge[columns].copy()
    df["event_date"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
    df["mmse"] = pd.to_numeric(df["MMSE"], errors="coerce")
    df["adas11"] = pd.to_numeric(df["ADAS11"], errors="coerce")
    df["adas13"] = pd.to_numeric(df["ADAS13"], errors="coerce")
    df["cdr_sb"] = pd.to_numeric(df["CDRSB"], errors="coerce")
    df["diagnosis"] = _diagnosis_from_adnimerge(df["DX"])

    dx_fallback, dx_conflicts = _collapse_dxsum(dxsum)
    df = df.merge(
        dx_fallback,
        left_on=["PTID", "event_date"],
        right_on=["PTID", "event_date"],
        how="left",
    )
    df["diagnosis_source"] = np.where(df["diagnosis"].notna(), "ADNIMERGE.DX", pd.NA)
    fallback_mask = df["diagnosis"].isna() & df["diagnosis_dxsum"].notna()
    df.loc[fallback_mask, "diagnosis"] = df.loc[fallback_mask, "diagnosis_dxsum"]
    df.loc[fallback_mask, "diagnosis_source"] = "DXSUM.DIAGNOSIS"

    invalid_masks = {
        "invalid_or_missing_patient_id": df["PTID"].isna(),
        "invalid_or_missing_cognitive_date": df["event_date"].isna(),
        "mmse_out_of_range": df["mmse"].notna() & ~df["mmse"].between(0, 30),
        "adas13_out_of_range": df["adas13"].notna() & ~df["adas13"].between(0, 85),
        "cdr_sb_out_of_range": df["cdr_sb"].notna() & ~df["cdr_sb"].between(0, 18),
        "diagnosis_out_of_range": df["diagnosis"].notna() & ~df["diagnosis"].isin([0, 1, 2]),
    }
    exclusions = _exclusion_rows(df.assign(cognitive_source_row=df.index), "cognitive_qc", "cognitive_source_row", invalid_masks)
    if any(mask.any() for name, mask in invalid_masks.items() if "missing" not in name):
        bad_counts = {name: int(mask.sum()) for name, mask in invalid_masks.items() if mask.any()}
        raise ValueError(f"Cognitive range validation failed: {bad_counts}")

    usable = ~(invalid_masks["invalid_or_missing_patient_id"] | invalid_masks["invalid_or_missing_cognitive_date"])
    df = df.loc[usable].copy()
    df["n_cognitive_available"] = df[COGNITIVE_STATE_FEATURES].notna().sum(axis=1)
    df["source_row"] = np.arange(len(df))
    df = (
        df.sort_values(["PTID", "event_date", "n_cognitive_available", "source_row"])
        .drop_duplicates(["PTID", "event_date"], keep="last")
        .rename(columns={"PTID": "patient_id", "COLPROT": "clinical_phase"})
        .reset_index(drop=True)
    )
    df["cognitive_event_id"] = "COG-" + df.index.astype(str).str.zfill(6)
    df["complete_cognitive_package"] = df[COGNITIVE_STATE_FEATURES].notna().all(axis=1)
    keep = [
        "cognitive_event_id", "patient_id", "event_date", "VISCODE",
        "clinical_phase", "mmse", "adas11", "adas13", "cdr_sb",
        "diagnosis", "diagnosis_source", "n_cognitive_available",
        "complete_cognitive_package",
    ]
    return df[keep].copy(), exclusions, dx_conflicts


def _assign_fixed_width_clusters(group: pd.DataFrame, window_days: int) -> pd.Series:
    dates = group["mri_date"].tolist()
    clusters = []
    cluster_id = 0
    cluster_start = None
    for date in dates:
        if cluster_start is None or (date - cluster_start).days > window_days:
            cluster_id += 1
            cluster_start = date
        clusters.append(cluster_id)
    return pd.Series(clusters, index=group.index)


def _normalize_manufacturer(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    upper = text.str.upper()
    out = text.copy()
    out = out.mask(upper.str.contains("SIEMENS", na=False), "Siemens")
    out = out.mask(upper.str.contains("PHILIPS", na=False), "Philips")
    out = out.mask(upper.str.contains(r"\bGE\b|GENERAL ELECTRIC", regex=True, na=False), "GE")
    return out.replace("", pd.NA)


def build_mri_events(
    freesurfer: pd.DataFrame,
    mriqc: pd.DataFrame,
    participants: pd.DataFrame,
    config: PipelineConfig,
):
    df = freesurfer.copy()
    pairs = df.attrs.get("thickness_pairs")
    if not pairs:
        raise ValueError("FreeSurfer thickness/surface-area pair metadata is missing")

    df["mri_date"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
    df["run_date"] = pd.to_datetime(df["RUNDATE"], errors="coerce")
    numeric_cols = ["ST10CV", "ST29SV", "ST88SV", "ST37SV", "ST96SV"] + [
        col for pair in pairs for col in pair
    ]
    numeric_frame = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    df = pd.concat([df.drop(columns=numeric_cols), numeric_frame], axis=1).copy()

    thickness_cols = [x[0] for x in pairs]
    area_cols = [x[1] for x in pairs]
    thickness_values = df[thickness_cols].to_numpy(dtype=float)
    area_values = df[area_cols].to_numpy(dtype=float)
    valid_region_matrix = np.isfinite(thickness_values) & np.isfinite(area_values) & (area_values > 0)
    df["n_cortical_regions_used"] = valid_region_matrix.sum(axis=1)
    numerator = np.where(valid_region_matrix, thickness_values * area_values, 0.0).sum(axis=1)
    denominator = np.where(valid_region_matrix, area_values, 0.0).sum(axis=1)
    df["weighted_cortical_thickness"] = np.divide(
        numerator,
        denominator,
        out=np.full(len(df), np.nan),
        where=denominator > 0,
    )

    df = df.rename(
        columns={
            "PTID": "patient_id",
            "PHASE": "phase",
            "ST10CV": "intracranial_volume",
            "ST29SV": "hippocampal_volume_left",
            "ST88SV": "hippocampal_volume_right",
            "ST37SV": "left_lateral_ventricle",
            "ST96SV": "right_lateral_ventricle",
        }
    )
    df["mri_source_row"] = np.arange(len(df))
    overall = df["OVERALLQC"].astype("string").str.strip().str.lower()
    legacy_qc_unavailable = (
        df["FSVER"].astype("string").str.startswith("7.2").fillna(False)
        & overall.isna()
    )
    explicit_pass = overall.eq("pass").fillna(False)
    df["mri_qc_status"] = np.select(
        [explicit_pass, legacy_qc_unavailable],
        ["pass", "legacy_qc_unavailable"],
        default="reject",
    )

    reasons = {
        "missing_patient_id": df["patient_id"].isna(),
        "missing_or_invalid_mri_date": df["mri_date"].isna(),
        "mri_qc_not_accepted": ~(explicit_pass | legacy_qc_unavailable),
        "incomplete_cortical_regions": df["n_cortical_regions_used"].lt(config.minimum_cortical_regions),
        "invalid_weighted_cortical_thickness": ~df["weighted_cortical_thickness"].between(
            config.cortical_thickness_min_mm, config.cortical_thickness_max_mm
        ),
        "invalid_intracranial_volume": ~df["intracranial_volume"].between(
            config.icv_min_mm3, config.icv_max_mm3
        ),
    }
    for feature in [
        "hippocampal_volume_left", "hippocampal_volume_right",
        "left_lateral_ventricle", "right_lateral_ventricle",
    ]:
        reasons[f"invalid_{feature}"] = (
            df[feature].isna() | (df[feature] <= 0) | (df[feature] >= df["intracranial_volume"])
        )

    exclusions = _exclusion_rows(df, "mri_qc", "mri_source_row", reasons)
    reject = pd.concat(reasons, axis=1).any(axis=1)
    usable = df.loc[~reject].copy()

    usable["_qc_rank"] = usable["mri_qc_status"].map({"pass": 2, "legacy_qc_unavailable": 1})
    usable["_imageuid_num"] = pd.to_numeric(usable["IMAGEUID"], errors="coerce").fillna(-1)
    usable = usable.sort_values(
        ["patient_id", "mri_date", "_qc_rank", "run_date", "_imageuid_num"]
    )
    exact_duplicate_mask = usable.duplicated(["patient_id", "mri_date"], keep="last")
    if exact_duplicate_mask.any():
        exact_drops = usable.loc[exact_duplicate_mask, ["mri_source_row", "patient_id", "mri_date"]].copy()
        exact_drops["stage"] = "mri_deduplication"
        exact_drops["reason"] = "duplicate_patient_mri_date_selected_other_scan"
        exclusions = pd.concat([exclusions, exact_drops], ignore_index=True, sort=False)
    usable = usable.loc[~exact_duplicate_mask].copy()

    usable = usable.sort_values(["patient_id", "mri_date"]).copy()
    usable["_episode_cluster"] = (
        usable.groupby("patient_id", group_keys=False)
        .apply(lambda g: _assign_fixed_width_clusters(g, config.repeat_mri_window_days), include_groups=False)
        .sort_index()
    )
    selection_order = usable.sort_values(
        ["patient_id", "_episode_cluster", "_qc_rank", "run_date", "mri_date", "_imageuid_num"]
    )
    repeat_drop_mask = selection_order.duplicated(["patient_id", "_episode_cluster"], keep="last")
    if repeat_drop_mask.any():
        repeat_drops = selection_order.loc[
            repeat_drop_mask, ["mri_source_row", "patient_id", "mri_date"]
        ].copy()
        repeat_drops["stage"] = "mri_deduplication"
        repeat_drops["reason"] = f"repeat_mri_within_{config.repeat_mri_window_days}_days_selected_other_scan"
        exclusions = pd.concat([exclusions, repeat_drops], ignore_index=True, sort=False)
    usable = selection_order.loc[~repeat_drop_mask].copy()

    qc = mriqc.copy()
    qc["mri_date"] = pd.to_datetime(qc["StudyDate"], errors="coerce")
    qc["scanner_manufacturer"] = _normalize_manufacturer(qc["ScannerManufacturer"])
    qc["scanner_model"] = qc["ScannerModel"].astype("string").str.strip().replace("", pd.NA)
    qc["mriqc_field_strength"] = pd.to_numeric(qc["MagneticFieldStrength"], errors="coerce")
    qc = (
        qc.dropna(subset=["ParticipantID", "mri_date"])
        .sort_values(["ParticipantID", "mri_date"])
        .drop_duplicates(["ParticipantID", "mri_date"], keep="last")
    )
    usable = usable.merge(
        qc[["ParticipantID", "mri_date", "scanner_manufacturer", "scanner_model", "mriqc_field_strength"]],
        left_on=["patient_id", "mri_date"],
        right_on=["ParticipantID", "mri_date"],
        how="left",
    ).drop(columns=["ParticipantID"])

    usable["mri_field_strength_tesla"] = pd.to_numeric(
        usable["FIELD_STRENGTH"].astype("string").str.upper().str.replace("TESLA", "", regex=False).str.replace("T", "", regex=False),
        errors="coerce",
    )
    usable["mri_field_strength_tesla"] = usable["mri_field_strength_tesla"].fillna(
        usable["mriqc_field_strength"]
    )
    usable = usable.merge(participants, on="patient_id", how="left")
    usable["age"] = usable["baseline_age"] + (
        usable["mri_date"] - usable["baseline_date"]
    ).dt.days / 365.2425
    age_bad = usable["age"].isna() | ~usable["age"].between(
        config.minimum_age_years, config.maximum_age_years
    )
    if age_bad.any():
        age_drops = usable.loc[age_bad, ["mri_source_row", "patient_id", "mri_date"]].copy()
        age_drops["stage"] = "mri_age"
        age_drops["reason"] = "missing_or_invalid_age_at_mri"
        exclusions = pd.concat([exclusions, age_drops], ignore_index=True, sort=False)
        usable = usable.loc[~age_bad].copy()

    usable = usable.sort_values(["patient_id", "mri_date", "IMAGEUID"]).reset_index(drop=True)
    usable["mri_anchor_id"] = "MRI-" + usable.index.astype(str).str.zfill(6)
    keep = [
        "mri_anchor_id", "patient_id", "mri_date", "phase", "VISCODE", "VISCODE2",
        "IMAGEUID", "FSVER", "run_date", "mri_qc_status", "OVERALLQC",
        "mri_field_strength_tesla", "scanner_manufacturer", "scanner_model",
        "intracranial_volume", *MRI_STATE_FEATURES, "n_cortical_regions_used", "age",
        "baseline_date", "baseline_age", "sex", "apoe4", "education_years",
    ]
    return usable[keep].copy(), exclusions


def build_pet_events(amyloid_pet: pd.DataFrame, config: PipelineConfig):
    df = amyloid_pet.copy()
    df["pet_date"] = pd.to_datetime(df["SCANDATE"], errors="coerce")
    df["process_date"] = pd.to_datetime(df["PROCESSDATE"], errors="coerce")
    df["centiloids"] = pd.to_numeric(df["CENTILOIDS"], errors="coerce")
    df["qc_flag_num"] = pd.to_numeric(df["qc_flag"], errors="coerce")
    df["amyloid_status"] = pd.to_numeric(df["AMYLOID_STATUS"], errors="coerce")
    df["pet_source_row"] = np.arange(len(df))
    reasons = {
        "missing_patient_id": df["PTID"].isna(),
        "missing_or_invalid_pet_date": df["pet_date"].isna(),
        "missing_centiloids": df["centiloids"].isna(),
        "pet_qc_not_accepted": ~df["qc_flag_num"].isin(config.pet_qc_allowed),
    }
    exclusions = _exclusion_rows(df, "pet_qc", "pet_source_row", reasons)
    reject = pd.concat(reasons, axis=1).any(axis=1)
    usable = df.loc[~reject].copy()
    usable = usable.sort_values(["PTID", "pet_date", "process_date", "LONIUID"])
    duplicate_mask = usable.duplicated(["PTID", "pet_date", "TRACER", "centiloids"], keep="last")
    if duplicate_mask.any():
        drops = usable.loc[duplicate_mask, ["pet_source_row", "PTID", "pet_date"]].rename(
            columns={"PTID": "patient_id"}
        )
        drops["stage"] = "pet_deduplication"
        drops["reason"] = "exact_duplicate_pet_record"
        exclusions = pd.concat([exclusions, drops], ignore_index=True, sort=False)
    usable = usable.loc[~duplicate_mask].rename(columns={"PTID": "patient_id"}).reset_index(drop=True)
    usable["pet_event_id"] = "PET-" + usable.index.astype(str).str.zfill(6)
    keep = [
        "pet_event_id", "patient_id", "pet_date", "VISCODE", "VISCODE2", "LONIUID",
        "TRACER", "centiloids", "amyloid_status", "qc_flag_num", "process_date",
    ]
    return usable[keep].copy(), exclusions


def _closest_event(group: pd.DataFrame, date_col: str, anchor_date: pd.Timestamp, window: int):
    if group is None or group.empty:
        return None
    candidates = group.copy()
    candidates["_delta"] = (candidates[date_col] - anchor_date).dt.days
    candidates = candidates[candidates["_delta"].abs() <= window].copy()
    if candidates.empty:
        return None
    candidates["_abs_delta"] = candidates["_delta"].abs()
    return candidates.sort_values(["_abs_delta", date_col]).iloc[0]


def build_baseline_episodes(
    participants: pd.DataFrame,
    mri_events: pd.DataFrame,
    cognitive_events: pd.DataFrame,
    pet_events: pd.DataFrame | None,
    config: PipelineConfig,
):
    complete_cog = cognitive_events[cognitive_events["complete_cognitive_package"]].copy()
    mri_groups = {pid: group for pid, group in mri_events.groupby("patient_id")}
    cog_groups = {pid: group for pid, group in complete_cog.groupby("patient_id")}
    pet_groups = (
        {pid: group for pid, group in pet_events.groupby("patient_id")}
        if config.include_amyloid and pet_events is not None
        else {}
    )
    cognitive_all_groups = {pid: group for pid, group in cognitive_events.groupby("patient_id")}

    rows = []
    exclusions = []
    required_static = ["baseline_date", "baseline_age", "sex", "apoe4", "education_years"]
    for participant in participants.itertuples(index=False):
        pid = participant.patient_id
        static_missing = [col for col in required_static if pd.isna(getattr(participant, col))]
        if static_missing:
            exclusions.append(
                {
                    "patient_id": pid,
                    "stage": "baseline_eligibility",
                    "reason": "missing_static_covariates:" + ",".join(static_missing),
                }
            )
            continue
        patient_mri = mri_groups.get(pid)
        patient_cog = cog_groups.get(pid)
        patient_pet = pet_groups.get(pid) if config.include_amyloid else None
        if patient_mri is None or patient_mri.empty:
            exclusions.append({"patient_id": pid, "stage": "baseline_eligibility", "reason": "no_usable_mri"})
            continue
        if patient_cog is None or patient_cog.empty:
            exclusions.append({"patient_id": pid, "stage": "baseline_eligibility", "reason": "no_complete_cognitive_package"})
            continue
        if config.include_amyloid and (patient_pet is None or patient_pet.empty):
            exclusions.append({"patient_id": pid, "stage": "baseline_eligibility", "reason": "no_accepted_amyloid_pet"})
            continue

        candidates = []
        for _, mri in patient_mri.sort_values("mri_date").iterrows():
            cog = _closest_event(patient_cog, "event_date", mri["mri_date"], config.cognitive_window_days)
            pet = (
                _closest_event(patient_pet, "pet_date", mri["mri_date"], config.pet_window_days)
                if config.include_amyloid else None
            )
            if cog is None or (config.include_amyloid and pet is None):
                continue
            source_dates = [mri["mri_date"], cog["event_date"]]
            if config.include_amyloid:
                source_dates.append(pet["pet_date"])
            cutoff = max(source_dates)
            cog_delta = int((cog["event_date"] - mri["mri_date"]).days)
            pet_delta = (
                int((pet["pet_date"] - mri["mri_date"]).days)
                if config.include_amyloid else 0
            )
            candidates.append(
                {
                    "cutoff": cutoff,
                    "total_abs_delta": abs(cog_delta) + abs(pet_delta),
                    "cog_abs_delta": abs(cog_delta),
                    "pet_abs_delta": abs(pet_delta),
                    "mri": mri,
                    "cog": cog,
                    "pet": pet,
                    "cog_delta": cog_delta,
                    "pet_delta": pet_delta,
                }
            )
        if not candidates:
            has_cog_window = any(
                _closest_event(patient_cog, "event_date", date, config.cognitive_window_days) is not None
                for date in patient_mri["mri_date"]
            )
            has_pet_window = (
                any(
                    _closest_event(patient_pet, "pet_date", date, config.pet_window_days) is not None
                    for date in patient_mri["mri_date"]
                )
                if config.include_amyloid else True
            )
            reason = (
                "no_baseline_episode_with_both_windows"
                if config.include_amyloid else "no_baseline_episode_with_cognitive_window"
            )
            if not has_cog_window:
                reason += ":cognition"
            if not has_pet_window:
                reason += ":pet"
            exclusions.append({"patient_id": pid, "stage": "baseline_eligibility", "reason": reason})
            continue

        selected = sorted(
            candidates,
            key=lambda x: (
                x["cutoff"], x["total_abs_delta"], x["pet_abs_delta"],
                x["cog_abs_delta"], -x["mri"]["mri_date"].value,
            ),
        )[0]
        mri, cog, pet = selected["mri"], selected["cog"], selected["pet"]
        future_mri_count = int((patient_mri["mri_date"] > selected["cutoff"]).sum())
        patient_cognitive_all = cognitive_all_groups.get(pid)
        future_cognitive_count = (
            int(
                (
                    (patient_cognitive_all["event_date"] > selected["cutoff"])
                    & patient_cognitive_all["n_cognitive_available"].gt(0)
                ).sum()
            )
            if patient_cognitive_all is not None else 0
        )
        if future_mri_count + future_cognitive_count == 0:
            exclusions.append(
                {"patient_id": pid, "stage": "baseline_eligibility", "reason": "no_future_observed_state"}
            )
            continue

        row = {
            "patient_id": pid,
            "baseline_state_date": mri["mri_date"],
            "baseline_information_cutoff": selected["cutoff"],
            "baseline_mri_anchor_id": mri["mri_anchor_id"],
            "baseline_cognitive_event_id": cog["cognitive_event_id"],
            "baseline_cognitive_date": cog["event_date"],
            "baseline_cognitive_delta_days": selected["cog_delta"],
            "baseline_intracranial_volume": mri["intracranial_volume"],
            "baseline_age": mri["age"],
            "sex": participant.sex,
            "apoe4": participant.apoe4,
            "education_years": participant.education_years,
            "phase": mri["phase"],
            "FSVER": mri["FSVER"],
            "mri_field_strength_tesla": mri["mri_field_strength_tesla"],
            "scanner_manufacturer": mri["scanner_manufacturer"],
            "scanner_model": mri["scanner_model"],
            "n_future_mri_events": future_mri_count,
            "n_future_cognitive_events": future_cognitive_count,
        }
        if config.include_amyloid:
            row.update(
                {
                    "baseline_pet_event_id": pet["pet_event_id"],
                    "baseline_pet_date": pet["pet_date"],
                    "baseline_pet_delta_days": selected["pet_delta"],
                    "baseline_amyloid_centiloids": pet["centiloids"],
                    "baseline_amyloid_status": pet["amyloid_status"],
                    "baseline_amyloid_tracer": pet["TRACER"],
                }
            )
        for feature in MRI_STATE_FEATURES:
            row[feature] = mri[feature]
        for feature in COGNITIVE_STATE_FEATURES:
            row[feature] = cog[feature]
        rows.append(row)

    baseline = pd.DataFrame(rows)
    if baseline.empty:
        raise ValueError("No participants satisfied the baseline episode rules")
    if baseline["patient_id"].duplicated().any():
        raise RuntimeError("Baseline construction produced multiple episodes for a patient")
    required_features = STATE_FEATURES + config.conditioning_features
    if baseline[required_features].isna().any().any():
        missing = baseline[required_features].isna().sum()
        raise RuntimeError(f"Baseline episodes are incomplete: {missing[missing > 0].to_dict()}")
    return baseline.sort_values("patient_id").reset_index(drop=True), pd.DataFrame(exclusions)


def _allocate_counts(n: int, fractions: dict[str, float]) -> dict[str, int]:
    raw = {name: n * fraction for name, fraction in fractions.items()}
    counts = {name: int(np.floor(value)) for name, value in raw.items()}
    remainder = n - sum(counts.values())
    order = sorted(fractions, key=lambda name: (raw[name] - counts[name], fractions[name]), reverse=True)
    for name in order[:remainder]:
        counts[name] += 1
    return counts


def create_or_load_split_manifest(baseline: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    if not np.isclose(sum(config.fractions.values()), 1.0):
        raise ValueError(f"Split fractions must sum to one: {config.fractions}")
    path = config.output_dir / "split_manifest.csv"
    current_patients = set(baseline["patient_id"])
    if path.exists() and not config.regenerate_split:
        existing = pd.read_csv(path)
        require_columns(existing, ["patient_id", "split"], "existing split manifest")
        if set(existing["patient_id"]) != current_patients:
            added = sorted(current_patients - set(existing["patient_id"]))[:10]
            removed = sorted(set(existing["patient_id"]) - current_patients)[:10]
            raise RuntimeError(
                "Eligible patient roster changed but regenerate_split=False. "
                f"Example added={added}, removed={removed}."
            )
        manifest = baseline.merge(existing[["patient_id", "split"]], on="patient_id", how="left")
    else:
        manifest = baseline.copy()
        diagnosis_stratum = manifest["diagnosis"].map({0.0: "CN", 1.0: "MCI", 2.0: "DEM"})
        if config.include_amyloid:
            amyloid_stratum = manifest["baseline_amyloid_status"].map(
                {0.0: "A-", 1.0: "A+"}
            ).fillna("A?")
            manifest["stratum"] = (
                diagnosis_stratum + "|" + amyloid_stratum + "|" + manifest["sex"].astype(str)
            )
        else:
            manifest["stratum"] = diagnosis_stratum + "|" + manifest["sex"].astype(str)
        manifest["split"] = pd.NA
        rng = np.random.default_rng(config.split_seed)
        for _, group in manifest.groupby("stratum", sort=True):
            ids = group["patient_id"].to_numpy().copy()
            rng.shuffle(ids)
            counts = _allocate_counts(len(ids), config.fractions)
            cursor = 0
            for split_name in ["train", "validation", "test"]:
                selected = set(ids[cursor:cursor + counts[split_name]])
                manifest.loc[manifest["patient_id"].isin(selected), "split"] = split_name
                cursor += counts[split_name]
        # The stratum only guides the assignment above. Dropping it makes a first
        # build write the same split_manifest.csv as every later build, which
        # reloads only patient_id and split; trained runs record its hash.
        manifest = manifest.drop(columns="stratum")

    if manifest["split"].isna().any() or ~manifest["split"].isin(config.fractions).all():
        raise RuntimeError("Split assignment is incomplete or invalid")
    split_sets = {
        name: set(manifest.loc[manifest["split"] == name, "patient_id"])
        for name in config.fractions
    }
    for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        if split_sets[left] & split_sets[right]:
            raise RuntimeError(f"Patient overlap detected between {left} and {right}")
    return manifest.sort_values(["split", "patient_id"]).reset_index(drop=True)


def _monotone_one_to_one_matches(
    anchors: pd.DataFrame,
    sources: pd.DataFrame,
    anchor_date_col: str,
    source_date_col: str,
    window_days: int,
) -> list[tuple[int, int, int]]:
    """Maximize match count, then minimize total absolute time difference."""
    anchors = anchors.sort_values(anchor_date_col).reset_index(drop=True)
    sources = sources.sort_values(source_date_col).reset_index(drop=True)
    n, m = len(anchors), len(sources)
    # score=(number matched, negative total absolute delta, negative future-source count)
    scores = [[(-10**9, -10**18, -10**9) for _ in range(m + 1)] for _ in range(n + 1)]
    actions = [[None for _ in range(m + 1)] for _ in range(n + 1)]
    scores[0][0] = (0, 0, 0)

    def update(i2, j2, score, action):
        if score > scores[i2][j2]:
            scores[i2][j2] = score
            actions[i2][j2] = action

    for i in range(n + 1):
        for j in range(m + 1):
            current = scores[i][j]
            if current[0] < 0:
                continue
            if i < n:
                update(i + 1, j, current, (i, j, "skip_anchor"))
            if j < m:
                update(i, j + 1, current, (i, j, "skip_source"))
            if i < n and j < m:
                delta = int((sources.loc[j, source_date_col] - anchors.loc[i, anchor_date_col]).days)
                if abs(delta) <= window_days:
                    match_score = (
                        current[0] + 1,
                        current[1] - abs(delta),
                        current[2] - int(delta > 0),
                    )
                    update(i + 1, j + 1, match_score, (i, j, "match"))

    i, j = n, m
    matches = []
    while i > 0 or j > 0:
        action = actions[i][j]
        if action is None:
            break
        prev_i, prev_j, kind = action
        if kind == "match":
            delta = int((sources.loc[prev_j, source_date_col] - anchors.loc[prev_i, anchor_date_col]).days)
            matches.append((prev_i, prev_j, delta))
        i, j = prev_i, prev_j
    return list(reversed(matches))


def build_aligned_states(
    split_name: str,
    manifest: pd.DataFrame,
    mri_events: pd.DataFrame,
    cognitive_events: pd.DataFrame,
    config: PipelineConfig,
):
    patients = manifest.loc[manifest["split"] == split_name].copy()
    complete_cog = cognitive_events[cognitive_events["complete_cognitive_package"]].copy()
    mri_groups = {pid: group for pid, group in mri_events.groupby("patient_id")}
    cog_groups = {pid: group for pid, group in complete_cog.groupby("patient_id")}
    rows = []
    links = []
    overlap_drops = []

    for baseline in patients.itertuples(index=False):
        base_row = {
            "patient_id": baseline.patient_id,
            "split": split_name,
            "state_date": baseline.baseline_state_date,
            "information_date": baseline.baseline_information_cutoff,
            "mri_anchor_id": baseline.baseline_mri_anchor_id,
            "cognitive_event_id": baseline.baseline_cognitive_event_id,
            "mri_date": baseline.baseline_state_date,
            "cognitive_date": baseline.baseline_cognitive_date,
            "cognitive_delta_days": baseline.baseline_cognitive_delta_days,
            "is_baseline": 1,
            "age": baseline.baseline_age,
        }
        for feature in STATE_FEATURES + config.conditioning_features:
            base_row[feature] = getattr(baseline, feature)
        rows.append(base_row)

        patient_mri = mri_groups.get(baseline.patient_id, pd.DataFrame())
        patient_cog = cog_groups.get(baseline.patient_id, pd.DataFrame())
        if patient_mri.empty or patient_cog.empty:
            continue
        future_mri = patient_mri[
            (patient_mri["mri_date"] > baseline.baseline_information_cutoff)
            & (patient_mri["mri_anchor_id"] != baseline.baseline_mri_anchor_id)
        ].sort_values("mri_date")
        future_cog = patient_cog[
            (patient_cog["event_date"] > baseline.baseline_information_cutoff)
            & (patient_cog["cognitive_event_id"] != baseline.baseline_cognitive_event_id)
        ].sort_values("event_date")
        if future_mri.empty or future_cog.empty:
            continue

        anchors = future_mri.reset_index(drop=True)
        sources = future_cog.reset_index(drop=True)
        matches = _monotone_one_to_one_matches(
            anchors, sources, "mri_date", "event_date", config.cognitive_window_days
        )
        previous_information_date = baseline.baseline_information_cutoff
        for mri_pos, cog_pos, delta in matches:
            mri = anchors.loc[mri_pos]
            cog = sources.loc[cog_pos]
            information_date = max(mri["mri_date"], cog["event_date"])
            if mri["mri_date"] <= previous_information_date:
                overlap_drops.append(
                    {
                        "patient_id": baseline.patient_id,
                        "mri_anchor_id": mri["mri_anchor_id"],
                        "cognitive_event_id": cog["cognitive_event_id"],
                        "stage": f"{split_name}_alignment",
                        "reason": "mri_target_not_after_previous_information_date",
                    }
                )
                continue
            row = {
                "patient_id": baseline.patient_id,
                "split": split_name,
                "state_date": mri["mri_date"],
                "information_date": information_date,
                "mri_anchor_id": mri["mri_anchor_id"],
                "cognitive_event_id": cog["cognitive_event_id"],
                "mri_date": mri["mri_date"],
                "cognitive_date": cog["event_date"],
                "cognitive_delta_days": delta,
                "is_baseline": 0,
                "age": mri["age"],
            }
            for feature in MRI_STATE_FEATURES:
                row[feature] = mri[feature]
            for feature in COGNITIVE_STATE_FEATURES:
                row[feature] = cog[feature]
            for feature in config.conditioning_features:
                row[feature] = getattr(baseline, feature)
            rows.append(row)
            links.append(
                {
                    "patient_id": baseline.patient_id,
                    "split": split_name,
                    "mri_anchor_id": mri["mri_anchor_id"],
                    "mri_date": mri["mri_date"],
                    "cognitive_event_id": cog["cognitive_event_id"],
                    "cognitive_date": cog["event_date"],
                    "delta_days": delta,
                    "link_type": "future_training_or_validation_alignment",
                }
            )
            previous_information_date = information_date

    states = pd.DataFrame(rows).sort_values(["patient_id", "state_date"]).reset_index(drop=True)
    states["state_index"] = states.groupby("patient_id").cumcount()
    required_features = STATE_FEATURES + config.conditioning_features
    if states[required_features].isna().any().any():
        missing = states[required_features].isna().sum()
        raise RuntimeError(f"{split_name} aligned states are incomplete: {missing[missing > 0].to_dict()}")
    if states["cognitive_event_id"].duplicated().any():
        duplicated = states.loc[states["cognitive_event_id"].duplicated(False), "cognitive_event_id"].tolist()[:10]
        raise RuntimeError(f"Cognitive source reuse detected in {split_name}: {duplicated}")
    return states, pd.DataFrame(links), pd.DataFrame(overlap_drops)


def make_consecutive_pairs(states: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    states = states.sort_values(["patient_id", "state_date"]).copy()
    parts = []
    for patient_id, group in states.groupby("patient_id", sort=False):
        group = group.reset_index(drop=True)
        for idx in range(1, len(group)):
            previous = group.iloc[idx - 1]
            current = group.iloc[idx]
            if current["state_date"] <= previous["information_date"]:
                raise RuntimeError(
                    f"Overlapping transition for {patient_id}: target {current['state_date']} "
                    f"is not after prior information date {previous['information_date']}"
                )
            row = {
                "patient_id": patient_id,
                "split": current["split"],
                "previous_state_date": previous["state_date"],
                "previous_information_date": previous["information_date"],
                "current_state_date": current["state_date"],
                "current_information_date": current["information_date"],
                "delta_days": int((current["state_date"] - previous["state_date"]).days),
                "previous_age": previous["age"],
                "current_age": current["age"],
            }
            for feature in STATE_FEATURES:
                row[f"previous_{feature}"] = previous[feature]
                row[f"current_{feature}"] = current[feature]
            for feature in config.conditioning_features:
                row[feature] = current[feature]
            parts.append(row)
    return pd.DataFrame(parts)


def build_rollout_events(
    split_name: str,
    manifest: pd.DataFrame,
    mri_events: pd.DataFrame,
    cognitive_events: pd.DataFrame,
    config: PipelineConfig,
) -> pd.DataFrame:
    baseline = manifest.loc[manifest["split"] == split_name].copy()
    allowed = set(baseline["patient_id"])
    cutoff_map = baseline.set_index("patient_id")["baseline_information_cutoff"]

    mri = mri_events[mri_events["patient_id"].isin(allowed)].copy()
    mri["cutoff"] = mri["patient_id"].map(cutoff_map)
    mri = mri[mri["mri_date"] > mri["cutoff"]].copy()
    mri_frame = mri[["patient_id", "mri_date", "age", *MRI_STATE_FEATURES, "mri_anchor_id"]].rename(
        columns={"mri_date": "event_date"}
    )
    for feature in COGNITIVE_STATE_FEATURES:
        mri_frame[feature] = np.nan
    mri_frame["cognitive_event_id"] = pd.NA

    cog = cognitive_events[cognitive_events["patient_id"].isin(allowed)].copy()
    cog["cutoff"] = cog["patient_id"].map(cutoff_map)
    cog = cog[cog["event_date"] > cog["cutoff"]].copy()
    cog_frame = cog[["patient_id", "event_date", *COGNITIVE_STATE_FEATURES, "cognitive_event_id"]].copy()
    for feature in MRI_STATE_FEATURES:
        cog_frame[feature] = np.nan
    cog_frame["mri_anchor_id"] = pd.NA
    cog_frame["age"] = np.nan

    combined = pd.concat([mri_frame, cog_frame], ignore_index=True, sort=False)

    def aggregate_event(group: pd.DataFrame) -> pd.Series:
        row = {}
        for col in ["age", *STATE_FEATURES, "mri_anchor_id", "cognitive_event_id"]:
            row[col] = _first_nonmissing(group[col])
        return pd.Series(row)

    events = (
        combined.groupby(["patient_id", "event_date"], as_index=False)
        .apply(aggregate_event, include_groups=False)
        .reset_index(drop=True)
    )
    events = events.merge(
        baseline[
            [
                "patient_id", "baseline_state_date", "baseline_information_cutoff",
                *config.conditioning_features,
            ]
        ],
        on="patient_id",
        how="left",
    )
    missing_age = events["age"].isna()
    if missing_age.any():
        # Age at cognitive-only target dates advances from the MRI-anchored baseline age.
        baseline_age = baseline.set_index("patient_id")["baseline_age"]
        events.loc[missing_age, "age"] = (
            events.loc[missing_age, "patient_id"].map(baseline_age)
            + (
                events.loc[missing_age, "event_date"]
                - events.loc[missing_age, "baseline_state_date"]
            ).dt.days / 365.2425
        )
    for feature in STATE_FEATURES:
        events[f"observed_{feature}"] = events[feature].notna().astype(int)
    mask_cols = [f"observed_{feature}" for feature in STATE_FEATURES]
    events = events[events[mask_cols].sum(axis=1) > 0].copy()
    events["days_since_baseline_state"] = (
        events["event_date"] - events["baseline_state_date"]
    ).dt.days
    events["days_since_information_cutoff"] = (
        events["event_date"] - events["baseline_information_cutoff"]
    ).dt.days
    if (events["days_since_information_cutoff"] <= 0).any():
        raise RuntimeError(f"{split_name} rollout contains targets at/before the information cutoff")
    events["split"] = split_name
    events = events.sort_values(["patient_id", "event_date"]).reset_index(drop=True)
    events["event_index"] = events.groupby("patient_id").cumcount() + 1
    events["rollout_event_id"] = split_name.upper() + "-EVENT-" + events.index.astype(str).str.zfill(6)
    return events


def build_baseline_links(manifest: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    links = []
    for row in manifest.itertuples(index=False):
        sources = [
            ("MRI", row.baseline_mri_anchor_id, row.baseline_state_date, 0),
            ("cognition", row.baseline_cognitive_event_id, row.baseline_cognitive_date, row.baseline_cognitive_delta_days),
        ]
        if config.include_amyloid:
            sources.append(
                ("amyloid_PET", row.baseline_pet_event_id, row.baseline_pet_date, row.baseline_pet_delta_days)
            )
        for modality, event_id, source_date, delta in sources:
            links.append(
                {
                    "patient_id": row.patient_id,
                    "split": row.split,
                    "link_type": "baseline_episode",
                    "modality": modality,
                    "source_event_id": event_id,
                    "source_date": source_date,
                    "anchor_date": row.baseline_state_date,
                    "information_cutoff": row.baseline_information_cutoff,
                    "delta_days_from_mri": delta,
                }
            )
    return pd.DataFrame(links)


def _split_summary(manifest: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    rows = []
    for split, group in manifest.groupby("split"):
        row = {
            "split": split,
            "patients": group["patient_id"].nunique(),
            "female_percent": 100 * group["sex"].eq("Female").mean(),
            "baseline_CN_percent": 100 * group["diagnosis"].eq(0).mean(),
            "baseline_MCI_percent": 100 * group["diagnosis"].eq(1).mean(),
            "baseline_dementia_percent": 100 * group["diagnosis"].eq(2).mean(),
            "median_future_mri_events": group["n_future_mri_events"].median(),
            "median_future_cognitive_events": group["n_future_cognitive_events"].median(),
        }
        if config.include_amyloid:
            row["amyloid_positive_percent"] = 100 * group["baseline_amyloid_status"].eq(1).mean()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("split")


def build_quality_checks(
    manifest: pd.DataFrame,
    train_states: pd.DataFrame,
    validation_states: pd.DataFrame,
    train_pairs: pd.DataFrame,
    validation_pairs: pd.DataFrame,
    validation_rollout: pd.DataFrame,
    test_rollout: pd.DataFrame,
    config: PipelineConfig,
) -> pd.DataFrame:
    """Return the executable data contract; every check is fatal if it fails."""
    checks: list[dict[str, object]] = []

    def add(check_id: str, passed: bool, observed, expected: str) -> None:
        checks.append(
            {
                "check_id": check_id,
                "passed": bool(passed),
                "observed": observed,
                "expected": expected,
                "severity": "error",
            }
        )

    add(
        "one_baseline_episode_per_patient",
        not manifest["patient_id"].duplicated().any(),
        int(manifest["patient_id"].duplicated().sum()),
        "0 duplicate patient IDs",
    )
    required_features = STATE_FEATURES + config.conditioning_features
    missing_baseline = int(manifest[required_features].isna().sum().sum())
    add("baseline_complete", missing_baseline == 0, missing_baseline, "0 missing required values")
    cognitive_gap = manifest["baseline_cognitive_delta_days"].abs()
    add(
        "baseline_cognition_within_window",
        cognitive_gap.le(config.cognitive_window_days).all(),
        int(cognitive_gap.max()),
        f"maximum <= {config.cognitive_window_days} days",
    )
    cutoff_source_columns = ["baseline_state_date", "baseline_cognitive_date"]
    if config.include_amyloid:
        pet_gap = manifest["baseline_pet_delta_days"].abs()
        add(
            "baseline_pet_within_window",
            pet_gap.le(config.pet_window_days).all(),
            int(pet_gap.max()),
            f"maximum <= {config.pet_window_days} days",
        )
        cutoff_source_columns.append("baseline_pet_date")
    expected_cutoff = manifest[cutoff_source_columns].max(axis=1)
    cutoff_mismatches = int((manifest["baseline_information_cutoff"] != expected_cutoff).sum())
    add(
        "baseline_information_cutoff_is_latest_source_date",
        cutoff_mismatches == 0,
        cutoff_mismatches,
        "0 mismatches",
    )

    split_sets = {
        name: set(manifest.loc[manifest["split"] == name, "patient_id"])
        for name in config.fractions
    }
    overlap = sum(
        len(split_sets[left] & split_sets[right])
        for left, right in [
            ("train", "validation"), ("train", "test"), ("validation", "test")
        ]
    )
    add("patient_splits_disjoint", overlap == 0, overlap, "0 overlapping patient IDs")
    observed_fractions = manifest["split"].value_counts(normalize=True)
    max_fraction_error = max(
        abs(float(observed_fractions.get(name, 0.0)) - fraction)
        for name, fraction in config.fractions.items()
    )
    add(
        "split_fraction_tolerance",
        max_fraction_error <= 0.01,
        round(max_fraction_error, 6),
        "maximum absolute error <= 0.01",
    )

    for split_name, states, pairs in [
        ("train", train_states, train_pairs),
        ("validation", validation_states, validation_pairs),
    ]:
        missing_state = int(states[required_features].isna().sum().sum())
        add(
            f"{split_name}_aligned_states_complete",
            missing_state == 0,
            missing_state,
            "0 missing required values",
        )
        for source_col in ["mri_anchor_id", "cognitive_event_id"]:
            reused = int(states[source_col].duplicated().sum())
            add(
                f"{split_name}_{source_col}_not_reused",
                reused == 0,
                reused,
                "0 reused source event IDs",
            )
        nonpositive_pairs = int((pairs["delta_days"] <= 0).sum()) if len(pairs) else 0
        add(
            f"{split_name}_pair_time_strictly_increases",
            nonpositive_pairs == 0,
            nonpositive_pairs,
            "0 non-positive transition intervals",
        )
        wrong_split = int((pairs["split"] != split_name).sum()) if len(pairs) else 0
        add(
            f"{split_name}_pair_membership",
            wrong_split == 0,
            wrong_split,
            "0 transitions assigned to another split",
        )

    for split_name, events in [
        ("validation", validation_rollout), ("test", test_rollout)
    ]:
        late_failures = int((events["days_since_information_cutoff"] <= 0).sum())
        add(
            f"{split_name}_rollout_after_baseline_cutoff",
            late_failures == 0,
            late_failures,
            "0 events at or before the information cutoff",
        )
        mask_cols = [f"observed_{feature}" for feature in STATE_FEATURES]
        empty_events = int((events[mask_cols].sum(axis=1) == 0).sum())
        add(
            f"{split_name}_rollout_has_observations",
            empty_events == 0,
            empty_events,
            "0 empty events",
        )
        payload_mask_mismatches = sum(
            int((events[feature].notna() != events[f"observed_{feature}"].eq(1)).sum())
            for feature in STATE_FEATURES
        )
        add(
            f"{split_name}_rollout_masks_match_payload",
            payload_mask_mismatches == 0,
            payload_mask_mismatches,
            "0 payload/mask mismatches",
        )
        invalid_age = int(
            (events["age"].isna() | ~events["age"].between(
                config.minimum_age_years, config.maximum_age_years
            )).sum()
        )
        add(
            f"{split_name}_rollout_age_valid",
            invalid_age == 0,
            invalid_age,
            "0 missing or out-of-range ages",
        )

    output_columns = set().union(
        manifest.columns,
        train_states.columns,
        validation_states.columns,
        train_pairs.columns,
        validation_pairs.columns,
        validation_rollout.columns,
        test_rollout.columns,
    )
    medication_columns = sorted(
        col for col in output_columns
        if "medication" in col.lower() or col.upper().startswith("RX")
    )
    add(
        "medication_excluded",
        not medication_columns,
        " | ".join(medication_columns),
        "no medication columns",
    )
    future_pet_columns = sorted(
        col for col in set(validation_rollout.columns) | set(test_rollout.columns)
        if col in {"pet_event_id", "pet_date", "centiloids", "amyloid_status"}
    )
    add(
        "future_pet_not_used_as_state_or_target",
        not future_pet_columns,
        " | ".join(future_pet_columns),
        "no longitudinal PET payload columns",
    )
    if not config.include_amyloid:
        amyloid_columns = sorted(
            col for col in output_columns
            if "amyloid" in col.lower() or "centiloid" in col.lower()
            or col.lower().startswith("baseline_pet")
        )
        add(
            "amyloid_completely_excluded",
            not amyloid_columns,
            " | ".join(amyloid_columns),
            "no amyloid/PET-derived columns",
        )

    result = pd.DataFrame(checks)
    failures = result.loc[~result["passed"]]
    if not failures.empty:
        details = failures[["check_id", "observed", "expected"]].to_dict("records")
        raise RuntimeError(f"Preprocessing quality checks failed: {details}")
    return result


def run_pipeline(config: PipelineConfig) -> dict[str, object]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    sources, inventory = load_sources(config)
    participants, static_conflicts = build_participants(sources["adnimerge"], config)
    cognitive, cognitive_exclusions, diagnosis_conflicts = build_cognitive_events(
        sources["adnimerge"], sources["dxsum"]
    )
    mri, mri_exclusions = build_mri_events(
        sources["freesurfer"], sources["mriqc"], participants, config
    )
    if config.include_amyloid:
        pet, pet_exclusions = build_pet_events(sources["amyloid_pet"], config)
    else:
        pet = None
        pet_exclusions = pd.DataFrame()
    baseline, baseline_exclusions = build_baseline_episodes(
        participants, mri, cognitive, pet, config
    )
    manifest = create_or_load_split_manifest(baseline, config)

    train_states, train_links, train_overlap_drops = build_aligned_states(
        "train", manifest, mri, cognitive, config
    )
    validation_states, validation_links, validation_overlap_drops = build_aligned_states(
        "validation", manifest, mri, cognitive, config
    )
    train_pairs = make_consecutive_pairs(train_states, config)
    validation_pairs = make_consecutive_pairs(validation_states, config)
    validation_rollout = build_rollout_events("validation", manifest, mri, cognitive, config)
    test_rollout = build_rollout_events("test", manifest, mri, cognitive, config)
    baseline_links = build_baseline_links(manifest, config)
    quality_checks = build_quality_checks(
        manifest,
        train_states,
        validation_states,
        train_pairs,
        validation_pairs,
        validation_rollout,
        test_rollout,
        config,
    )

    exclusion_ledger = pd.concat(
        [
            cognitive_exclusions, mri_exclusions, pet_exclusions, baseline_exclusions,
            train_overlap_drops, validation_overlap_drops,
        ],
        ignore_index=True,
        sort=False,
    )
    alignment_links = pd.concat([baseline_links, train_links, validation_links], ignore_index=True, sort=False)
    split_summary = _split_summary(manifest, config)

    artifacts = {
        "source_inventory": inventory,
        "participants": participants,
        "static_conflicts": static_conflicts,
        "diagnosis_conflicts": diagnosis_conflicts,
        "cognitive_events": cognitive,
        "mri_events": mri,
        "split_manifest": manifest,
        "exclusion_ledger": exclusion_ledger,
        "alignment_links": alignment_links,
        "train_aligned_states": train_states,
        "train_consecutive_pairs": train_pairs,
        "validation_aligned_states": validation_states,
        "validation_consecutive_pairs": validation_pairs,
        "validation_rollout_events": validation_rollout,
        "test_rollout_events": test_rollout,
        "split_summary": split_summary,
        "quality_checks": quality_checks,
    }
    if config.include_amyloid:
        artifacts["pet_events"] = pet

    for name, value in artifacts.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(config.output_dir / f"{name}.csv", index=False)

    report = {
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(config).items()
        },
        "counts": {
            "participants": len(participants),
            "usable_mri_events": len(mri),
            "cognitive_events": len(cognitive),
            "complete_cognitive_events": int(cognitive["complete_cognitive_package"].sum()),
            "accepted_pet_events": len(pet) if pet is not None else 0,
            "baseline_eligible_patients": len(manifest),
            "train_aligned_states": len(train_states),
            "train_consecutive_pairs": len(train_pairs),
            "validation_aligned_states": len(validation_states),
            "validation_consecutive_pairs": len(validation_pairs),
            "validation_rollout_events": len(validation_rollout),
            "test_rollout_events": len(test_rollout),
            "exclusion_ledger_rows": len(exclusion_ledger),
        },
        "split_counts": manifest["split"].value_counts().sort_index().to_dict(),
        "state_features": STATE_FEATURES,
        "conditioning_features": config.conditioning_features,
        "future_validation_and_test_alignment": False,
        "validation_auxiliary_alignment": True,
        "medication_included": False,
        "amyloid_included": config.include_amyloid,
        "amyloid_is_state": False,
        "icv_normalization_applied": False,
    }
    with (config.output_dir / "preprocessing_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)

    artifacts["report"] = report
    return artifacts


def print_pipeline_summary(artifacts: dict[str, object]) -> None:
    report = artifacts["report"]
    print("ADNI longitudinal preprocessing completed")
    print(json.dumps(report["counts"], indent=2))
    print("\nPatient split summary")
    print(artifacts["split_summary"].to_string(index=False))
    print(f"\nArtifacts saved under: {report['config']['output_dir']}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build the ADNI cohort: baseline episodes, the patient split, aligned "
            "training pairs and sparse validation/test rollout events."
        )
    )
    parser.add_argument("--project-root", default=None,
                        help="Repository root (default: search upwards from the current folder).")
    parser.add_argument("--output-dir", default=None,
                        help="Where to write the cohort (default: outputs/cohort).")
    parser.add_argument("--regenerate-split", action="store_true",
                        help="Rebuild split_manifest.csv even if one already exists.")
    args = parser.parse_args(argv)
    config = default_config(args.project_root, args.output_dir, regenerate_split=args.regenerate_split)
    print_pipeline_summary(run_pipeline(config))


if __name__ == "__main__":
    main()
