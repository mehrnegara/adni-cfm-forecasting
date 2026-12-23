"""Configuration for models trained on the ADNI cohort built by ``adni_cfm.cohort``.

Amyloid PET and intracranial volume are baseline conditioning variables. They
are intentionally absent from ``X_COLS`` so the model never forecasts them as
dynamic disease state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


COHORT_DIRNAME = "cohort"
OUTPUTS_DIRNAME = "outputs"
TRAIN_PAIRS_FILENAME = "train_consecutive_pairs.csv"
VALIDATION_PAIRS_FILENAME = "validation_consecutive_pairs.csv"
SPLIT_MANIFEST_FILENAME = "split_manifest.csv"
VALIDATION_EVENTS_FILENAME = "validation_rollout_events.csv"
TEST_EVENTS_FILENAME = "test_rollout_events.csv"
DEFAULT_EXPERIMENT_NAME = "adni_cfm"

LATERALIZED_X_COLS = [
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

BILATERAL_VOLUME_SOURCES = {
    "bilateral_hippocampal_volume": (
        "hippocampal_volume_left",
        "hippocampal_volume_right",
    ),
    "bilateral_lateral_ventricle_volume": (
        "left_lateral_ventricle",
        "right_lateral_ventricle",
    ),
}

BILATERAL_SUM_X_COLS = [
    "bilateral_hippocampal_volume",
    "bilateral_lateral_ventricle_volume",
    "weighted_cortical_thickness",
    "mmse",
    "adas13",
    "cdr_sb",
    "diagnosis",
]

# The library default is the lateralized representation; the training notebook
# selects bilateral_sum explicitly.
VOLUME_REPRESENTATION_PRESET = "lateralized"
X_COLS = list(LATERALIZED_X_COLS)

DIAGNOSIS_COL = "diagnosis"
AMYLOID_CONDITION_COL = "baseline_amyloid_centiloids"
ICV_CONDITION_COL = "baseline_intracranial_volume"
CONTINUOUS_X_COLS = [col for col in X_COLS if col != DIAGNOSIS_COL]

Y_CONTEXT_COLS = [
    "t_norm",
    "age_prev_norm",
    "sex_label",
    "apoe4",
    "education_years_norm",
    "baseline_amyloid_norm",
    "baseline_icv_norm",
]

SOFTPLUS_TRANSFORM_EPSILON = 1e-3
BOUNDED_LOGIT_TRANSFORM_EPSILON = 1e-4
TARGET_TRANSFORM_PRESET = "identity"
NOMINAL_ROLLOUT_STEP_DAYS = 365.25
SPLIT_LONG_ROLLOUT_GAPS = False
ROLLOUT_CONDITIONING_MODE = "autoregressive"
FUTURE_ROLLOUT_STEPS = 0


def x_cols_for_volume_representation(preset: str = VOLUME_REPRESENTATION_PRESET) -> list[str]:
    """Return the modeled state without mutating the cohort files."""

    preset = str(preset).strip().lower()
    if preset == "lateralized":
        return list(LATERALIZED_X_COLS)
    if preset == "bilateral_sum":
        return list(BILATERAL_SUM_X_COLS)
    raise ValueError("volume representation must be 'lateralized' or 'bilateral_sum'.")


def x_feature_transforms_for_preset(
    preset: str = TARGET_TRANSFORM_PRESET,
    epsilon: float = SOFTPLUS_TRANSFORM_EPSILON,
    bounded_epsilon: float = BOUNDED_LOGIT_TRANSFORM_EPSILON,
    x_cols: list[str] | None = None,
) -> dict[str, dict]:
    """Return featurewise state transforms; diagnosis remains categorical.

    ``domain_aware`` uses a positive-support transform for structural volumes
    and bounded logits for variables with an enforced finite support.  The
    cortical-thickness support is the accepted pipeline QC range, whereas the
    cognitive-score supports are their instrument ranges.
    """

    preset = str(preset).strip().lower()
    epsilon = float(epsilon)
    bounded_epsilon = float(bounded_epsilon)
    if preset in {"identity", "none", "raw"}:
        return {}
    if epsilon <= 0.0:
        raise ValueError("softplus epsilon must be positive.")
    if not 0.0 < bounded_epsilon < 0.5:
        raise ValueError("bounded-logit epsilon must lie strictly between 0 and 0.5.")
    active_x_cols = X_COLS if x_cols is None else list(x_cols)
    if preset == "softplus":
        return {
            col: {"name": "softplus_shift", "epsilon": epsilon, "clip_min": 0.0}
            for col in active_x_cols
            if col != DIAGNOSIS_COL
        }
    if preset not in {"domain_aware", "bounded"}:
        raise ValueError(
            "target transform preset must be 'domain_aware', 'softplus', or 'identity'."
        )

    volume_features = {
        "hippocampal_volume_left",
        "hippocampal_volume_right",
        "left_lateral_ventricle",
        "right_lateral_ventricle",
        *BILATERAL_VOLUME_SOURCES,
    }
    bounded_features = {
        # This support is the preprocessing QC acceptance range, not a formal
        # FreeSurfer instrument limit.
        "weighted_cortical_thickness": (0.5, 5.0),
        "mmse": (0.0, 30.0),
        "adas13": (0.0, 85.0),
        "cdr_sb": (0.0, 18.0),
    }
    transforms: dict[str, dict] = {}
    unknown = []
    for col in active_x_cols:
        if col == DIAGNOSIS_COL:
            continue
        if col in volume_features:
            transforms[col] = {
                "name": "softplus_shift",
                "epsilon": epsilon,
                "clip_min": 0.0,
            }
        elif col in bounded_features:
            lower, upper = bounded_features[col]
            transforms[col] = {
                "name": "bounded_logit",
                "lower": lower,
                "upper": upper,
                "epsilon": bounded_epsilon,
            }
        else:
            unknown.append(col)
    if unknown:
        raise ValueError(
            "domain_aware has no declared support rule for state feature(s): "
            f"{unknown}. Add an explicit rule rather than silently using identity."
        )
    return transforms


@dataclass
class ADNIConfig:
    """Feature and rollout settings for the frozen 70/15/15 patient split."""

    experiment_name: str = DEFAULT_EXPERIMENT_NAME
    x_cols: list[str] = field(default_factory=lambda: list(X_COLS))
    volume_representation: str = VOLUME_REPRESENTATION_PRESET
    y_context_cols: list[str] = field(default_factory=lambda: list(Y_CONTEXT_COLS))
    diagnosis_col: str = DIAGNOSIS_COL
    amyloid_condition_col: str = AMYLOID_CONDITION_COL
    icv_condition_col: str = ICV_CONDITION_COL
    n_samples: int = 200
    seed: int = 142
    split_long_rollout_gaps: bool = SPLIT_LONG_ROLLOUT_GAPS
    nominal_rollout_step_days: float = NOMINAL_ROLLOUT_STEP_DAYS
    rollout_conditioning_mode: str = ROLLOUT_CONDITIONING_MODE
    future_rollout_steps: int = FUTURE_ROLLOUT_STEPS
    future_step_days: float | None = None
    training_pair_mode: str = "consecutive"
    project_diagnosis_feedback: bool = True
    x_feature_transforms: dict[str, dict] = field(
        default_factory=lambda: x_feature_transforms_for_preset(TARGET_TRANSFORM_PRESET)
    )

    @property
    def n_dim_x(self) -> int:
        return len(self.x_cols)

    @property
    def n_dim_y(self) -> int:
        return self.n_dim_x + len(self.y_context_cols)

    @property
    def continuous_x_cols(self) -> list[str]:
        return [col for col in self.x_cols if col != self.diagnosis_col]


def discover_project_root(start: str | Path | None = None) -> Path:
    """Find the repository root: the folder whose ``outputs/cohort`` holds a built cohort."""

    current = Path.cwd().resolve() if start is None else Path(start).resolve()
    for candidate in [current, *current.parents]:
        cohort = candidate / OUTPUTS_DIRNAME / COHORT_DIRNAME
        if (cohort / SPLIT_MANIFEST_FILENAME).exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find {OUTPUTS_DIRNAME}/{COHORT_DIRNAME}/{SPLIT_MANIFEST_FILENAME} in "
        f"{current} or its parents. Build the cohort first: python -m adni_cfm.cohort"
    )


def default_dataset_dir(project_root: str | Path | None = None) -> Path:
    root = discover_project_root(project_root)
    return root / OUTPUTS_DIRNAME / COHORT_DIRNAME


def default_artifact_paths(project_root: str | Path | None = None) -> dict[str, Path]:
    data_dir = default_dataset_dir(project_root)
    return {
        "train_pairs": data_dir / TRAIN_PAIRS_FILENAME,
        "validation_pairs": data_dir / VALIDATION_PAIRS_FILENAME,
        "manifest": data_dir / SPLIT_MANIFEST_FILENAME,
        "validation_events": data_dir / VALIDATION_EVENTS_FILENAME,
        "test_events": data_dir / TEST_EVENTS_FILENAME,
    }


def default_comparison_root(project_root: str | Path | None = None) -> Path:
    """Experiment folder for the published settings: ``outputs/experiments``."""

    return discover_project_root(project_root) / OUTPUTS_DIRNAME / "experiments"


def comparison_root_for_settings(
    project_root: str | Path | None = None,
    training_pair_mode: str = "consecutive",
    rollout_conditioning_mode: str = ROLLOUT_CONDITIONING_MODE,
    split_long_rollout_gaps: bool = SPLIT_LONG_ROLLOUT_GAPS,
    future_rollout_steps: int = FUTURE_ROLLOUT_STEPS,
    target_transform: str = TARGET_TRANSFORM_PRESET,
    volume_representation: str = VOLUME_REPRESENTATION_PRESET,
) -> Path:
    """Return the experiment folder for these settings.

    The published settings (bilateral volumes, domain-aware transform,
    autoregressive rollout, no auxiliary or future steps) use
    ``outputs/experiments``. Any other combination gets its own sibling folder,
    so runs with different settings never overwrite each other.
    """

    if str(training_pair_mode).strip().lower() != "consecutive":
        raise ValueError("The cohort defines consecutive training pairs only.")
    root = default_comparison_root(project_root)
    suffix = []
    volume_representation = str(volume_representation).strip().lower()
    x_cols_for_volume_representation(volume_representation)  # validate early
    if volume_representation != "bilateral_sum":
        suffix.append(f"{volume_representation}_volumes")
    if str(rollout_conditioning_mode).strip().lower() == "baseline":
        suffix.append("baseline_rollout")
    if bool(split_long_rollout_gaps):
        suffix.append("auxiliary_rollout")
    if int(future_rollout_steps) > 0:
        suffix.append(f"future_{int(future_rollout_steps)}")
    target_transform = str(target_transform).strip().lower()
    if target_transform not in {"domain_aware", "bounded"}:
        suffix.append(f"{target_transform}_transform")
    return root.with_name(f"{root.name}_{'_'.join(suffix)}") if suffix else root
