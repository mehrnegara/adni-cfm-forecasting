"""Contracts for domain-aware state transforms and raw-space evaluation scaling."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from adni_cfm.config import (
    ADNIConfig,
    x_feature_transforms_for_preset,
)
from adni_cfm.data import (
    EVALUATION_NORMALIZATION_CONTRACT,
    build_norm_stats_from_train_pairs,
    build_rollout_data,
    inverse_transform_x_feature_values,
    normalize_raw_x_array_for_evaluation,
    transform_x_feature_values,
    verify_evaluation_normalization_artifacts,
    x_feature_transform_specs,
)
from adni_cfm.metrics import (
    diagnosis_patient_balanced_summary_tables,
    evaluate_patient_balanced_normalized,
    normalized_ranked_probability_score,
    summarize_diagnosis_probabilities_patient_balanced,
)
from adni_cfm.rollout import (
    generated_mask_from_expected_rows,
)
from adni_cfm.select_architectures import (
    composite_crps_brier_score,
)


BOUNDED_TRANSFORMS = {
    "weighted_cortical_thickness": {
        "name": "bounded_logit", "lower": 0.5, "upper": 5.0, "epsilon": 1e-4,
    },
    "mmse": {
        "name": "bounded_logit", "lower": 0.0, "upper": 30.0, "epsilon": 1e-4,
    },
    "adas13": {
        "name": "bounded_logit", "lower": 0.0, "upper": 85.0, "epsilon": 1e-4,
    },
    "cdr_sb": {
        "name": "bounded_logit", "lower": 0.0, "upper": 18.0, "epsilon": 1e-4,
    },
}


def _bounded_specs() -> dict[str, dict]:
    return x_feature_transform_specs(
        ADNIConfig(
            x_cols=list(BOUNDED_TRANSFORMS),
            x_feature_transforms=BOUNDED_TRANSFORMS,
        )
    )


class DomainAwareTransformTests(unittest.TestCase):
    def test_composite_architecture_score_uses_equal_state_dimension_weights(self):
        score = composite_crps_brier_score(
            continuous_macro_crps=0.2,
            diagnosis_normalized_brier=0.5,
            n_continuous_features=6,
        )
        self.assertAlmostEqual(score, (6.0 * 0.2 + 0.5) / 7.0, places=7)
        self.assertEqual(composite_crps_brier_score(0.0, 0.0, 6), 0.0)
        self.assertEqual(composite_crps_brier_score(1.0, 1.0, 6), 1.0)
        with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
            composite_crps_brier_score(0.2, 1.1, 6)

    def test_normalized_rps_respects_ordinal_distance(self):
        probabilities = np.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        scores = normalized_ranked_probability_score(
            probabilities,
            true_class=np.asarray([0, 0, 0]),
        )
        np.testing.assert_allclose(scores, [0.0, 0.5, 1.0])

        # In contrast, normalized multiclass Brier gives either completely
        # wrong hard-class forecast the same score. This is the intended
        # exact-category behavior of the architecture-selection component.
        true_cu = np.array([1.0, 0.0, 0.0])
        normalized_brier = np.sum(
            (probabilities[1:] - true_cu[None, :]) ** 2, axis=1
        ) / 2.0
        np.testing.assert_allclose(normalized_brier, [1.0, 1.0])

    def test_diagnosis_scores_are_patient_macro_before_composite(self):
        diagnosis = pd.DataFrame(
            {
                "patient_id": ["A", "A", "B"],
                "true_diagnosis_class": [0, 0, 0],
                "predicted_diagnosis_class": [0, 0, 1],
                "generated": [True, True, True],
                "p_CN_NL": [1.0, 1.0, 0.0],
                "p_MCI": [0.0, 0.0, 1.0],
                "p_Dementia_AD": [0.0, 0.0, 0.0],
            }
        )
        summary = summarize_diagnosis_probabilities_patient_balanced(diagnosis).iloc[0]
        # Patient A has nRPS 0 and patient B has nRPS 0.5; patients are equal.
        self.assertAlmostEqual(float(summary["nrps"]), 0.25, places=7)
        # Multiclass Brier is also patient-macro before normalization and use
        # in the architecture-selection composite.
        self.assertAlmostEqual(float(summary["brier"]), 1.0, places=7)
        self.assertAlmostEqual(
            composite_crps_brier_score(0.2, float(summary["brier"]) / 2.0, 6),
            (6.0 * 0.2 + 0.5) / 7.0,
            places=7,
        )
        self.assertAlmostEqual(float(summary["accuracy"]), 0.5, places=7)
        self.assertEqual(int(summary["n_patients"]), 2)

    def test_progression_recall_is_patient_macro_over_progressors(self):
        diagnosis = pd.DataFrame(
            {
                "patient_id": ["A", "A", "B", "C"],
                "baseline_diagnosis_class": [0, 0, 1, 1],
                "true_diagnosis_class": [1, 2, 2, 1],
                "predicted_diagnosis_class": [1, 0, 2, 1],
                "generated": [True, True, True, True],
                "p_CN_NL": [0.0, 1.0, 0.0, 0.0],
                "p_MCI": [1.0, 0.0, 0.0, 1.0],
                "p_Dementia_AD": [0.0, 0.0, 1.0, 0.0],
            }
        )
        summary = summarize_diagnosis_probabilities_patient_balanced(diagnosis).iloc[0]
        self.assertEqual(int(summary["n_progression_rows"]), 3)
        self.assertEqual(int(summary["n_progression_patients"]), 2)
        self.assertAlmostEqual(float(summary["progression_recall"]), 0.75, places=7)

    def test_last_visit_uses_last_observed_diagnosis_not_last_sparse_event(self):
        diagnosis = pd.DataFrame(
            {
                "patient_id": ["A", "A", "B"],
                "t_days": [100.0, 200.0, 150.0],
                # A's later sparse event has another target but no diagnosis.
                "has_ground_truth": [True, True, True],
                "true_diagnosis_class": [0, -1, 1],
                "predicted_diagnosis_class": [0, -1, 1],
                "generated": [True, True, True],
                "p_CN_NL": [1.0, np.nan, 0.0],
                "p_MCI": [0.0, np.nan, 1.0],
                "p_Dementia_AD": [0.0, np.nan, 0.0],
            }
        )
        summaries = diagnosis_patient_balanced_summary_tables(diagnosis)
        last = summaries.loc[
            summaries["diagnosis_metric_group"] == "last_visit"
        ].iloc[0]
        self.assertEqual(int(last["n_patients"]), 2)
        self.assertEqual(int(last["n_rows"]), 2)
        self.assertAlmostEqual(float(last["accuracy"]), 1.0, places=7)

    def test_domain_aware_preset_is_feature_specific(self):
        features = [
            "bilateral_hippocampal_volume",
            "bilateral_lateral_ventricle_volume",
            "weighted_cortical_thickness",
            "mmse",
            "adas13",
            "cdr_sb",
            "diagnosis",
        ]
        transforms = x_feature_transforms_for_preset(
            "domain_aware", epsilon=1e-3, bounded_epsilon=1e-4, x_cols=features
        )
        self.assertEqual(transforms[features[0]]["name"], "softplus_shift")
        self.assertEqual(transforms[features[1]]["name"], "softplus_shift")
        self.assertEqual(transforms["weighted_cortical_thickness"]["lower"], 0.5)
        self.assertEqual(transforms["mmse"]["upper"], 30.0)
        self.assertEqual(transforms["adas13"]["upper"], 85.0)
        self.assertEqual(transforms["cdr_sb"]["upper"], 18.0)
        self.assertNotIn("diagnosis", transforms)

    def test_bounded_logit_interior_round_trip_and_endpoints(self):
        specs = _bounded_specs()
        for feature, raw_spec in BOUNDED_TRANSFORMS.items():
            with self.subTest(feature=feature):
                lower, upper = raw_spec["lower"], raw_spec["upper"]
                span = upper - lower
                interior = np.array([
                    lower + 0.01 * span,
                    lower + 0.25 * span,
                    (lower + upper) / 2.0,
                    upper - 0.01 * span,
                ])
                latent = transform_x_feature_values(interior, feature, specs)
                restored = inverse_transform_x_feature_values(latent, feature, specs)
                self.assertTrue(np.isfinite(latent).all())
                np.testing.assert_allclose(
                    restored, interior, rtol=2e-6, atol=2e-6 * span
                )

                endpoints = np.array([lower, upper])
                endpoint_latent = transform_x_feature_values(endpoints, feature, specs)
                endpoint_restored = inverse_transform_x_feature_values(
                    endpoint_latent, feature, specs
                )
                epsilon = raw_spec["epsilon"]
                expected = np.array([
                    lower + epsilon * span,
                    upper - epsilon * span,
                ])
                self.assertTrue(np.isfinite(endpoint_latent).all())
                np.testing.assert_allclose(
                    endpoint_restored, expected, rtol=2e-6, atol=2e-6 * span
                )

    def test_bounded_logit_rejects_invalid_contracts_and_data(self):
        invalid_specs = [
            {"name": "bounded_logit", "upper": 30.0, "epsilon": 1e-4},
            {"name": "bounded_logit", "lower": 0.0, "epsilon": 1e-4},
            {"name": "bounded_logit", "lower": 30.0, "upper": 30.0, "epsilon": 1e-4},
            {"name": "bounded_logit", "lower": 31.0, "upper": 30.0, "epsilon": 1e-4},
            {"name": "bounded_logit", "lower": 0.0, "upper": 30.0, "epsilon": 0.0},
            {"name": "bounded_logit", "lower": 0.0, "upper": 30.0, "epsilon": 0.5},
        ]
        for invalid_spec in invalid_specs:
            with self.subTest(spec=invalid_spec), self.assertRaises(ValueError):
                x_feature_transform_specs(
                    ADNIConfig(
                        x_cols=["mmse"],
                        x_feature_transforms={"mmse": invalid_spec},
                    )
                )
        specs = _bounded_specs()
        for raw in (-1e-6, 30.0 + 1e-6):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "mmse"):
                transform_x_feature_values(np.array([raw]), "mmse", specs)

    def test_extreme_generated_logits_decode_inside_support(self):
        specs = _bounded_specs()
        latent = np.array([-1e6, -100.0, 0.0, 100.0, 1e6])
        for feature, raw_spec in BOUNDED_TRANSFORMS.items():
            with self.subTest(feature=feature):
                restored = inverse_transform_x_feature_values(latent, feature, specs)
                self.assertTrue(np.isfinite(restored).all())
                self.assertTrue(np.all(restored >= raw_spec["lower"]))
                self.assertTrue(np.all(restored <= raw_spec["upper"]))

    def test_volume_transform_rejects_negative_raw_values(self):
        feature = "bilateral_hippocampal_volume"
        transforms = x_feature_transforms_for_preset(
            "domain_aware", x_cols=[feature]
        )
        specs = x_feature_transform_specs(
            ADNIConfig(x_cols=[feature], x_feature_transforms=transforms)
        )
        self.assertTrue(
            np.isfinite(transform_x_feature_values(np.array([0.0]), feature, specs)).all()
        )
        with self.assertRaisesRegex(ValueError, "must be at least 0"):
            transform_x_feature_values(np.array([-1e-6]), feature, specs)

    def test_training_stats_keep_model_and_raw_ranges_separate(self):
        pairs = pd.DataFrame(
            {
                "previous_mmse": [0.0, 15.0],
                "current_mmse": [15.0, 30.0],
                "previous_diagnosis": [0.0, 1.0],
                "current_diagnosis": [1.0, 2.0],
                "previous_age": [70.0, 71.0],
                "education_years": [12.0, 16.0],
                "baseline_amyloid_centiloids": [20.0, 80.0],
                "baseline_intracranial_volume": [1_200_000.0, 1_500_000.0],
                "delta_days": [180.0, 365.0],
            }
        )
        config = ADNIConfig(
            x_cols=["mmse", "diagnosis"],
            x_feature_transforms={"mmse": BOUNDED_TRANSFORMS["mmse"]},
        )
        stats = build_norm_stats_from_train_pairs(pairs, config, Path("synthetic"))
        self.assertEqual(stats["x_raw_feature_min"]["mmse"], 0.0)
        self.assertEqual(stats["x_raw_feature_max"]["mmse"], 30.0)
        self.assertNotEqual(stats["x_feature_min"]["mmse"], 0.0)
        self.assertNotEqual(stats["x_feature_max"]["mmse"], 30.0)
        self.assertEqual(stats["target_transform"], "domain_aware")
        self.assertEqual(stats["evaluation_normalization"]["range"], [0.0, 1.0])
        self.assertFalse(stats["evaluation_normalization"]["clipped"])

    def test_sparse_truth_preserves_exact_bounded_endpoints(self):
        pairs = pd.DataFrame(
            {
                "previous_mmse": [0.0, 30.0],
                "current_mmse": [30.0, 0.0],
                "previous_diagnosis": [0.0, 1.0],
                "current_diagnosis": [1.0, 2.0],
                "previous_age": [70.0, 71.0],
                "education_years": [12.0, 16.0],
                "baseline_amyloid_centiloids": [20.0, 80.0],
                "baseline_intracranial_volume": [1_200_000.0, 1_500_000.0],
                "delta_days": [180.0, 365.0],
            }
        )
        config = ADNIConfig(
            x_cols=["mmse", "diagnosis"],
            x_feature_transforms={"mmse": BOUNDED_TRANSFORMS["mmse"]},
        )
        stats = build_norm_stats_from_train_pairs(pairs, config, Path("synthetic"))
        manifest = pd.DataFrame(
            {
                "patient_id": ["p1"],
                "split": ["validation"],
                "baseline_state_date": ["2020-01-01"],
                "baseline_age": [70.0],
                "mmse": [30.0],
                "diagnosis": [0.0],
                "sex": ["Male"],
                "apoe4": [1.0],
                "education_years": [14.0],
                "baseline_amyloid_centiloids": [50.0],
                "baseline_intracranial_volume": [1_350_000.0],
            }
        )
        events = pd.DataFrame(
            {
                "patient_id": ["p1"],
                "split": ["validation"],
                "event_date": ["2020-06-29"],
                "event_index": [1],
                "baseline_state_date": ["2020-01-01"],
                "days_since_baseline_state": [180.0],
                "mmse": [0.0],
                "diagnosis": [1.0],
                "observed_mmse": [1],
                "observed_diagnosis": [1],
                "sex": ["Male"],
                "apoe4": [1.0],
                "education_years": [14.0],
                "baseline_amyloid_centiloids": [50.0],
                "baseline_intracranial_volume": [1_350_000.0],
            }
        )
        rollout = build_rollout_data(
            events, manifest, stats, config, split_name="validation"
        )
        self.assertEqual(float(rollout.truth_true[0, 0]), 0.0)
        self.assertEqual(float(rollout.processed_df.loc[0, "mmse_prev"]), 30.0)
        self.assertTrue(np.isfinite(rollout.truth_norm.numpy()).all())

    def test_raw_evaluation_normalization_ignores_model_space_and_does_not_clip(self):
        features = ["bilateral_hippocampal_volume", "mmse", "adas13", "cdr_sb"]
        stats = {
            "x_raw_feature_min": dict(zip(features, [1_000.0, 0.0, 0.0, 0.0])),
            "x_raw_feature_max": dict(zip(features, [5_000.0, 30.0, 85.0, 18.0])),
            "x_feature_min": {feature: -9.0 for feature in features},
            "x_feature_max": {feature: 9.0 for feature in features},
        }
        raw = np.array(
            [
                [[1_000.0, 0.0, 42.5, 18.0], [5_000.0, 30.0, 85.0, 0.0]],
                [[7_000.0, 45.0, -42.5, np.nan], [3_000.0, 15.0, np.nan, 9.0]],
            ]
        )
        raw_before = raw.copy()
        normalized = normalize_raw_x_array_for_evaluation(raw, features, stats)
        expected = np.array(
            [
                [[0.0, 0.0, 0.5, 1.0], [1.0, 1.0, 1.0, 0.0]],
                [[1.5, 1.5, -0.5, np.nan], [0.5, 0.5, np.nan, 0.5]],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(normalized, expected, atol=1e-6, equal_nan=True)
        np.testing.assert_array_equal(raw, raw_before)

    def test_patient_macro_metrics_use_direct_raw_normalization(self):
        features = ["mmse"]
        stats = {
            "x_raw_feature_min": {"mmse": 5.0},
            "x_raw_feature_max": {"mmse": 30.0},
            "x_feature_min": {"mmse": -9.21024036697585},
            "x_feature_max": {"mmse": 9.21024036697596},
        }
        samples = normalize_raw_x_array_for_evaluation(
            np.array([[[10.0], [10.0]]]), features, stats
        )
        truth = normalize_raw_x_array_for_evaluation(
            np.array([[20.0]]), features, stats
        )
        summary, _, _ = evaluate_patient_balanced_normalized(
            samples,
            truth,
            feature_names=features,
            patient_ids=np.array(["patient-1"]),
            observed_feature_mask=np.array([[True]]),
        )
        self.assertAlmostEqual(
            summary.loc[0, "macro_patient_normalized_mae"], 0.4, places=6
        )
        self.assertAlmostEqual(
            summary.loc[0, "macro_patient_normalized_crps"], 0.4, places=6
        )

    def test_evaluation_artifact_guard_rejects_model_space_values(self):
        features = ["mmse"]
        stats = {
            "x_feature_order": features,
            "x_raw_feature_min": {"mmse": 0.0},
            "x_raw_feature_max": {"mmse": 30.0},
            "evaluation_normalization": dict(EVALUATION_NORMALIZATION_CONTRACT),
        }
        samples_true = np.array([[[5.0], [25.0]]], dtype=np.float32)
        truth_true = np.array([[15.0]], dtype=np.float32)
        samples_evaluation = normalize_raw_x_array_for_evaluation(
            samples_true, features, stats
        )
        truth_evaluation = normalize_raw_x_array_for_evaluation(
            truth_true, features, stats
        )
        verify_evaluation_normalization_artifacts(
            samples_true,
            truth_true,
            samples_evaluation,
            truth_evaluation,
            features,
            stats,
        )
        mislabeled_model_space = samples_evaluation + 0.25
        with self.assertRaisesRegex(ValueError, "not direct raw-value normalization"):
            verify_evaluation_normalization_artifacts(
                samples_true,
                truth_true,
                mislabeled_model_space,
                truth_evaluation,
                features,
                stats,
            )

    def test_generated_mask_requires_every_expected_value_to_be_finite(self):
        samples = np.full((3, 2, 2), np.nan, dtype=np.float32)
        samples[1] = 0.0
        np.testing.assert_array_equal(
            generated_mask_from_expected_rows(samples, [1]),
            np.array([False, True, False]),
        )
        for invalid_row in (
            np.full((2, 2), np.nan, dtype=np.float32),
            np.full((2, 2), np.inf, dtype=np.float32),
            np.array([[0.0, np.nan], [0.0, 0.0]], dtype=np.float32),
        ):
            invalid = samples.copy()
            invalid[1] = invalid_row
            with self.subTest(invalid_row=invalid_row), self.assertRaises(ValueError):
                generated_mask_from_expected_rows(invalid, [1])


if __name__ == "__main__":
    unittest.main()
