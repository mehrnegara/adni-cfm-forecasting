import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


from adni_cfm.paired_diagnosis_significance import (
    COMPARISON_METRICS,
    benjamini_hochberg,
    paired_patient_rows,
)


class PairedDiagnosisSignificanceTests(unittest.TestCase):
    def test_event_metrics_are_averaged_within_patient_before_pairing(self):
        flow = pd.DataFrame(
            {
                "patient_id": ["A", "A", "B"],
                "accuracy": [1.0, 0.0, 1.0],
            }
        )
        comparator = pd.DataFrame(
            {
                "patient_id": ["A", "A", "B"],
                "accuracy": [0.0, 0.0, 1.0],
            }
        )
        paired = paired_patient_rows(flow, comparator, "accuracy", "comparator")
        differences = dict(
            zip(
                paired["patient_id"],
                paired["difference_flow_minus_comparator"],
            )
        )
        self.assertAlmostEqual(differences["A"], 0.5)
        self.assertAlmostEqual(differences["B"], 0.0)
        self.assertAlmostEqual(float(paired["difference_flow_minus_comparator"].mean()), 0.25)

    def test_progression_recall_uses_only_finite_eligible_events(self):
        flow = pd.DataFrame(
            {
                "patient_id": ["A", "A", "B", "B"],
                "progression_recall": [1.0, np.nan, 0.0, 1.0],
            }
        )
        comparator = pd.DataFrame(
            {
                "patient_id": ["A", "A", "B", "B"],
                "progression_recall": [0.0, np.nan, 0.0, 0.0],
            }
        )
        paired = paired_patient_rows(
            flow, comparator, "progression_recall", "comparator"
        )
        self.assertEqual(dict(zip(paired["patient_id"], paired["flow_n_events"])), {"A": 1, "B": 2})
        self.assertAlmostEqual(
            float(paired["difference_flow_minus_comparator"].mean()),
            0.75,
        )

    def test_bh_adjustment_and_deterministic_nll_exclusion(self):
        adjusted = benjamini_hochberg(np.array([0.01, 0.04, 0.03]))
        np.testing.assert_allclose(adjusted, np.array([0.03, 0.04, 0.04]))
        self.assertNotIn("nll", COMPARISON_METRICS["deterministic_mlp"])
        self.assertIn("nll", COMPARISON_METRICS["gaussian_mlp"])


if __name__ == "__main__":
    unittest.main()
