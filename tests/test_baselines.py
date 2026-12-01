import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_baselines import (  # noqa: E402
    FEATURES,
    feature_matrix,
    fit_logistic,
    predict_eps_rule,
    predict_random,
    predict_tone_rule,
    scale_surprise,
    split_for_year,
)


class BaselineRuleTests(unittest.TestCase):
    def test_seeded_random_predictions_are_reproducible_and_order_independent(self):
        event_ids = np.array(["event-c", "event-a", "event-b"])
        predictions = predict_random(event_ids, seed=42)
        reordered = predict_random(event_ids[::-1], seed=42)
        self.assertTrue(np.array_equal(predictions, reordered[::-1]))
        self.assertTrue(np.array_equal(predictions, predict_random(event_ids, seed=42)))

    def test_eps_rule_counts_zero_as_down(self):
        predictions = predict_eps_rule([-1, 0, 0.01, 5])
        np.testing.assert_array_equal(predictions, [0, 0, 1, 1])

    def test_tone_rule_predicts_up_only_for_a_positive_change(self):
        predictions = predict_tone_rule([-0.1, 0, 0.001])
        np.testing.assert_array_equal(predictions, [0, 0, 1])

    def test_surprise_scaling_uses_capped_fixed_endpoints(self):
        scaled = scale_surprise([-150, -100, 0, 100, 150])
        np.testing.assert_allclose(scaled, [0, 0, 0.5, 1, 1])

    def test_chronological_split_boundaries(self):
        self.assertEqual(split_for_year(2014), None)
        self.assertEqual(split_for_year(2015), "train")
        self.assertEqual(split_for_year(2022), "train")
        self.assertEqual(split_for_year(2023), "validation")
        self.assertEqual(split_for_year(2024), "test")
        self.assertEqual(split_for_year(2025), "test")
        self.assertEqual(split_for_year(2026), None)

    def test_logistic_regression_uses_only_training_rows(self):
        frame = pd.DataFrame(
            np.zeros((20, len(FEATURES))),
            columns=FEATURES,
        )
        frame["eps_surprise_feature"] = np.linspace(-100, 100, len(frame))
        frame["label"] = ["DOWN"] * 10 + ["UP"] * 10
        frame["split"] = "train"

        model = fit_logistic(frame)
        probabilities = model.predict_proba(feature_matrix(frame))[:, 1]
        self.assertEqual(probabilities.shape, (20,))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())

        frame.loc[0, "split"] = "validation"
        with self.assertRaisesRegex(ValueError, "training rows"):
            fit_logistic(frame)


if __name__ == "__main__":
    unittest.main()
