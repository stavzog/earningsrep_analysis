import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_test_confusion import confusion_counts, make_rows  # noqa: E402


class ConfusionCountTests(unittest.TestCase):
    def test_reconstructs_counts_from_accuracy_and_predicted_up_rate(self):
        # 6 actual UP, 4 actual DOWN; 7 correct predictions and 5 predicted UP.
        counts = confusion_counts(
            test_accuracy=0.7,
            test_predicted_up=0.5,
            test_events=10,
            test_up=6,
        )
        self.assertEqual(counts, {"tn": 3, "fp": 1, "fn": 2, "tp": 4})

    def test_tolerates_float32_rounding_in_predicted_up_rate(self):
        counts = confusion_counts(
            test_accuracy=1197 / 2020,
            test_predicted_up=0.590099036693573,
            test_events=2020,
            test_up=1013,
        )
        self.assertEqual(counts, {"tn": 506, "fp": 501, "fn": 322, "tp": 691})

    def test_rejects_metrics_that_do_not_imply_integer_confusion_counts(self):
        with self.assertRaisesRegex(ValueError, "integer confusion counts"):
            confusion_counts(
                test_accuracy=0.8,
                test_predicted_up=0.5,
                test_events=10,
                test_up=6,
            )

    def test_makes_one_row_per_seed_with_class_recall(self):
        rows = make_rows(
            [
                {
                    "model": "A",
                    "seed": "42",
                    "test_accuracy": "0.7",
                    "test_predicted_up": "0.5",
                }
            ],
            test_events=10,
            test_up=6,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["tn"], rows[0]["fp"]), (3, 1))
        self.assertEqual((rows[0]["fn"], rows[0]["tp"]), (2, 4))
        self.assertAlmostEqual(rows[0]["up_recall"], 4 / 6, places=6)
        self.assertAlmostEqual(rows[0]["down_recall"], 3 / 4)


if __name__ == "__main__":
    unittest.main()
