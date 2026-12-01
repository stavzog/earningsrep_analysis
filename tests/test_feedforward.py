import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_baselines import FEATURES  # noqa: E402
from run_feedforward import (  # noqa: E402
    FeedForward,
    MODEL_FEATURES,
    Standardizer,
    grid_configs,
    predict_proba,
    prepare_model_data,
    raw_inputs,
    select_config,
    train_model,
)


def synthetic_frame(rows_per_split=40, seed=0):
    rng = np.random.default_rng(seed)
    n = rows_per_split * 3
    frame = pd.DataFrame(rng.uniform(0, 1, size=(n, len(FEATURES))), columns=FEATURES)
    frame["eps_surprise_feature"] = rng.uniform(-100, 100, size=n)
    frame["tone_change"] = rng.normal(0, 0.1, size=n)
    frame["split"] = ["train"] * rows_per_split + ["validation"] * rows_per_split + [
        "test"
    ] * rows_per_split
    frame["label"] = np.where(frame["eps_surprise_feature"] > 0, "UP", "DOWN")
    frame["event_id"] = [f"e{i}" for i in range(n)]
    return frame


SMALL_CONFIG = {
    "hidden_sizes": (8, 4),
    "dropout": 0.2,
    "learning_rate": 1e-2,
    "weight_decay": 1e-4,
    "batch_size": 16,
    "max_epochs": 30,
    "patience": 5,
}


class FeedForwardTests(unittest.TestCase):
    def setUp(self):
        torch.use_deterministic_algorithms(True)

    def test_model_b_is_model_a_plus_tone_change(self):
        self.assertEqual(MODEL_FEATURES["A"], FEATURES)
        self.assertEqual(len(MODEL_FEATURES["A"]), 16)
        self.assertEqual(len(MODEL_FEATURES["B"]), 17)
        self.assertEqual(MODEL_FEATURES["B"][:16], MODEL_FEATURES["A"])
        self.assertEqual(MODEL_FEATURES["B"][-1], "tone_change")

    def test_raw_inputs_map_eps_like_b3(self):
        frame = synthetic_frame()
        frame.loc[0, "eps_surprise_feature"] = -100
        frame.loc[1, "eps_surprise_feature"] = 100
        values = raw_inputs(frame, "B")
        eps = values[:, FEATURES.index("eps_surprise_feature")]
        self.assertAlmostEqual(eps[0], 0.0)
        self.assertAlmostEqual(eps[1], 1.0)
        np.testing.assert_allclose(values[:, -1], frame["tone_change"])

    def test_standardizer_rejects_non_training_rows(self):
        with self.assertRaises(ValueError):
            Standardizer().fit(np.zeros((2, 3)), ["train", "validation"])

    def test_scaling_uses_training_rows_only(self):
        frame = synthetic_frame()
        _, scaler = prepare_model_data(frame, "B")
        changed = frame.copy()
        not_train = changed["split"] != "train"
        changed.loc[not_train, FEATURES + ["tone_change"]] += 1000.0
        _, changed_scaler = prepare_model_data(changed, "B")
        np.testing.assert_allclose(scaler.mean_, changed_scaler.mean_)
        np.testing.assert_allclose(scaler.std_, changed_scaler.std_)

        scaled, _ = prepare_model_data(frame, "A")
        train = (frame["split"] == "train").to_numpy()
        np.testing.assert_allclose(scaled[train].mean(axis=0), 0, atol=1e-9)

    def test_constant_training_feature_does_not_divide_by_zero(self):
        values = np.column_stack([np.ones(5), np.arange(5.0)])
        scaler = Standardizer().fit(values, ["train"] * 5)
        self.assertTrue(np.isfinite(scaler.transform(values)).all())

    def test_output_shape_and_finite_probabilities(self):
        for n_inputs in (16, 17):
            model = FeedForward(n_inputs, (32, 16), 0.2)
            prob = predict_proba(model, np.random.default_rng(0).normal(size=(7, n_inputs)))
            self.assertEqual(prob.shape, (7,))
            self.assertTrue(np.isfinite(prob).all())
            self.assertTrue(((prob >= 0) & (prob <= 1)).all())

    def _train(self, seed):
        frame = synthetic_frame()
        X, _ = prepare_model_data(frame, "B")
        y = frame["label"].eq("UP").to_numpy(dtype=np.float32)
        train = (frame["split"] == "train").to_numpy()
        val = (frame["split"] == "validation").to_numpy()
        model, info = train_model(X[train], y[train], X[val], y[val], SMALL_CONFIG, seed)
        return predict_proba(model, X), info, X[val], y[val], model

    def test_training_is_reproducible_with_a_fixed_seed(self):
        prob_1, info_1, *_ = self._train(seed=3)
        prob_2, info_2, *_ = self._train(seed=3)
        np.testing.assert_array_equal(prob_1, prob_2)
        self.assertEqual(info_1, info_2)

    def test_early_stopping_restores_best_validation_weights(self):
        _, info, X_val, y_val, model = self._train(seed=1)
        self.assertLessEqual(info["best_epoch"], info["epochs_run"])
        self.assertLessEqual(info["epochs_run"], SMALL_CONFIG["max_epochs"])
        model.eval()
        with torch.no_grad():
            restored_loss = float(torch.nn.BCEWithLogitsLoss()(
                model(torch.as_tensor(X_val, dtype=torch.float32)),
                torch.as_tensor(y_val, dtype=torch.float32),
            ))
        self.assertAlmostEqual(restored_loss, info["best_val_loss"], places=5)

    def test_grid_has_eight_configs_with_fixed_settings(self):
        configs = grid_configs()
        self.assertEqual(len(configs), 8)
        for config in configs:
            self.assertEqual(config["weight_decay"], 1e-4)
            self.assertEqual(config["batch_size"], 256)
            self.assertEqual(config["max_epochs"], 200)
            self.assertEqual(config["patience"], 20)

    def test_selection_uses_mean_validation_loss_over_models_and_seeds(self):
        grid = pd.DataFrame({
            "config": ["x", "x", "y", "y"],
            "model": ["A", "B", "A", "B"],
            "best_val_loss": [0.60, 0.70, 0.66, 0.66],
        })
        selected, means = select_config(grid)
        self.assertEqual(selected, "x")
        self.assertAlmostEqual(means["x"], 0.65)


if __name__ == "__main__":
    unittest.main()
