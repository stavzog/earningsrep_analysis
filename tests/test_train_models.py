import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_models as tm  # noqa: E402

FEATURES = [f"feature_{i}" for i in range(15)] + ["eps_surprise_feature"]


def write_split(data_dir, split, n, seed):
    """Synthetic windows (oldest-call padding) plus matching model_inputs rows."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4, 16)).astype(np.float32)
    mask = np.zeros((n, 4), dtype=np.float32)
    for row, previous in enumerate(rng.integers(0, 4, size=n)):
        mask[row, 3 - previous:] = 1
    X[mask == 0] = 0
    y = (X[:, -1, 0] > 0).astype(np.int8)
    ids = np.array([f"{split}-{i}" for i in range(n)])
    np.savez(data_dir / f"windows_{split}.npz", X=X, mask=mask, y=y, event_id=ids,
             feature_names=np.array(FEATURES))
    rows = pd.DataFrame(X[:, -1, :], columns=FEATURES)
    rows.insert(0, "event_id", ids)
    rows["split"] = split
    rows["label"] = np.where(y == 1, "UP", "DOWN")
    rows["tone_change"] = rng.normal(size=n).astype(np.float32)
    return rows


class MaskingTests(unittest.TestCase):
    def test_padded_steps_do_not_change_output(self):
        torch.manual_seed(0)
        model = tm.MaskedGRUClassifier(16, 8).eval()
        x = torch.randn(6, 4, 16)
        mask = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1]] * 2, dtype=torch.float32)
        noisy = x.clone()
        noisy[mask == 0] = torch.randn(int((mask == 0).sum()), 16) * 100
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(x, mask), model(noisy, mask)))
            only_real = model(x[:1, 2:], torch.ones(1, 2))
            self.assertTrue(torch.allclose(model(x[:1], mask[:1]), only_real))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name) / "data"
        self.out_dir = Path(self.tmp.name) / "out"
        self.data_dir.mkdir()
        frames = [write_split(self.data_dir, "train", 64, 1),
                  write_split(self.data_dir, "validation", 32, 2)]
        test_rows = frames[1].assign(event_id=lambda f: "test-" + f["event_id"], split="test")
        # Shuffled on purpose: rows must be aligned to the windows' event order.
        self.inputs = pd.concat(frames + [test_rows]).sample(frac=1, random_state=0)
        self.inputs.to_parquet(self.data_dir / "model_inputs.parquet")
        # Unreadable on purpose: any attempt to load it fails loudly.
        (self.data_dir / "windows_test.npz").write_bytes(b"must never be read")
        small = {"GRID": {"hidden_size": [2, 4], "learning_rate": [1e-2], "weight_decay": [0.0]},
                 "MAX_EPOCHS": 3, "PATIENCE": 2}
        self.patches = [mock.patch.object(tm, k, v) for k, v in small.items()]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        self.tmp.cleanup()

    def run_stage(self, model, stage, *extra):
        argv = ["--model", model, "--stage", stage, "--data-dir", str(self.data_dir),
                "--output-dir", str(self.out_dir), "--dataset-commit", "abc1234", *extra]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            tm.main(argv)

    def run_all(self, model, seeds=("7", "8")):
        self.run_stage(model, "grid")
        self.run_stage(model, "rerun", "--seeds", *seeds, "--top-k", "1")
        self.run_stage(model, "ablation", "--seeds", *seeds)

    def test_test_split_is_never_read(self):
        opened, read_rows = [], []
        real_load, real_read = np.load, pd.read_parquet

        def tracking_load(path, *args, **kwargs):
            opened.append(Path(path).name)
            return real_load(path, *args, **kwargs)

        def tracking_read(path, *args, **kwargs):
            frame = real_read(path, *args, **kwargs)
            read_rows.extend(frame["split"])
            return frame

        with mock.patch.object(tm.np, "load", tracking_load), \
                mock.patch.object(tm.pd, "read_parquet", tracking_read):
            for model in "ABC":
                self.run_all(model)
        self.assertIn("windows_train.npz", opened)
        self.assertNotIn("windows_test.npz", opened)
        self.assertTrue(read_rows)
        self.assertNotIn("test", read_rows)

    def test_checkpoints_hold_full_config_for_every_seed(self):
        self.run_all("C")
        best = torch.load(self.out_dir / "C" / "best_model.pt", weights_only=False)
        config = best["config"]
        self.assertEqual(set(config), {"hidden_size", "learning_rate", "weight_decay"})
        self.assertEqual({k: best[k] for k in config}, config)
        self.assertEqual(best["seed"], 7)
        self.assertGreaterEqual(best["best_epoch"], 1)
        self.assertEqual(best["feature_names"], FEATURES)
        self.assertEqual(best["provenance"]["dataset_builder_commit"], "abc1234")
        self.assertEqual(best["provenance"]["data_dir"], str(self.data_dir.resolve()))
        tm.MaskedGRUClassifier(16, config["hidden_size"]).load_state_dict(best["model_state_dict"])
        for seed in (7, 8):
            saved = torch.load(self.out_dir / "C" / "winner_seeds" / f"seed_{seed}.pt",
                               weights_only=False)
            self.assertEqual((saved["seed"], saved["config"]), (seed, config))

    def test_input_sizes_and_eps_ablation(self):
        for model, size in {"A": 16, "B": 17, "C": 16}.items():
            self.run_all(model, seeds=("1",))
            rerun = pd.read_csv(self.out_dir / model / "rerun_results.csv")
            ablation = pd.read_csv(self.out_dir / model / "ablation_results.csv")
            self.assertTrue((rerun["input_features"] == size).all())
            self.assertTrue((ablation["input_features"] == size - 1).all())

    def test_feedforward_rows_follow_window_order(self):
        data = tm.prepare_data(self.data_dir, "A")
        windows = np.load(self.data_dir / "windows_train.npz")
        scaled = data["train"].tensors[0][:, 0, :].numpy() * data["scaler_scale"] + data["scaler_mean"]
        self.assertTrue(np.allclose(scaled, windows["X"][:, -1, :], atol=1e-5))

    def test_missing_event_is_an_error(self):
        self.inputs.iloc[1:].to_parquet(self.data_dir / "model_inputs.parquet")
        with self.assertRaises(ValueError):
            tm.prepare_data(self.data_dir, "B")


class TestEvaluationTests(PipelineTests):
    def test_scores_every_seed_once_and_refuses_a_second_run(self):
        import evaluate_test

        frame = write_split(self.data_dir, "test", 24, 3)
        inputs = pd.concat([self.inputs[self.inputs["split"] != "test"], frame])
        inputs.to_parquet(self.data_dir / "model_inputs.parquet")
        for model in "ABC":
            self.run_all(model, seeds=("42", "43", "44", "45", "46"))
        argv = ["--data-dir", str(self.data_dir), "--output-dir", str(self.out_dir)]
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate_test.main(argv)
        summary = pd.read_csv(self.out_dir / "test_summary.csv")
        self.assertEqual(summary["model"].tolist(), ["A", "B", "C"])
        self.assertTrue((summary["seeds"] == 5).all())
        with self.assertRaises(SystemExit):
            evaluate_test.main(argv)

    # The inherited pipeline tests already ran in PipelineTests.
    test_test_split_is_never_read = None
    test_checkpoints_hold_full_config_for_every_seed = None
    test_input_sizes_and_eps_ablation = None
    test_feedforward_rows_follow_window_order = None
    test_missing_event_is_an_error = None


class SelectionRuleTests(unittest.TestCase):
    def summary(self, rows):
        return pd.DataFrame(rows, columns=["hidden_size", "learning_rate", "weight_decay", "seeds",
                                           "ok_seeds", "mean_validation_loss", "se_validation_loss"])

    def test_tie_within_one_se_goes_to_smaller_model(self):
        selection = tm.select_winner(self.summary([
            (32, 3e-4, 1e-4, 5, 5, 0.650, 0.002),
            (16, 1e-3, 1e-4, 5, 5, 0.651, 0.003),
            (8, 1e-3, 0.0, 5, 5, 0.660, 0.001),
        ]))
        self.assertEqual(selection["lowest_mean_validation_loss"]["hidden_size"], 32)
        self.assertEqual(selection["winner"]["hidden_size"], 16)

    def test_incomplete_configs_are_excluded(self):
        selection = tm.select_winner(self.summary([
            (8, 1e-3, 0.0, 5, 4, 0.600, 0.001),
            (16, 1e-3, 0.0, 5, 5, 0.650, 0.001),
        ]))
        self.assertEqual(selection["winner"]["hidden_size"], 16)


if __name__ == "__main__":
    unittest.main()
