"""Unclipped scoring and independently reloaded baseline evaluation tests."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from rememtree.baselines import DEFAULT_TSLIB_ROOT, SOURCE_MANIFEST, train_baseline
from rememtree.data import Scaler, Segment
from rememtree.evaluate_baseline import baseline_metrics, evaluate_baseline


class MetricScaleTests(unittest.TestCase):
    def test_exact_clipped_prediction_still_has_unclipped_error(self):
        scaler = Scaler(np.array([10., 20.]), np.array([2., 5.]), clip=1.)
        raw = np.array([[10., 20.], [30., 70.]])
        segment = Segment("test", scaler.transform(raw), raw, np.array(["0", "1"]), 0, 2, 1)
        prediction = np.array([[1 / np.sqrt(2), 1 / np.sqrt(2)]])
        metric = baseline_metrics(prediction, segment, scaler)
        self.assertAlmostEqual(metric["model_mse"], 0.)
        self.assertAlmostEqual(metric["mse"], 81.)
        self.assertAlmostEqual(metric["mae"], 9.)
        self.assertAlmostEqual(metric["raw_mse"], 1174.5)
        self.assertAlmostEqual(metric["raw_mae"], 31.5)
        np.testing.assert_allclose(metric["per_channel_mse"], [81., 81.])

    def test_wrong_prediction_shape_and_nonfinite_values_fail(self):
        scaler = Scaler(np.zeros(2), np.ones(2))
        raw = np.zeros((3, 2))
        segment = Segment("test", raw, raw, np.array(["0", "1", "2"]), 0, 2, 1)
        with self.assertRaises(ValueError):
            baseline_metrics(np.zeros((1, 2)), segment, scaler)
        with self.assertRaises(ValueError):
            baseline_metrics(np.full((2, 2), np.nan), segment, scaler)

    def test_task_overrides_cannot_change_training_horizon(self):
        with self.assertRaisesRegex(ValueError, "trained task"):
            evaluate_baseline("unused", "unused", overrides={"horizon": 4})


@unittest.skipUnless((DEFAULT_TSLIB_ROOT / SOURCE_MANIFEST).exists(), "Fetch official source first")
class SavedBaselineEvaluationTests(unittest.TestCase):
    def test_reloaded_test_artifacts_and_unclipped_truth(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            data.mkdir()
            n = 120
            values = np.column_stack((np.sin(np.arange(n) / 8), np.cos(np.arange(n) / 7)))
            values[96:] += 20  # Held-out shift must remain visible in primary metrics.
            frame = pd.DataFrame({"date": np.arange(n).astype(str), "a": values[:, 0], "b": values[:, 1]})
            frame.to_csv(data / "unit.csv", index=False)
            cfg = {"dataset": "unit", "data_root": str(data), "lookback": 16, "horizon": 3,
                   "baseline": "DLinear", "seed": 83, "device": "cpu", "debug": True,
                   "steps": 2, "validate_every": 1, "batch_size": 8, "eval_batch_size": 8,
                   "suite_role": "benchmark"}
            checkpoint = train_baseline(cfg, root / "train")
            output = root / "test"
            metrics = evaluate_baseline(checkpoint, output, "test")
            self.assertEqual(metrics["suite_role"], "benchmark")
            self.assertEqual(metrics["actual_batch_size"], 8)
            self.assertIsNone(metrics["resource_cost"])
            self.assertIsNone(metrics["total_objective"])
            self.assertGreater(metrics["mse"], 100.)
            self.assertGreater(metrics["mse"], 2 * metrics["model_mse"])
            with np.load(output / "predictions.npz", allow_pickle=False) as predictions:
                self.assertNotIn("baseline", predictions.files)
                np.testing.assert_array_equal(predictions["raw_y_true"], values[99:])
                np.testing.assert_array_equal(predictions["origin"], np.arange(96, 117))
                np.testing.assert_array_equal(predictions["target_index"], np.arange(99, 120))
                self.assertAlmostEqual(metrics["mse"], float(np.mean((predictions["y_pred"] - predictions["y_true"]) ** 2)))
                self.assertAlmostEqual(metrics["model_mse"], float(np.mean((predictions["model_y_pred"] - predictions["model_y_true"]) ** 2)))
                self.assertGreater(np.max(predictions["y_true"]), 3)
            reload_check = json.loads((output / "evaluation_reload_check.json").read_text())
            self.assertTrue(reload_check["passed"])
            self.assertEqual(reload_check["max_abs_diff"], 0.)
            for filename in ("train_log.csv", "reload_check.json", "trace.csv", "batch_trace.csv", "environment.json"):
                self.assertTrue((output / filename).is_file())
            with self.assertRaises(FileExistsError):
                evaluate_baseline(checkpoint, output, "test")
            validation = evaluate_baseline(checkpoint, root / "val", "val", {"suite_role": "selection"})
            self.assertEqual(validation["suite_role"], "selection")
            self.assertEqual(validation["split"], "val")


if __name__ == "__main__":
    unittest.main()
