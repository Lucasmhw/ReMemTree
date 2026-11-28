"""Shared protocol and actual pinned-upstream baseline smoke tests.

Tests do not download source implicitly. Run scripts/fetch_baselines.py first;
network-independent protocol tests run even when third_party is absent.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from rememtree.baselines import (
    DEFAULT_TSLIB_ROOT, SOURCE_MANIFEST, TSLIB_COMMIT, TSLIB_REPOSITORY,
    SUPPORTED_BASELINES, official_config, segment_sequences, build_baseline,
    train_baseline, checkpoint_load_baseline, predict_baseline, verify_tslib,
)
from rememtree.data import Segment, load_dataset, Scaler
from rememtree.utils import seed_everything


def small_segment(lookback=16, horizon=3, p=3, n=40):
    values = np.sin(np.arange(n * p).reshape(n, p) / 11)
    return Segment("test", values, values, np.arange(n).astype(str), 0, lookback, horizon)


class BaselineProtocolTests(unittest.TestCase):
    def test_sequence_conversion_has_right_order_padding_and_scale(self):
        values = np.arange(16, dtype=float).reshape(8, 2)
        segment = Segment("unit", values, values, np.arange(8).astype(str), 0, 3, 2)
        actual = segment_sequences(segment)
        self.assertEqual(actual.shape, (6, 3, 2))
        np.testing.assert_array_equal(actual[0], [[0, 0], [0, 0], [0, 1]])
        np.testing.assert_array_equal(actual[2], [[0, 1], [2, 3], [4, 5]])
        np.testing.assert_array_equal(actual[5], [[6, 7], [8, 9], [10, 11]])

    def test_future_labels_do_not_enter_earlier_input_window(self):
        original = small_segment()
        changed = small_segment()
        changed.y[20:] = 900
        np.testing.assert_array_equal(segment_sequences(original)[:20], segment_sequences(changed)[:20])

    def test_one_vector_output_is_not_one_step_label(self):
        cfg = official_config({"lookback": 32, "horizon": 7}, 8, "PatchTST")
        self.assertEqual(cfg["pred_len"], 1)
        self.assertEqual(cfg["label_len"], 0)
        self.assertEqual(cfg["enc_in"], 8)
        self.assertEqual(cfg["seq_len"], 32)

    def test_invalid_architecture_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            official_config({"lookback": 8, "horizon": 1}, 2, "PatchTST")
        with self.assertRaises(ValueError):
            official_config({"lookback": 32, "d_model": 31, "horizon": 1}, 2, "iTransformer")

    def test_modified_upstream_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "models").mkdir()
            hashes = {}
            for name in SUPPORTED_BASELINES:
                content = f"# source identity fixture {name}\n".encode()
                (root / "models" / f"{name}.py").write_bytes(content)
                hashes[f"models/{name}.py"] = hashlib.sha256(content).hexdigest()
            manifest = {"commit": TSLIB_COMMIT, "repository": TSLIB_REPOSITORY,
                        "source_file_sha256": hashes}
            (root / SOURCE_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
            verify_tslib(root)
            (root / "models" / "DLinear.py").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_tslib(root)


@unittest.skipUnless((DEFAULT_TSLIB_ROOT / SOURCE_MANIFEST).exists(),
                     "Fetch pinned TSLib with scripts/fetch_baselines.py first")
class OfficialSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed_everything(991, debug=True, threads=1)
        verify_tslib(DEFAULT_TSLIB_ROOT)

    def test_all_available_official_models_forward_backward(self):
        sequence = torch.randn(4, 16, 3)
        for name in SUPPORTED_BASELINES:
            if name in ("PatchTST", "iTransformer") and importlib.util.find_spec("reformer_pytorch") is None:
                continue
            with self.subTest(model=name):
                model = build_baseline({"baseline": name, "lookback": 16, "horizon": 3,
                                        "d_model": 8, "d_ff": 16, "n_heads": 2,
                                        "e_layers": 1, "num_kernels": 2, "top_k": 2}, 3)
                prediction = model(sequence.clone())
                self.assertEqual(tuple(prediction.shape), (4, 3))
                self.assertTrue(torch.isfinite(prediction).all())
                prediction.square().mean().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                # The network's class is loaded directly from the pinned source.
                self.assertIn(TSLIB_COMMIT, type(model.network).__module__)

    def test_training_save_reload_and_test_prediction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            data.mkdir()
            n = 120
            frame = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="h").astype(str),
                                  "a": np.sin(np.arange(n) / 8), "b": np.cos(np.arange(n) / 7),
                                  "c": np.sin(np.arange(n) / 17)})
            frame.to_csv(data / "unit.csv", index=False)
            config = {"dataset": "unit", "data_root": str(data), "lookback": 16, "horizon": 3,
                      "baseline": "DLinear", "seed": 76, "device": "cpu", "debug": True,
                      "steps": 3, "validate_every": 1, "batch_size": 8, "eval_batch_size": 8}
            output = root / "run"
            checkpoint = train_baseline(config, output)
            model, payload = checkpoint_load_baseline(checkpoint, "cpu")
            scaler = Scaler.from_dict(payload["data_manifest"]["scaler"])
            segments, _, _ = load_dataset("unit", data, 16, 3, scaler=scaler)
            prediction = predict_baseline(model, segments["test"], batchsize=8)
            self.assertEqual(prediction.shape, (segments["test"].n_origins, 3))
            second, _ = checkpoint_load_baseline(checkpoint, "cpu")
            np.testing.assert_array_equal(prediction, predict_baseline(second, segments["test"], 8))
            self.assertEqual(payload["model_config"]["model_type"], "tslib_baseline")
            self.assertFalse(payload["model_config"]["protocol"]["paper_equivalence"])
            self.assertEqual(payload["model_config"]["horizon"], 3)
            self.assertEqual(payload["model_config"]["official_config"]["pred_len"], 1)
            for filename in ("train_log.csv", "data_manifest.json", "environment.json", "upstream_source.json",
                             "reload_check.json", "training_summary.json"):
                self.assertTrue((output / filename).is_file())
            with self.assertRaises(FileExistsError):
                train_baseline(config, output)

    def test_timesnet_evaluation_does_not_share_future_windows(self):
        model = build_baseline({"baseline": "TimesNet", "lookback": 16, "horizon": 3,
                                "d_model": 8, "d_ff": 16, "n_heads": 2, "e_layers": 1,
                                "num_kernels": 2, "top_k": 2}, 3)
        original = small_segment(n=24)
        changed = small_segment(n=24)
        changed.y[12:] = 100
        # The requested size is deliberately >1. Adapter must use one origin for
        # TimesNet's cross-batch FFT period decision, so later windows cannot leak.
        expected = predict_baseline(model, original, batchsize=16)
        actual = predict_baseline(model, changed, batchsize=16)
        np.testing.assert_array_equal(expected[:12], actual[:12])


if __name__ == "__main__":
    unittest.main()
