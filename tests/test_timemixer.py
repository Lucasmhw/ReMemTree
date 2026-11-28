"""Real pinned TimeMixer architecture checks, not empirical benchmark results.

Tests use small, explicitly synthetic fixtures. Source is never downloaded or
patched by this module; fetch the fixed upstream archive before running it.
"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from rememtree.baselines import (
    DEFAULT_TSLIB_ROOT, SOURCE_MANIFEST, TSLIB_COMMIT, build_baseline,
    checkpoint_load_baseline, official_config, predict_baseline,
    train_baseline, verify_tslib,
)
from rememtree.data import Segment, Scaler, load_dataset
from rememtree.utils import seed_everything


def small_config(**overrides):
    config = {"baseline": "TimeMixer", "lookback": 16, "horizon": 3,
              "d_model": 8, "d_ff": 16, "n_heads": 2, "e_layers": 1,
              "dropout": 0.1}
    config.update(overrides)
    return config


class TimeMixerConfigurationTests(unittest.TestCase):
    def test_explicit_safe_defaults_and_direct_horizon(self):
        cfg = official_config({"lookback": 32, "horizon": 4}, 7, "TimeMixer")
        self.assertEqual(cfg["pred_len"], 1)
        self.assertEqual(cfg["seq_len"], 32)
        self.assertEqual(cfg["decomp_method"], "moving_avg")
        self.assertEqual(cfg["down_sampling_method"], "avg")
        self.assertEqual(cfg["down_sampling_layers"], 3)
        self.assertEqual(cfg["down_sampling_window"], 2)
        self.assertEqual(cfg["channel_independence"], 1)
        self.assertEqual(cfg["use_norm"], 1)

    def test_unsafe_or_degenerate_configs_fail_before_upstream_import(self):
        cases = [
            ({"decomp_method": "dft_decomp"}, "mixes batch origins"),
            ({"down_sampling_method": "conv"}, "unregistered"),
            ({"down_sampling_layers": 0}, "at least one"),
            ({"down_sampling_window": 1}, "window >= 2"),
            ({"down_sampling_layers": 5}, "coarsest scale"),
            ({"channel_independence": 2}, "must be 0 or 1"),
            ({"use_norm": -1}, "must be 0 or 1"),
        ]
        for override, message in cases:
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, message):
                official_config(small_config(**override), 3, "TimeMixer")

    def test_existing_architecture_configurations_remain_unchanged(self):
        # Freeze the complete prior default dictionary, not merely a few keys.
        expected = {
            "task_name": "long_term_forecast", "seq_len": 32, "label_len": 0,
            "pred_len": 1, "enc_in": 7, "dec_in": 7, "c_out": 7,
            "d_model": 32, "n_heads": 4, "e_layers": 2, "d_layers": 1,
            "d_ff": 64, "dropout": .1, "factor": 1, "activation": "gelu",
            "embed": "timeF", "freq": "h", "output_attention": False,
            "moving_avg": 25, "top_k": 3, "num_kernels": 4, "individual": False,
        }
        for name in ("DLinear", "PatchTST", "iTransformer", "TSMixer", "TimesNet"):
            with self.subTest(name=name):
                self.assertEqual(official_config({"horizon": 4}, 7, name), expected)


@unittest.skipUnless((DEFAULT_TSLIB_ROOT / SOURCE_MANIFEST).exists(),
                     "Fetch pinned TSLib with scripts/fetch_baselines.py first")
class OfficialTimeMixerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed_everything(23991, debug=True, threads=1)
        cls.source = verify_tslib(DEFAULT_TSLIB_ROOT)

    def test_real_forward_backward_updates_registered_parameters(self):
        for channel_independence in (0, 1):
            with self.subTest(channel_independence=channel_independence):
                model = build_baseline(small_config(channel_independence=channel_independence), 3)
                self.assertIn(TSLIB_COMMIT, type(model.network).__module__)
                before = {key: value.clone() for key, value in model.state_dict().items()}
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
                sequence, target = torch.randn(4, 16, 3), torch.randn(4, 3)
                with torch.autograd.set_detect_anomaly(True):
                    prediction = model(sequence)
                    self.assertEqual(tuple(prediction.shape), (4, 3))
                    loss = (prediction - target).square().mean()
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                gradients = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertTrue(gradients)
                self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
                self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)
                optimizer.step()
                self.assertTrue(any(not torch.equal(before[key], value)
                                    for key, value in model.state_dict().items()))
        # Hash verification after execution also detects any accidental edit.
        self.assertEqual(verify_tslib(DEFAULT_TSLIB_ROOT), self.source)

    def test_origins_are_independent_of_batch_companions_and_order(self):
        # float64 narrows differences from differently shaped linear kernels;
        # statistical normalization/decomposition must never reduce batch axis.
        for channel_independence in (0, 1):
            for pooling in ("avg", "max"):
                with self.subTest(channel_independence=channel_independence, pooling=pooling):
                    model = build_baseline(small_config(
                        channel_independence=channel_independence,
                        down_sampling_method=pooling), 3).double().eval()
                    sequence = torch.randn(5, 16, 3, dtype=torch.float64)
                    changed = sequence.clone()
                    changed[1:] = torch.randn_like(changed[1:]) * 100 + 50
                    order = torch.tensor([3, 0, 4, 1, 2])
                    with torch.inference_mode():
                        batch = model(sequence)
                        alone = torch.cat([model(sequence[i:i + 1]) for i in range(5)])
                        mixed = model(changed)
                        reordered = model(sequence[order])
                    torch.testing.assert_close(batch, alone, rtol=1e-10, atol=1e-11)
                    torch.testing.assert_close(batch[0], mixed[0], rtol=0, atol=0)
                    torch.testing.assert_close(batch[order], reordered, rtol=1e-10, atol=1e-11)

    def test_output_has_zero_cross_origin_input_gradient(self):
        model = build_baseline(small_config(), 3).double().eval()
        sequence = torch.randn(4, 16, 3, dtype=torch.float64, requires_grad=True)
        gradient = torch.autograd.grad(model(sequence)[0].sum(), sequence)[0]
        self.assertEqual(torch.count_nonzero(gradient[1:]).item(), 0)
        self.assertGreater(gradient[0].abs().sum().item(), 0)

    def test_prediction_batches_cannot_borrow_later_observations(self):
        values = np.sin(np.arange(40 * 3).reshape(40, 3) / 11)
        original = Segment("unit", values.copy(), values.copy(), np.arange(40).astype(str), 0, 16, 3)
        changed = Segment("unit", values.copy(), values.copy(), np.arange(40).astype(str), 0, 16, 3)
        changed.y[12:] = np.arange(28 * 3).reshape(28, 3) * 100
        model = build_baseline(small_config(), 3)
        # Origins 12..15 share the first batch with 0..11. Their different
        # observed inputs still must not change any earlier prediction.
        expected = predict_baseline(model, original, batchsize=16)
        actual = predict_baseline(model, changed, batchsize=16)
        np.testing.assert_array_equal(expected[:12], actual[:12])
        self.assertFalse(np.array_equal(expected[12:], actual[12:]))

    def test_training_saved_checkpoint_reloads_for_test_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            data.mkdir()
            n = 120
            pd.DataFrame({
                "date": pd.date_range("2020-01-01", periods=n, freq="h").astype(str),
                "a": np.sin(np.arange(n) / 8), "b": np.cos(np.arange(n) / 7),
                "c": np.sin(np.arange(n) / 17),
            }).to_csv(data / "unit_timemixer.csv", index=False)
            config = small_config(dataset="unit_timemixer", data_root=str(data),
                                  seed=23991, device="cpu", debug=True, threads=1,
                                  steps=3, validate_every=1, batch_size=8, eval_batch_size=8)
            checkpoint = train_baseline(config, root / "train")
            first, payload = checkpoint_load_baseline(checkpoint, "cpu")
            second, _ = checkpoint_load_baseline(checkpoint, "cpu")
            scaler = Scaler.from_dict(payload["data_manifest"]["scaler"])
            segments, _, _ = load_dataset("unit_timemixer", data, 16, 3, scaler=scaler)
            a = predict_baseline(first, segments["test"], batchsize=8)
            b = predict_baseline(second, segments["test"], batchsize=8)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(a.shape, (segments["test"].n_origins, 3))
            self.assertTrue(np.isfinite(a).all())
            self.assertEqual(payload["model_config"]["model_name"], "TimeMixer")
            self.assertEqual(payload["model_config"]["official_config"]["decomp_method"], "moving_avg")
            self.assertEqual(payload["model_config"]["official_config"]["down_sampling_layers"], 3)
            self.assertEqual(payload["model_config"]["horizon"], 3)
            self.assertFalse(payload["model_config"]["protocol"]["paper_equivalence"])
            reload = json.loads((root / "train" / "reload_check.json").read_text())
            self.assertTrue(reload["passed"])
            self.assertEqual(reload["max_abs_diff"], 0)


if __name__ == "__main__":
    unittest.main()
