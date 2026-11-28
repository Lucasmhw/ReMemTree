"""Independent finite-family oracles for the tree controller.

The production controller never enumerates configurations or the full time
tree.  Small exhaustive implementations below deliberately do both to detect
normalization, parent retention, marginal and epoch-boundary mistakes.
"""
import itertools
import math
import unittest

import numpy as np

from rememtree.controller import SpatialTreeDP, PTWLane, TreeController, replay_lengths


def enumerate_configs(children, M, K, node=0):
    if node is None or node < 0:
        return [{}]
    left, right = children[node]
    answer = [{}]
    for mode, lcfg, rcfg in itertools.product(
        range(M), enumerate_configs(children, M, K, left),
        enumerate_configs(children, M, K, right),
    ):
        if 1 + len(lcfg) + len(rcfg) <= K:
            answer.append({node: mode, **lcfg, **rcfg})
    return answer


def logsum(values):
    values = np.asarray(values, dtype=float)
    top = values.max()
    return float(top + np.log(np.exp(values - top).sum()))


def brute_spatial(configs, log_weights):
    masses = np.array([sum(log_weights[n, m] for n, m in cfg.items()) for cfg in configs])
    logZ = logsum(masses)
    probabilities = np.exp(masses - logZ)
    margins = np.zeros_like(log_weights)
    for probability, cfg in zip(probabilities, configs):
        for n, m in cfg.items():
            margins[n, m] += probability
    return logZ, margins, probabilities


def brute_time(configs, history, E, eta, K, shape):
    """Full dyadic tree oracle, retaining all nodes only inside this test."""
    nodes = {}

    def evaluate(start, size):
        end = min(start + size, len(history))
        data = history[start:end] if end > start else []
        n = len(data)
        cumulative = np.sum(data, axis=0) if n else np.zeros(shape)
        weights = -eta * (cumulative - n / 2)
        logZspace, q, _ = brute_spatial(configs, weights)
        logZ = logZspace - math.log(len(configs)) - eta * n * K / 2
        if size == 1:
            logW, product = logZ, None
        else:
            product = evaluate(start, size // 2) + evaluate(start + size // 2, size // 2)
            logW = float(np.logaddexp(logZ, product)) - math.log(2)
        nodes[(start, size)] = (logZ, logW, product, q)
        return logW

    root_logW = evaluate(0, E)
    position = len(history)
    qmix = np.zeros(shape)
    betas = []
    if position < E:
        reach, start, size = 1.0, 0, E
        while True:
            logZ, _, product, q = nodes[(start, size)]
            tau = 1.0 if size == 1 else math.exp(logZ - float(np.logaddexp(logZ, product)))
            beta = reach * tau
            betas.append(beta)
            qmix += beta * q
            if size == 1:
                break
            reach *= 1 - tau
            half = size // 2
            start += half if position >= start + half else 0
            size = half
    return root_logW, qmix, np.array(betas), nodes


class SpatialTests(unittest.TestCase):
    children = ((1, 2), (None, None), (None, None))

    def test_manual_37_config_example(self):
        dp = SpatialTreeDP(self.children, K=2, M=4)
        result = dp.evaluate(np.zeros((3, 4)))
        self.assertAlmostEqual(math.exp(result.log_partition), 37, places=12)
        np.testing.assert_allclose(np.exp(result.tables[0]), [1, 4, 32], atol=1e-12)
        np.testing.assert_allclose(result.marginals[0], 9 / 37, atol=1e-14)
        np.testing.assert_allclose(result.marginals[1:], 4 / 37, atol=1e-14)

    def test_partition_and_reverse_marginals_against_exhaustive_oracle(self):
        rng = np.random.default_rng(401)
        cases = [self.children, ((2, 1), (3, None), (None, None), (None, None))]
        for children in cases:
            for K in range(len(children) + 1):
                configs = enumerate_configs(children, 3, K)
                dp = SpatialTreeDP(children, K, 3)
                for _ in range(8):
                    weights = rng.normal(0, 3, (len(children), 3))
                    expectedZ, expectedq, _ = brute_spatial(configs, weights)
                    result = dp.evaluate(weights)
                    self.assertAlmostEqual(result.log_partition, expectedZ, places=11)
                    np.testing.assert_allclose(result.marginals, expectedq, atol=5e-13, rtol=5e-12)

    def test_ancestral_sampler_matches_full_distribution(self):
        dp = SpatialTreeDP(self.children, 2, 2)
        weights = np.array([[0.1, -0.2], [0.4, 0.3], [-0.3, 0.5]])
        configs = enumerate_configs(self.children, 2, 2)
        _, _, probabilities = brute_spatial(configs, weights)
        keys = [tuple(sorted(c.items())) for c in configs]
        indices = {key: i for i, key in enumerate(keys)}
        counts = np.zeros(len(keys))
        result = dp.evaluate(weights)
        rng = np.random.default_rng(78)
        for _ in range(6000):
            config = dp.sample(result, rng)
            dp.validate(config)
            counts[indices[tuple(sorted(config.items()))]] += 1
        np.testing.assert_allclose(counts / counts.sum(), probabilities, atol=0.02, rtol=0)

    def test_extreme_log_weights_stay_finite(self):
        dp = SpatialTreeDP(self.children, 3, 2)
        result = dp.evaluate(np.array([[10000., -10000.], [5000., -5000.], [-1000., 1000.]]))
        self.assertTrue(np.isfinite(result.log_partition))
        self.assertTrue(np.isfinite(result.marginals).all())
        for _ in range(10):
            dp.validate(dp.sample(result, np.random.default_rng(4)))

    def test_topology_validation(self):
        for children in [((1, 1), (None, None)), ((1, None), (0, None)), ((None, None), (None, None))]:
            with self.assertRaises(ValueError):
                SpatialTreeDP(children, 1, 2)


class PTWTests(unittest.TestCase):
    def test_compact_stack_matches_complete_time_tree_every_step(self):
        children = ((1, 2), (None, None), (None, None))
        dp = SpatialTreeDP(children, 2, 2)
        lane = PTWLane(dp, epoch_blocks=8, eta=0.31)
        configs = enumerate_configs(children, 2, 2)
        history = []
        rng = np.random.default_rng(309)
        for position in range(8):
            expectedW, expectedq, expectedbeta, nodes = brute_time(configs, history, 8, .31, 2, (3, 2))
            q, beta = lane.policy()
            self.assertAlmostEqual(lane.stack[0].log_w, expectedW, places=12)
            np.testing.assert_allclose(q, expectedq, atol=2e-12)
            np.testing.assert_allclose(beta, expectedbeta, atol=2e-12)
            for interval in lane.stack:
                expected = nodes[(interval.start, interval.size)]
                self.assertAlmostEqual(interval.log_z, expected[0], places=12)
                self.assertAlmostEqual(interval.log_w, expected[1], places=12)
            estimate = rng.uniform(0, 8, (3, 2))
            history.append(estimate)
            lane.observe(estimate)
        expectedW, _, _, _ = brute_time(configs, history, 8, .31, 2, (3, 2))
        self.assertAlmostEqual(lane.last_completed_log_weight, expectedW, places=12)
        self.assertEqual(lane.epoch, 1)
        self.assertEqual(lane.position, 0)
        self.assertTrue(all(v.count == 0 for v in lane.stack))
        self.assertEqual(lane.stack[0].log_w, 0)

    def test_memory_is_depth_times_modes_not_full_epoch_times_modes(self):
        dp = SpatialTreeDP(((None, None),), 1, 2)
        lane = PTWLane(dp, epoch_blocks=256, eta=.3)
        expected_arrays = 9 * 1 * 2 * 8
        for _ in range(260):
            self.assertEqual(len(lane.stack), 9)
            self.assertEqual(lane.array_bytes, expected_arrays)
            lane.observe(np.array([[.3, .8]]))
        self.assertEqual(lane.epoch, 1)
        self.assertEqual(lane.position, 4)

    def test_dummy_slot_correction_keeps_neutral_full_information_uniform(self):
        dp = SpatialTreeDP(((1, 2), (None, None), (None, None)), 2, 2)
        lane = PTWLane(dp, 8, .9)
        initial, _ = lane.policy()
        lane.observe(np.full((3, 2), .5))
        updated, _ = lane.policy()
        # Every configuration costs K/2, regardless of active node count.
        np.testing.assert_allclose(initial, updated, atol=2e-14)
        self.assertAlmostEqual(lane.stack[0].log_w, -.9, places=13)


class ControllerTests(unittest.TestCase):
    children = ((1, 2), (None, None), (None, None))

    def make(self, **kwargs):
        options = dict(K=2, W=2, H=8, D=3, epoch_blocks=4, eta=.3, epsilon=.2, seed=55)
        options.update(kwargs)
        return TreeController(self.children, **options)

    def test_replay_length_grid(self):
        self.assertEqual(replay_lengths(1), (1,))
        self.assertEqual(replay_lengths(6), (1, 2, 4, 6))
        self.assertEqual(replay_lengths(8), (1, 2, 4, 8))

    def test_exploration_marginals_include_ancestor_events(self):
        ctl = self.make()
        expected = np.full((3, 4), 1 / 12)
        expected[0, ctl.mode_to_index[("P", 1)]] = 9 / 12
        np.testing.assert_allclose(ctl.exploration_marginals, expected)

    def test_issued_mixture_marginal_is_used_for_importance_weight(self):
        ctl = self.make(seed=103, epoch_blocks=8)
        config, info = ctl.choose(0)
        self.assertTrue(config)  # Fixed seed makes this deterministic.
        values = {n: .7 for n in config}
        expected = np.zeros((3, 4))
        for node, mode in info['selected_mode_indices'].items():
            expected[node, mode] = .7 / info['selected_probabilities'][node]
        result = ctl.feedback(0, values)
        np.testing.assert_allclose(ctl.lanes[0].stack[0].cumulative, expected)
        self.assertAlmostEqual(result['max_importance_estimate'], expected.max())
        self.assertGreater(expected.max(), 1)
        self.assertEqual(ctl.lanes[1].stack[0].count, 0)

    def test_pending_protocol_and_lane_local_epoch_reset(self):
        ctl = self.make(epoch_blocks=2)
        selected = {}
        for block in range(16):
            if block >= 2:
                old = block - 2
                ctl.feedback(old, {n: .25 for n in selected.pop(old)})
            config, info = ctl.choose(block)
            selected[block] = config
            self.assertEqual(info['lane'], block % 2)
            self.assertLessEqual(len(ctl.pending), 2)
            self.assertLessEqual(len(config), 2)
            for n, p in info['selected_probabilities'].items():
                self.assertGreaterEqual(p, ctl.epsilon / ctl.d - 1e-14)
            self.assertEqual(len(ctl.lanes[block % 2].stack), 2)
        for block in sorted(selected):
            ctl.feedback(block, {n: .25 for n in selected[block]})
        self.assertEqual([v.epoch for v in ctl.lanes], [4, 4])
        self.assertEqual(len(ctl.pending), 0)
        with self.assertRaises(ValueError):
            ctl.feedback(0, {})

    def test_missing_feedback_and_out_of_range_scores_fail_loudly(self):
        ctl = self.make()
        config, _ = ctl.choose(0)
        ctl.choose(1)
        with self.assertRaises(RuntimeError):
            ctl.choose(2)
        if config:
            with self.assertRaises(ValueError):
                ctl.feedback(0, {n: 1.0001 for n in config})
        ctl.feedback(0, {n: .5 for n in config})
        ctl.choose(2)

    def test_same_seed_and_feedback_reproduces_every_choice(self):
        a, b = self.make(seed=987), self.make(seed=987)
        history = {}
        for block in range(30):
            if block >= 2:
                values = {n: (n + 1) / 4 for n in history[block - 2]}
                a.feedback(block - 2, values)
                b.feedback(block - 2, values)
            ca, ma = a.choose(block)
            cb, mb = b.choose(block)
            self.assertEqual(ca, cb)
            np.testing.assert_array_equal(ma['marginals'], mb['marginals'])
            history[block] = ca

    def test_budget_must_cover_exploration_chain(self):
        with self.assertRaises(ValueError):
            self.make(K=1)
        with self.assertRaises(ValueError):
            self.make(D=9)
        with self.assertRaises(ValueError):
            self.make(epoch_blocks=7)


if __name__ == '__main__':
    unittest.main()
