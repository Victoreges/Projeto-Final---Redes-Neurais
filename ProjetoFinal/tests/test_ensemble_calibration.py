"""Testes de fusão, seleção e calibração temporal sem rótulos de teste."""
import unittest
import numpy as np

from decision_stage import Candidate
from ensemble_calibration import (
    G_METHODS, CHANNEL_POOL, add_g_candidates, average_outputs,
    combine_channels, select_channels, temporal_fpr_threshold,
)
from pipeline import classification_counts


class TestEnsembleCalibration(unittest.TestCase):
    def test_average(self):
        a = (np.array([.2, .5]), np.full((2, 3), .1), None)
        b = (np.array([.4, .9]), np.full((2, 3), .3), None)
        event, p, hard = average_outputs([a, b])
        np.testing.assert_allclose(event, [.3, .7])
        np.testing.assert_allclose(p, .2)
        self.assertIsNone(hard)

    def test_selection_per_channel(self):
        y = np.eye(3, dtype=bool)
        sources = {str(j): np.column_stack([y[:, k] if j == k else ~y[:, k]
                                           for k in range(3)]).astype(float)
                   for j in range(3)}
        chosen = select_channels(sources, y, np.ones(3, bool))
        self.assertEqual(chosen, ('0', '1', '2'))
        np.testing.assert_array_equal(combine_channels(sources, chosen), y)

    def test_temporal_threshold_exact_with_ties(self):
        rng = np.random.default_rng(17)
        p = rng.integers(0, 12, 120) / 12
        y = rng.random(120) < .25
        budget = .05
        t, f, detail = temporal_fpr_threshold(p, y, budget, 3)
        parts = np.array_split(np.arange(len(p)), 3)
        valid = [v for v in np.unique(p) if all(
            ((p[ix] > v)[~y[ix]]).mean() <= budget for ix in parts)]
        expected = max(valid, key=lambda v: (classification_counts(y, p > v)['f1'], v))
        self.assertEqual(t, expected)
        self.assertAlmostEqual(f, classification_counts(y, p > t)['f1'])
        self.assertLessEqual(detail['g_block_fpr_max'], budget)

    def test_blocks_without_normal(self):
        p = np.arange(30) / 30
        y = np.r_[np.ones(10, bool), np.zeros(20, bool)]
        _, _, d = temporal_fpr_threshold(p, y)
        self.assertEqual(d['g_valid_normal_blocks'], 2)

    def test_frozen_gate_and_parent_scores(self):
        rng = np.random.default_rng(7)
        y = rng.random((150, 3)) < .2
        candidates = {}
        cal = {}
        for name in CHANNEL_POOL:
            p = np.clip(.35 * y + .65 * rng.random(y.shape), 0, 1)
            cal[name] = p
            def inference(x):
                return x.max(1), x, None
            c = Candidate(name, 'F', name, inference).calibrate(cal, y)
            candidates[name] = c
        base = candidates[CHANNEL_POOL[0]]
        g, winner = add_g_candidates(candidates,
             {'f_validation_selected_detection': base.name}, cal, y, Candidate)
        self.assertEqual(set(g), set(G_METHODS))
        np.testing.assert_array_equal(g[G_METHODS[1]].predict(cal)[2], base.predict(cal)[2])
        self.assertEqual(g[G_METHODS[1]].threshold, base.threshold)
        for child, parent in zip(G_METHODS[2:], (G_METHODS[1], G_METHODS[0])):
            for a, b in zip(g[child].scores(cal)[:2], g[parent].scores(cal)[:2]):
                np.testing.assert_array_equal(a, b)
            self.assertLessEqual(g[child].metadata['g_block_fpr_max'], .05)
        self.assertLessEqual(({**candidates, **g})[winner].validation_fpr, .05)
        self.assertEqual(set(candidates), set(CHANNEL_POOL))

if __name__ == '__main__':
    unittest.main()
