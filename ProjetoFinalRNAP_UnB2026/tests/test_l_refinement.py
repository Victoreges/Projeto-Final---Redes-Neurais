"""Regressão das ponderações L2/L3 e da referência K2."""
import unittest
from types import SimpleNamespace
import numpy as np

from classifiers import MASKS
from decision_stage import Candidate, fit_g1_members
from ensemble_calibration import fit_equal_ensemble
from l_refinement import (L_METHODS, selective_weights, negative_weights,
                          fit_selective_specialists, fit_weighted_specialists,
                          fit_positive_ensemble)
from main_alora_fdi_v68x import METHOD_NAMES


class Timer:
    def measure(self, stage, name, fn, *args, **kwargs):
        return fn(*args, **kwargs)


class TestL(unittest.TestCase):
    def setUp(self):
        self.y = np.tile(MASKS.astype(int), (4, 1))
        self.m = np.repeat([.02, .05, .10, .20], 8) * self.y.any(1)

    def test_disjoint_weights(self):
        for j in range(3):
            p = self.y[:, j].astype(bool) & (self.m <= .05)
            n = self.y.any(1) & ~self.y[:, j].astype(bool)
            for nf in (1., 2.):
                w, pc, nc = selective_weights(self.y, self.m, j, 2., nf)
                expected = np.where(p, 2., np.where(n, nf, 1.))
                np.testing.assert_array_equal(w, expected / expected.mean())
                self.assertEqual((pc, nc), (8, 12))

    def test_invalid_magnitudes(self):
        for bad in (np.zeros(len(self.y)), np.ones(len(self.y)), self.m[:-1]):
            with self.assertRaises(ValueError):
                selective_weights(self.y, bad, 0)

    def test_negative_only_reproduces_k2(self):
        x = np.random.default_rng(42).normal(size=(len(self.y), 54))
        for j in range(3):
            np.testing.assert_array_equal(selective_weights(self.y, self.m, j, 1., 2.)[0],
                                          negative_weights(self.y, j)[0])
        for context in (False, True):
            a = fit_selective_specialists(x, self.y, self.m, context, 62, 3, 1., 2.)
            b = fit_weighted_specialists(x, self.y, context, 62, 3, 2.)
            np.testing.assert_array_equal(a.predict(x), b.predict(x))

    def test_candidates_no_inference_labels_and_preserve_g1(self):
        rng = np.random.default_rng(43)
        fit = {'relative': rng.normal(size=(len(self.y), 54))}
        cal = {'relative': rng.normal(size=(len(self.y), 54))}
        test = {'relative': rng.normal(size=(17, 54))}
        args = SimpleNamespace(classifier_mlp_iterations=3)
        timer = Timer()
        members = fit_g1_members(args, timer, fit, cal, self.y, self.y, 62)
        g = fit_equal_ensemble(members, cal, self.y, Candidate)
        baseline = g.predict(test)
        for joint in (False, True):
            c = fit_positive_ensemble(args, timer, members, fit, cal,
                                       self.y, self.y, self.m, 62, joint)
            self.assertEqual(c.name, L_METHODS[2 if joint else 1])
            self.assertTrue(np.isfinite(c.scores(test)[0]).all())
            self.assertEqual(c.predict(test)[1].shape, (17, 3))
        for a, b in zip(baseline, g.predict(test)):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(len(METHOD_NAMES), 3)


if __name__ == '__main__':
    unittest.main()
