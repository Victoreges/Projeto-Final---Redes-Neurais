import unittest
from types import SimpleNamespace

import numpy as np

from classifiers import MASKS
from decision_stage import Candidate, fit_g1_members
from ensemble_calibration import fit_equal_ensemble
from l_refinement import (fit_negative_ensemble, negative_weights,
                          fit_weighted_specialists)
from individual_models import fit_specialists


class DirectTimer:
    def measure(self, stage, name, fn, *args, **kwargs):
        return fn(*args, **kwargs)


class TestK(unittest.TestCase):
    def test_weight_only_selective_negatives(self):
        y = MASKS.astype(int)
        for j in range(3):
            w, count = negative_weights(y, j)
            mask = y.any(1) & ~y[:, j].astype(bool)
            self.assertEqual(count, 3)
            self.assertAlmostEqual(w.mean(), 1.)
            np.testing.assert_allclose(w[mask], 2*w[~mask][0])
            np.testing.assert_allclose(w[~mask], w[~mask][0])

    def test_factor_one_reproduces_specialists(self):
        rng = np.random.default_rng(21)
        x = rng.normal(size=(128, 54))
        y = MASKS[np.tile(np.arange(8), 16)].astype(int)
        for context in (False, True):
            a = fit_specialists(x, y, 'mlp', context, 62, 3)
            b = fit_weighted_specialists(x, y, context, 62, 3, 1.)
            np.testing.assert_allclose(a.predict(x), b.predict(x), atol=1e-12, rtol=1e-12)

    def test_negative_candidate_preserves_base(self):
        rng = np.random.default_rng(22)
        y = MASKS[np.tile(np.arange(8), 32)].astype(int)
        fit = {'relative': rng.normal(size=(len(y), 54))}
        cal = {'relative': rng.normal(size=(len(y), 54))}
        args = SimpleNamespace(classifier_mlp_iterations=3)
        timer = DirectTimer()
        members = fit_g1_members(args, timer, fit, cal, y, y, 62)
        base = fit_equal_ensemble(members, cal, y, Candidate)
        original = base.predict(cal)
        k2 = fit_negative_ensemble(args, timer, members, fit, cal, y, y, 62)
        for a,b in zip(original, base.predict(cal)):
            np.testing.assert_array_equal(a,b)
        self.assertEqual(k2.predict(cal)[1].shape, (len(y), 3))
        self.assertTrue(np.isfinite(k2.scores(cal)[1]).all())


if __name__ == '__main__':
    unittest.main()
