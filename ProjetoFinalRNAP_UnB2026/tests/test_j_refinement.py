"""Regressão do ensemble reduzido da J frente ao fluxo completo da I."""
import unittest
from types import SimpleNamespace

import numpy as np

from classifiers import MASKS
from decision_stage import Candidate, fit_candidates, fit_g1_members
from ensemble_calibration import ENSEMBLE_MEMBERS, G_METHODS, add_g_candidates, fit_equal_ensemble
from main_alora_fdi_v68x import REFERENCE_METHOD_NAMES as METHOD_NAMES


class DirectTimer:
    def __init__(self):
        self.calls = []

    def measure(self, stage, name, fn, *args, **kwargs):
        self.calls.append((stage, name))
        return fn(*args, **kwargs)


class TestRefinement(unittest.TestCase):
    def test_fixed_ensemble_exact_regression(self):
        rng = np.random.default_rng(70)
        n = 256
        y = MASKS[np.tile(np.arange(8), n // 8)].astype(int)
        sizes = dict(base=18, signed=21, temporal=43, q5=42)

        def blocks():
            b = {k: rng.normal(size=(n, d)) for k, d in sizes.items()}
            extra = rng.normal(size=(n, 12))
            b.update({k + '_relative': np.column_stack((x, extra))
                      for k, x in list(b.items())})
            b['relative'] = b['q5_relative'].copy()
            return b

        fit, cal, test = blocks(), blocks(), blocks()
        args = SimpleNamespace(classifier_mlp_iterations=3, x_mlp_iterations=3,
                               x_rejection_penalty=.25, multitask_alpha=1.)
        mags = np.where(y.any(1), .02, 0.)
        old, selected = fit_candidates(args, DirectTimer(), fit, cal, y, y, 62, mags)
        gs, _ = add_g_candidates(old, selected, cal, y, Candidate)
        old.update(gs)
        timer = DirectTimer()
        new = fit_g1_members(args, timer, fit, cal, y, y, 62)
        self.assertEqual(tuple(new), ENSEMBLE_MEMBERS)
        self.assertEqual(len(timer.calls), 3)
        g = fit_equal_ensemble(new, cal, y, Candidate)
        new[g.name] = g
        self.assertEqual(tuple(new), METHOD_NAMES)
        for name in METHOD_NAMES:
            a, b = old[name], new[name]
            self.assertEqual(a.threshold, b.threshold)
            np.testing.assert_array_equal(a.variable_thresholds, b.variable_thresholds)
            for data in (cal, test):
                for p, q in zip(a.predict(data), b.predict(data)):
                    np.testing.assert_array_equal(p, q)


if __name__ == '__main__':
    unittest.main()
