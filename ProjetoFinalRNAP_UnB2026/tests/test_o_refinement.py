import unittest
from types import SimpleNamespace
import numpy as np
from classifiers import MASKS
from decision_stage import Candidate, fit_g1_members
from ensemble_calibration import fit_equal_ensemble
from n_refinement import fixed_detector_candidate, selective_mask
from o_refinement import (regime_features, regime_input, selective_threshold,
                          fit_o_candidates, O_METHODS)
from individual_models import fit_gated_threshold

class Timer:
    def measure(self, stage, name, fn, *args, **kwargs):
        return fn(*args, **kwargs)

class TestO(unittest.TestCase):
    def test_regime_features_causal(self):
        raw = np.tile(np.array([0., .005, .005, 2., 2., 7.])[:,None], (1,3))
        scale = np.ones(3)
        r = regime_features(raw, [0], 5, scale)
        np.testing.assert_allclose(r[0,0], [.2,.4,0,0,1,.4,.5])
        raw[5] = -1000
        np.testing.assert_array_equal(r,regime_features(raw,[0],5,scale))
        raw[:5,1] = 0.
        a = regime_features(raw,[0],5,scale)
        np.testing.assert_array_equal(r[:,0],a[:,0])
        np.testing.assert_array_equal(a[0,1],[1,0,1,0,0,1,0])

    def test_threshold_exact_brute_force(self):
        rng = np.random.default_rng(11)
        for _ in range(20):
            p = rng.integers(0,6,100)/5
            y, g, s = [rng.random(100) > .4 for i in range(3)]
            mask = g & s
            def score(t):
                a = g & (p>=t)
                f1 = 2*(a&y).sum()/(a.sum()+y.sum())
                ba = (a[mask&y].mean()+1-a[mask&~y].mean())/2
                return (f1+ba)/2,t
            expected = max(score(t) for t in np.r_[np.inf,np.unique(p[g])])[1]
            th, f, d = selective_threshold(p,y,g,s)
            self.assertEqual(th,expected)
            self.assertAlmostEqual(d['objective'],score(th)[0])
            self.assertFalse(d['fallback'])

    def test_fallback(self):
        p = np.array([.1,.2,.3,.4]); y = np.array([0,1,0,1],bool)
        g = np.ones(4,bool); s = y.copy()
        t,f,a = selective_threshold(p,y,g,s)
        self.assertEqual((t,f),fit_gated_threshold(p,y,g))
        self.assertTrue(a['fallback'])

    def test_factorial_design_and_fixed_detector(self):
        rng = np.random.default_rng(62)
        y = np.tile(MASKS.astype(int),(20,1))
        def blocks(n):
            return dict(relative=rng.normal(size=(n,54)),regime=rng.random((n,3,7)))
        fit,cal,test = blocks(len(y)),blocks(len(y)),blocks(31)
        args = SimpleNamespace(classifier_mlp_iterations=3)
        timer = Timer()
        members = fit_g1_members(args,timer,fit,cal,y,y,62)
        g = fit_equal_ensemble(members,cal,y,Candidate); members[g.name] = g
        old = fixed_detector_candidate('N1_g1_local',g,lambda b: members['F2_mlp_local'].scores(b)[1],cal,y,'F2_mlp_local')
        trials = fit_o_candidates(args,timer,members,fit,cal,y,y,62)
        self.assertEqual(regime_input(test,0).shape,(31,25))
        for c in trials.values():
            self.assertEqual(c.threshold,g.threshold)
            np.testing.assert_array_equal(c.predict(test)[0],g.predict(test)[0])
            np.testing.assert_array_equal(c.predict(test)[2],g.predict(test)[2])
        for a,b in zip(old.predict(test),trials[old.name].predict(test)):
            np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(trials[old.name].scores(test)[1],trials[O_METHODS[0]].scores(test)[1])
        np.testing.assert_array_equal(trials[O_METHODS[1]].scores(test)[1],trials[O_METHODS[2]].scores(test)[1])
