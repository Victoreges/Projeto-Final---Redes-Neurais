import unittest
from types import SimpleNamespace
import numpy as np
from classifiers import MASKS
from decision_stage import Candidate, fit_g1_members
from ensemble_calibration import fit_equal_ensemble
from n_refinement import (N_METHODS, fit_n_candidates, select_local, selective_metrics,
                          fit_selected_specialists, selective_mask)

class Timer:
    def measure(self, stage, name, fn, *args, **kwargs):
        return fn(*args, **kwargs)

class TestN(unittest.TestCase):
    def setUp(self):
        self.y = np.tile(MASKS.astype(int), (20,1))
        self.rng = np.random.default_rng(62)
        self.x = self.rng.normal(size=(len(self.y),54))

    def test_strict_selection_excludes_k0_k3_and_handles_reverse_signal(self):
        x = np.zeros_like(self.x)
        x[:,0] = -self.y[:,0]
        x[:,1] = self.y[:,0]
        cols, auc, fallback = select_local(x, self.y, 0, 2)
        np.testing.assert_array_equal(cols,[0,1])
        np.testing.assert_allclose(auc[:3],[0,1,.5])
        self.assertFalse(fallback)
        x[~selective_mask(self.y)] = 1e6
        b, a, _ = select_local(x,self.y,0,2)
        np.testing.assert_array_equal(cols,b)
        np.testing.assert_array_equal(auc,a)

    def test_fallback(self):
        y = np.tile([1,1,1],(len(self.x),1))
        cols, auc, fallback = select_local(self.x,y,0)
        np.testing.assert_array_equal(cols,np.arange(18))
        self.assertTrue(np.isnan(auc).all() and fallback)

    def test_metrics_distinguish_all_and_selective(self):
        p = self.y.astype(float)
        r = selective_metrics(self.y,p, np.ones(len(p),bool))[0]
        self.assertEqual(r['n_within_attacks_positive'],80)
        self.assertEqual(r['n_selective_positive'],60)
        self.assertEqual(r['n_selective_negative'],60)
        self.assertEqual(r['roc_auc_selective'],1)
        only_k3 = np.tile([1,1,1],(3,1))
        self.assertTrue(np.isnan(selective_metrics(only_k3,only_k3)[0]['roc_auc_selective']))

    def test_fixed_g1_detection_and_local_probabilities(self):
        fit = {'relative': self.x}
        cal = {'relative': self.rng.normal(size=self.x.shape)}
        test = {'relative': self.rng.normal(size=(17,54))}
        args = SimpleNamespace(classifier_mlp_iterations=3)
        timer = Timer()
        members = fit_g1_members(args,timer,fit,cal,self.y,self.y,62)
        g = fit_equal_ensemble(members,cal,self.y,Candidate)
        members[g.name] = g
        baseline = g.predict(test)
        trials = fit_n_candidates(args,timer,members,fit,cal,self.y,self.y,62)
        for trial in trials.values():
            self.assertEqual(trial.threshold,g.threshold)
            np.testing.assert_array_equal(trial.predict(test)[0],baseline[0])
            np.testing.assert_array_equal(trial.predict(test)[2],baseline[2])
        np.testing.assert_array_equal(trials[N_METHODS[0]].scores(test)[1],members['F2_mlp_local'].scores(test)[1])
        for j in range(3):
            self.assertEqual(len(trials[N_METHODS[1]].metadata[f'n_channel_{j}_columns'].split(',')),9)
        for a,b in zip(baseline,g.predict(test)):
            np.testing.assert_array_equal(a,b)

    def test_selected_all_features_reproduce_local(self):
        from individual_models import fit_specialists
        a = fit_selected_specialists(self.x,self.y,62,3,18)
        b = fit_specialists(self.x,self.y,'mlp',False,62,3)
        np.testing.assert_array_equal(a.predict(self.x),b.predict(self.x))
