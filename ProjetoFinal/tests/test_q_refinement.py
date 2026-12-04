import unittest
from types import SimpleNamespace
import numpy as np
from classifiers import MASKS
from decision_stage import Candidate, fit_g1_members
from ensemble_calibration import fit_equal_ensemble
from p_refinement import fit_p_candidates, P_METHODS
from q_refinement import (Q_METHODS, CADENCE_NS, immediate_post_mask, post_weights,
                          penalized_threshold, fit_q_candidates)

class Timer:
    def measure(self, stage, name, fn, *a, **kw): return fn(*a,**kw)

class TestQ(unittest.TestCase):
    def test_post_mask_sparse_and_gap(self):
        y=np.array([0,1,1,0,0,1,0,0]); t=np.arange(len(y))*CADENCE_NS; t[6:]+=CADENCE_NS
        np.testing.assert_array_equal(immediate_post_mask(y,t,np.array([0,2,3,4,6,7])),[0,0,1,0,0,0])
    def test_weights(self):
        y=np.array([1,0,0,1,0]); p=np.array([0,1,0,0,1],bool)
        w=post_weights(y,p); self.assertAlmostEqual(w.mean(),1.); self.assertAlmostEqual(w[1]/w[0],2.)
        np.testing.assert_array_equal(post_weights(y,np.zeros_like(p)),np.ones(len(y)))
        with self.assertRaises(ValueError):post_weights(y,y)
    def test_calibration_grid(self):
        s=np.array([.1,.2,.4,.5,.6,.7,.8,.9]); y=np.array([0,0,0,1,0,1,1,1],bool); p=np.array([0,0,0,0,1,0,0,0],bool)
        base=.45; t=penalized_threshold(s,y,p,base)
        def obj(t):
            a=s>t; return (2*(a&y).sum()/(a.sum()+y.sum())-.5*a[p].mean(),2*(a&y).sum()/(a.sum()+y.sum()),t)
        grid=np.unique(np.r_[np.quantile(s,np.linspace(.5,.999,300)),base])
        self.assertEqual(t,max(grid,key=obj)); self.assertGreaterEqual(obj(t)[0],obj(base)[0])
        self.assertEqual(penalized_threshold(s,y,np.zeros_like(p),base),base)
        self.assertEqual(penalized_threshold(s,y,p,base,0),base)
    def test_pairs(self):
        rng=np.random.default_rng(62); y=np.tile(MASKS.astype(int),(12,1)); args=SimpleNamespace(classifier_mlp_iterations=3); timer=Timer()
        def b(n):return dict(relative=rng.normal(size=(n,54)),regime=rng.random((n,3,7)),drift=rng.normal(size=(n,3,4)))
        f,c,t=b(len(y)),b(len(y)),b(29)
        m=fit_g1_members(args,timer,f,c,y,y,62); g=fit_equal_ensemble(m,c,y,Candidate);m[g.name]=g
        m.update(fit_p_candidates(args,timer,m,f,c,y,y,62,only_regime=True))
        self.assertNotIn(P_METHODS[1],m)
        p=(~y.any(1)) & (np.arange(len(y))%16==0)
        q=fit_q_candidates(args,timer,m,f,c,y,y,p,p,62)
        np.testing.assert_array_equal(q[Q_METHODS[1]].scores(t)[0],m[P_METHODS[0]].scores(t)[0])
        np.testing.assert_array_equal(q[Q_METHODS[0]].scores(t)[0],q[Q_METHODS[2]].scores(t)[0])
        for x in q.values():
            np.testing.assert_array_equal(x.scores(t)[1],m['O2_regime_local'].scores(t)[1])
            self.assertEqual(x.metadata['q_cal_post_count'],p.sum())
        self.assertGreaterEqual(q[Q_METHODS[1]].metadata['q_cal_objective'],m[P_METHODS[0]].validation_f1-.5*m[P_METHODS[0]].metadata['q_cal_post_fpr']-1e-12)
