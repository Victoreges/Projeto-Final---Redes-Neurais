import unittest
from types import SimpleNamespace
import numpy as np
from classifiers import MASKS
from decision_stage import Candidate,fit_g1_members
from ensemble_calibration import fit_equal_ensemble
from o_refinement import fit_o_candidates
from p_refinement import (robust_reference,drift_features,CADENCE_NS,fit_p_candidates,
                           P_METHODS,joint_input,specialist_input)

class Timer:
    def measure(self,stage,name,fn,*a,**kw): return fn(*a,**kw)

class TestP(unittest.TestCase):
    def test_causal_and_gap(self):
        rng=np.random.default_rng(32); r=rng.normal(size=(260,3)); t=np.arange(len(r))*CADENCE_NS
        t[130:]+=CADENCE_NS
        ref=robust_reference(rng.normal(size=(100,3)))
        a,f=drift_features(r,t,ref,19)
        self.assertTrue(f[:42].all()); self.assertFalse(f[42]); self.assertTrue(f[130:172].all())
        self.assertFalse(f[172]); self.assertTrue(np.isfinite(a).all())
        r2=r.copy(); r2[100:]+=1e5
        b,_=drift_features(r2,t,ref,19)
        np.testing.assert_array_equal(a[:100],b[:100]); np.testing.assert_array_equal(a[100:119,:,:2],b[100:119,:,:2])
        r2=r.copy();r2[:,1]+=100
        b,_=drift_features(r2,t,ref,19)
        np.testing.assert_array_equal(a[:,0],b[:,0])
    def test_rolling_matches_naive(self):
        rng=np.random.default_rng(11);r=rng.normal(size=(130,3));t=np.arange(len(r))*CADENCE_NS
        rc,rs=robust_reference(r[:50]); x,f=drift_features(r,t,(rc,rs),4,12,5)
        for i in range(len(r)):
            past=r[max(0,i-4-12+1):max(0,i-4+1)]
            c,s=(rc,rs) if len(past)<5 else (np.median(past,0),None)
            if s is None: s=np.maximum(1.4826*np.median(abs(past-c),0),.25*rs)
            z=(r[i]-c)/s
            np.testing.assert_allclose(x[i,:,2],np.sign(z)*np.log1p(abs(z)))
            self.assertEqual(f[i],len(past)<5)
    def test_constant(self):
        r=np.zeros((150,3)); ref=robust_reference(r); a,f=drift_features(r,np.arange(len(r))*CADENCE_NS,ref,19)
        self.assertTrue(np.isfinite(a).all()); self.assertTrue(np.all(a[:,:,:1]==0)); self.assertTrue(np.all(a[:,:,2:]==0))
    def test_controls_and_p_outputs(self):
        rng=np.random.default_rng(62); y=np.tile(MASKS.astype(int),(12,1)); args=SimpleNamespace(classifier_mlp_iterations=3); timer=Timer()
        def b(n): return dict(relative=rng.normal(size=(n,54)),regime=rng.random((n,3,7)),drift=rng.normal(size=(n,3,4)))
        fit,cal,test=b(len(y)),b(len(y)),b(29)
        members=fit_g1_members(args,timer,fit,cal,y,y,62);g=fit_equal_ensemble(members,cal,y,Candidate);members[g.name]=g
        old=fit_o_candidates(args,timer,members,fit,cal,y,y,62)
        new=fit_p_candidates(args,timer,members,fit,cal,y,y,62)
        for name in ('N1_g1_local','O2_regime_local'):
            for a,z in zip(old[name].predict(test),new[name].predict(test)):np.testing.assert_array_equal(a,z)
        for name,k,d in zip(P_METHODS,(('regime',),('drift',),('regime','drift')),(7,4,11)):
            self.assertEqual(joint_input(test,k).shape,(29,54+3*d))
            self.assertEqual(specialist_input(test,k,0,True).shape,(29,36+3*d))
            self.assertEqual(specialist_input(test,k,0,False).shape,(29,18+d))
            np.testing.assert_array_equal(new[name].scores(test)[1],new['O2_regime_local'].scores(test)[1])
            self.assertTrue(np.isfinite(new[name].scores(test)[0]).all())
