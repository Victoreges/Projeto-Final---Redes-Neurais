import unittest
import numpy as np
from classifiers import (MASKS, encode, decode, marginals, fit_set_model,
    fit_rejection, calibration_stats)

class TestMulticlass(unittest.TestCase):
    def test_mapping_and_marginals(self):
        np.testing.assert_array_equal(encode(MASKS),np.arange(8))
        p=np.eye(7)
        np.testing.assert_array_equal(decode(p)[0],np.arange(1,8))
        np.testing.assert_array_equal(marginals(p),MASKS[1:])
        np.testing.assert_array_equal(decode(p,1.01)[0],np.zeros(7))

    def test_conditional_training_and_missing_classes(self):
        rng=np.random.default_rng(12)
        x=rng.normal(size=(100,18)); y=MASKS[np.tile([0,1,2,3,4],20)]
        for kind in ('logistic','mlp'):
            m=fit_set_model(x,y,kind,3,3)
            np.testing.assert_allclose(m.scaler.mean_,x[y.any(axis=1)].mean(axis=0))
            p=m.predict(x); self.assertEqual(p.shape,(100,7))
            np.testing.assert_allclose(p.sum(axis=1),1)
            self.assertTrue((p[:,4:]==0).all())
            np.testing.assert_allclose(m.predict(x[:7]),p[:7])
        m=fit_set_model(x,MASKS[np.tile([0,7],50)],'logistic',1)
        self.assertTrue((m.predict(x)[:,6]==1).all())

    def test_rejection_matches_exhaustive(self):
        rng=np.random.default_rng(44)
        y=MASKS[rng.integers(0,8,1000)]; a=rng.random(1000)>.4
        p=rng.random((1000,7)); p/=p.sum(axis=1,keepdims=True)
        th,stats=fit_rejection(p,y,a)
        for t in [np.inf,0,*np.unique(p.max(axis=1))]:
            s=calibration_stats(decode(p,t)[0],y,a)
            self.assertGreaterEqual(stats['utility']+1e-12,s['utility'])
        np.testing.assert_equal(stats,calibration_stats(decode(p,th)[0],y,a))

    def test_gate_and_cardinality(self):
        y=MASKS[[1,1,3,3,7,0]]; a=np.array([1,0,1,1,1,1],bool)
        s=calibration_stats(np.array([1,1,3,7,7,0]),y,a)
        self.assertEqual(s['exact_selective'],.5)
        self.assertEqual(s['wrong_selective'],.25)
        self.assertEqual(s['false_alarm_assignment'],0)
        self.assertEqual(s['exact_k3'],1)
        # k=3 cannot inflate primary objective.
        t=calibration_stats(np.array([1,1,3,7,1,0]),y,a)
        self.assertEqual(s['utility'],t['utility'])

if __name__=='__main__': unittest.main()
