import unittest
import numpy as np
from classifiers import (chronological_blocks, fusion_features, fit_fusion, METHODS,
                               shared_thresholds, fpr_budget_threshold, TRADITIONAL_COLUMNS)

class TestFusion(unittest.TestCase):
    def test_chronological_disjoint(self):
        for n in (2400,70174,70175):
            blocks=chronological_blocks(n)
            self.assertEqual(blocks[-1].start,int(.7*n)+int(.15*n))
            self.assertEqual(blocks[-1].stop,n)
            self.assertEqual(blocks[0].start,0)
            self.assertTrue(all(a.stop==b.start for a,b in zip(blocks,blocks[1:])))
            self.assertEqual(len(np.unique(np.concatenate([np.arange(n)[b] for b in blocks]))),n)

    def test_features(self):
        r=np.array([[-2,3,4],[1,2,3]],float)
        q=np.zeros((2,3,3));q[...,0]=-1;q[...,2]=2
        mat={k:np.full((2,3),v) for k,v in [('quantile_normalized',.3),('quantile_violation',.4),('empirical_global',.5),('quantile_empirical',.6)]}
        x=fusion_features(r,q,mat)
        np.testing.assert_allclose(x[0,:6],[2,3,.3,.4,.5,.6])
        np.testing.assert_allclose(x[0,TRADITIONAL_COLUMNS],[2,.5,3,.5,4,.5])
        # Future rows cannot change features of the current row.
        np.testing.assert_array_equal(x[:1],fusion_features(r[:1],q[:1],{k:v[:1] for k,v in mat.items()}))

    def test_models_and_independent_inference(self):
        rng=np.random.default_rng(6);x=rng.random((256,18)); y=np.column_stack([x[:,0]>.8,x[:,6]>.8,x[:,12]>.8]).astype(int)
        for name in METHODS:
            model=fit_fusion(x[:192],y[:192],name,62,3)
            np.testing.assert_allclose(model.scaler.mean_,x[:192,model.columns].mean(axis=0))
            p=model.predict(x[192:]); self.assertEqual(p.shape,(64,3))
            self.assertTrue(np.all((p>=0)&(p<=1)))
            np.testing.assert_allclose(p[:1],model.predict(x[192:193]),atol=1e-12)
            self.assertEqual(len(model.columns),6 if 'traditional' in name else 18)

    def test_threshold_or_and_budget(self):
        p=np.array([[.5,.3,.4],[.6,.5,.3],[.3,.6,.6]])
        for th in [.5,.6,0.,1.]:
            np.testing.assert_array_equal((p>=shared_thresholds(th)).any(1),p.max(1)>th)
        scores=np.r_[np.arange(20)/20,[.2,.3,.9]];y=np.r_[np.zeros(20),np.ones(3)]
        for budget in [.05,.1,.2]:
            th=fpr_budget_threshold(scores,y,budget)
            self.assertLessEqual((scores[y==0]>th).mean(),budget)
        self.assertEqual(fpr_budget_threshold(np.ones(10),np.zeros(10),.1),1.)

if __name__=='__main__': unittest.main()
