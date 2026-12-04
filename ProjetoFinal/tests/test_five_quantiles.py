import unittest
import numpy as np
import torch
from alora_core import ALoRaQuantilePredictor, ALoRaFiveQuantilePredictor, prediction_objective
from features import augment_five as augment,fit_five_reference as fit_reference,five_diagnostics as diagnostics
from classifiers import fit_fusion
from classifiers import fit_balanced_set_model

class TestFiveQuantiles(unittest.TestCase):
    def test_model_paired_and_grad(self):
        kw=dict(context_len=15,d_model=8,n_heads=2,e_layers=1)
        torch.manual_seed(4); a=ALoRaQuantilePredictor(**kw); rng=torch.get_rng_state()
        torch.manual_seed(4); b=ALoRaFiveQuantilePredictor(**kw)
        torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
        for k,v in a.state_dict().items(): torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
        x=torch.randn(3,15,3); q,_=b(x); q3,_=a(x)
        self.assertEqual(q.shape,(3,3,5)); self.assertTrue((q.diff(dim=-1)>=0).all())
        torch.testing.assert_close(q[..., [0,2,4]],q3,rtol=0,atol=0)
        loss=prediction_objective(q,torch.randn(3,3),'quantile',feature_weights=(2,1,2)); loss.backward()
        self.assertTrue(torch.isfinite(b.inner_fraction_head.weight.grad).all()); self.assertGreater(b.inner_fraction_head.weight.grad.abs().sum().item(),0)
    def test_pinball_five(self):
        q=torch.tensor([[[0.,1.,2.,3.,4.]]]); y=torch.tensor([[2.]])
        self.assertAlmostEqual(prediction_objective(q,y,'quantile').item(),.28,places=6)
    def test_features(self):
        q=np.tile(np.arange(5.),(7,3,1)); y=np.repeat(np.array([-1.,0.,1.,2.,3.,4.,5.])[:,None],3,axis=1); x=np.ones((7,18)); ref=fit_reference(q,y)
        f=augment(x,q,y,ref); self.assertEqual(f.shape,(7,42))
        np.testing.assert_array_equal(f[:,:18],x); np.testing.assert_array_equal(f[:,18:21],y-2)
        np.testing.assert_allclose(f[:,24],[.05,.05,.25,.5,.75,.95,.95]); np.testing.assert_allclose(f[:,21],2.)
        np.testing.assert_array_equal(f[:4],augment(x[:4],q[:4],y[:4],ref))
        d=diagnostics(q,y,np.zeros_like(y,bool),ref); np.testing.assert_allclose(d['q5_coverage_iqr'],3/7)
    def test_ties_and_crossing(self):
        q=np.zeros((5,3,5)); y=np.zeros((5,3)); ref=fit_reference(q,y)
        self.assertTrue(np.isfinite(augment(np.ones((5,18)),q,y,ref)).all())
        q[0,0,0]=1
        with self.assertRaises(ValueError): fit_reference(q,y)
    def test_classifier_fit(self):
        rng=np.random.default_rng(1); q=np.tile(np.arange(5.),(32,3,1)); y=rng.normal(size=(32,3)); x=augment(np.ones((32,18)),q,y,fit_reference(q,y)); labels=np.array([[(i>>j)&1 for j in range(3)] for i in range(32)])
        for kind in ('logistic','mlp'):
            f=fit_fusion(x,labels,f'supervised_{kind}_full',1,2,full_feature_count=42); self.assertEqual(f.predict(x).shape,(32,3))
            for policy in ('weighted','oversampled'):
                m=fit_balanced_set_model(x,labels,kind,policy,1,2,full_feature_count=42); np.testing.assert_allclose(m.predict(x).sum(1),1)
if __name__=='__main__': unittest.main()
