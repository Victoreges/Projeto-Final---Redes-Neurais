import unittest
import numpy as np
import torch
from alora_core import ALoRaQuantilePredictor, ALoRaTFDIPredictor, prediction_objective, set_seed
from features import fit_quantile_reference, quantile_features, interval_diagnostics
from pipeline import fit_violation_threshold

class QuantileTests(unittest.TestCase):
    def test_head_and_seed(self):
        set_seed(62); a=ALoRaTFDIPredictor(15,3,8,2,1); next_a=torch.rand(4)
        set_seed(62); b=ALoRaQuantilePredictor(15,3,8,2,1); next_b=torch.rand(4)
        torch.testing.assert_close(next_a,next_b,rtol=0,atol=0)
        for name,v in a.state_dict().items(): torch.testing.assert_close(v,b.state_dict()[name],rtol=0,atol=0)
        x=torch.randn(4,15,3); q,_=b(x); m,_=a(x)
        self.assertEqual(q.shape,(4,3,3)); self.assertTrue(torch.all(torch.diff(q,dim=-1)>=0)); torch.testing.assert_close(q[...,1],m,rtol=0,atol=0)
        loss=prediction_objective(q,torch.randn(4,3),'quantile',feature_weights=(2,1,2)); loss.backward()
        self.assertTrue(torch.isfinite(loss)); self.assertTrue(torch.isfinite(b.interval_head.weight.grad).all())
    def test_pinball(self):
        q=torch.tensor([[[0.,1.,2.]]]); y=torch.tensor([[1.]])
        self.assertAlmostEqual(prediction_objective(q,y,'quantile').item(),.2/3,places=6)
    def test_scores(self):
        q=np.array([[[0.,1.,2.]],[[0.,1.,2.]],[[0.,1.,2.]]]); y=np.array([[1.],[1.5],[3.]])
        ref=fit_quantile_reference(q[:2],y[:2]); f=quantile_features(q,y,ref)
        np.testing.assert_allclose(f['quantile_violation'][:,0],[0,0,1]); np.testing.assert_allclose(f['quantile_normalized'][:,0],[0,.25,1]); np.testing.assert_allclose(f['quantile_empirical'][:,0],[-np.log(1),-np.log(2/3),-np.log(1/3)])
        # Earlier scores independent of later measurements.
        np.testing.assert_array_equal(f['quantile_empirical'][:2],quantile_features(q[:2],y[:2],ref)['quantile_empirical'])
        diag=interval_diagnostics(q,y,np.array([[0],[1],[1]],bool),ref); self.assertAlmostEqual(diag['coverage_attacked_channel'][0],.5)
    def test_degenerate_width(self):
        q=np.zeros((3,1,3)); y=np.zeros((3,1)); ref=fit_quantile_reference(q,y)
        self.assertTrue(np.isfinite(quantile_features(q,y,ref)['quantile_normalized']).all())
        threshold,_=fit_violation_threshold([0,0,1],[1,0,1]); self.assertGreater(threshold,0)
        threshold,_=fit_violation_threshold([0,0],[1,0]); self.assertEqual(threshold,float('inf'))
        q[0,0,0]=1
        with self.assertRaises(ValueError): quantile_features(q,y,ref)
if __name__=='__main__': unittest.main()
