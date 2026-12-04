import unittest
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from pipeline import PredictiveMeterDataset, attack_reference_scale
from robust_training import RobustHistoryDataset

class TestRobustTraining(unittest.TestCase):
    def setUp(self):
        self.raw=np.random.default_rng(7).uniform(.01,2,(250,3)); self.scaler=StandardScaler().fit(self.raw)
        self.base=PredictiveMeterDataset(self.scaler.transform(self.raw),pd.date_range('2024-01-01',periods=250,freq='15min',tz='UTC'),16)
    def dataset(self,rate): return RobustHistoryDataset(self.base,rate,self.scaler,attack_reference_scale(self.raw),[.02,.05,.1,.2],42)
    def test_paired_masks_and_targets(self):
        zero,a,b=map(self.dataset,(0,.1,.3)); self.assertFalse(zero.selected.any()); self.assertEqual(a.selected.sum(),round(.1*len(a))); self.assertEqual(b.selected.sum(),round(.3*len(b))); self.assertFalse((a.selected&~b.selected).any())
        old=self.base.data.clone()
        for i in range(len(b)):
            hist,target,*_=self.base[i]; h0,t0,*_=zero[i]; h,t,*_=b[i]
            torch.testing.assert_close(h0,hist,rtol=0,atol=0); torch.testing.assert_close(t0,target,rtol=0,atol=0); torch.testing.assert_close(t,target,rtol=0,atol=0)
            if b.selected[i]:
                self.assertFalse(torch.equal(h,hist)); torch.testing.assert_close(h[:-b.lengths[i]],hist[:-b.lengths[i]],rtol=0,atol=0)
            else: torch.testing.assert_close(h,hist,rtol=0,atol=0)
            if a.selected[i]: torch.testing.assert_close(a[i][0],h,rtol=0,atol=0)
        torch.testing.assert_close(old,self.base.data,rtol=0,atol=0)
    def test_rng_isolation(self):
        before=torch.random.get_rng_state().clone(); self.dataset(.3); torch.testing.assert_close(before,torch.random.get_rng_state(),rtol=0,atol=0)
    def test_reproducibility(self):
        a,b=self.dataset(.3),self.dataset(.3); np.testing.assert_array_equal(a.selected,b.selected); np.testing.assert_array_equal(a.channels,b.channels); np.testing.assert_array_equal(a.magnitudes,b.magnitudes)

    def test_zero_rate_loader_preserves_original_order(self):
        from pipeline import make_loader
        torch.manual_seed(62); original=list(make_loader(self.base,16,True))
        torch.manual_seed(62); control=list(make_loader(self.dataset(0),16,True))
        self.assertEqual(len(original),len(control))
        for a,b in zip(original,control):
            for x,y in zip(a,b): torch.testing.assert_close(x,y,rtol=0,atol=0)
