import unittest
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from alora_core import ALoRaFiveQuantilePredictor, score_loader
from pipeline import PredictiveMeterDataset, make_loader, fit_empirical_tail_model
from features import fit_quantile_reference, fit_five_reference
from improvements import relative_floor
from individual_features import feature_blocks
from individual_models import fit_classifier
from o_refinement import regime_features
from w_cost import operational_features, predictor_inventory, classifier_inventory, measure, predictor_conditions, methods_for, BASE_METHODS

class TestCost(unittest.TestCase):
    def test_operational_equivalence(self):
        r=np.random.default_rng(7).random((80,3)); ts=pd.date_range('2024-01-01',periods=len(r),freq='15min',tz='UTC')
        scaler=StandardScaler().fit(r); ds=PredictiveMeterDataset(scaler.transform(r),ts,8)
        model=ALoRaFiveQuantilePredictor(7,3,8,2,1,0.)
        sc=score_loader(model,make_loader(ds,32,False),torch.device('cpu'),.01)
        refs=(fit_empirical_tail_model(sc.residuals),fit_quantile_reference(sc.quantiles,sc.targets),fit_five_reference(sc.quantiles_full,sc.targets))
        floor=relative_floor(r); scale=r.std(0)
        expected=feature_blocks(sc,ts[ds.starts+7],*refs,scaler,floor)
        actual=operational_features(sc,r,ds.starts,7,*refs,scaler,floor,scale)
        np.testing.assert_array_equal(expected['relative'],actual['relative'])
        np.testing.assert_array_equal(regime_features(r,ds.starts,7,scale),actual['regime'])
        self.assertNotIn('regime',operational_features(sc,r,ds.starts,7,*refs,scaler,floor,scale,False))
    def test_inventory(self):
        m=ALoRaFiveQuantilePredictor(15,3,128,4,3,0.)
        p=predictor_inventory(m); self.assertEqual(p['w_transformer_parameters'],sum(x.numel() for x in m.parameters()))
        self.assertGreater(p['w_transformer_state_dict_bytes'],p['w_transformer_parameter_bytes'])
        rng=np.random.default_rng(8); x=rng.random((80,25)); y=np.arange(80)%2
        c=fit_classifier(x,y,'mlp',2,62,2); d=classifier_inventory([c]); self.assertEqual(d['w_mlp_parameters'],25*32+32+32*16+16+16+1)
        self.assertEqual(d['w_mlp_mac_per_unique_forward'],25*32+32*16+16)
        self.assertEqual(len(BASE_METHODS),3); self.assertEqual(len(predictor_conditions()),2)
        self.assertEqual(len(methods_for(0.,.30)),1)
    def test_measure(self):
        data=measure(lambda:np.sum([1,2,3]),lambda:None,torch.device('cpu'),3,1)
        self.assertEqual(data['w_repetitions'],3); self.assertGreater(data['w_latency_p50_ms'],0)
        self.assertGreaterEqual(data['w_latency_p95_ms'],data['w_latency_p50_ms'])
