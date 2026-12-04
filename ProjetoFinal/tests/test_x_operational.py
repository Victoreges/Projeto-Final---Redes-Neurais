import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from alora_core import ALoRaFiveQuantilePredictor, score_loader
from pipeline import PredictiveMeterDataset, make_loader
from x_operational import score_operational, OperationalPolicy, save_bundle, load_bundle
from p_refinement import P_METHODS
from q_refinement import Q_METHODS
from decision_stage import Candidate

class Counter:
    def __init__(self,p): self.p=np.asarray(p,float); self.calls=0
    def predict(self,b): self.calls+=1; return np.tile(self.p,(len(b['relative']) if isinstance(b,dict) else len(b),1))

class TestOperational(unittest.TestCase):
    def test_no_svd_and_exact_quantiles(self):
        raw=np.random.default_rng(2).normal(size=(40,3)); ts=pd.date_range('2024-01-01',periods=40,freq='15min',tz='UTC')
        ds=PredictiveMeterDataset(raw,ts,8); loader=make_loader(ds,16,False); dev=torch.device('cpu')
        model=ALoRaFiveQuantilePredictor(7,3,8,2,1,0.)
        expected=score_loader(model,loader,dev,.01)
        with patch('torch.linalg.svdvals',side_effect=AssertionError('SVD na operação')):
            actual=score_operational(model,loader,dev)
        for k in ('quantiles_full','quantiles','targets','predictions','residuals'):
            np.testing.assert_array_equal(getattr(expected,k),getattr(actual,k))

    def test_reuse_and_separate_local(self):
        b={'relative':np.zeros((4,54)),'regime':np.zeros((4,3,7))}
        joint,local,ctx,individual=Counter([.5]+[.5/7]*7),Counter([.2,.3,.4]),Counter([.3,.4,.5]),Counter([.1,.2,.3])
        p=OperationalPolicy(P_METHODS[0],joint,local,ctx)
        e,v,_=p(b); np.testing.assert_array_equal(v,np.tile([.2,.3,.4],(4,1)))
        self.assertEqual((joint.calls,local.calls,ctx.calls,individual.calls),(1,1,1,0))
        q=OperationalPolicy(Q_METHODS[2],joint,local,ctx,individual)
        e2,v2,_=q(b); np.testing.assert_array_equal(e,e2)
        np.testing.assert_array_equal(v2,np.tile([.1,.2,.3],(4,1)))
        self.assertEqual((joint.calls,local.calls,ctx.calls,individual.calls),(2,2,2,1))

    def test_bundle_roundtrip(self):
        model=ALoRaFiveQuantilePredictor(7,3,8,2,1,0.)
        args=SimpleNamespace(d_model=8,n_heads=2,e_layers=1,dropout=0.)
        b={'relative':np.zeros((4,54)),'regime':np.zeros((4,3,7))}
        p=OperationalPolicy(P_METHODS[0],Counter([.5]+[.5/7]*7),Counter([.2,.3,.4]),Counter([.3,.4,.5]))
        c=Candidate(P_METHODS[0],'P1','multiple',p,threshold=.4,variable_thresholds=np.array([.2,.3,.4]))
        scaler=StandardScaler().fit(np.arange(12).reshape(4,3))
        with TemporaryDirectory() as d:
            path=Path(d)/'test.joblib'; save_bundle(path,model,{c.name:c},scaler,{},{},{},np.ones(3),np.ones(3),args,{'meter_id':'42'})
            with self.assertRaises(ValueError): load_bundle(path,torch.device('cpu'))
            restored,data=load_bundle(path,torch.device('cpu'),True)
            for a,z in zip(c.predict(b),data['methods'][c.name].predict(b)): np.testing.assert_array_equal(a,z)
            for k,v in model.state_dict().items(): torch.testing.assert_close(v,restored.state_dict()[k],atol=0,rtol=0)
