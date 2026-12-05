"""Testes dos diagnósticos descritivos M."""
import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from classifiers import chronological_blocks
from diagnostics import (ATTR_NAMES, STEP, correlation, drift, history_flags,
                         paired_rows, prediction_rows, profile_rows, score_summary, stats)
from pipeline import attack_reference_scale

class TestDiagnostics(unittest.TestCase):
    def test_attributes(self):
        self.assertEqual(len(ATTR_NAMES),18)
        self.assertEqual(ATTR_NAMES[-1],'absolute_relative_residual')

    def test_profile_gaps(self):
        ts=np.arange(8,dtype=np.int64)*STEP; ts[4:]+=STEP
        r,n=correlation(np.arange(8.),ts,1)
        self.assertEqual(n,6); self.assertAlmostEqual(r,1.)
        self.assertEqual(correlation(np.arange(8.),ts,4)[1],0)
        raw=np.tile(np.arange(1200.)[:,None],(1,3))
        times=pd.date_range('2023-01-01',periods=len(raw),freq='15min',tz='UTC')
        parts=chronological_blocks(len(raw)); train=raw[parts[0]]
        rows=profile_rows({},raw,times,parts,attack_reference_scale(train),StandardScaler().fit(train))
        self.assertEqual(len(rows),15); self.assertEqual(rows[0]['ks'],0.)
        self.assertGreater(rows[-1]['ks'],.99)

    def test_empty_drift(self):
        self.assertEqual(stats([])['n'],0)
        self.assertTrue(np.isnan(stats([])['q50']))
        a=np.array([1.,2.,3.]); self.assertEqual(drift(a,a)['ks'],0.)
        self.assertAlmostEqual(drift(a,a+10,2)['wasserstein_scaled'],5.)

    def test_history_excludes_target(self):
        y=np.zeros((8,3),int); y[3,1]=1
        flags=history_flags(y,np.arange(5),3)
        np.testing.assert_array_equal(flags[:,1],[False,True,True,True,False])
        self.assertFalse(flags[:,0].any())

    def test_pairing_and_prediction(self):
        raw=np.tile(np.arange(8.)[:,None],(1,3)); scaler=StandardScaler().fit(raw)
        y=np.zeros_like(raw,dtype=int); y[3:5,0]=1
        changed=raw.copy(); changed[3:5,0]+=1
        starts=np.arange(5); ix=starts+3
        a=scaler.transform(raw[ix]).astype(np.float32); b=scaler.transform(changed[ix]).astype(np.float32)
        q=np.stack([a-2,a-1,a,a+1,a+2],-1)
        clean=SimpleNamespace(targets=a,predictions=a,residuals=np.zeros_like(a),quantiles_full=q,y_event=np.zeros(len(a)),y_var=np.zeros_like(a))
        sc=SimpleNamespace(targets=b,predictions=a,residuals=b-a,quantiles_full=q,y_event=y[ix].any(1),y_var=y[ix])
        attack=SimpleNamespace(data=changed,variable_labels=y)
        rows=paired_rows({},sc,clean,attack,raw,starts,3,scaler,clean)
        attacked=next(r for r in rows if r['feature']=='kWh_to_installation' and r['group']=='attacked')
        self.assertEqual(attacked['n_targets'],2)
        self.assertAlmostEqual(attacked['absolute_delta_raw_mean'],1.)
        self.assertEqual(attacked['history_prediction_shift_std_mean'],0.)
        self.assertEqual(attacked['coverage_clean_target_clean_history'],1.)
        p=prediction_rows({},'clean',clean,scaler,clean)
        self.assertEqual(p[0]['mae_std'],0.); self.assertEqual(p[0]['coverage_q05_q95'],1.)
        with self.assertRaises(AssertionError):
            paired_rows({},sc,clean,attack,raw,starts[::-1],3,scaler,clean)

    def test_score_separability(self):
        score=np.array([.1,.2,.9,.8]); y=np.array([0,0,1,1],bool)
        r=score_summary({},'test','event','G1',score,y,y,.5)
        self.assertEqual(r['roc_auc'],1.); self.assertEqual(r['pr_auc'],1.)
        self.assertEqual(r['event_normal_positive_rate'],0.)
        self.assertEqual(r['positive_positive_rate'],1.)
        self.assertTrue(np.isnan(r['roc_auc_within_attacks']))
