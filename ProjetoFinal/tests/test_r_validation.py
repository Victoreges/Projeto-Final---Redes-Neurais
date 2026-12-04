import unittest
import numpy as np
from pipeline import inject_fdi
from r_validation import enforce_nonnegative, attack_audit, stratified_detection, stratified_channel

class TestR(unittest.TestCase):
    def setUp(self):
        self.raw = np.tile([0., .001, .5], (1200,1))
        self.scale = np.array([.1,.1,.5])
        self.original = inject_fdi(self.raw,.2,3,.1,4,self.scale,'relative',62,15)
        self.trial = enforce_nonnegative(self.raw,self.original)

    def test_domain_amplitude_and_labels(self):
        a,b=self.original,self.trial
        self.assertTrue((a.data<0).any())
        self.assertTrue((b.data>=0).all())
        np.testing.assert_allclose(abs(a.data-self.raw),abs(b.data-self.raw),rtol=1e-12,atol=1e-15)
        for key in ('event_labels','variable_labels','episode_id','episode_position','magnitude'):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        np.testing.assert_array_equal(b.data[~b.variable_labels.astype(bool)],self.raw[~b.variable_labels.astype(bool)])
        for ep in np.unique(b.episode_id[b.event_labels.astype(bool)]):
            delta=b.data[b.episode_id==ep]-self.raw[b.episode_id==ep]
            self.assertTrue((np.sign(delta)==np.sign(delta[0])).all())

    def test_original_not_modified_and_seed(self):
        other=inject_fdi(self.raw,.2,3,.1,4,self.scale,'relative',62,15)
        np.testing.assert_array_equal(other.data,self.original.data)
        new=inject_fdi(self.raw,.2,3,.1,4,self.scale,'relative',1000062,15)
        self.assertFalse(np.array_equal(new.event_labels,other.event_labels))

    def test_audit_and_strata(self):
        audit,z,n,y=attack_audit(self.raw,self.trial,self.original,np.arange(len(self.raw)))
        self.assertEqual(audit['r_n_negative_attacked'],0)
        self.assertGreater(audit['r_n_negative_original'],0)
        self.assertGreater(audit['r_n_direction_changed'],0)
        d=stratified_detection(y.any(1),z,n,y)
        self.assertEqual(d['r_recall_mixed_zero_origin'],1.)
        self.assertEqual(d['r_n_mixed_zero_origin'],int(y.any(1).sum()))
        v=stratified_channel(y[:,0],z[:,0],n[:,0],y[:,0])
        self.assertEqual(v['r_recall_zero_origin'],1.)
        self.assertTrue(np.isnan(v['r_recall_nonzero_origin']))

    def test_invalid_domain(self):
        x=self.raw.copy();x[0,0]=-1
        with self.assertRaises(ValueError): enforce_nonnegative(x,self.original)

if __name__=='__main__': unittest.main()
