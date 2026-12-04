import unittest
import numpy as np
from features import augment_temporal as augment
from classifiers import fit_fusion
from classifiers import fit_balanced_set_model

class TestTemporal(unittest.TestCase):
    def setUp(self):
        self.r=np.arange(30,dtype=float).reshape(10,3)-5
        self.x=np.ones((10,18)); self.t=np.arange(10,dtype=np.int64)*900_000_000_000
    def test_shapes_and_moments(self):
        a=augment(self.x,self.r,self.t,'temporal'); self.assertEqual(a.shape,(10,43))
        np.testing.assert_array_equal(a[:,:18],self.x)
        np.testing.assert_array_equal(a[3,18:22],self.r[3::-1,0])
        self.assertAlmostEqual(a[3,22],self.r[:4,0].mean()); self.assertAlmostEqual(a[3,23],self.r[:4,0].std())
        self.assertEqual(a[3,24],3); self.assertEqual(a[3,-1],1)
        np.testing.assert_array_equal(augment(self.x,self.r,self.t,'signed')[:,18:],self.r)
    def test_future_invariance(self):
        a=augment(self.x,self.r,self.t,'temporal'); self.r[5:]+=9999
        np.testing.assert_array_equal(a[:5],augment(self.x,self.r,self.t,'temporal')[:5])
    def test_gap_and_block_reset(self):
        self.t[5:]+=900_000_000_000
        a=augment(self.x,self.r,self.t,'temporal'); self.assertEqual(a[5,-1],0); self.assertEqual(a[6,-1],1/3)
        np.testing.assert_array_equal(a[5:],augment(self.x[5:],self.r[5:],self.t[5:],'temporal'))
    def test_invalid_timestamps(self):
        self.t[1]=self.t[0]
        with self.assertRaises(ValueError): augment(self.x,self.r,self.t,'temporal')
    def test_fit_augmented(self):
        y=((np.arange(10)[:,None]+np.arange(3))%3==0).astype(int); y[0]=0
        a=augment(self.x,self.r,self.t,'temporal')
        for kind in ('logistic','mlp'):
            f=fit_fusion(a,y,f'supervised_{kind}_full',1,2,full_feature_count=43)
            self.assertEqual(f.predict(a).shape,(10,3))
            for policy in ('weighted','oversampled'):
                m=fit_balanced_set_model(a,y,kind,policy,1,2,full_feature_count=43)
                np.testing.assert_allclose(m.predict(a).sum(1),1)
if __name__=='__main__': unittest.main()
