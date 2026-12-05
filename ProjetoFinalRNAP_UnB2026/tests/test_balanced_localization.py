import unittest
import numpy as np
from classifiers import MASKS, fit_set_model, decode
from classifiers import balance_plan, fit_balanced_set_model

class TestBalance(unittest.TestCase):
    def setUp(self):
        self.y=np.repeat(np.arange(1,8),[8,10,6,7,9,8,30])
        self.x=np.random.default_rng(13).normal(size=(len(self.y),18))
    def test_weights(self):
        ids,w,c,fc,m=balance_plan(self.y,'weighted',4)
        np.testing.assert_array_equal(ids,np.arange(len(self.y)))
        np.testing.assert_array_equal(c,fc)
        np.testing.assert_allclose(m,np.full(7,len(self.y)/7))
        self.assertAlmostEqual(w.mean(),1.)
    def test_oversample(self):
        ids,w,c,fc,m=balance_plan(self.y,'oversampled',4)
        self.assertIsNone(w)
        self.assertEqual(len(np.unique(ids)),len(self.y))
        np.testing.assert_array_equal(fc,np.full(7,30))
        np.testing.assert_array_equal(m,fc)
        np.testing.assert_array_equal(ids,balance_plan(self.y,'oversampled',4)[0])
    def test_missing_class(self):
        for policy in ('weighted','oversampled'):
            _,_,_,fc,m=balance_plan(np.array([1,1,7]),policy,4)
            np.testing.assert_array_equal(fc[1:6],0)
            np.testing.assert_array_equal(m[1:6],0)
            self.assertEqual(m[0],m[6])
    def test_models_and_no_normal_leakage(self):
        x=np.vstack([self.x,np.full((12,18),1e6)])
        labels=MASKS[np.r_[self.y,np.zeros(12,int)]]
        for kind in ('logistic','mlp'):
            old=fit_set_model(x,labels,kind,4,3)
            for policy in ('weighted','oversampled'):
                m=fit_balanced_set_model(x,labels,kind,policy,4,3)
                np.testing.assert_array_equal(m.scaler.mean_,old.scaler.mean_)
                p=m.predict(x)
                np.testing.assert_allclose(p.sum(axis=1),1)
                np.testing.assert_allclose(m.predict(x[:4]),p[:4])
                self.assertTrue(np.isin(decode(p)[0],np.arange(1,8)).all())
                m2=fit_balanced_set_model(x,labels,kind,policy,4,3)
                np.testing.assert_array_equal(m.predict(x),m2.predict(x))
                self.assertEqual(m.fit_indices_sha256,m2.fit_indices_sha256)
    def test_single_class(self):
        for policy in ('weighted','oversampled'):
            m=fit_balanced_set_model(self.x,MASKS[np.full(len(self.x),7)],'mlp',policy,4,3)
            np.testing.assert_array_equal(m.predict(self.x)[:,6],1.)

if __name__=='__main__': unittest.main()
