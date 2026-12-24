"""Small deterministic tests. No network access needed."""
import unittest
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from graph import incidence,weights,components
from exact import law
from audits import upper
from adaptive import folds,chord_min


class Checks(unittest.TestCase):
    def test_dependent_signed_sum(self):
        # Three private signs and one inactive row, with two nominations of row 2.
        s,p,r=law(np.array([2,2,-1]))
        values=np.array([x+y+29*z+14*v for x,y,z,v in product([-1,1],repeat=4)])
        np.testing.assert_allclose(p,[(values==j).mean() for j in s])
        self.assertLessEqual(np.mean(abs(values)>r),.05)
        self.assertGreater(np.mean(abs(values)>r-1),.05)

    def test_weights_and_components(self):
        p=np.array([1,0,-1,2,5,-1,7,6,9,8])
        A=incidence(p)
        w,lo,hi=weights(A)
        self.assertLessEqual(max(A.T@w),1+1e-10)
        self.assertLess(hi-lo,hi*1e-7)
        for key in ['nearest','reach']:
            f=folds(p,key)
            self.assertTrue(np.all(f[p>=0]==f[p[p>=0]]))
        self.assertEqual(len(np.unique(components(p))),5)

    def test_upper_cutoff(self):
        got=upper(20,10,np.arange(11))
        for h,value in enumerate(got):
            self.assertEqual(value,max(b for b in range(21) if hypergeom.cdf(h,20,b,10)>.01))

    def test_mixture_bound(self):
        x=np.linspace(-1,1,11)
        p=np.log1p(.3*(.1-x))
        m=np.log1p(-.3*(.1-x))
        # No small groups. The constraint s <= 0 gives a minimum at zero.
        from adaptive import GAMMA
        lower=chord_min(p[None,:],m[None,:],x,1,np.zeros((1,len(GAMMA))))
        self.assertLessEqual(lower[0],np.log1p(.6*.3*.1)+1e-12)

    def test_saved_comparisons(self):
        out=Path(__file__).resolve().parent/'results'
        d=pd.read_csv(out/'verification.csv')
        self.assertEqual(len(d),23)
        self.assertTrue(d.match.all())
        a=pd.read_csv(out/'table2_adaptive.csv')
        self.assertEqual(set(a.split),{'nearest','reach'})
        self.assertTrue(np.all(a.groups*a.draws_per_group==16384))
        b=pd.read_csv(out/'table1_audit.csv')
        self.assertEqual(len(b),9)
        self.assertTrue(b.power_pct.between(0,100).all())


if __name__=='__main__':
    unittest.main()
