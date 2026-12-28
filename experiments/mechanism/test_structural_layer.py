#!/usr/bin/env python3
import unittest
import torch
from structural_layer_analysis import structural_features,correlation
torch.set_num_threads(2)


class StructuralTests(unittest.TestCase):
    def test_positive_heads(self):
        torch.manual_seed(7)
        x=1+torch.rand(5,3000,dtype=torch.float64)
        w=torch.randn(5,dtype=torch.float64)
        r=structural_features(x,w,torch.ones(5))
        self.assertAlmostEqual(r['empirical_gate_alignment'],1.,places=10)
        self.assertEqual(r['minority_energy_fraction'],0.)

    def test_fixed_sign_polar_identity(self):
        torch.manual_seed(7)
        x=torch.rand(6,3000,dtype=torch.float64)+1
        x[3:]*=-1
        w=torch.tensor([-1.,-2.,-1.,1.,2.,3.],dtype=torch.float64)
        p=(x>0).double().mean(1)
        r=structural_features(x,w,p)
        actual=correlation((w[:,None]*x.clamp_min(0)).sum(0),(w[:,None]*x).sum(0))
        self.assertAlmostEqual(r['polar_only_predicted_corr'],actual,places=10)
        self.assertAlmostEqual(r['empirical_gate_alignment'],actual,places=10)

    def test_permutation_and_scale_invariance(self):
        torch.manual_seed(8)
        x=torch.randn(8,2000,dtype=torch.float64)+torch.linspace(-3,3,8)[:,None]
        w=torch.randn(8,dtype=torch.float64);p=(x>0).double().mean(1)
        a=structural_features(x,w,p);perm=torch.randperm(8)
        b=structural_features(x[perm]*2,w[perm]*3,p[perm])
        for key in a:
            if a[key] is not None and b[key] is not None:
                self.assertAlmostEqual(a[key],b[key],places=8,msg=key)

    def test_independent_gaussian_forward_model(self):
        torch.manual_seed(71)
        x=torch.randn(4,150000,dtype=torch.float64)+torch.tensor([-1.,0.,.8,1.7])[:,None]
        w=torch.tensor([1.,-.7,1.3,-.5],dtype=torch.float64)
        p=(x>0).double().mean(1)
        r=structural_features(x,w,p)
        actual=correlation((w[:,None]*x.clamp_min(0)).sum(0),(w[:,None]*x).sum(0))
        self.assertLess(abs(r['gaussian_diag_predicted_corr']-actual),.006)


if __name__=='__main__':unittest.main()
