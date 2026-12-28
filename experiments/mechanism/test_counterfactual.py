"""Synthetic algebra and retrieval tests; requires PyTorch with safe loader."""
import unittest
import torch
from mixed_sign_counterfactual import native_mask, top, recall


class CounterfactualTest(unittest.TestCase):
    def test_group_identity(self):
        torch.manual_seed(42)
        x=torch.randn(6,37)
        w=torch.randn(6,1)
        mid=torch.tensor([True,False,True,False,False,True])
        exact=(w*x.relu()).sum(0)
        linear=(w*x).sum(0)
        delta=w*(-x).relu()
        dm,dp=delta[mid].sum(0),delta[~mid].sum(0)
        torch.testing.assert_close(exact-linear,dm+dp)
        torch.testing.assert_close(exact-dm,(w[mid]*x[mid]).sum(0)+(w[~mid]*x[~mid].relu()).sum(0))
        mask=torch.ones(37,dtype=torch.bool)
        ref=top(exact,mask,7)
        lm=1-recall(top(exact-dm,mask,7),ref)
        lp=1-recall(top(exact-dp,mask,7),ref)
        lt=1-recall(top(linear,mask,7),ref)
        self.assertAlmostEqual(.5*(lm+lt-lp)+.5*(lp+lt-lm),lt)

    def test_refinement_recovers_covered_reference(self):
        exact=torch.tensor([5.,4.,3.,2.,1.])
        proxy=torch.tensor([1.,5.,4.,3.,2.])
        mask=torch.ones(5,dtype=torch.bool)
        ref=top(exact,mask,2)
        for b in [2,3,5]:
            proposal=top(proxy,mask,b)
            selected=proposal[exact[proposal].topk(2,sorted=False).indices]
            self.assertEqual(recall(selected,ref),recall(proposal,ref))

    def test_candidate_mask(self):
        mask=native_mask(torch.tensor([0,2,-1]),10,4)
        self.assertEqual(mask.tolist(),[True]*4+[False]*4+[True]*2)


if __name__=='__main__':
    unittest.main()
