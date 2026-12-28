import unittest
import numpy as np
from rank_sign import row_analysis, aggregate_buckets, BINS


class RankSignTests(unittest.TestCase):
    def test_positive_only_exact_and_no_attribution(self):
        x = np.random.default_rng(1).uniform(.1, 2, (4, 5000)).astype('float32')
        native = x.sum(0)
        truth = np.argsort(native)[-512:]
        buckets, d = row_analysis(x, native, truth)
        self.assertTrue(all(r['final_hits'] == r['gt_count'] for r in buckets))
        self.assertEqual(d['PD_fraction'], 1)
        for g in ('PD','ND','mixed'):
            self.assertAlmostEqual(d[g+'_shapley_recall_gain'], 0)

    def test_mixed_restore_and_partition(self):
        x = np.random.default_rng(2).normal(size=(4,5000)).astype('float32')
        native = np.maximum(x,0).sum(0)
        truth = np.argsort(native)[-512:]
        buckets, d = row_analysis(x, native, truth)
        self.assertEqual(d['mixed_fraction'], 1)
        self.assertAlmostEqual(d['restore_mixed'], 1)
        self.assertAlmostEqual(d['mixed_shapley_recall_gain'], 1-d['restore_none'])
        self.assertAlmostEqual(d['shapley_sum_residual'], 0)
        for b in (512,1024,2048,4096):
            rs = [r for r in buckets if r['B_blocks']==b]
            self.assertEqual(sum(r['gt_count'] for r in rs),512)
            self.assertAlmostEqual(sum(r['final_hits'] for r in rs)/512,d[f'recall_B{b}'])
            self.assertTrue(all(r['proposal_hits']==r['final_hits'] for r in rs))
        agg = aggregate_buckets(buckets*2,['B_blocks','rank_low','rank_high'])
        self.assertTrue(all(r['n_query_layers']==2 for r in agg))

    def test_ground_truth_sorted_by_score_not_id(self):
        x = np.zeros((4,5000),dtype='float32')
        x[0] = np.arange(5000)
        native=x.sum(0)
        truth=np.arange(4488,5000)
        _,d=row_analysis(x,native,truth)
        self.assertEqual(d['gt_rank_boundary_ties'],0)
        x[:]=0
        buckets,d=row_analysis(x,x.sum(0),truth)
        self.assertEqual(d['gt_rank_boundary_ties'],len(BINS)-1)
        self.assertEqual(len(buckets),20)

    def test_bucket_ranks_and_constant_negative_offset(self):
        x=np.zeros((4,5000),dtype='float32')
        x[0]=np.arange(1,5001)
        x[1,-32:]=-100000
        native=np.maximum(x,0).sum(0)
        truth=np.arange(4488,5000)
        buckets,_=row_analysis(x,native,truth)
        direct=[r for r in buckets if r['B_blocks']==512]
        self.assertEqual(direct[0]['final_hits'],0)
        self.assertTrue(all(r['final_hits']==r['gt_count'] for r in direct[1:]))
        x[1,:]=-100000
        buckets,d=row_analysis(x,native,truth)
        self.assertTrue(all(r['final_hits']==r['gt_count'] for r in buckets))
        self.assertAlmostEqual(d['ND_negative_magnitude_share'],1)
        self.assertAlmostEqual(d['ND_negative_centered_std_ratio'],0)
        self.assertAlmostEqual(d['ND_shapley_recall_gain'],0)


if __name__ == '__main__':
    unittest.main()
