import math
import unittest
from prepare_hybrid import BM25,rrf


class HybridTests(unittest.TestCase):
    def test_bm25_formula_and_unique_query_terms(self):
        model=BM25(['rare term','common term','common common'])
        expected=math.log(1+(3-1+0.5)/(1+0.5))
        self.assertAlmostEqual(model.scores('rare')[0],expected)
        self.assertEqual(model.scores('rare rare').tolist(),model.scores('rare').tolist())
        self.assertEqual(model.scores('absent').tolist(),[0,0,0])
        self.assertEqual(BM25(['','']).scores('x').tolist(),[0,0])

    def test_rrf_agreement_and_missing_source(self):
        ids,scores=rrf([[0,1,2],[3,1,0]],60)
        self.assertEqual(set(ids),{0,1,2,3})
        self.assertAlmostEqual(scores[0],1/61+1/63)
        self.assertAlmostEqual(scores[3],1/61)
        self.assertEqual(len(ids),len(set(ids)))
        with self.assertRaises(ValueError):rrf([[0,0]])


if __name__=='__main__':unittest.main()
