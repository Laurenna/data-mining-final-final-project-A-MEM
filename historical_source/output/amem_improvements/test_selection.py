"""Offline tests of exact candidate recovery, selection and ranking isolation."""
import unittest
import numpy as np
from prepare_variants import recover_ids,select,rank_candidates,serialize


def text(label):
    return serialize(dict(timestamp='2020',content=label,context='',keywords=[],tags=[]))


class SelectionTests(unittest.TestCase):
    def test_exact_recovery_preserves_repeats_and_rejects_corruption(self):
        texts=[text('A'),text('B')]
        self.assertEqual(recover_ids(texts[0]+texts[1]+texts[0],texts),[0,1,0])
        with self.assertRaises(ValueError):recover_ids(texts[0]+'corrupted',texts)
        with self.assertRaises(ValueError):recover_ids(texts[0],[texts[0],texts[0]])

    def test_budget_is_bytes_and_notes_not_truncated(self):
        texts=['abc','\u00e9\u00e9','xy']
        kept,skipped,context=select([0,1,2],texts,5)
        self.assertEqual((kept,skipped,context),([0,2],[1],'abcxy'))
        with self.assertRaises(ValueError):select([1],texts,1)

    def test_ranking_only_reorders_existing_unique_candidates(self):
        matrix=np.array([[1,0],[0,1],[1,1],[10,0]])
        order,scores=rank_candidates([2,1,0],matrix,[1,0])
        self.assertEqual(order,[0,2,1])
        self.assertNotIn(3,order)
        self.assertEqual(set(scores),{'0','1','2'})


if __name__=='__main__':unittest.main()
