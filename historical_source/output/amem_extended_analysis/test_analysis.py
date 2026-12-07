import unittest
import numpy as np
from analyze_existing import mapping,bootstrap
class Tests(unittest.TestCase):
 def test_mapping_caption_and_rejection(self):
  sample={'conversation':{'session_1_date_time':'today','session_1':[{'dia_id':'D1:1','speaker':'Alice','text':'hi','img_url':'x','blip_caption':'a cat'}]}}
  state={'memories':{'id':{'content':'Speaker Alicesays : [Image: a cat] hi','timestamp':'today'}}}
  self.assertEqual(mapping(sample,state)[0],{0:'D1:1'})
  state['memories']['id']['content']='wrong'
  with self.assertRaises(AssertionError):mapping(sample,state)
 def test_cluster_constant(self):
  r=bootstrap([.2]*6,[0,0,1,1,2,2],np.random.default_rng(1),100)
  self.assertTrue(np.allclose(r['percentile_95_ci'],[.2,.2]))
  self.assertEqual(r['conversation_count'],3)
if __name__=='__main__':unittest.main()
