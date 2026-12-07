import unittest
from prepare_diversity import rank,redundancy
class Tests(unittest.TestCase):
 def test_guard(self):
  a={'timestamp':'May','content':'Alice bought 2 blue climbing shoes today'}
  for b in [dict(a,timestamp='June'),dict(a,content=a['content'].replace('2','3')),dict(a,content=a['content'].replace('Alice','Bob'))]:
   self.assertEqual(redundancy(a,b),0)
 def test_soft_penalty(self):
  a={'timestamp':'May','content':'Alice bought blue climbing shoes today'}
  b=dict(a);c={'timestamp':'May','content':'Alice visited a new outdoor shop'}
  notes=[a,b,c];rel={0:.9,1:.89,2:.8}
  self.assertEqual(rank([0,1,2],rel,notes,1)[0],[0,1,2])
  self.assertEqual(rank([0,1,2],rel,notes,.8)[0],[0,2,1])
if __name__=='__main__':unittest.main()
