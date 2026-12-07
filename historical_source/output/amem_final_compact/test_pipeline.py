"""Offline regression checks for preserving the upstream retrieval pipeline."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from run_pipeline import expand, orders
from prepare_variants import serialize

class PipelineTests(unittest.TestCase):
    def test_links_match_upstream(self):
        # Execute only this pure method, never import or initialize API clients.
        path=Path('/Users/linwanqing/Desktop/data mining/final project/memory_layer.py')
        tree=ast.parse(path.read_text())
        fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='find_related_memories_raw')
        fn.returns=None
        for arg in fn.args.args:arg.annotation=None
        scope={'valid_link':lambda i,n:isinstance(i,(int,np.integer)) and not isinstance(i,bool) and 0<=i<n}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),scope)
        notes=[dict(timestamp='date',content=str(i),context='ctx',keywords=[],tags=[],links=[]) for i in range(6)]
        notes[0]['links']=[True,-1,'x',1,2,3,4,5]
        notes[1]['links']=[0,2]
        seeds=[0,1];k=2
        fake=SimpleNamespace(memories={i:SimpleNamespace(**n) for i,n in enumerate(notes)},retriever=SimpleNamespace(search=lambda query,k:seeds))
        original=scope['find_related_memories_raw'](fake,'query',k)
        ids=expand(seeds,notes,k)
        self.assertEqual(ids,[0,1,2,3,1,0,2])
        self.assertEqual(original,''.join(serialize(notes[i]) for i in ids))
    def test_no_lexical_hits_preserves_dense(self):
        state={'corpus':['apple','pear','banana'],'embeddings':np.array([[1.,0],[0,1],[-1,0]])}
        config={'retrieval_k':2,'bm25_k1':1.2,'bm25_b':.75,'rrf_c':60}
        result,lexical=orders(state,'unmatched',[1,0],config)
        self.assertEqual(lexical,[])
        self.assertEqual(result['amem_budget'],[0,1])
        self.assertEqual(result['amem_budget'],result['amem_bm25_rrf_budget'])

if __name__=='__main__':unittest.main()
