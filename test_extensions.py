"""Fast offline tests for leakage controls, fixed labels and deployed results."""
import unittest
import tempfile
import csv,json
import numpy as np
import pandas as pd
from pathlib import Path
from extension_results import calibrate,apply_threshold,status
from review_data import fill_training
from augment import augment
from dataset import ASPECTS,LABELS

ROOT=Path(__file__).resolve().parent

class TestExtensions(unittest.TestCase):
    def test_ignored_positions(self):
        y=np.array([[1,0,-1,2,0,0]])
        p=np.array([[1,1,2,3,0,0]])
        block=status(y,p)
        self.assertEqual(block.shape,(1,24,2))
        self.assertEqual(block.sum((0,1)).tolist(),[2,5])
        self.assertFalse(block[0,8:12].any())
    def test_thresholds(self):
        y=np.zeros((10,6),int)
        y[:3,0]=1
        y[3:5,0]=2
        y[-2:,0]=-1
        scores=np.zeros((10,6,4))
        scores[:3,0,0]=.28
        scores[3:8,0,0]=.18
        scores[-2:,0,0]=.98
        thresholds,n=calibrate(y,scores)
        self.assertEqual(n[0].tolist(),[3,2,0,0])
        self.assertAlmostEqual(thresholds[0,0],(.25*3+.35*12)/15)
        self.assertTrue(np.all(thresholds[0,1:]==.35))
        self.assertTrue(np.allclose(calibrate(y[:-2],scores[:-2])[0],thresholds))
        self.assertEqual(int(apply_threshold(np.array([[[.30,.27,.05,.01]]]),np.array([[.35,.22,.4,.4]]))[0,0]),2)
    def test_only_rare_augmentation(self):
        y=np.zeros((34,6),int)
        y[:,0]=1
        y[0,2]=2
        x=np.array(['tehnya enak banget '+str(n) for n in range(len(y))],dtype=object)
        xx,yy=augment(x,y,42)
        self.assertEqual(len(xx),35)
        self.assertEqual(yy[-1].tolist(),[-1,-1,2,-1,-1,-1])
        self.assertTrue(np.array_equal(yy[:-1],y))
    def test_review_training_only(self):
        with tempfile.TemporaryDirectory() as t:
            file=Path(t)/'decisions.csv'
            with file.open('w',newline='') as out:
                csv.writer(out).writerows([['review_id','aspect','proposed','candidate'],
                    ['train',ASPECTS[0],LABELS[1],1],['outside',ASPECTS[1],LABELS[2],1],
                    ['train',ASPECTS[2],LABELS[3],0]])
            y=np.array([[-1,-1,-1,0,1,2]])
            applied,n=fill_training(['train'],y,file)
            self.assertEqual(n,1)
            self.assertEqual(applied.tolist(),[[1,-1,-1,0,1,2]])
            self.assertEqual(y[0,0],-1)
    def test_published_extensions(self):
        results=pd.read_csv(ROOT/'results/extensions.csv').set_index('stage')
        demo=pd.DataFrame(json.loads((ROOT/'site/extensions.json').read_text())).set_index('stage')
        self.assertEqual(set(results.index),set('CEFGHIJKL'))
        self.assertTrue(np.allclose(results.loc[demo.index,demo.columns],demo,atol=1e-9))
        self.assertTrue((results.n_pairs==24).all())
        self.assertTrue((results.cells==9745).all())
        self.assertTrue(np.allclose(results.f1_macro-results.loc['C','f1_macro'],results.d_macro_C))
        t=pd.read_csv(ROOT/'results/thresholds.csv')
        self.assertEqual(len(t),120)
        self.assertTrue((t.fallback==(t.inner_n<3)).all())
        self.assertTrue(t.threshold.between(.1,.75).all())
        s=pd.read_csv(ROOT/'results/support_groups.csv')
        for name,r in s.groupby('stage'):
            self.assertAlmostEqual((r.macro*r.types).sum()/24,results.loc[name,'f1_macro'])
            self.assertAlmostEqual(2*r.tp.sum()/(r.gold+r.calls).sum(),results.loc[name,'f1_micro'])
if __name__=='__main__':
    unittest.main()
