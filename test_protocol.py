import unittest
import numpy as np
from sklearn.metrics import f1_score
from dataset import majority,normalize
from evaluate import score,reliability

class TestProtocol(unittest.TestCase):
    def test_empty_is_unknown(self):
        self.assertEqual(majority(['','POSITIF','']), '')
        self.assertEqual(majority(['','POSITIF','POSITIF']), 'POSITIF')
        self.assertEqual(majority(['NETRAL','POSITIF','NEGATIF']), '')
        self.assertEqual(majority(['TIDAK_DISEBUT','TIDAK_DISEBUT','']), 'TIDAK_DISEBUT')

    def test_normalized_duplicate(self):
        self.assertEqual(normalize('  Sedap  Sekali !'),normalize('sedap sekali'))
        self.assertNotEqual(normalize('🙂'),normalize('🙁'))

    def test_masked_polarity(self):
        y=np.array([[1,2,-1],[0,0,0]])
        p=np.array([[1,3,4],[0,0,0]])
        a=score(y,p)
        self.assertEqual([a[k] for k in ('tp','fp','fn')],[1,1,1])
        self.assertAlmostEqual(a['f1_micro'],.5)
        self.assertAlmostEqual(a['f1_aspect'],1.)
        self.assertAlmostEqual(a['hamming'],.1)
        self.assertEqual(a['n_exact'],1)
        self.assertEqual(a['exact'],1)
        p[0,2]=0
        self.assertEqual(score(y,p),a)

    def test_reliability(self):
        rng=np.random.default_rng(42)
        v=np.array([['a','a',''],['b','b','b']]*30)
        self.assertAlmostEqual(reliability(v,['a','b'],rng)['alpha'],1)

    def test_sklearn_equivalence(self):
        rng=np.random.default_rng(1)
        y=rng.integers(-1,5,(70,6))
        p=rng.integers(0,5,(70,6))
        y1=np.eye(5)[y.clip(0)][:,:,1:].reshape(70,-1)
        p1=np.eye(5)[np.where(y<0,0,p)][:,:,1:].reshape(70,-1)
        for average in ['micro','macro']:
            self.assertAlmostEqual(f1_score(y1,p1,average=average),score(y,p)['f1_'+average])

    def test_balancing_and_attention(self):
        import torch
        from net import AspectGate
        model=AspectGate(768,anchored=True).eval()
        labels=torch.tensor([[1,2,3,4,0,-1]]*40+[[0,0,0,0,4,1]])
        model.set_training_priors(labels)
        self.assertTrue(torch.all((model.pos_weight>=1)&(model.pos_weight<=3)))
        self.assertGreater(model.pos_weight[4].item(),1.)
        self.assertEqual(model.pos_weight[5].item(),1.)
        g=torch.tensor([[0,0,0,1,2,3,4,5,6,-1]])
        h=torch.randn(1,10,768)
        mask=torch.tensor([[1]*9+[0]])
        a=model(h,mask,groups=g)
        self.assertEqual(tuple(a.shape),(1,6))
        model.adjust=False
        b=model(h,mask,groups=g)
        self.assertTrue(torch.equal(a>0,b>0))
        self.assertTrue(torch.isfinite(model(h,mask,labels[:1],g)))
        self.assertTrue(torch.isfinite(model(h,mask,torch.zeros_like(labels[:1]),g)))

if __name__=='__main__':
    unittest.main()
