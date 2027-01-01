from unittest import TestCase
import numpy as np
from quillpair.evaluation.coverage import trials, choose, metrics, BASE
from quillpair.evaluation.cedar import assess, score
from quillpair.studio.heldout import rotations
from quillpair.preprocessing.photo import photo_mask


class Robustness(TestCase):
    def test_same_baseline(self):
        ids = np.repeat(np.arange(40),7)
        x = np.random.default_rng(55).normal(size=(280,20))
        x /= np.linalg.norm(x,axis=1,keepdims=True)
        old = rotations(x,ids)
        for key,value in metrics(trials(x,ids),BASE).items():
            self.assertAlmostEqual(value,old[key])

    def test_candidate_caps(self):
        x = np.array([[.91,.91,.96,.91,.91],[.02,.02,.05,.02,.02],
                      [.34,.34,.28,.06,.06],[1,1,1,0,0],[1,1,1,1,0]])
        result = metrics(x,choose(x))
        self.assertEqual(result["wrong"],0)
        self.assertEqual(result["unknown_accepted"],0)
        self.assertLess(result["rejected"],metrics(x,BASE)["rejected"])

    def test_no_winner_keeps_base(self):
        x = np.ones((5,12))
        x[4,-1] = 0
        self.assertEqual(choose(x),BASE)

    def test_external_scores(self):
        real = np.tile([1.,0.],(24,1))
        fake = np.tile([0.,1.],(24,1))
        genuine, forgery = score(real,fake)
        self.assertEqual(assess(genuine,forgery,.5),dict(genuine=19,skilled=24,
                         genuine_rejected=0,skilled_accepted=0,auc=1))
        self.assertEqual(assess(genuine,genuine,1)["auc"],.5)

    def test_empty(self):
        with self.assertRaises(ValueError):
            photo_mask(np.full((90,180),255,np.uint8))
