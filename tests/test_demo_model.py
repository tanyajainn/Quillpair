from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import json
import numpy as np
from importlib.util import find_spec
from unittest import SkipTest
if find_spec("torch") is None:
    raise SkipTest("PyTorch missing. Install CPU torch and run Check-Release.cmd for full verification.")
import torch
from quillpair.studio.engine import Encoder
from quillpair.evaluation.demo_benchmark import evaluate, open_set


class PublicModel(TestCase):
    def test_load_and_encode(self):
        engine = Encoder.demo()
        self.assertTrue(engine.synthetic)
        self.assertFalse(engine.model.training)
        self.assertEqual(sum(p.numel() for p in engine.model.parameters()),113904)
        records=json.loads(Path('quillpair/studio/demo.json').read_text())['records']
        vectors=[engine.extract(r['png'])['vector'] for r in records]
        self.assertEqual(np.shape(vectors),(4,4224))
        np.testing.assert_allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5)
        self.assertGreater(np.max(np.std(vectors,axis=0)),1e-6)

    def test_bad_archive(self):
        with patch.object(Path,'read_bytes',return_value=b'invalid'):
            with self.assertRaisesRegex(ValueError,'Unexpected demo model'):
                Encoder.demo()

    def test_ranking(self):
        x=np.repeat(np.eye(20)[:,None,:],10,axis=1)
        self.assertEqual(evaluate(x),dict(top1=100,top3=100,queries=100))
        x[:,5:]=np.roll(x[:,5:],1,axis=0)
        self.assertEqual(evaluate(x)['top1'],0)

    def test_unseen_families_and_ties(self):
        x = np.repeat(np.eye(30)[:,None,:], 10, axis=1)
        self.assertEqual(open_set(x), dict(known=100, unknown=50, open_set_auc=1.0))
        x[20:] = x[0]
        self.assertEqual(open_set(x)["open_set_auc"], 0.5)
        with self.assertRaises(ValueError):
            open_set(x[:20])
