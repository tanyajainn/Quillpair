import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from importlib.util import find_spec
from unittest import SkipTest
if find_spec("torch") is None:
    raise SkipTest("PyTorch missing. Install CPU torch and run Check-Release.cmd for full verification.")
import torch
import torch.nn.functional as F
from quillpair.models.siamese import SiameseNetwork
from quillpair.studio.engine import Encoder
from quillpair.studio.spatial import embed, review
from quillpair.studio.upgrade import migrate
from quillpair.studio.storage import Vault
from quillpair.studio.check import check


class Spatial(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "demo.pt"
        m = SiameseNetwork()
        torch.save(dict(epoch=7,embedding_dim=128,model_state_dict=m.state_dict()), self.path)
        self.engine = Encoder(self.path)

    def test_parity(self):
        enc = self.engine.model.encoder
        x = torch.rand(3,1,128,256)
        with torch.inference_mode():
            grid = F.adaptive_avg_pool2d(enc.features(x), (4,8))
            grid = F.normalize((grid-grid.mean((2,3),keepdim=True)).flatten(1),dim=1)
            expected = F.normalize(torch.cat([enc(x),.5*grid],1),dim=1)
            torch.testing.assert_close(embed(enc,x), expected)
        self.assertNotEqual(self.engine.version,hashlib.sha256(self.path.read_bytes()).hexdigest())

    def test_smoke(self):
        check(self.path)

    def test_review(self):
        groups = [dict(samples=[0]*5)]*2
        for top,second,status in [(.93,.8,"unresolved"),(.95,.94,"close"),(.95,.90,"review")]:
            rows = [dict(score=top,duplicate=False),dict(score=second)]
            self.assertEqual(review(rows,groups,True)["status"],status)
        self.assertEqual(review(rows[:1],groups[:1],True)["status"],"limited")

    def test_upgrade(self):
        old = self.root/"old.db"
        new = self.root/"new.db"
        image = json.loads(Path("quillpair/studio/demo.json").read_text())["records"][0]["png"]
        vault = Vault(old)
        password="temp example password"
        vault.unlock(password,"legacy")
        item=Encoder().extract(image)
        vault.data["groups"]=[dict(samples=[item])]
        vault.save(vault.data,"test")
        vault.lock()
        before=old.read_bytes()
        with self.assertRaises(ValueError):
            migrate(old,new,"wrong passphrase", "legacy",self.engine)
        self.assertFalse(new.exists())
        self.assertEqual(migrate(old,new,password,"legacy",self.engine),1)
        self.assertEqual(old.read_bytes(),before)
        after = Vault(new)
        after.unlock(password,self.engine.version)
        self.assertEqual(after.data["groups"][0]["samples"][0]["vector"], self.engine.extract(image)["vector"])
        with self.assertRaises(ValueError):
            migrate(old,new,password,"legacy",self.engine)

    def test_frozen_policy(self):
        import numpy as np
        from quillpair.studio.heldout import evaluate
        labels = np.repeat(np.arange(40),6)
        stats = evaluate(np.eye(40)[labels],labels)
        self.assertEqual(stats["correct"],1)
        self.assertEqual(stats["unknown_accepted"],0)
