import base64
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from quillpair.studio.engine import Encoder, learn
from quillpair.studio.storage import Vault
from quillpair.studio.server import create_app
from quillpair.studio.research import catalog, lookup, ocr, tesseract
from PIL import Image

FIXTURES = json.loads(Path("quillpair/studio/demo.json").read_text())["records"]
PASS = "demo fictional samples only"


class Studio(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.app = create_app(self.root, Encoder(), "demo", "localhost", allow_network=True)
        self.client = self.app.test_client()
        self.headers = {"Origin": "http://localhost", "X-QuillPair": "demo"}
        self.rev = self.post("unlock", password=PASS)["rev"]

    def post(self, action, code=200, **kwargs):
        r = self.client.post("/api/" + action, json=kwargs, headers=self.headers)
        self.assertEqual(r.status_code, code, r.data[:100])
        return r.json

    def sample(self, n=0):
        return self.post("scan", permission=True, image=FIXTURES[n]["png"])

    def add(self, n=0, **kwargs):
        r = self.post(
            "new",
            confirmed=True,
            candidate=self.sample(n)["id"],
            rev=self.rev,
            **kwargs
        )
        self.rev = r["rev"]
        return r["groups"][-1]

    def test_profile_recall_lock(self):
        g = self.add(name="Fictional Canary", org="Demo College")
        self.assertEqual(self.sample()["rows"][0]["id"], g["id"])
        self.post("lock")
        self.post("state", 401)
        self.assertNotIn(
            b"Fictional Canary", (self.root / "collection.sqlite3").read_bytes()
        )
        state = self.post("unlock", password=PASS)
        self.assertEqual(state["groups"][0]["org"], "Demo College")
        self.assertNotIn("vector", state["groups"][0]["samples"][0])

    def test_unknown_history_correction(self):
        g = self.add()
        self.assertEqual(g["kind"], "unknown")
        h = self.post(
            "link",
            group=g["id"],
            candidate=self.sample(1)["id"],
            confirmed=True,
            rev=self.rev,
        )
        s = h["groups"][0]["samples"]
        self.assertEqual(len(s), 2)
        h = self.post("remove", group=g["id"], sample=s[1]["id"], rev=h["rev"])
        h = self.post("edit", group=g["id"], name="Z", confirmed=True, rev=h["rev"])
        self.assertEqual(h["groups"][0]["kind"], "person")
        self.assertFalse(self.post("delete", group=g["id"], rev=h["rev"])["groups"])

    def test_duplicate_and_revision(self):
        self.add()
        c = self.sample()
        self.assertTrue(c["rows"][0]["duplicate"])
        self.post("new", 400, confirmed=True, candidate=c["id"], rev=self.rev)
        self.post("learning", 400, rev=self.rev - 1)

    def test_integrity(self):
        self.post("lock")
        from contextlib import closing
        with closing(sqlite3.connect(self.root / "collection.sqlite3")) as db, db:
            blob = db.execute("SELECT data FROM vault").fetchone()[0]
            db.execute("UPDATE vault SET data=?", (blob[:-1] + bytes([blob[-1] ^ 1]),))
        self.post("unlock", 400, password=PASS)

    def test_origin_guard(self):
        self.assertEqual(self.client.post("/api/state", json={}).status_code, 403)
        self.assertEqual(
            self.client.post(
                "/api/state",
                json={},
                headers=dict(self.headers, Origin="https://example.org"),
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.get("/", headers={"Host": "example.org"}).status_code, 403
        )
        with self.client.get("/") as response:
            self.assertEqual(response.headers["Cache-Control"], "no-store")

    def test_model_binding_and_password(self):
        v = Vault(self.root / "collection.sqlite3")
        with self.assertRaises(ValueError):
            v.unlock(PASS, "different")
        with self.assertRaises(ValueError):
            v.unlock("different passphrase", "shape-v1")

    def test_input_and_consent(self):
        self.post("scan", 400, image=FIXTURES[0]["png"])
        self.post(
            "scan", 400, permission=True, image=base64.b64encode(b"wrong").decode()
        )
        self.post("new", 400, candidate=self.sample()["id"], rev=self.rev)

    def test_catalog(self):
        c = self.sample()
        self.post("catalog", 400, candidate=c["id"])
        r = self.post("catalog", candidate=c["id"], approved=True)
        self.assertEqual(len(r["results"]), 4)
        self.assertAlmostEqual(r["results"][0]["score"], 1, 5)
        with self.assertRaises(ValueError):
            catalog("https://example.org/archive.json")

    @patch("quillpair.studio.research.requests.get")
    def test_remote_approval(self, get):
        self.post("lookup", 400, query="Oxford", lang="en")
        get.assert_not_called()
        reply = get.return_value.__enter__.return_value
        reply.status_code = 200
        reply.iter_content.return_value = [json.dumps({
            "query": {"pages": {"1": {"title": "Oxford"}}}
        }).encode()]
        results = self.post("lookup", approved=True, query="Oxford", lang="en")[
            "results"
        ]
        self.assertEqual(results[0]["url"], "https://en.wikipedia.org/wiki/Oxford")
        self.assertEqual(get.call_args.kwargs["params"]["gsrsearch"], "Oxford")
        self.assertNotIn("image", str(get.call_args))
        resp = get.return_value.__enter__.return_value
        resp.status_code = 200
        resp.iter_content.return_value = [
            Path("quillpair/studio/demo.json").read_bytes()
        ]
        url = "https://raw.githubusercontent.com/example/project/main/demo.json"
        self.assertEqual(
            len(
                self.post(
                    "catalog", url=url, approved=True, candidate=self.sample()["id"]
                )["results"]
            ),
            4,
        )

    def test_learning_gate(self):
        groups = [
            dict(
                kind="person",
                id=str(i),
                samples=[dict(vector=v.tolist()) for _ in range(3)],
            )
            for i, v in enumerate(np.eye(2))
        ]
        info, head = learn(groups)
        self.assertEqual(info["correct"], 6)
        self.assertIsNone(head)
        groups[1]["kind"] = "unknown"
        self.assertEqual(learn(groups)[0]["eligible"], 1)

    def test_concurrent_write(self):
        v = Vault(self.root / "collection.sqlite3")
        v.unlock(PASS, "shape-v1")
        self.add()
        with self.assertRaises(ValueError):
            v.save(v.data, "second session")

    def test_training_path(self):
        from importlib.util import find_spec
        if find_spec("torch") is None:
            self.skipTest("PyTorch missing. Training path unchecked.")
        from quillpair.models.siamese import SiameseNetwork
        import torch

        path = self.root / "test.pt"
        torch.save(
            dict(
                embedding_dim=128,
                epoch=7,
                model_state_dict=SiameseNetwork().state_dict(),
            ),
            path,
        )
        v = Encoder(path).extract(FIXTURES[0]["png"])["vector"]
        self.assertEqual(len(v), 4224)
        self.assertAlmostEqual(np.linalg.norm(v), 1, 5)

    def test_refit_and_rollback(self):
        rng = np.random.default_rng(715)
        for _ in range(100):
            x = rng.normal(size=(9, 5))
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            groups = [
                dict(
                    kind="person",
                    id=str(i),
                    samples=[dict(vector=v.tolist()) for v in x[i * 3 : i * 3 + 3]],
                )
                for i in range(3)
            ]
            info, head = learn(groups)
            if head is not None:
                self.assertGreater(info["correct"], info["baseline"])
                self.assertIsNone(learn(groups, False)[1])
                return
        self.fail("Expected a reproducible active ranker case")

    def test_idle_lock(self):
        with patch("quillpair.studio.server.time.monotonic", return_value=10**12):
            self.app.expire()
        self.post("state", 401)

    @unittest.skipUnless(tesseract(), "Tesseract is optional")
    def test_local_ocr(self):
        with Image.open("examples/fictional-letter.png") as image:
            text = ocr(image)
        self.assertIn("university", text.lower())

    def test_seen_and_undo(self):
        g=self.add()
        scan=self.sample()
        self.assertEqual(scan["decision"]["status"],"repeat")
        self.post("sighting",400,rev=self.rev,group=g["id"],candidate=scan["id"])
        r=self.post("sighting",rev=self.rev,group=g["id"],candidate=scan["id"],confirmed=True)
        self.assertEqual(len(r["groups"][0]["samples"]),1)
        s=r["groups"][0]["samples"][0]
        r=self.post("forget",rev=r["rev"],group=g["id"],sample=s["id"],entry=s["seen"][0]["id"],confirmed=True)
        self.assertEqual(r["groups"][0]["samples"][0]["seen"],[])
        self.post("sighting",400,rev=r["rev"],group=g["id"],candidate=self.sample(1)["id"],confirmed=True)

    def test_correction(self):
        g=self.add(name="Demo")
        r=self.post("link",rev=self.rev,group=g["id"],candidate=self.sample(1)["id"],confirmed=True)
        r=self.post("split",rev=r["rev"],group=g["id"],sample=g["samples"][0]["id"],confirmed=True)
        self.assertEqual([x["kind"] for x in r["groups"]],["person","unknown"])
        r=self.post("undo_name",rev=r["rev"],group=g["id"],confirmed=True)
        self.assertEqual(r["groups"][0]["kind"],"unknown")

    def test_context(self):
        g=self.add()
        self.post("cite",400,rev=self.rev,group=g["id"],title="Example",url="https://example.org/",confirmed=True)
        r=self.post("cite",rev=self.rev,group=g["id"],title="Example",url="https://en.wikipedia.org/wiki/Example",confirmed=True)
        r=self.post("uncite",rev=r["rev"],group=g["id"],entry=r["groups"][0]["sources"][0]["id"],confirmed=True)
        self.assertEqual(r["groups"][0]["sources"],[])
