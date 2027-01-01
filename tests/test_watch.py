"""Exercise passive decoys and self-declared links with fictional data."""
import json
from pathlib import Path
import tempfile
import unittest
from quillpair.studio.engine import Encoder
from quillpair.studio.guard import DECOYS
from quillpair.studio.server import create_app

MARKS = json.loads(Path("quillpair/studio/demo.json").read_text())["records"]
PASSWORD = "fictional card test only"


class Watch(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.app = create_app(self.path, Encoder(), "test", "localhost")
        self.owner = self.app.test_client()
        self.other = self.app.test_client()
        self.rev = self.post("unlock", password=PASSWORD)["rev"]

    def post(self, action, expected=200, **kwargs):
        res = self.owner.post("/api/" + action, json=kwargs,
                              headers={"Origin":"http://localhost", "X-QuillPair":"test"})
        self.assertEqual(res.status_code, expected, res.data[:100])
        return res.json

    def scan(self, index=0):
        return self.post("scan", permission=True, image=MARKS[index]["png"])

    def test_decoys(self):
        before = self.post("state")
        for path in DECOYS:
            for _ in range(2):
                r = self.other.post(path+"?test=secret", data="private value")
                self.assertEqual((r.status_code, r.data), (404, b"Not found"))
        self.assertEqual(self.other.get("/other").status_code, 404)
        alerts = self.post("security")["alerts"]
        self.assertEqual(set(alerts), set(DECOYS.values()))
        for event in alerts.values():
            self.assertEqual(set(event), {"count","last"})
            self.assertEqual(event["count"], 2)
        self.assertEqual(self.post("state"), before)
        self.assertFalse((self.path / ".env").exists())
        self.assertFalse((self.path / "backup.zip").exists())

    def test_protected_alerts(self):
        r = self.other.post("/api/security",json={},headers={"Origin":"http://localhost"})
        self.assertEqual(r.status_code,403)
        self.assertIn("Session refused", self.post("security")["alerts"])
        self.post("lock")
        self.post("security",401)

    def test_card(self):
        first = self.scan()
        self.assertEqual(first["personal"], {})
        state = self.post("card_add", rev=self.rev, confirmed=True,
                          candidate=first["id"], linkedin="demo-mark", github="demo-code")
        self.assertEqual(state["groups"], [])
        self.assertNotIn("demo-mark", json.dumps(state))
        self.post("lock")
        self.post("unlock",password=PASSWORD)
        self.assertEqual(self.scan(1)["personal"], {})
        sample = self.scan()
        self.assertEqual(sample["personal"]["LinkedIn"], "https://www.linkedin.com/in/demo-mark/")
        self.assertEqual(sample["personal"]["GitHub"], "https://github.com/demo-code")
        self.post("card_add",400,rev=state["rev"],confirmed=True,candidate=sample["id"])
        self.post("card_remove",400,rev=state["rev"],confirmed=False)
        self.post("card_remove",rev=state["rev"],confirmed=True)
        self.assertEqual(self.scan()["personal"], {})

    def test_reject_card(self):
        candidate = self.scan()["id"]
        for bad in ("", "https://invalid.test", "a@b", "a/b", "a?b", "a"*101):
            self.post("card_add",400,rev=self.rev,confirmed=True,candidate=candidate,linkedin=bad)
        self.post("card_add",400,rev=self.rev,confirmed=False,candidate=candidate,github="demo")
        self.post("card_add",400,rev=self.rev,confirmed=True,candidate="stale",github="demo")
        self.assertEqual(self.post("state")["card"]["count"],0)
