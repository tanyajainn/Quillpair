import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from quillpair.studio.server import create_app
from quillpair.studio.engine import Encoder

SAMPLES = json.loads(Path("quillpair/studio/demo.json").read_text())["records"]
PASSWORD = "temporary test data only"


class Integrated(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.open_vault()

    def open_vault(self):
        self.client = create_app(self.folder, Encoder(), "test", "localhost").test_client()
        self.rev = self.post("unlock",password=PASSWORD)["rev"]

    def post(self, action, code=200, **data):
        res = self.client.post("/api/"+action, json=data,
            headers={"Origin":"http://localhost","X-QuillPair":"test"})
        self.assertEqual(res.status_code,code,res.data[:120])
        return res.json

    def scan(self,index):
        return self.post("scan",image=SAMPLES[index]["png"],permission=True)

    def edit(self,action,**fields):
        result = self.post(action,confirmed=True,rev=self.rev,**fields)
        self.rev = result["rev"]
        return result

    def test_named_and_remove_identity(self):
        c = self.scan(0)["id"]
        self.post("new",400,rev=self.rev,candidate=c,confirmed=True,name="Demo",github="a/b")
        group = self.edit("new",candidate=c,name="Demo",github="demo-a",linkedin="demo-b")["groups"][0]
        self.assertEqual(group["profiles"]["LinkedIn"],"https://www.linkedin.com/in/demo-b/")
        self.open_vault()
        self.assertTrue(self.scan(0)["rows"][0]["duplicate"])
        unknown = self.edit("undo_name",group=group["id"])["groups"][0]
        self.assertEqual(unknown["profiles"],{})
        self.assertEqual(unknown["github"],"")

    @patch("requests.sessions.Session.request", side_effect=AssertionError("Network attempted"))
    def test_default_offline(self, request):
        self.assertFalse(self.post("info")["online"])
        candidate=self.scan(0)["id"]
        for endpoint in ("discover","lookup","suggest","catalog"):
            result=self.post(endpoint,403,approved=True,candidate=candidate,url="https://example.org")
            self.assertIn("Offline mode",result["error"])
        self.assertTrue(self.post("catalog",approved=True,candidate=candidate)["results"])
        request.assert_not_called()

    def test_resolve_and_split(self):
        profile = self.edit("new",candidate=self.scan(0)["id"],name="Known")["groups"][0]["id"]
        anon = self.edit("new",candidate=self.scan(1)["id"])["groups"][1]["id"]
        self.edit("sighting",candidate=self.scan(1)["id"],group=anon)
        self.edit("cite",group=anon,title="Context",url="https://www.wikidata.org/wiki/Q123")
        self.post("resolve",400,rev=self.rev,group=anon,target=profile)
        self.post("resolve",400,rev=self.rev-1,confirmed=True,group=anon,target=profile)
        self.post("resolve",400,rev=self.rev,confirmed=True,group=profile,target=anon)
        self.edit("resolve",group=anon,target=profile)
        self.open_vault()
        groups = self.post("state")["groups"]
        self.assertEqual(len(groups),1)
        self.assertEqual(groups[0]["sources"][0]["title"],"Context")
        self.assertEqual(self.scan(1)["rows"][0]["id"],profile)
        sample = next(s for s in groups[0]["samples"] if s.get("seen"))
        split = self.edit("split",group=profile,sample=sample["id"])["groups"][-1]
        self.assertEqual(split["kind"],"unknown")
        self.assertEqual(len(split["samples"][0]["seen"]),1)
