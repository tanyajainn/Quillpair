from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json
from quillpair.studio.engine import Encoder
from quillpair.studio.server import create_app


class Lettering(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.client = create_app(Path(folder.name),Encoder(),"test","localhost").test_client()
        self.mark = json.loads(Path("quillpair/studio/demo.json").read_text())["records"][0]["png"]

    def post(self, route, **data):
        return self.client.post("/api/"+route,json=data,headers={
            "Origin":"http://localhost","X-QuillPair":"test"})

    @patch("quillpair.studio.lettering.transcribe")
    def test_local_only(self, read):
        read.return_value = ["Demo"]
        self.assertEqual(self.post("lettering",candidate="old").status_code,403)
        self.post("unlock",password="temporary test only")
        scan = self.post("scan",permission=True,image=self.mark).json
        self.assertEqual(self.post("lettering",candidate="old").status_code,400)
        read.assert_not_called()
        self.assertEqual(self.post("lettering",candidate=scan["id"]).json,{"terms":["Demo"]})
        read.assert_called_once_with(scan["preview"])
        self.assertEqual(self.post("lookup",query="Demo",lang="en",approved=True).status_code,403)
        self.post("discard")
        self.assertEqual(self.post("lettering",candidate=scan["id"]).status_code,400)
