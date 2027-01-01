"""No external calls or persistent data."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
from quillpair.studio.server import create_app
from quillpair.studio.engine import Encoder
from quillpair.studio import gemini


class Gemini(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.client = self.start("fictional-key-only")

    def start(self, key):
        c = create_app(self.tmp, Encoder(), "test", "localhost",key,allow_network=True).test_client()
        r = c.post("/api/unlock",json={"password":"fictional passphrase"},
                   headers={"Origin":"http://localhost","X-QuillPair":"test"})
        self.assertEqual(r.status_code,200)
        return c

    def request(self, **extra):
        return self.client.post("/api/suggest",json={"query":"Oxford","approved":True,**extra},
                                headers={"Origin":"http://localhost"})

    @patch("quillpair.studio.gemini.suggest")
    def test_gate(self,send):
        for invalid in ({"approved":False},{"image":"data"},{"query":"user@example.com"},
                        {"query":"1234"},{"query":""},{"query":"https://example.org"}):
            self.assertEqual(self.request(**invalid).status_code,400)
        self.client.post("/api/lock",json={},headers={"Origin":"http://localhost"})
        self.assertEqual(self.request().status_code,401)
        self.client = self.start(None)
        self.assertEqual(self.request().status_code,403)
        send.assert_not_called()

    @patch("quillpair.studio.gemini.suggest",return_value=["Oxford campus"])
    def test_limit(self, send):
        for i in range(5):
            self.assertEqual(self.request().json["remaining"],4-i)
        self.assertEqual(self.request().status_code,429)
        self.assertEqual(send.call_count,5)

    @patch("quillpair.studio.gemini.requests.Session")
    def test_text_only(self,session):
        post = session.return_value.__enter__.return_value.post
        r = post.return_value.__enter__.return_value
        r.status_code = 200
        parts = [{"text":"Oxford campus\nhttps://example.org\n<script>\nOxford campus"}]
        r.iter_content.return_value = [json.dumps({"candidates":[{"content":{"parts":parts}}]}).encode()]
        response = self.request()
        self.assertEqual(response.json["terms"],["Oxford campus"])
        self.assertNotIn("fictional-key",response.text)
        self.assertEqual(post.call_args.args,(gemini.URL,))
        self.assertFalse(post.call_args.kwargs["allow_redirects"])
        body = post.call_args.kwargs["json"]
        self.assertEqual(body["contents"],[{"role":"user","parts":[{"text":"Oxford"}]}])
        self.assertNotIn("tools",body)
        self.assertNotIn("fictional-key",json.dumps(body))

    @patch("quillpair.studio.gemini.requests.Session")
    def test_invalid_responses(self,session):
        r = session.return_value.__enter__.return_value.post.return_value.__enter__.return_value
        for code,content in [(302,b""),(429,b"quota"),(200,b"{}"),(200,b"x"*65537)]:
            r.status_code = code
            r.iter_content.return_value = [content]
            self.assertEqual(self.request().status_code,400)
