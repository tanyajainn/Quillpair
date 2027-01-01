"""Local boundary tests. No personal vault, network or trained weights."""
import base64
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from quillpair.studio.engine import Encoder, read_image
from quillpair.studio.server import create_app
from quillpair.studio.storage import Vault

ORIGIN = {"Origin": "http://localhost"}
START = dict(ORIGIN, **{"X-QuillPair": "temporary-test-ticket"})
PASSWORD = "temporary test vault only"


class Security(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.app = create_app(self.root, Encoder(), START["X-QuillPair"], "localhost", allow_network=True)
        self.owner = self.app.test_client()
        self.other = self.app.test_client()

    def post(self, action, data=None, headers=ORIGIN):
        return self.owner.post("/api/" + action, json={} if data is None else data,
                               headers=headers)

    def start(self):
        response = self.post("info", headers=START)
        self.assertEqual(response.status_code, 200)
        self.assertIn("HttpOnly", response.headers["Set-Cookie"])
        self.assertIn("SameSite=Strict", response.headers["Set-Cookie"])

    def test_isolation(self):
        self.start()
        old = self.owner.get_cookie("quillpair_session", path="/api/")
        self.assertEqual(self.post("unlock", {"password": PASSWORD}).status_code, 200)
        for action in ("info", "unlock", "state", "delete", "lock"):
            response = self.other.post("/api/" + action, json={"rev": 1}, headers=START)
            self.assertEqual(response.status_code, 403)
        self.other.set_cookie(old.key, old.value, path="/api/")
        self.assertEqual(self.other.post("/api/state", json={}, headers=ORIGIN).status_code, 403)
        self.assertEqual(self.post("state").status_code, 200)

    def test_expired_launch(self):
        with patch("quillpair.studio.guard.time.monotonic", return_value=10**12):
            self.assertEqual(self.post("info", headers=START).status_code, 403)

    def test_inputs(self):
        self.start()
        for data in ([], {"rev": True}, {"query": {}}, {"doc": "a\0b"},
                     {"query": "\ud800"}, {"password": ""}):
            self.assertEqual(self.post("unlock", data).status_code, 400)
        self.assertEqual(self.post("info", {"x": "x"*17000}).status_code, 413)
        self.assertEqual(self.post("scan", {"image": "x"*9000001}).status_code, 413)

    def test_images(self):
        buf = io.BytesIO()
        Image.new("L", (8193, 1)).save(buf, "PNG")
        for data in ("", "!!!!", base64.b64encode(buf.getvalue()).decode()):
            with self.assertRaises(ValueError):
                read_image(data)

    def test_limit_keeps_lock_available(self):
        self.start()
        for _ in range(12):
            self.assertEqual(self.post("lookup").status_code, 401)
        self.assertEqual(self.post("lookup").status_code, 429)
        self.assertEqual(self.post("lock").status_code, 200)

    @patch("quillpair.studio.research.requests.get")
    def test_lookup_limit(self, get):
        self.start()
        self.post("unlock", {"password": PASSWORD})
        reply = get.return_value.__enter__.return_value
        reply.status_code = 200
        reply.iter_content.return_value = [b" " * 524289, b"{}"]
        response = self.post("lookup", dict(approved=True, query="Oxford", lang="en"))
        self.assertEqual(response.status_code, 400)
        self.assertTrue(get.call_args.kwargs["stream"])

    def test_previous_revision(self):
        path = self.root / "collection.sqlite3"
        vault = Vault(path)
        vault.unlock(PASSWORD, "fixture")
        vault.save(vault.data.copy(), "private synthetic marker")
        vault.save(vault.data.copy(), "new marker")
        snapshot = path.with_suffix(".sqlite3.previous")
        self.assertNotIn(b"private synthetic marker", snapshot.read_bytes())
        prior = Vault(snapshot)
        prior.unlock(PASSWORD, "fixture")
        self.assertEqual(prior.rev, vault.rev - 1)
        self.assertEqual(prior.data["events"][0]["action"], "private synthetic marker")
