import base64
import io
import unittest
from PIL import Image, PngImagePlugin
from quillpair.lens import clean_png, check_origin


class Lens(unittest.TestCase):
    def test_public_origins_only(self):
        check_origin("https://www.google.com/?hl=en")
        for url in ("http://www.google.com", "https://www.google.com.evil.invalid",
                    "https://www.google.com@other.invalid/", "file:///test"):
            with self.assertRaises(ValueError):
                check_origin(url)

    def test_metadata_removed(self):
        meta = PngImagePlugin.PngInfo()
        meta.add_text("note","fictional private alias")
        raw = io.BytesIO()
        Image.new("RGB",(75,22),"green").save(raw,"PNG",pnginfo=meta)
        data = clean_png(base64.b64encode(raw.getvalue()).decode())
        self.assertNotIn(b"private alias",data)
        with Image.open(io.BytesIO(data)) as im:
            self.assertEqual(im.size,(75,22))

    def test_invalid(self):
        for item in (None, "bad!", "a"*12000001):
            with self.assertRaises(ValueError):
                clean_png(item)

    def test_default_opens_local_editor_only(self):
        from unittest.mock import patch
        from quillpair.lens import main, EDITOR
        with patch("sys.argv", ["lens"]), patch("webbrowser.open") as launch:
            main()
            launch.assert_called_once_with(EDITOR)
            self.assertTrue(EDITOR.startswith("file:"))
