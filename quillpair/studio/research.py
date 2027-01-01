"""Optional text-only public context search. No image upload."""

import io
import json
import time
import os
from pathlib import Path
import shutil
import subprocess
from urllib.parse import quote
from .discovery import links
import requests


def tesseract():
    exe = shutil.which("tesseract")
    if not exe and os.name == "nt":
        path = (
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "Tesseract-OCR"
            / "tesseract.exe"
        )
        if path.is_file():
            exe = str(path)
    return exe


def ocr(image):
    exe = tesseract()
    if not exe:
        raise ValueError(
            "Local OCR needs Tesseract. Type the public institution or place below."
        )
    buf = io.BytesIO()
    image.thumbnail((2000, 2000))
    image.save(buf, format="PNG")
    try:
        response = subprocess.run(
            [exe, "stdin", "stdout", "--psm", "6"],
            input=buf.getvalue(),
            capture_output=True,
            env={**{k: os.environ[k] for k in ("SystemRoot", "PATH", "TEMP", "TMP", "TESSDATA_PREFIX") if k in os.environ}, "OMP_THREAD_LIMIT": "1"},
            timeout=20,
            check=True,
        )
        return response.stdout.decode("utf8", "replace")[:3000]
    except (OSError, subprocess.SubprocessError) as e:
        raise ValueError(
            "OCR unavailable. Enter the organization or place manually."
        ) from e


def lookup(query, lang):
    for attempt in range(2):
        try:
            return _lookup(query, lang)
        except ValueError as exc:
            if attempt or not isinstance(exc.__cause__, (requests.Timeout,requests.ConnectionError)):
                raise
            time.sleep(.4)


def _lookup(query, lang):
    if lang not in (
        "en",
        "de",
        "fr",
        "es",
        "ar",
        "hi",
        "tr",
        "id",
        "it",
        "ja",
        "pt",
        "zh",
    ):
        raise ValueError("Unsupported language.")
    if not 2 <= len(query) <= 100 or any(c in query for c in "@<>\n"):
        raise ValueError("Enter a public organization or place, 2-100 characters.")
    host = f"https://{lang}.wikipedia.org"
    try:
        started = time.monotonic()
        with requests.get(
            host + "/w/api.php",
            params=dict(
                action="query",
                format="json",
                generator="search",
                gsrsearch=query,
                gsrlimit=5,
                prop="extracts|pageprops", ppprop="wikibase_item",
                exintro=1,
                explaintext=1,
                exchars=260,
                exlimit=5,
            ),
            stream=True, timeout=(8, 10),
            allow_redirects=False,
            headers={
                "User-Agent": "QuillPairResearch/0.3 (https://github.com/tanyajainn/Quillpair)"
            },
        ) as res:
            if res.status_code != 200:
                raise ValueError()
            buf = bytearray()
            for part in res.iter_content(16384):
                if len(buf) + len(part) > 524288 or time.monotonic() - started > 15:
                    raise ValueError()
                buf.extend(part)
            data = json.loads(buf)
        if "error" in data:
            raise ValueError()
        pages = sorted(
            data.get("query", {}).get("pages", {}).values(),
            key=lambda p: p.get("index", 100),
        )
        return [
            dict(
                title=p["title"],
                item=p.get("pageprops",{}).get("wikibase_item",""),
                text=p.get("extract", "")[:400],
                url=host + "/wiki/" + quote(p["title"].replace(" ", "_"), safe=""),
            )
            for p in pages
        ]
    except (ValueError, requests.RequestException, KeyError, AttributeError, TypeError, RecursionError) as e:
        raise ValueError(
            "Wikipedia unavailable. Try the browser search link or work offline."
        ) from e


def catalog(url):
    """Fetch one reviewed, fixed-host catalog. Never dereference its contents."""
    import re

    if not re.fullmatch(
        r"https://raw\.githubusercontent\.com/[a-zA-Z0-9-]+/[a-zA-Z0-9_.-]+/[a-zA-Z0-9_-]+/(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]+\.json",
        url,
    ):
        raise ValueError(
            "Use a raw.githubusercontent.com JSON URL with a simple branch or commit."
        )
    try:
        started = time.monotonic()
        with requests.get(url, stream=True, timeout=(3, 8), allow_redirects=False) as r:
            if r.status_code != 200:
                raise ValueError()
            buf = bytearray()
            for part in r.iter_content(16384):
                buf.extend(part)
                if len(buf) > 1_000_000 or time.monotonic() - started > 15:
                    raise ValueError()
            return json.loads(buf)
    except (ValueError, requests.RequestException, RecursionError) as e:
        raise ValueError("Catalog unavailable. Check the URL and 1 MB limit.") from e


def catalog_rows(data, encoder, candidate):
    import numpy as np
    import io
    import base64
    from PIL import Image

    if (
        not isinstance(data, dict)
        or data.get("format") != "quillpair-catalog-v1"
        or not isinstance(data.get("records"), list)
        or not 1 <= len(data["records"]) <= 24
    ):
        raise ValueError("Expected a QuillPair catalog with 1 to 24 references.")
    matches = []
    for rec in data["records"]:
        if (
            not isinstance(rec, dict)
            or rec.get("permitted") is not True
            or not isinstance(rec.get("alias"), str)
            or not 1 <= len(rec["alias"]) <= 80
            or not isinstance(rec.get("png"), str)
            or len(rec["png"]) > 120000
        ):
            raise ValueError("Missing alias, permission or image.")
        try:
            with Image.open(
                io.BytesIO(base64.b64decode(rec["png"], validate=True)), formats=["PNG"]
            ) as im:
                if im.width * im.height > 500000:
                    raise ValueError("Use reference images under 0.5 MP.")
        except (OSError, Image.DecompressionBombError) as e:
            raise ValueError("Invalid catalog image.") from e
        sample = encoder.extract(rec["png"])
        matches.append(
            dict(
                alias=rec["alias"],
                profiles=links(rec.get("linkedin"),rec.get("github")),
                exact=candidate["fingerprint"] == sample["fingerprint"],
                preview=sample["preview"],
                score=float(
                    np.clip(np.dot(candidate["vector"], sample["vector"]), -1, 1)
                ),
            )
        )
    return sorted(matches, key=lambda x: -x["score"])[:5]
