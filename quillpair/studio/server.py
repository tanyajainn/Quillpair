import argparse
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import secrets
import threading
import time
import webbrowser
from flask import Flask, jsonify, request, send_from_directory
from .engine import Encoder, compare, learn, read_image
from .storage import Vault
from .research import ocr, tesseract, lookup, catalog, catalog_rows


def clean(data, key, limit=100):
    v = data.get(key, "")
    if not isinstance(v, str) or len(v) > limit:
        raise ValueError("Invalid or oversized field.")
    return v.strip()


def create_app(folder, encoder, token, host):
    app = Flask(__name__, static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = 9_000_000
    vault = Vault(folder / "collection.sqlite3")
    mutex = threading.RLock()
    session = dict(last=0, candidate=None, failures=0, retry=0)

    def lock():
        vault.lock()
        session["candidate"] = None

    def expire():
        with mutex:
            if vault.data is not None and time.monotonic() - session["last"] > 600:
                lock()

    app.expire = expire

    @app.before_request
    def guard():
        if request.host != host:
            return "Invalid host", 403
        if request.path.startswith("/api/"):
            if (
                request.headers.get("Origin") != "http://" + host
                or not secrets.compare_digest(
                    request.headers.get("X-QuillPair", "").encode(), token.encode()
                )
                or not request.is_json
            ):
                return "Forbidden", 403

    @app.after_request
    def secure(resp):
        resp.headers.update(
            {
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Cross-Origin-Resource-Policy": "same-origin",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'",
            }
        )
        return resp

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    def public():
        info, _ = learn(vault.data["groups"], vault.data["learning"])
        groups = deepcopy(vault.data["groups"])
        for g in groups:
            for s in g["samples"]:
                del s["vector"], s["fingerprint"]
        return dict(
            groups=groups, events=vault.data["events"], learn=info, rev=vault.rev
        )

    @app.post("/api/<action>")
    def api(action):
        d = request.get_json()
        if not isinstance(d, dict):
            return jsonify(error="Expected an object."), 400
        with mutex:
            expire()
            try:
                if action == "info":
                    return jsonify(
                        exists=vault.row() is not None,
                        engine=encoder.name,
                        ocr=bool(tesseract()),
                    )
                if action == "lock":
                    lock()
                    return jsonify(ok=True)
                if action == "unlock":
                    if time.monotonic() < session["retry"]:
                        raise ValueError("Please wait before retrying.")
                    if vault.data is not None:
                        lock()
                    try:
                        vault.unlock(d.get("password"), encoder.version)
                    except ValueError:
                        session["failures"] += 1
                        session["retry"] = time.monotonic() + min(
                            30, 2 ** min(5, session["failures"] - 1)
                        )
                        raise
                    session["failures"] = 0
                    session["candidate"] = None
                if vault.data is None:
                    return jsonify(error="Vault locked."), 401
                session["last"] = time.monotonic()
                if action in ("unlock", "state"):
                    return jsonify(public())
                if action == "ocr":
                    return jsonify(text=ocr(read_image(d.get("image"))))
                if action == "catalog":
                    s = session["candidate"]
                    if not s or d.get("candidate") != s["id"]:
                        raise ValueError("Compare a signature first.")
                    if d.get("approved") is not True:
                        raise ValueError("Only use a trusted, authorized catalog.")
                    path = clean(d, "url", 350)
                    if path:
                        data = catalog(path)
                    else:
                        import json

                        data = json.loads(
                            (Path(__file__).parent / "demo.json").read_text()
                        )
                    return jsonify(results=catalog_rows(data, encoder, s))
                if action == "lookup":
                    if d.get("approved") is not True:
                        raise ValueError("Review the exact search text first.")
                    return jsonify(results=lookup(clean(d, "query"), clean(d, "lang")))
                if action == "discard":
                    session["candidate"] = None
                    return jsonify(ok=True)
                if action == "scan":
                    session["candidate"] = None
                    if d.get("permission") is not True:
                        raise ValueError("Permission is required.")
                    sample = encoder.extract(d.get("image"))
                    sample.update(
                        id=secrets.token_hex(8),
                        doc=clean(d, "doc", 60) or "Untitled",
                        date=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    )
                    session["candidate"] = sample
                    groups = vault.data["groups"]
                    _, head = learn(groups, vault.data["learning"])
                    return jsonify(
                        id=sample["id"],
                        preview=sample["preview"],
                        rows=compare(groups, sample, head),
                    )
                if d.get("rev") != vault.rev:
                    raise ValueError("Collection changed. Reload the workspace.")
                state = deepcopy(vault.data)
                groups = state["groups"]
                g = next((g for g in groups if g["id"] == d.get("group")), None)
                if action in ("delete", "edit", "remove", "link") and not g:
                    raise ValueError("Select a record.")
                if action in ("edit", "new", "link") and d.get("confirmed") is not True:
                    raise ValueError("Confirm the assignment first.")
                if action == "learning":
                    state["learning"] = not state["learning"]
                    note = (
                        "Adaptive ranking enabled"
                        if state["learning"]
                        else "Adaptive ranking disabled"
                    )
                elif action == "delete":
                    groups.remove(g)
                    note = "Record deleted"
                elif action == "remove":
                    if len(g["samples"]) < 2:
                        raise ValueError(
                            "Delete this record to remove its only sample."
                        )
                    item = next(
                        (s for s in g["samples"] if s["id"] == d.get("sample")), None
                    )
                    if not item:
                        raise ValueError("Sample unavailable.")
                    g["samples"].remove(item)
                    note = "Sample removed"
                elif action in ("new", "link", "edit"):
                    if action == "new":
                        if len(groups) >= 200:
                            raise ValueError("Pilot limit of 200 records reached.")
                        state["counter"] += 1
                        g = dict(
                            id=f"QP-{state['counter']:04}", samples=[], kind="unknown"
                        )
                        groups.append(g)
                    if action in ("new", "edit"):
                        name = clean(d, "name")
                        if g["kind"] == "person" and not name:
                            raise ValueError("Enter a profile name.")
                        g.update(
                            name=name or "Unknown " + g["id"][3:],
                            kind="person" if name else "unknown",
                            org=clean(d, "org"),
                            role=clean(d, "role"),
                            place=clean(d, "place"),
                            notes=clean(d, "notes", 500),
                        )
                    if action in ("new", "link"):
                        s = session["candidate"]
                        if not s or s["id"] != d.get("candidate"):
                            raise ValueError("Scan the signature again.")
                        if any(
                            a["fingerprint"] == s["fingerprint"]
                            for record in groups
                            for a in record["samples"]
                        ):
                            raise ValueError(
                                "Identical normalized image already saved. Use a separate sample."
                            )
                        if len(g["samples"]) >= 30:
                            raise ValueError("Pilot limit of 30 samples per record.")
                        g["samples"].append(s)
                    note = {
                        "edit": "Record edited",
                        "link": "Sample linked",
                        "new": "Record created",
                    }[action]
                else:
                    return jsonify(error="Unknown action."), 404
                vault.save(state, note)
                session["candidate"] = None
                return jsonify(public())
            except ValueError as exc:
                return jsonify(error=str(exc)), 400

    return app


def main():
    from waitress import create_server

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    home = Path.home() / "QuillPairData"
    checkpoint = args.checkpoint
    encoder = Encoder(checkpoint)
    folder = home / "studio" / encoder.version[:16]
    token = secrets.token_urlsafe(32)
    host = "127.0.0.1:48731"
    app = create_app(folder, encoder, token, host)
    server = create_server(
        app,
        host="127.0.0.1",
        port=48731,
        threads=4,
        max_request_body_size=9_000_000,
        inbuf_overflow=10_000_000,
        outbuf_overflow=100_000_000,
        channel_timeout=60,
    )

    def timer():
        while True:
            time.sleep(10)
            app.expire()

    threading.Thread(target=timer, daemon=True).start()
    url = "http://" + host + "/#" + token
    print("QuillPair |", encoder.name, "| vault:", folder)
    print("Private launch link (keep private):", url, flush=True)
    print("Use Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    server.run()


if __name__ == "__main__":
    main()
