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
from .discovery import links, query_for, load_public, rank, BATCH, PAGES
from .spatial import review
from .research import ocr, tesseract, lookup, catalog, catalog_rows


def clean(data, key, limit=100):
    v = data.get(key, "")
    if not isinstance(v, str) or len(v) > limit:
        raise ValueError("Invalid or oversized field.")
    return v.strip()


def create_app(folder, encoder, token, host, gemini_key=None, *, allow_network=False):
    app = Flask(__name__, static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = 9_000_000
    vault = Vault(folder / "collection.sqlite3")
    mutex = threading.RLock()
    session = dict(last=0, candidate=None, failures=0, retry=0)

    def lock():
        cache.clear()
        vault.lock()
        session["candidate"] = None

    def expire():
        with mutex:
            if vault.data is not None and time.monotonic() - session["last"] > 600:
                lock()

    app.expire = expire

    from .guard import BrowserGuard
    app.config.update(
        SECRET_KEY=secrets.token_bytes(32),
        SESSION_COOKIE_NAME="quillpair_session",
        SESSION_COOKIE_PATH="/api/",
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Strict",
    )
    browser = BrowserGuard(token, host, mutex)
    app.before_request(browser.check)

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

    def card_status(data):
        card = data.get("card", {})
        return {"count": len(card.get("prints", []))}

    def public():
        info, _ = learn(vault.data["groups"], vault.data["learning"])
        groups = deepcopy(vault.data["groups"])
        for g in groups:
            g["profiles"] = links(g.get("linkedin"), g.get("github")) if g["kind"] == "person" else {}
            for s in g["samples"]:
                del s["vector"], s["fingerprint"]
        return dict(
            card=card_status(vault.data), groups=groups, events=vault.data["events"], learn=info, rev=vault.rev
        )

    cache = {}
    downloading = threading.Lock()

    attempts = 5

    @app.before_request
    def network_policy():
        if allow_network is True:
            return
        if (request.path in {"/api/discover", "/api/public-cards", "/api/lookup", "/api/suggest"}
                or (request.path == "/api/catalog" and request.get_json().get("url"))):
            return jsonify(error="Offline mode. Stop Studio and run Start-QuillPair.cmd online."), 403


    @app.post("/api/suggest")
    def suggestions():
        from .gemini import valid, suggest
        nonlocal attempts
        data = request.get_json()
        with mutex:
            expire()
            if not browser.current() or vault.data is None:
                return jsonify(error="Vault locked."), 401
            if not gemini_key:
                return jsonify(error="Gemini disabled."), 403
            if (set(data) != {"query","approved"} or data["approved"] is not True
                    or not valid(data["query"])):
                return jsonify(error="Approve only a public organization or place. Use letters without numbers or URLs."), 400
            if attempts <= 0:
                return jsonify(error="Five attempts used for this launch."), 429
            attempts -= 1
        try:
            terms = suggest(data["query"], gemini_key)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        with mutex:
            expire()
            if not browser.current() or vault.data is None:
                return jsonify(error="Session changed."), 401
            return jsonify(terms=terms, remaining=attempts)

    reading = threading.Lock()

    card_lookup = threading.Lock()

    @app.post("/api/public-cards")
    def public_cards():
        from .public_cards import search_cards
        data = request.get_json()
        with mutex:
            expire()
            if not browser.current() or vault.data is None:
                return jsonify(error="Unlock Studio first."),401
            selected = session["candidate"]
            if (not selected or not isinstance(data,dict)
                    or set(data) - {"language"} != {"candidate","query","approved"}
                    or data["candidate"] != selected["id"] or data["approved"] is not True):
                return jsonify(error="Review this scan and approve the search first."),400
            text = data["query"]
            if (not isinstance(text,str) or not 2 <= len(text.strip()) <= 80
                    or len(text)>80 or not text.isprintable() or not any(c.isalpha() for c in text)
                    or any(c in text for c in "@<>/:")):
                return jsonify(error="Use a short public name without URLs or contact details."),400
            if not card_lookup.acquire(blocking=False):
                return jsonify(error="Search already running."),409
        try:
            result = search_cards(text.strip(), data.get("language","en"))
        except ValueError as exc:
            return jsonify(error=str(exc)),400
        finally:
            card_lookup.release()
        with mutex:
            expire()
            if not browser.current() or vault.data is None or session["candidate"] is not selected:
                return jsonify(error="Scan expired or changed."),409
            return jsonify(result)

    @app.post("/api/lettering")
    def lettering():
        from .lettering import transcribe
        data = request.get_json()
        with mutex:
            expire()
            if not browser.current() or vault.data is None:
                return jsonify(error="Unlock Studio first."),401
            selected = session["candidate"]
            if not selected or not isinstance(data,dict) or data.get("candidate") != selected["id"]:
                return jsonify(error="Compare a crop first."),400
            if not reading.acquire(blocking=False):
                return jsonify(error="Reading another crop."),409
        try:
            terms = transcribe(selected["preview"])
        except (ImportError, OSError, RuntimeError, ValueError, TypeError):
            return jsonify(error="Reader unavailable. Run Setup-Lettering.cmd and restart Studio."),400
        finally:
            reading.release()
        with mutex:
            expire()
            if not browser.current() or vault.data is None or session["candidate"] is not selected:
                return jsonify(error="Crop changed. Compare again."),409
            return jsonify(terms=terms)

    @app.post("/api/discover")
    def discover():
        data = request.get_json()
        if not isinstance(data,dict):
            return jsonify(error="Expected an object."),400
        mode = data.get("mode")
        index = data.get("index")
        try:
            targeted = mode in ("my_linkedin", "my_github")
            account = clean(data, "account") if targeted else None
            query_for(mode, index, account)
            if targeted and data.get("share_handle") is not True:
                raise ValueError("Approve sharing the public handle with Wikidata.")
        except ValueError as exc:
            return jsonify(error=str(exc)),400
        with mutex:
            if not browser.current():
                return jsonify(error="Session changed."), 403
            expire()
            if vault.data is None:
                return jsonify(error="Vault locked."),401
            candidate = session["candidate"]
            if not candidate or data.get("candidate") != candidate["id"]:
                return jsonify(error="Compare your crop again."),400
            if data.get("approved") is not True:
                return jsonify(error="Approve public reference downloads first."),400
            session["last"] = time.monotonic()
            missing = targeted or (mode,index) not in cache
            if missing and not downloading.acquire(blocking=False):
                return jsonify(error="A reference download is already running."),409
        # Let lock/discard/expiry proceed during slow network requests.
        try:
            if targeted:
                fetched = load_public(mode,index,encoder,account)
            elif missing:
                fetched = load_public(mode,index,encoder)
            with mutex:
                expire()
                if vault.data is None or session["candidate"] is not candidate:
                    return jsonify(error="Scan expired or changed. Start again."),409
                if targeted:
                    refs, requested = fetched
                    return jsonify(results=rank(refs, candidate), compared=len(refs),
                                   requested=requested, more=False, page=1,
                                   targeted=True, cached=False)
                if missing:
                    cache[mode,index] = fetched
                pages = [cache[mode,i] for i in range(index+1) if (mode,i) in cache]
                records = {(r["qid"],r["filename"]): r for group,_ in pages for r in group}
                return jsonify(results=rank(records.values(), candidate),
                               compared=len(records), requested=sum(n for _,n in pages),
                               more=index+1<PAGES and cache[mode,index][1]==BATCH,
                               page=index+1,cached=not missing)
        except ValueError as exc:
            return jsonify(error=str(exc)),400
        finally:
            if missing:
                downloading.release()

    @app.post("/api/<action>")
    def api(action):
        d = request.get_json()
        if not isinstance(d, dict):
            return jsonify(error="Expected an object."), 400
        with mutex:
            if not browser.current():
                return jsonify(error="Session changed."), 403
            expire()
            try:
                if action == "info":
                    return jsonify(
                        exists=vault.row() is not None,
                        engine=encoder.name,
                        gemini=bool(gemini_key) and allow_network is True,
                        online=allow_network is True,
                        ocr=bool(tesseract()),
                    )
                if action == "lock":
                    lock()
                    browser.rotate()
                    return jsonify(ok=True)
                if action == "unlock":
                    if time.monotonic() < session["retry"]:
                        raise ValueError("Please wait before retrying.")
                    if vault.data is not None:
                        lock()
                    try:
                        vault.unlock(d.get("password"), encoder.version)
                    except ValueError:
                        browser.record("Unlock refused")
                        session["failures"] += 1
                        session["retry"] = time.monotonic() + min(
                            30, 2 ** min(5, session["failures"] - 1)
                        )
                        raise
                    browser.rotate()
                    session["failures"] = 0
                    session["candidate"] = None
                if vault.data is None:
                    return jsonify(error="Vault locked."), 401
                if action == "security":
                    # Viewing counters must never extend an unlocked session.
                    return jsonify(alerts=browser.alerts)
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
                if action == "photo":
                    if d.get("permission") is not True:
                        raise ValueError("Permission is required.")
                    from quillpair.preprocessing.photo import photo_mask
                    from .engine import pack
                    import numpy as np
                    pixels = photo_mask(np.asarray(read_image(d.get("image")).convert("L")))
                    probe = dict(vector=encoder.vector(pixels), fingerprint=None)
                    return jsonify(preview=pack(255-pixels), rows=compare(vault.data["groups"],probe,None)[:3])
                if action == "scan":
                    session["candidate"] = None
                    if d.get("permission") is not True:
                        raise ValueError("Permission is required.")
                    existing = set(vault.data.get("card", {}).get("prints", []))
                    existing.update(s["fingerprint"] for g in vault.data["groups"] for s in g["samples"])
                    sample, cleanup = encoder.scan(d.get("image"), existing)
                    sample.update(
                        id=secrets.token_hex(8),
                        doc=clean(d, "doc", 60) or "Untitled",
                        date=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    )
                    session["candidate"] = sample
                    groups = vault.data["groups"]
                    _, head = learn(groups, vault.data["learning"])
                    rows = compare(groups, sample, head)
                    card = vault.data.get("card", {})
                    saved = sample["fingerprint"] in card.get("prints", [])
                    return jsonify(
                        cleanup=cleanup,
                        personal=links(card.get("linkedin"), card.get("github")) if saved else {},
                        decision=review(rows, groups, encoder.model is not None and not encoder.synthetic),
                        id=sample["id"],
                        preview=sample["preview"],
                        rows=rows,
                    )
                if d.get("rev") != vault.rev:
                    raise ValueError("Collection changed. Reload the workspace.")
                state = deepcopy(vault.data)
                groups = state["groups"]
                g = next((g for g in groups if g["id"] == d.get("group")), None)
                if action in ("delete", "edit", "remove", "link", "sighting", "forget", "undo_name", "split", "cite", "uncite") and not g:
                    raise ValueError("Select a record.")
                if action in ("edit", "new", "link") and d.get("confirmed") is not True:
                    raise ValueError("Confirm the assignment first.")
                if action in ("sighting", "forget", "undo_name", "split", "cite", "uncite") and d.get("confirmed") is not True:
                    raise ValueError("Confirm the change first.")
                if action == "resolve":
                    target = next((x for x in groups if x["id"] == d.get("target")), None)
                    if (d.get("confirmed") is not True or not g or g["kind"] != "unknown"
                            or not target or target["kind"] != "person"):
                        raise ValueError("Confirm the unknown group and its destination profile.")
                    if len(target["samples"]) + len(g["samples"]) > 30:
                        raise ValueError("Combined profile exceeds 30 samples.")
                    if any(g.get(k) for k in ("org", "place", "notes", "role")):
                        raise ValueError("Preserve this group's notes by assigning a name instead.")
                    refs = target.setdefault("sources", [])
                    urls = {x["url"] for x in refs}
                    refs.extend(x for x in g.get("sources", []) if x["url"] not in urls)
                    if len(refs) > 20:
                        raise ValueError("Combined profile exceeds 20 sources.")
                    target["samples"].extend(g["samples"])
                    target["samples"].sort(key=lambda x:x["date"])
                    groups.remove(g)
                    note = "Resolved " + g["id"] + " into " + target["id"]
                elif action == "sighting":
                    sample = session["candidate"]
                    if not sample or sample["id"] != d.get("candidate"):
                        raise ValueError("Compare again.")
                    item = next((i for i in g["samples"] if i["fingerprint"] == sample["fingerprint"]), None)
                    if not item:
                        raise ValueError("Only identical normalized pixels can be logged as a repeat.")
                    if len(item.get("seen", [])) >= 100:
                        raise ValueError("Remove an older sighting first.")
                    item.setdefault("seen", []).append({k:sample[k] for k in ("id","date","doc")})
                    note = "Repeat logged for " + g["id"]
                elif action == "forget":
                    item = next((i for i in g["samples"] if i["id"] == d.get("sample")), None)
                    if not item or not any(t["id"] == d.get("entry") for t in item.get("seen", [])):
                        raise ValueError("Sighting unavailable.")
                    item["seen"] = [t for t in item["seen"] if t["id"] != d["entry"]]
                    note = "Repeat removed from " + g["id"]
                elif action == "split":
                    item = next((i for i in g["samples"] if i["id"] == d.get("sample")), None)
                    if not item or len(g["samples"]) < 2 or len(groups) >= 200:
                        raise ValueError("Cannot separate this example.")
                    g["samples"].remove(item)
                    state["counter"] += 1
                    number = f"{state['counter']:04}"
                    groups.append(dict(id="QP-"+number, name="Unknown "+number, kind="unknown",
                                       org="", role="", place="", notes="", samples=[item]))
                    note = "Separated sample from " + g["id"] + " into QP-" + number
                elif action == "undo_name":
                    if g["kind"] != "person":
                        raise ValueError("This record is already anonymous.")
                    g.update(kind="unknown", name="Unknown "+g["id"][3:], org="", role="", place="", notes="", sources=[], linkedin="", github="")
                    note = "Removed profile details and learning label for " + g["id"]
                elif action == "cite":
                    import re
                    url = clean(d, "url", 1000)
                    title = clean(d, "title", 200)
                    if not title or not re.fullmatch(r"https://(?:[a-z]{2}\.wikipedia\.org/wiki/[^\s]+|www\.wikidata\.org/wiki/Q[1-9][0-9]{0,11})", url):
                        raise ValueError("Choose a public article.")
                    refs = g.setdefault("sources", [])
                    if len(refs) >= 20 or any(i["url"] == url for i in refs):
                        raise ValueError("Already saved or source limit reached.")
                    refs.append(dict(id=secrets.token_hex(8), title=title, url=url,
                                     date=datetime.now(timezone.utc).isoformat(timespec="seconds")))
                    note = "Context source added to " + g["id"]
                elif action == "uncite":
                    refs = g.get("sources", [])
                    if not any(i["id"] == d.get("entry") for i in refs):
                        raise ValueError("Source unavailable.")
                    g["sources"] = [i for i in refs if i["id"] != d["entry"]]
                    note = "Source removed from " + g["id"]
                elif action in ("card_add", "card_remove"):
                    if d.get("confirmed") is not True:
                        raise ValueError("Confirm your personal card change.")
                    if action == "card_remove":
                        if not state.pop("card", None):
                            raise ValueError("No personal card saved.")
                        note = "Personal card removed"
                    else:
                        mark = session["candidate"]
                        if not mark or d.get("candidate") != mark["id"]:
                            raise ValueError("Compare your mark again.")
                        card = state.get("card")
                        if card is None:
                            li = clean(d, "linkedin", 100)
                            gh = clean(d, "github", 39)
                            handles = links(li, gh)
                            if not handles or len(handles) != bool(li) + bool(gh):
                                raise ValueError("Use a LinkedIn slug or GitHub username, without a URL.")
                            card = state["card"] = dict(linkedin=li, github=gh, prints=[])
                        if len(card["prints"]) >= 5 or mark["fingerprint"] in card["prints"]:
                            raise ValueError("Use a distinct mark. Maximum five per card.")
                        card["prints"].append(mark["fingerprint"])
                        note = "Personal card sample saved"
                elif action == "learning":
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
                        li = clean(d, "linkedin", 100)
                        gh = clean(d, "github", 39)
                        if ((li or gh) and not name) or len(links(li, gh)) != bool(li) + bool(gh):
                            raise ValueError("Only named profiles can have valid handles. Remove URL prefixes.")
                        g.update(
                            linkedin=li, github=gh,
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
                if action in ("new", "edit", "link", "delete", "remove"):
                    note += " · " + g["id"]
                vault.save(state, note)
                if action not in ("card_add", "card_remove"):
                    session["candidate"] = None
                return jsonify(public())
            except ValueError as exc:
                return jsonify(error=str(exc)), 400

    return app


def main():
    from waitress import create_server

    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--demo", action="store_true",help="Use bundled synthetic weights and a separate offline collection.")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--gemini", action="store_true")
    args = parser.parse_args()
    if args.demo and (args.online or args.gemini):
        parser.error("Demo mode is offline.")
    key = None
    if args.gemini and not args.online:
        parser.error("Gemini requires explicit --online mode.")
    if args.gemini:
        import getpass
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = getpass.getpass("Gemini free-tier key (hidden, Enter to skip): ").strip()
        if key and (not key.isascii() or not key.isprintable() or " " in key or not 15 <= len(key) <= 256):
            raise SystemExit("Invalid key format.")
    home = Path.home() / "QuillPairData"
    encoder = Encoder.demo() if args.demo else Encoder(args.checkpoint)
    folder = home / ("synthetic-demo" if args.demo else "studio-v25") / encoder.version[:16]
    token = secrets.token_urlsafe(32)
    host = "127.0.0.1:48731"
    app = create_app(folder, encoder, token, host, gemini_key=key, allow_network=args.online)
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
    print("Online mode available with consent" if args.online else "Offline mode")
    print("Use Ctrl+C to stop.")
    if not webbrowser.open(url):
        raise SystemExit("Set your default browser and restart Studio.")
    server.run()


if __name__ == "__main__":
    main()
