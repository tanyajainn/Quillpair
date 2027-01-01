"""One loopback browser per run. No account database or shared credentials."""
from collections import deque
import secrets
import time
from flask import session, request, jsonify


# Virtual decoys only. Never create fake secrets or expose a filesystem path.
DECOYS = {
    "/.env": "Environment file",
    "/.git/config": "Git configuration",
    "/admin": "Admin panel",
    "/collection.sqlite3": "Vault file",
    "/backup.zip": "Backup archive",
    "/api/export": "Bulk export",
    "/api/admin": "Admin API",
}


class BrowserGuard:
    def __init__(self, token, host, mutex):
        self.alerts = {}
        self.host = host
        self.ticket = token
        self.deadline = time.monotonic() + 120
        self.owner = None
        self.mutex = mutex
        self.hits = {k: deque() for k in ("api","remote","images","unlock")}

    def rotate(self):
        # Invalidate earlier signed cookies, even if a client retained a copy.
        self.owner = secrets.token_urlsafe(32)
        session.clear()
        session["browser"] = self.owner

    def current(self):
        return self.owner is not None and session.get("browser") == self.owner

    def limit(self, group, count, now):
        bucket = self.hits[group]
        while bucket and bucket[0] <= now - 60:
            bucket.popleft()
        if len(bucket) >= count:
            return False
        bucket.append(now)
        return True

    def record(self, category):
        # Categories are fixed by the server. Space use is independent of traffic.
        with self.mutex:
            item = self.alerts.setdefault(category, {"count": 0})
            item["count"] = min(999999, item["count"] + 1)
            item["last"] = int(time.time())

    def check(self):
        if request.host != self.host:
            return "Invalid host", 403
        decoy = DECOYS.get(request.path.rstrip("/").lower())
        if decoy:
            self.record(decoy)
            return "Not found", 404
        if request.path != "/" and not request.path.startswith("/api/") and not request.path.startswith("/static/"):
            return "Not found", 404
        if not request.path.startswith("/api/"):
            return
        if request.method != "POST" or request.headers.get("Origin") != "http://" + self.host or not request.is_json:
            return jsonify(error="Invalid local request."), 403
        action = request.path.rsplit("/",1)[-1]
        with self.mutex:
            now = time.monotonic()
            if not self.current():
                given = request.headers.get("X-QuillPair","")
                if (action not in ("info","unlock") or not self.ticket or now > self.deadline or
                        not secrets.compare_digest(given.encode(),self.ticket.encode())):
                    self.record("Session refused")
                    return jsonify(error="Restart Studio to open an authorized browser."), 403
                self.ticket = None
                self.rotate()
            # Locking the vault always remains possible.
            allowed = action == "lock" or self.limit("api", 120, now)
            if action in ("discover","lookup","catalog","suggest","public-cards"):
                allowed = allowed and self.limit("remote", 12, now)
            elif action in ("scan","ocr","lettering","photo"):
                allowed = allowed and self.limit("images", 30, now)
            elif action == "unlock":
                allowed = allowed and self.limit("unlock", 8, now)
            if not allowed:
                self.record("Rate limit")
                return jsonify(error="Request limit reached. Wait one minute."), 429, {"Retry-After":"60"}
        if request.content_length is None:
            return jsonify(error="Content length required."), 411
        if request.content_length > (9_000_000 if action in ("scan","ocr","photo") else 16384):
            return jsonify(error="Request too large."), 413
        try:
            data = request.get_json(silent=True)
        except RecursionError:
            data = None
        # The API accepts only flat objects of primitive values.
        if not isinstance(data,dict) or len(data)>16:
            return jsonify(error="Expected a small JSON object."),400
        for k,v in data.items():
            if len(k)>40 or type(v) not in (str,bool,int,type(None)):
                return jsonify(error="Invalid field."),400
            if isinstance(v,str):
                try:
                    v.encode("utf-8")
                except UnicodeError:
                    return jsonify(error="Invalid text."),400
                if k != "password" and ("\x00" in v or any(c in v for c in "\u202e\u202d\u2066\u2067\u2068\u2069")):
                    return jsonify(error="Unsupported control character."),400
        if "rev" in data and type(data["rev"]) is not int:
            return jsonify(error="Invalid revision."),400
