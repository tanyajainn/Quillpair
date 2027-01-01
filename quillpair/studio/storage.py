"""One authenticated SQLite record, with optimistic concurrency control."""

import json
import secrets
import sqlite3
from tempfile import TemporaryDirectory
from pathlib import Path
from contextlib import closing
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag


class Vault:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(path)) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS vault (id INTEGER PRIMARY KEY, salt BLOB, rev INTEGER, data BLOB)"
            )
            db.commit()
        self.lock()

    def lock(self):
        self.key = self.data = self.rev = self.salt = None

    def row(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT salt,rev,data FROM vault WHERE id=1").fetchone()

    def unlock(self, password, model):
        row = self.row()
        if not isinstance(password, str) or not 12 <= len(password) <= 512:
            raise ValueError("Use 12 to 512 characters.")
        salt = row[0] if row else secrets.token_bytes(16)
        key = AESGCM(
            Scrypt(salt=salt, length=32, n=2**15, r=8, p=1).derive(password.encode())
        )
        if row:
            _, rev, blob = row
            try:
                state = json.loads(
                    key.decrypt(blob[:12], blob[12:], f"QP1/{rev}".encode())
                )
            except InvalidTag as e:
                raise ValueError("Incorrect passphrase or damaged vault.") from e
            if state["model"] != model:
                raise ValueError(
                    "Different model. Reopen using the original checkpoint."
                )
        else:
            rev = 0
            state = dict(model=model, groups=[], counter=0, events=[], learning=True)
        self.key, self.salt, self.rev, self.data = key, salt, rev, state
        if not row:
            self.save(state, "Vault created")

    def save(self, state, action):
        from datetime import datetime, timezone

        state["events"] = [
            dict(
                time=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                action=action,
            )
        ] + state["events"][:99]
        nonce = secrets.token_bytes(12)
        rev = self.rev + 1
        blob = nonce + self.key.encrypt(
            nonce, json.dumps(state).encode(), f"QP1/{rev}".encode()
        )
        with closing(sqlite3.connect(self.path)) as db:
            if rev == 1:
                c = db.execute(
                    "INSERT OR IGNORE INTO vault VALUES (1,?,?,?)",
                    (self.salt, rev, blob),
                )
            else:
                # Keep one encrypted previous revision. Publish only a closed file.
                with TemporaryDirectory(dir=self.path.parent) as folder:
                    snapshot = Path(folder) / "snapshot.db"
                    with closing(sqlite3.connect(snapshot)) as backup:
                        db.backup(backup)
                    snapshot.replace(self.path.with_suffix(".sqlite3.previous"))
                c = db.execute(
                    "UPDATE vault SET rev=?,data=? WHERE id=1 AND rev=? AND salt=?",
                    (rev, blob, rev - 1, self.salt),
                )
            if c.rowcount != 1:
                self.lock()
                raise ValueError("Another session changed the vault. Unlock again.")
            db.commit()
        self.rev, self.data = rev, state
