"""Read a snapshot of the old vault and re-encode normalized masks locally."""
from pathlib import Path
import hashlib
import sqlite3
from contextlib import closing
from tempfile import TemporaryDirectory
from getpass import getpass
import numpy as np
from .storage import Vault
from .engine import Encoder, read_image

HOME = Path.home() / "QuillPairData"
CHECKPOINT = HOME / "v2/checkpoints/20261230_232937/best_model.pt"


def migrate(source, dest, password, old_model, encoder):
    if not source.is_file():
        raise ValueError("No old vault found.")
    if dest.exists():
        raise ValueError("Destination exists. Import is available only before first launch.")
    with TemporaryDirectory() as d:
        snap = Path(d) / "original.sqlite3"
        with closing(sqlite3.connect(source.resolve().as_uri()+"?mode=ro", uri=True)) as src:
            with closing(sqlite3.connect(snap)) as dst:
                src.backup(dst)
        original = Vault(snap)
        if not original.row():
            raise ValueError("The original vault has no saved workspace.")
        original.unlock(password, old_model)
        state = original.data
        original.lock()
        for group in state["groups"]:
            for item in group["samples"]:
                pixels = 255 - np.asarray(read_image(item["preview"]).convert("L"))
                if pixels.shape != (128, 256) or hashlib.sha256(pixels.tobytes()).hexdigest() != item["fingerprint"]:
                    raise ValueError("Preview verification failed. Original preserved.")
                item["vector"] = encoder.vector(pixels)
        state["model"] = encoder.version
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as stage:
            tmp = Path(stage) / "new.sqlite3"
            target = Vault(tmp)
            target.unlock(password, encoder.version)
            target.save(state, "Imported verified previews into spatial vault")
            target.lock()
            target.unlock(password, encoder.version)
            if target.data != state:
                raise ValueError("Reopen verification failed.")
            target.lock()
            # Atomic no-replace publication on NTFS.
            dest.hardlink_to(tmp)
    return len(state["groups"])


if __name__ == "__main__":
    old_path = HOME / "checkpoints/20261230_035558/best_model.pt"
    old = hashlib.sha256(old_path.read_bytes()).hexdigest()
    enc = Encoder(CHECKPOINT)
    src = HOME / "studio" / old[:16] / "collection.sqlite3"
    dst = HOME / "studio-v25" / enc.version[:16] / "collection.sqlite3"
    print("Close both Studio versions first. Import creates a separate vault using the same passphrase.")
    print("Read from", src)
    print("New copy", dst)
    if not src.is_file() or dst.exists():
        raise SystemExit("Original unavailable or destination already exists. No changes made.")
    print("Imported groups", migrate(src, dst, getpass("Old vault passphrase (hidden): "), old, enc))
