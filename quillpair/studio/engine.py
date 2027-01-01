"""Feature extraction and conservative, reversible local learning."""

from quillpair.preprocessing.denoise import adaptive_denoise
from .spatial import binding, embed
import base64
import hashlib
import io
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageOps, UnidentifiedImageError
from quillpair.preprocessing.threshold import threshold_image
from quillpair.preprocessing.crop import crop_signature
from quillpair.preprocessing.normalize import normalize_signature


def read_image(encoded):
    if not isinstance(encoded, str) or len(encoded) > 8000000:
        raise ValueError("Choose a cropped image under 6 MB.")
    try:
        with Image.open(
            io.BytesIO(base64.b64decode(encoded, validate=True)),
            formats=("PNG", "JPEG", "WEBP"),
        ) as im:
            if max(im.size) > 8192 or im.width * im.height > 8_000_000 or getattr(im, "n_frames", 1) != 1:
                raise ValueError("Choose a single frame up to 8 megapixels and 8192 pixels per side.")
            im = ImageOps.exif_transpose(im).convert("RGBA")
            paper = Image.new("RGB", im.size, "white")
            paper.paste(im, mask=im.getchannel("A"))
            return paper
    except (OSError, SyntaxError, OverflowError, UnidentifiedImageError, Image.DecompressionBombError) as e:
        raise ValueError("Unreadable or oversized image.") from e


def pack(pixels):
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def unit(row):
    return row / np.maximum(np.linalg.norm(row, axis=-1, keepdims=True), 1e-10)


class Encoder:
    def __init__(self, checkpoint=None):
        self.synthetic = False
        self.model = None
        self.name = "Shape baseline"
        self.version = "shape-v1"
        if checkpoint:
            import torch
            from quillpair.models.siamese import SiameseNetwork

            path = Path(checkpoint)
            data = torch.load(path, map_location="cpu", weights_only=True)
            self.model = SiameseNetwork(data["embedding_dim"])
            self.model.load_state_dict(data["model_state_dict"])
            self.model.eval()
            if data["embedding_dim"] != 128 or data["epoch"] != 7:
                raise ValueError("Expected the V2 epoch 7 checkpoint with 128 global features.")
            self.version = binding(hashlib.sha256(path.read_bytes()).hexdigest())
            self.name = f"V3.4 · 4×8 spatial CNN / epoch {int(data['epoch'])}"

    @classmethod
    def demo(cls):
        """Read fixed synthetic weights without loading a pickle or a private checkpoint."""
        import torch
        from quillpair.models.siamese import SiameseNetwork

        raw = Path(__file__).with_name("synthetic.npz").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != "f6a58c93b49f7dc4e5c6364409827eeac4ebdf278d206fa0ff90c58a63a3921d":
            raise ValueError("Unexpected demo model. Restore synthetic.npz from the release.")
        engine = cls()
        engine.synthetic = True
        engine.name = "Synthetic CNN · demo only"
        engine.version = binding("synthetic-" + digest)
        engine.model = SiameseNetwork(128)
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            state = {key: torch.from_numpy(archive[key]) for key in archive.files}
        engine.model.load_state_dict(state, strict=True)
        engine.model.eval()
        return engine

    def vector(self, pixels):
        if self.model is not None:
            import torch

            x = torch.from_numpy(pixels.astype(np.float32) / 255)[None, None]
            with torch.inference_mode():
                v = embed(self.model.encoder, x)[0].numpy()
        else:
            v = (
                cv2.resize(pixels, (32, 16), interpolation=cv2.INTER_AREA)
                .astype(float)
                .ravel()
            )
        if not np.isfinite(v).all() or np.linalg.norm(v) < 1e-8:
            raise ValueError("No usable embedding. Select a clearer mark.")
        return unit(v).tolist()

    def extract(self, raw):
        return self.scan(raw)[0]

    def scan(self, raw, existing=()):
        gray = np.asarray(read_image(raw).convert("L"))
        if min(gray.shape) < 31 or np.ptp(gray) < 18:
            raise ValueError("Choose a larger crop with visible dark strokes.")
        filtered, decision = adaptive_denoise(gray)
        # Vault records from before adaptive cleanup may use the unfiltered mask.
        if decision == "median3" and existing:
            try:
                old = self.normalize(gray)
            except ValueError:
                pass
            else:
                if hashlib.sha256(old.tobytes()).hexdigest() in existing:
                    filtered, decision = gray, "legacy"
        pixels = self.normalize(filtered)
        return dict(
            preview=pack(255 - pixels),
            vector=self.vector(pixels),
            fingerprint=hashlib.sha256(pixels.tobytes()).hexdigest(),
        ), decision

    @staticmethod
    def normalize(gray):
        binary = threshold_image(gray, method="adaptive")
        coverage = np.mean(binary > 0)
        if coverage < 0.001 or coverage > 0.42:
            raise ValueError("Select one dark signature on light paper.")
        cropped = crop_signature(binary)
        if min(cropped.shape) < 18:
            raise ValueError("Too little ink. Choose a larger sample.")
        return normalize_signature(cropped)


def learn(groups, enabled=True):
    """Train a regularized linear head on manually labelled profile samples only.

    Use leave-one-out top-1 retrieval as an internal gate, never a test metric.
    The dual form limits the matrix size for a small personal collection.
    """
    ready = [g for g in groups if g["kind"] == "person" and len(g["samples"]) >= 3]
    info = dict(active=False, eligible=len(ready), enabled=enabled)
    if sum(min(12, len(g["samples"])) for g in ready) > 360:
        info["limited"] = True
        return info, None
    if not enabled or len(ready) < 2:
        return info, None
    rows, labels = [], []
    for i, g in enumerate(ready):
        for sample in g["samples"][-12:]:
            rows.append(sample["vector"])
            labels.append(i)
    x = np.asarray(rows)
    y = np.eye(len(ready))[labels]
    gram = x @ x.T
    # Ridge regression, LOO prediction via the diagonal of the smoother matrix.
    smooth = np.linalg.solve(gram + 0.1 * np.eye(len(rows)), gram)
    fitted = smooth @ y
    diag = np.diag(smooth)[:, None]
    loo = (fitted - diag * y) / (1 - diag)
    totals = gram @ y
    lengths = (y * totals).sum(0)
    squares = np.broadcast_to(lengths, totals.shape).copy()
    idx = np.arange(len(labels))
    squares[idx, labels] += gram.diagonal() - 2 * totals[idx, labels]
    totals[idx, labels] -= gram.diagonal()
    base = totals / np.sqrt(np.maximum(squares, 1e-20))
    baseline = int(np.sum(base.argmax(1) == labels))
    correct = int(np.sum(loo.argmax(1) == labels))
    info.update(active=correct > baseline, correct=correct, baseline=baseline, n=len(x))
    if not info["active"]:
        return info, None
    weights = np.linalg.solve(gram + 0.1 * np.eye(len(rows)), y)
    return info, (x.T @ weights, [g["id"] for g in ready])


def compare(groups, query, head):
    q = np.asarray(query["vector"])
    rerank = {}
    if head is not None:
        weights, ids = head
        rerank = dict(zip(ids, (q @ weights).tolist()))
    rows = []
    for g in groups:
        refs = np.asarray([s["vector"] for s in g["samples"]])
        scores = refs @ q
        winner = g["samples"][int(scores.argmax())]
        rows.append(
            dict(
                id=g["id"],
                score=float(np.clip(unit(refs.mean(0)) @ q, -1, 1)),
                closest=float(np.clip(scores.max(), -1, 1)),
                preview=winner["preview"],
                learned=rerank.get(g["id"]),
                duplicate=any(
                    s["fingerprint"] == query["fingerprint"] for s in g["samples"]
                ),
            )
        )
    return sorted(rows, key=lambda r: (r["duplicate"], r["score"]), reverse=True)
