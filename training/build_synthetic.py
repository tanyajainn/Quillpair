"""QuillPair synthetic smoke dataset. Run python -B -m training.build_synthetic.

Families of curves stand in for writers solely to exercise the pipeline.
label=1 means same generated family. No real signatures or skilled forgeries.
"""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from quillpair.preprocessing.pipeline import preprocess_signature

SPLITS = {"train": 80, "validation": 10, "test": 10}
SAMPLES = 8


def template(rng):
    # Each family has fixed loops, joins, ascenders and descenders.
    count = int(rng.integers(5, 11))
    strokes = []
    for i in range(count):
        height = rng.uniform(25, 75)
        end = rng.uniform(-12, 43)
        loop = rng.uniform(-0.3, 0.55)
        strokes.extend([(i, 0), (i + .6, -height), (i + .6 + loop, end)])
    pts = np.array(strokes, dtype=float)
    pts[:, 0] *= 390 / count
    return pts


def render(base, rng):
    # Smooth nearby control points with a cubic spline.
    pts = base + rng.normal(0, 2.2, base.shape)
    pts[:, 0] -= pts[:, 1] * rng.uniform(-.1, .35)
    pts[:, 1] += pts[:, 0] * rng.uniform(-.045, .045)
    p = np.vstack([pts[0], pts, pts[-1]])
    a, b, c, d = (p[j:j+len(pts)-1, None] for j in range(4))
    t = np.linspace(0, 1, 18)[None, :, None]
    curve = .5 * (2*b + (c-a)*t + (2*a-5*b+4*c-d)*t*t + (3*b-a-3*c+d)*t**3)
    xy = curve.reshape(-1, 2)
    xy += [260, 110] - (xy.min(0) + xy.max(0))/2
    image = np.full((220, 520), 255, dtype=np.uint8)
    cv2.polylines(image, [np.rint(xy).astype(np.int32)], False,
                  int(rng.integers(10, 121)), int(rng.integers(1, 5)), cv2.LINE_AA)
    shade = np.linspace(rng.uniform(.6, 1), 1, image.shape[1])
    return np.uint8(image * shade)


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def build(target):
    if target.exists():
        raise FileExistsError(f"Existing dataset left untouched: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    first = 0
    with TemporaryDirectory(dir=target.parent) as temp:
        root = Path(temp) / "dataset"
        root.mkdir()
        for split, size in SPLITS.items():
            families = list(range(first, first+size))
            first += size
            rows, pairs = [], []
            for fid in families:
                rng = np.random.default_rng([2027, fid])
                base = template(rng)
                folder = root / split / f"S{fid:03}"
                folder.mkdir(parents=True)
                for j in range(SAMPLES):
                    raw = Path(temp) / "input.png"
                    Image.fromarray(render(base, rng)).save(raw)
                    result = preprocess_signature(raw)
                    if result.shape != (128, 256) or result.dtype != np.uint8 or not result.any():
                        raise ValueError("Invalid preprocessing output")
                    if result.tobytes() in seen:
                        raise ValueError("Duplicate normalized pixels")
                    seen.add(result.tobytes())
                    out = folder / f"{j}.png"
                    Image.fromarray(result).save(out)
                    rows.append((out.relative_to(root).as_posix(), folder.name))
            # Cyclic pairing gives each anchor one positive and one negative.
            for i, (anchor, family) in enumerate(rows):
                j = i % SAMPLES
                positive = rows[i-j+(j+1)%SAMPLES]
                negative = rows[(i+SAMPLES)%len(rows)]
                for (other, other_family), label in [(positive, 1), (negative, 0)]:
                    if anchor == other or (family == other_family) != bool(label):
                        raise ValueError("Pair label mismatch")
                    pairs.append((anchor, other, label))
            if len(set(pairs)) != 2*len(rows):
                raise ValueError("Duplicate pairs")
            write_csv(root / split / "images.csv", ["path","family"], rows)
            write_csv(root / split / "pairs.csv", ["left","right","label"], pairs)
            print(f"{split}: {size} families, {len(rows)} images, {len(pairs)} pairs")
        root.rename(target)
    print(f"Saved {len(seen)} unique normalized images in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path.home()/"QuillPairData"/"synthetic"/"v1")
    build(parser.parse_args().output)
