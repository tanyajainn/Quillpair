"""Paired validation only. The original ZIP, frozen masks and checkpoint stay local."""
import csv
import json
from collections import Counter
from pathlib import PureWindowsPath
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from quillpair.preprocessing.denoise import adaptive_denoise
from quillpair.studio.engine import Encoder
from quillpair.studio.heldout import rotations
from quillpair.studio.upgrade import CHECKPOINT, HOME


def raw_samples(source, wanted, root):
    from training.import_mendeley_v2 import RANGES, MIB, inventory, unpack, read_gray
    with ZipFile(source) as z:
        items = [item for item in z.infolist() if not item.is_dir()]
        parts = {PureWindowsPath(item.filename).name.lower(): item for item in items}
        if len(items) != len(RANGES) or set(parts) != {f"{a}-{b}.rar" for a,b in RANGES}:
            raise ValueError("Unexpected dataset archive layout.")
        for a,b in RANGES:
            item = parts[f"{a}-{b}.rar"]
            if not 0 < item.file_size <= 2048*MIB:
                raise ValueError("Invalid archive size.")
            print("Reading validation scans", a, b, flush=True)
            with TemporaryDirectory(dir=root) as tmp:
                archive = Path(tmp)/"scans.rar"
                with z.open(item) as src, archive.open("xb") as dst:
                    shutil.copyfileobj(src, dst, MIB)
                files, groups, size = inventory(archive,a,b)
                if shutil.disk_usage(root).free < size + 1024*MIB:
                    raise ValueError("Insufficient temporary storage.")
                folder = Path(tmp)/"raw"
                unpack(archive, folder, files)
                for fid, paths in sorted(groups.items()):
                    for i, path in enumerate(paths):
                        key = f"validation/M{fid:04d}/{i:02d}.png"
                        if key in wanted:
                            yield key, read_gray(folder/path)


def paired(engine, gray, expected):
    if np.ptp(gray) < 18:
        return None, None, "contrast"
    filtered, decision = adaptive_denoise(gray)
    def mask(x):
        try:
            return engine.normalize(x)
        except ValueError:
            return None
    before = mask(gray)
    if before is not None and not np.array_equal(before, expected):
        raise ValueError("Raw scan does not reproduce its frozen mask. Check archive and version.")
    after = mask(filtered) if decision == "median3" else before
    return before, after, decision


def measure(engine, root, wanted, samples):
    decisions = Counter()
    rejected = [0, 0]
    seen = set()
    labels, original, cleaned = [], [], []
    changed = 0
    for key, gray in samples:
        if key in seen or key not in wanted or key.split('/')[1] != wanted[key]:
            raise ValueError("Invalid validation mapping.")
        seen.add(key)
        with Image.open(root/key, formats=["PNG"]) as im:
            old, new, decision = paired(engine, gray, np.asarray(im.convert("L")))
        decisions[decision] += 1
        rejected[0] += old is None
        rejected[1] += new is None
        if old is None or new is None:
            continue
        same = np.array_equal(old,new)
        changed += int(not same)
        labels.append(wanted[key])
        original.append(engine.vector(old))
        cleaned.append(original[-1] if same else engine.vector(new))
    if seen != set(wanted) or set(labels) != set(wanted.values()) or min(Counter(labels).values()) < 6:
        raise ValueError("Incomplete validation set or too few paired samples.")
    ids = np.asarray(labels)
    before = rotations(np.asarray(original), ids)
    after = rotations(np.asarray(cleaned), ids)
    return dict(split="validation", model=engine.version, scans=len(seen), paired=len(labels),
                rejected_before=rejected[0], rejected_after=rejected[1],
                cleanup=dict(decisions), changed_masks=changed, before=before, after=after,
                delta_percentage_points={k:round(100*(after[k]-before[k]),4)
                    for k in ("top1","correct","wrong","rejected","unknown_accepted")})


def main():
    import torch
    from training.import_mendeley_v2 import ZIP, BASE
    torch.set_num_threads(2)
    root = BASE/"mendeley-v1"
    with (root/"validation/images.csv").open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    wanted = {r["path"]:r["family"] for r in rows}
    if len(rows) != len(wanted) or len(wanted) != 1093 or len(set(wanted.values())) != 41:
        raise ValueError("Expected the original 1,093 validation images from 41 writers.")
    report = measure(Encoder(CHECKPOINT), root, wanted, raw_samples(ZIP, wanted, BASE))
    out = HOME/"reports"/"cleanup-validation.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    text = json.dumps(report,indent=2)
    print(text)
    out.write_text(text, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
