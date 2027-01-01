"""Offline claimed-writer benchmark on a separately supplied CEDAR collection."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from quillpair.studio.engine import Encoder, unit
from quillpair.studio.upgrade import CHECKPOINT, HOME
from quillpair.preprocessing.denoise import adaptive_denoise


def score(genuine, forged):
    # No query is used to build the reference centroid.
    center = unit(genuine[:5].mean(axis=0))
    return genuine[5:] @ center, forged @ center


def assess(positives, negatives, threshold):
    diff = positives[:,None] - negatives[None,:]
    return dict(genuine=len(positives),skilled=len(negatives),
                genuine_rejected=float((positives < threshold).mean()),
                skilled_accepted=float((negatives >= threshold).mean()),
                auc=float((diff>0).mean()+.5*(diff==0).mean()))


def load(folder, encoder):
    seen = set()
    for writer in range(1,56):
        batches = []
        for sub, prefix in [("full_org","original"),("full_forg","forgeries")]:
            vectors = []
            for n in range(1,25):
                path = folder/sub/f"{prefix}_{writer}_{n}.png"
                if not path.resolve().is_relative_to(folder):
                    raise ValueError("Unexpected CEDAR path.")
                with Image.open(path,formats=["PNG"]) as im:
                    if im.width*im.height>8000000 or im.is_animated or min(im.size)<31:
                        raise ValueError("Unexpected CEDAR scan.")
                    gray = np.asarray(im.convert("L"))
                pixels = encoder.normalize(adaptive_denoise(gray)[0])
                digest = hashlib.sha256(pixels.tobytes()).digest()
                if digest in seen:
                    raise ValueError("Duplicate mask in external benchmark. Review data before scoring.")
                seen.add(digest)
                vectors.append(encoder.vector(pixels))
            batches.append(np.asarray(vectors))
        yield score(*batches)
        if writer%5==0:
            print("Processed",writer,"of 55",flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("signatures",type=Path)
    folder = parser.parse_args().signatures.resolve()
    if not (folder/"full_forg"/"forgeries_55_24.png").is_file():
        raise SystemExit("Supply the CEDAR signatures folder containing full_org and full_forg.")
    import torch
    torch.set_num_threads(2)
    encoder = Encoder(CHECKPOINT)
    dest = HOME/"reports"/("cedar-"+encoder.version[:16]+".json")
    if dest.exists():
        raise SystemExit("Keep the original CEDAR report.")
    scores = list(load(folder,encoder))
    calibration = np.concatenate([f for _,f in scores[:20]])
    cap = int(len(calibration)*.01)
    threshold = float(np.nextafter(np.sort(calibration)[-cap-1],np.inf))
    pos,neg = (np.concatenate(arrays) for arrays in zip(*scores[20:]))
    report = dict(model=encoder.version,threshold=threshold,calibration_writers=20,
                  test_writers=35,**assess(pos,neg,threshold))
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open("x") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
