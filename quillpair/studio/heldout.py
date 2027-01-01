"""Optional, fixed-policy evaluation on normalized test masks. No fitting."""
import csv
import json
import sys
import numpy as np
from PIL import Image
from .engine import Encoder, unit
from .upgrade import CHECKPOINT, HOME
from .spatial import SCORE, GAP


def evaluate(vectors, ids):
    writers = np.unique(ids)
    if len(writers) != 40 or any(np.sum(ids == w) < 6 for w in writers):
        raise ValueError("Expected 40 test writers with at least six distinct samples each.")
    return rotations(vectors, ids)


def rotations(vectors, ids):
    writers = np.unique(ids)
    known = wrong = correct = unseen = false = top = 0
    for seed in range(5):
        rng = np.random.default_rng(seed)
        for held in np.array_split(rng.permutation(writers), 4):
            enrolled = np.setdiff1d(writers, held)
            queries, gallery = [], []
            for w in enrolled:
                idx = rng.permutation(np.flatnonzero(ids == w))
                gallery.append(unit(vectors[idx[:5]].mean(0)))
                queries.extend(idx[5:])
            ix = np.r_[queries, np.flatnonzero(np.isin(ids, held))]
            scores = vectors[ix] @ np.stack(gallery).T
            ordered = np.sort(scores, axis=1)
            accept = (ordered[:,-1] >= SCORE) & (ordered[:,-1]-ordered[:,-2] >= GAP)
            n = len(queries)
            hit = enrolled[scores[:n].argmax(1)] == ids[ix[:n]]
            top += int(hit.sum())
            known += n
            unseen += len(ix)-n
            false += int(accept[n:].sum())
            correct += int((hit & accept[:n]).sum())
            wrong += int((~hit & accept[:n]).sum())
    return dict(known_queries=known, unknown_queries=unseen, top1=top/known,
                correct=correct/known, wrong=wrong/known, rejected=(known-correct-wrong)/known,
                unknown_accepted=false/unseen)


def main():
    if sys.argv[1:] != ["--final"]:
        raise SystemExit("Read README.md before explicitly choosing --final.")
    root = (HOME/"real/mendeley-v1/test").resolve()
    engine = Encoder(CHECKPOINT)
    out = HOME/"studio-v25"/("heldout-"+engine.version[:16]+".json")
    if out.exists():
        raise SystemExit("Report already exists. Retain the original result.")
    vectors, ids = [], []
    with (root/"images.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            path = (root.parent/row["path"]).resolve()
            if path.parent.parent != root or path.parent.name != row["family"]:
                raise ValueError("Unexpected test location.")
            with Image.open(path,formats=["PNG"]) as im:
                if im.size != (256,128):
                    raise ValueError("Unexpected normalized image dimensions.")
                vectors.append(engine.vector(np.asarray(im.convert("L"))))
            ids.append(row["family"])
    result = evaluate(np.asarray(vectors),np.asarray(ids))
    result.update(engine=engine.version,score=SCORE,gap=GAP,images=len(ids))
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open("x") as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
    print(out)


if __name__ == "__main__":
    main()
