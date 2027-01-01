"""Tune on validation only. Compare frozen policies on test only by explicit request."""
import argparse
import csv
import hashlib
import json
from collections import Counter
import numpy as np
from PIL import Image
from quillpair.studio.engine import Encoder, unit
from quillpair.studio.spatial import SCORE, GAP
from quillpair.studio.upgrade import CHECKPOINT, HOME


def trials(x, ids):
    writers = np.unique(ids)
    outcomes = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        for held in np.array_split(rng.permutation(writers), 4):
            enrolled = np.setdiff1d(writers, held)
            refs, probes = [], []
            for writer in enrolled:
                idx = rng.permutation(np.flatnonzero(ids == writer))
                refs.append(unit(x[idx[:5]].mean(axis=0)))
                probes.extend(idx[5:])
            ix = np.r_[probes,np.flatnonzero(np.isin(ids,held))]
            scores = x[ix] @ np.array(refs).T
            ordered = np.sort(scores,axis=1)
            best = ordered[:,-1]
            hit = ids[ix] == enrolled[scores.argmax(axis=1)]
            outcomes.append(np.column_stack([best, best-ordered[:,-2],
                best-ordered[:,-5], hit, np.arange(len(ix)) < len(probes)]))
    return np.vstack(outcomes).T


def metrics(data, policy):
    best,gap,lead,hit,known = data
    k = known.astype(bool)
    hit = hit.astype(bool)
    accept = (best + policy["weight"]*lead >= policy["threshold"]) & (gap >= policy["gap"])
    return dict(top1=float(hit[k].mean()),correct=float((hit & accept)[k].mean()),
                wrong=float((~hit & accept)[k].mean()),rejected=float((~accept)[k].mean()),
                unknown_accepted=float(accept[~k].mean()))


BASE = dict(threshold=SCORE,gap=GAP,weight=0.0)


def choose(data):
    best,gap,lead,hit,known = data
    baseline = metrics(data,BASE)
    chosen, result = BASE, baseline
    unknown = known == 0
    wrong = (known == 1) & (hit == 0)
    old = (best >= SCORE) & (gap >= GAP)
    # Bound counts directly, including ties. Never trade more mistakes for coverage.
    limits = [(unknown,min(int(unknown.sum()*.01),int(old[unknown].sum()))),
              (wrong,int(old[wrong].sum()))]
    for w in (0.,.05,.1,.2,.4,.8):
        score = best + w*lead
        for g in np.arange(0, .061, .0025):
            floor = .90
            for subset, cap in limits:
                values = score[subset & (gap >= g)]
                if len(values) > cap:
                    floor = max(floor, float(np.nextafter(np.partition(values,-cap-1)[-cap-1],np.inf)))
            policy = dict(weight=w,threshold=floor,gap=float(g))
            new = metrics(data,policy)
            if new["correct"] > result["correct"] and new["rejected"] < result["rejected"]:
                chosen,result = policy,new
    return chosen


def load(engine, final):
    root = (HOME/"real/mendeley-v1").resolve()
    target = "test" if final else "validation"
    seen, writers = set(), set()
    ids, masks = [], []
    for split in (["train","validation","test"] if final else ["train","validation"]):
        with (root/split/"images.csv").open(encoding="utf-8-sig",newline="") as f:
            rows = list(csv.DictReader(f))
        counts = Counter(row["family"] for row in rows)
        expected = {"train":(325,8843),"validation":(41,1093),"test":(40,1112)}
        if (len(counts),len(rows)) != expected[split] or writers.intersection(counts):
            raise ValueError("Writer overlap or unexpected split size.")
        writers.update(counts)
        for row in rows:
            path = (root/row["path"]).resolve()
            if path.parent.parent != root/split or path.parent.name != row["family"]:
                raise ValueError("Unexpected mask location.")
            with Image.open(path,formats=["PNG"]) as im:
                if im.size != (256,128):
                    raise ValueError("Unexpected mask dimensions.")
                pixels = np.asarray(im.convert("L"))
            digest = hashlib.sha256(pixels.tobytes()).digest()
            if digest in seen:
                raise ValueError("Repeated normalized mask. Audit the splits.")
            seen.add(digest)
            if split == target and counts[row["family"]] >= 6:
                ids.append(row["family"])
                masks.append(pixels)
    if len(set(ids)) != 40:
        raise ValueError("Expected 40 eligible writers. Keep the final protocol fixed.")
    import torch
    from quillpair.studio.spatial import embed
    with torch.inference_mode():
        pixels = torch.tensor(np.stack(masks),dtype=torch.float32).unsqueeze(1)/255
        vectors = torch.cat([embed(engine.model.encoder,b) for b in pixels.split(16)]).numpy()
    if not np.isfinite(vectors).all():
        raise ValueError("Invalid vectors.")
    return trials(vectors.astype(float),np.asarray(ids))


def main():
    import torch
    torch.set_num_threads(2)
    args = argparse.ArgumentParser()
    args.add_argument("--final", action="store_true")
    final = args.parse_args().final
    engine = Encoder(CHECKPOINT)
    reports = HOME/"reports"
    reports.mkdir(exist_ok=True,parents=True)
    lock = reports/("coverage-validation-"+engine.version[:16]+".json")
    out = HOME/"studio-v25"/("heldout-"+engine.version[:16]+".json")
    if out.exists():
        raise SystemExit("Final result exists. Keep it and do not retune.")
    if final:
        frozen = json.loads(lock.read_text(encoding="utf8"))
        if frozen["model"] != engine.version or frozen["base_policy"] != BASE:
            raise ValueError("Model or baseline mismatch.")
        policy = frozen["candidate_policy"]
    elif lock.exists():
        print(lock.read_text(encoding="utf8"))
        return
    print("Checking split integrity and encoding", "test" if final else "validation",flush=True)
    data = load(engine,final)
    if not final:
        policy = choose(data)
    report = dict(split="test" if final else "validation",model=engine.version,
                  base_policy=BASE,candidate_policy=policy,changed=policy!=BASE,
                  known=int(data[4].sum()),unknown=int((data[4]==0).sum()),
                  baseline=metrics(data,BASE),candidate=metrics(data,policy))
    dest = out if final else lock
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2),dest)


if __name__ == "__main__":
    main()
