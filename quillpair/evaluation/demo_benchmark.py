"""Reproduce the public synthetic retrieval benchmark. No real examples."""
import json
import cv2
import numpy as np
import torch
from quillpair.studio.engine import Encoder, pack, unit
from quillpair.studio.spatial import embed
from training.demo_weights import images
from quillpair.preprocessing.denoise import adaptive_denoise


def evaluate(vectors):
    # 20 enrolled families, five references and five queries each.
    gallery = unit(vectors[:20,:5].mean(axis=1))
    scores = vectors[:20,5:].reshape(100,-1) @ gallery.T
    truth = np.repeat(np.arange(20),5)
    order = np.argsort(-scores, axis=1, kind="stable")
    return dict(top1=int((order[:,0]==truth).sum()),
                top3=int((order[:,:3]==truth[:,None]).any(axis=1).sum()),
                queries=len(truth))


def open_set(vectors):
    """Five queries each from 20 enrolled and ten never-enrolled families."""
    if vectors.shape[:2] != (30, 10) or not np.isfinite(vectors).all():
        raise ValueError("Expected 30 complete synthetic families.")
    gallery = unit(vectors[:20, :5].mean(axis=1))
    best = (vectors[:, 5:] @ gallery.T).max(axis=-1)
    known, unknown = best[:20].ravel(), best[20:].ravel()
    diff = known[:, None] - unknown[None, :]
    return dict(known=len(known), unknown=len(unknown),
                open_set_auc=float((diff > 0).mean() + .5 * (diff == 0).mean()))


def run():
    torch.set_num_threads(2)
    demo = Encoder.demo()
    baseline = Encoder()
    pixels = []
    rotated = []
    white_edges = []
    for group in images(3402,30,10):
        for i,image in enumerate(group):
            if i < 5:
                white = variant = image
            else:
                # Fixed alternating camera tilt. Expand the canvas to avoid clipping.
                matrix = cv2.getRotationMatrix2D((260,110), 10 if i%2 else -10, 1)
                matrix[:,2] += [20,60]
                variant = cv2.warpAffine(image,matrix,(560,340),borderMode=cv2.BORDER_REPLICATE)
                white = cv2.warpAffine(image,matrix,(560,340),borderValue=int(image.max()))
            white_edges.append(demo.normalize(adaptive_denoise(white)[0]))
            rotated.append(demo.normalize(adaptive_denoise(variant)[0]))
            pixels.append(demo.normalize(adaptive_denoise(image)[0]))
    if len({p.tobytes() for p in pixels}) != len(pixels):
        raise ValueError("Duplicate test masks.")
    return dict(seed=3402, families=20, unknown_families=10, references_per_family=5,
                clean=compare(pixels, demo, baseline),tilt=compare(rotated,demo,baseline),
                tilt_white_border=compare(white_edges,demo,baseline))


def compare(pixels, demo, baseline):
    x = torch.tensor(np.stack(pixels),dtype=torch.float32).unsqueeze(1)/255
    with torch.inference_mode():
        z = torch.cat([embed(demo.model.encoder,batch) for batch in x.split(16)]).numpy()
    np.testing.assert_allclose(z[0],demo.extract(pack(next(images(3402,1,1))[0]))["vector"],atol=1e-5)
    shape = np.array([baseline.vector(p) for p in pixels])
    def report(features):
        groups = features.reshape(30, 10, -1)
        return {**evaluate(groups[:20]), **open_set(groups)}
    return dict(shape=report(shape), cnn=report(z))


if __name__ == "__main__":
    print(json.dumps(run(),indent=2))
