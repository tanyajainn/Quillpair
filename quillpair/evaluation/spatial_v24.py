import csv
import torch
import numpy as np

from pathlib import Path
from sklearn.metrics import roc_auc_score
from training.dataset import SignaturePairDataset
from quillpair.models.siamese import SiameseNetwork

base = Path.home() / "QuillPairData"
root = base / "real" / "mendeley-v1"

v23 = (
    base / "v2_3" / "checkpoints" /
    "20261231_005249"
)

checkpoints = {
    "Original V2": (
        base / "v2" / "checkpoints" /
        "20261230_232937" / "best_model.pt"
    ),
    "V2.3 Epoch 1": v23 / "epoch_1.pt",
    "V2.3 Epoch 2": v23 / "epoch_2.pt",
    "V2.3 Epoch 3": v23 / "epoch_3.pt"
}

dataset = SignaturePairDataset(root, "validation")

with (root / "validation" / "images.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    rows = list(csv.DictReader(f))

families = np.array([r["family"] for r in rows])

print("Caching validation images in RAM...")

images = torch.stack([
    dataset.load_tensor(r["path"]) for r in rows
])

writers = np.array([
    w for w in np.unique(families)
    if np.sum(families == w) >= 6
])

assert len(writers) == 40

def evaluate(vectors):

    known = []
    unknown = []
    correct = []
    margins = []
    unknown_margins = []

    for seed in range(5):

        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(writers)

        for fold in range(4):

            unseen = shuffled[fold*10:(fold+1)*10]
            enrolled = np.setdiff1d(writers, unseen)

            gallery = []
            queries = []
            truth = []

            for writer in enrolled:

                idx = rng.permutation(
                    np.where(families == writer)[0]
                )

                centroid = vectors[idx[:5]].mean(axis=0)
                centroid /= max(np.linalg.norm(centroid), 1e-12)

                gallery.append(centroid)
                queries.extend(vectors[idx[5:]])
                truth.extend([writer] * len(idx[5:]))

            gallery = np.stack(gallery)

            scores = np.stack(queries) @ gallery.T
            ordered = np.sort(scores, axis=1)

            known.extend(ordered[:, -1])
            margins.extend(ordered[:, -1] - ordered[:, -2])

            predicted = enrolled[scores.argmax(axis=1)]

            correct.extend(predicted == np.array(truth))

            scores = (
                vectors[np.isin(families, unseen)]
                @ gallery.T
            )

            ordered = np.sort(scores, axis=1)

            unknown.extend(ordered[:, -1])
            unknown_margins.extend(
                ordered[:, -1] - ordered[:, -2]
            )

    known = np.array(known)
    unknown = np.array(unknown)
    correct = np.array(correct)
    margins = np.array(margins)
    unknown_margins = np.array(unknown_margins)

    auc = roc_auc_score(
        np.r_[np.ones(len(known)), np.zeros(len(unknown))],
        np.r_[known, unknown]
    )

    accepted = (known >= 0.985) & (margins >= 0.05)

    far = np.mean(
        (unknown >= 0.985) & (unknown_margins >= 0.05)
    )

    return [
        correct.mean(),
        auc,
        np.mean(accepted & correct),
        np.mean(accepted & ~correct),
        far
    ]


import torch.nn.functional as F
import time

print("\n" + "=" * 65)
print("QUILLPAIR V2.4 - SPATIAL FEATURE EXPERIMENT")
print("=" * 65)

checkpoint = checkpoints["Original V2"]

data = torch.load(
    checkpoint,
    map_location="cpu",
    weights_only=True
)

model = SiameseNetwork()
model.load_state_dict(data["model_state_dict"])
model.eval()

start = time.perf_counter()

features = []
original = []

print("Extracting spatial feature maps...")

with torch.inference_mode():

    for i in range(0, len(images), 32):

        batch = images[i:i+32]

        maps = model.encoder.features(batch)

        pooled = model.encoder.pool(maps)

        embedding = model.encoder.embedding(
            torch.flatten(pooled, 1)
        )

        embedding = F.normalize(embedding, dim=1)

        features.append(maps)
        original.append(embedding)

        if i % 256 == 0:
            print("Processed:", min(i+32, len(images)))

features = torch.cat(features)
original = torch.cat(original)

print("Feature maps:", features.shape)
print("Original embeddings:", original.shape)

results = {}

print("\nEvaluating original model...")

results["Original"] = evaluate(original.numpy())

for height, width in [(2,2), (2,4), (4,8)]:

    print(f"\nTesting spatial grid {height}x{width}")

    spatial = F.adaptive_avg_pool2d(
        features, (height, width)
    )

    spatial = spatial - spatial.mean(
        dim=(2,3), keepdim=True
    )

    spatial = torch.flatten(spatial, 1)
    spatial = F.normalize(spatial, dim=1)

    for weight in [0.15, 0.30, 0.50, 0.75]:

        combined = torch.cat([
            original,
            spatial * weight
        ], dim=1)

        combined = F.normalize(combined, dim=1)

        assert torch.isfinite(combined).all()

        name = f"{height}x{width} W={weight}"

        results[name] = evaluate(combined.numpy())

        print(
            f"{name} | "
            f"Top1: {results[name][0]:.2%} | "
            f"AUC: {results[name][1]:.5f}"
        )

print("\n" + "=" * 75)
print("SPATIAL FEATURE RESULTS")
print("=" * 75)

print(
    f"{'Configuration':<18}"
    f"{'Top1':>10}"
    f"{'AUC':>10}"
    f"{'Correct':>10}"
    f"{'Wrong':>10}"
    f"{'Unknown':>10}"
)

for name, r in sorted(
    results.items(),
    key=lambda item: item[1][1],
    reverse=True
):

    print(
        f"{name:<18}"
        f"{r[0]:>10.2%}"
        f"{r[1]:>10.5f}"
        f"{r[2]:>10.2%}"
        f"{r[3]:>10.2%}"
        f"{r[4]:>10.2%}"
    )

best_auc = max(results, key=lambda k: results[k][1])
best_top1 = max(results, key=lambda k: results[k][0])

print("\nBest AUC:", best_auc)
print("Best Top-1:", best_top1)

print(
    "Elapsed seconds:",
    round(time.perf_counter()-start, 2)
)

print("\nSPATIAL EXPERIMENT COMPLETE")
