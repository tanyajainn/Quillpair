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


    return known, unknown, correct, margins, unknown_margins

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


print("\nQUILLPAIR V2.4.1 - SPATIAL CALIBRATION")
print("=" * 70)

configurations = {
    "Original": None,
    "2x2 W0.30": (2, 2, 0.30),
    "4x8 W0.30": (4, 8, 0.30),
    "4x8 W0.50": (4, 8, 0.50)
}

all_results = []

for name, config in configurations.items():

    print(f"\nEvaluating {name}")

    if config is None:
        vectors = original

    else:
        h, w, weight = config

        spatial = F.adaptive_avg_pool2d(
            features, (h, w)
        )

        spatial = spatial - spatial.mean(
            dim=(2,3), keepdim=True
        )

        spatial = F.normalize(
            torch.flatten(spatial, 1), dim=1
        )

        vectors = F.normalize(
            torch.cat([
                original, spatial * weight
            ], dim=1),
            dim=1
        )

    known, unknown, correct, km, um = evaluate(
        vectors.numpy()
    )

    for limit in [0.01, 0.02, 0.05, 0.10]:

        best = None

        for margin in np.arange(0, 0.201, 0.0025):

            unknown_candidates = unknown[um >= margin]

            wrong_candidates = known[
                (km >= margin) & (~correct)
            ]

            def candidate_threshold(values, allowed):

                if len(values) <= allowed:
                    return -1.0

                index = len(values) - allowed - 1

                value = np.partition(
                    values, index
                )[index]

                return float(np.nextafter(
                    value, np.float32(np.inf)
                ))

            threshold = max(
                candidate_threshold(
                    unknown_candidates,
                    int(limit * len(unknown))
                ),
                candidate_threshold(
                    wrong_candidates,
                    int(limit * len(known))
                )
            )

            accepted = (
                (known >= threshold) &
                (km >= margin)
            )

            far = np.mean(
                (unknown >= threshold) &
                (um >= margin)
            )

            identification = np.mean(
                accepted & correct
            )

            wrong = np.mean(
                accepted & ~correct
            )

            rejection = np.mean(~accepted)

            if far > limit or wrong > limit:
                continue

            candidate = (
                identification,
                -wrong,
                -far,
                threshold,
                margin,
                rejection
            )

            if best is None or candidate > best:
                best = candidate

        if best is not None:

            identification, nw, nf, threshold, margin, rejection = best

            all_results.append([
                name, limit, threshold, margin,
                identification, -nw, -nf, rejection
            ])

print("\n" + "=" * 85)
print("FINAL CALIBRATED COMPARISON")
print("=" * 85)

for limit in [0.01, 0.02, 0.05, 0.10]:

    print(f"\nRISK LIMIT: {limit:.0%}")

    print(
        f"{'Model':<15}"
        f"{'Threshold':>11}"
        f"{'Margin':>10}"
        f"{'Correct':>11}"
        f"{'Wrong':>10}"
        f"{'Unknown':>10}"
        f"{'Rejected':>11}"
    )

    rows = sorted(
        [r for r in all_results if r[1] == limit],
        key=lambda r: r[4],
        reverse=True
    )

    for r in rows:

        print(
            f"{r[0]:<15}"
            f"{r[2]:>11.6f}"
            f"{r[3]:>10.4f}"
            f"{r[4]:>11.2%}"
            f"{r[5]:>10.2%}"
            f"{r[6]:>10.2%}"
            f"{r[7]:>11.2%}"
        )

report = base / "v2_4" / "reports"
report.mkdir(parents=True, exist_ok=True)

with (report / "calibration.csv").open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "model", "risk_limit", "threshold",
        "margin", "correct_id", "wrong_id",
        "unknown_accepted", "rejected"
    ])

    writer.writerows(all_results)

print("\nReport:", report / "calibration.csv")
print("CALIBRATION COMPLETE")
