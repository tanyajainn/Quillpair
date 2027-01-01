import csv
import time
import torch
import numpy as np

from pathlib import Path
from training.dataset import SignaturePairDataset
from quillpair.models.siamese import SiameseNetwork

print("=" * 65)
print("QUILLPAIR V2.3 - HARD NEGATIVE MINING")
print("=" * 65)

base = Path.home() / "QuillPairData"
root = base / "real" / "mendeley-v1"

checkpoint = (
    base / "v2" / "checkpoints" /
    "20261230_232937" / "best_model.pt"
)

output = base / "v2" / "mining"
output.mkdir(parents=True, exist_ok=True)

data = torch.load(
    checkpoint,
    map_location="cpu",
    weights_only=True
)

model = SiameseNetwork()
model.load_state_dict(data["model_state_dict"])
model.eval()

dataset = SignaturePairDataset(root, "train")

with (root / "train" / "images.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    rows = list(csv.DictReader(f))

families = np.array([r["family"] for r in rows])
paths = [r["path"] for r in rows]

print("Training images:", len(rows))
print("Training signers:", len(set(families)))
print("Checkpoint epoch:", data["epoch"])

start = time.perf_counter()
embeddings = []

with torch.inference_mode():

    for i in range(0, len(rows), 32):

        batch = torch.stack([
            dataset.load_tensor(r["path"])
            for r in rows[i:i+32]
        ])

        embeddings.append(model.encoder(batch))

        if i % 512 == 0:
            print(
                "Encoded:",
                min(i+32, len(rows)),
                "/",
                len(rows),
                flush=True
            )

vectors = torch.cat(embeddings).numpy()

assert np.isfinite(vectors).all()

print("\nEmbedding shape:", vectors.shape)
print("Mining difficult pairs...")

hard = []
best_scores = []
random_scores = []

rng = np.random.default_rng(42)

for start_idx in range(0, len(rows), 256):

    end_idx = min(start_idx + 256, len(rows))

    similarity = (
        vectors[start_idx:end_idx] @ vectors.T
    )

    for local, scores in enumerate(similarity):

        idx = start_idx + local

        different = families != families[idx]
        scores[~different] = -np.inf

        candidates = np.argpartition(
            scores, -5
        )[-5:]

        candidates = candidates[
            np.argsort(scores[candidates])[::-1]
        ]

        best_scores.append(scores[candidates[0]])

        random_idx = rng.choice(
            np.flatnonzero(different)
        )

        random_scores.append(scores[random_idx])

        for rank, j in enumerate(candidates, 1):

            hard.append((
                paths[idx],
                paths[j],
                0,
                float(scores[j]),
                rank
            ))

    if start_idx % 1024 == 0:
        print("Mined:", end_idx, "/", len(rows))

best_scores = np.array(best_scores)
random_scores = np.array(random_scores)

with (output / "hard_negatives.csv").open(
    "w", encoding="utf-8", newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "left", "right", "label",
        "similarity", "rank"
    ])

    writer.writerows(hard)

print("\n" + "=" * 65)
print("HARD NEGATIVE ANALYSIS")
print("=" * 65)

print("Candidate pairs:", len(hard))
print(f"Random negative mean: {random_scores.mean():.6f}")
print(f"Hard negative mean: {best_scores.mean():.6f}")
print(f"Maximum similarity: {best_scores.max():.6f}")
print(f"Minimum similarity: {best_scores.min():.6f}")

for threshold in [0.90, 0.95, 0.97, 0.99, 0.995, 0.999]:

    count = np.sum(best_scores >= threshold)

    print(
        f"Above {threshold:.3f}: "
        f"{count} ({count/len(rows):.2%})"
    )

elapsed = time.perf_counter() - start

print(f"\nElapsed: {elapsed:.2f} seconds")
print("Saved:", output / "hard_negatives.csv")
print("\nMINING COMPLETE")
