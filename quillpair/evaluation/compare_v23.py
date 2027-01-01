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

results = {}

for name, path in checkpoints.items():

    print("\nEvaluating:", name, flush=True)

    data = torch.load(
        path, map_location="cpu", weights_only=True
    )

    model = SiameseNetwork()
    model.load_state_dict(data["model_state_dict"])
    model.eval()

    with torch.inference_mode():

        vectors = torch.cat([
            model.encoder(images[i:i+32])
            for i in range(0, len(images), 32)
        ]).numpy()

    assert np.isfinite(vectors).all()

    results[name] = evaluate(vectors)

print("\n" + "=" * 72)
print("QUILLPAIR - CHECKPOINT COMPARISON")
print("=" * 72)

for name, result in results.items():

    print(f"\n{name}")
    print(f"Top-1 accuracy:         {result[0]:.2%}")
    print(f"Open-set ROC-AUC:       {result[1]:.6f}")
    print(f"Correct identification: {result[2]:.2%}")
    print(f"Wrong identification:   {result[3]:.2%}")
    print(f"Unknown accepted:       {result[4]:.2%}")

print("\nCOMPARISON COMPLETE")
