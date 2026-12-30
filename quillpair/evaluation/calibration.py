from pathlib import Path
import numpy as np
import torch

from sklearn.metrics import roc_curve, roc_auc_score

from training.dataset import SignaturePairDataset
from quillpair.models.siamese import SiameseNetwork

ROOT = Path.home() / "QuillPairData"

DATA = ROOT / "synthetic" / "v1"

MODEL = (
    ROOT / "checkpoints" /
    "20261230_035558" / "best_model.pt"
)

checkpoint = torch.load(
    MODEL,
    map_location="cpu",
    weights_only=True
)

model = SiameseNetwork(checkpoint["embedding_dim"])

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


def exhaustive_scores(split):

    dataset = SignaturePairDataset(DATA, split)

    files = sorted(
        (DATA / split).glob("*/*.png")
    )

    embeddings = []

    with torch.no_grad():

        for start in range(0, len(files), 16):

            batch = torch.stack([
                dataset.load_tensor(
                    p.relative_to(DATA).as_posix()
                )
                for p in files[start:start + 16]
            ])

            embeddings.append(model.encoder(batch))

    embeddings = torch.cat(embeddings)

    matrix = (
        embeddings @ embeddings.T
    ).clamp(-1, 1).numpy()

    families = np.array([
        p.parent.name for p in files
    ])

    i, j = np.triu_indices(len(files), k=1)

    labels = (families[i] == families[j]).astype(int)

    return labels, matrix[i, j]


labels, scores = exhaustive_scores("validation")

fpr, tpr, thresholds = roc_curve(
    labels,
    scores,
    drop_intermediate=False
)

print("=" * 65)
print("QUILLPAIR - VALIDATION THRESHOLD ANALYSIS")
print("=" * 65)

print("Pairs:", len(labels))
print("ROC-AUC:", round(roc_auc_score(labels, scores), 6))

print("\nTARGET FAR CALIBRATION")

for target in [0.20, 0.10, 0.05, 0.02, 0.01, 0.005, 0.001]:

    valid = np.where(
        (fpr <= target) & np.isfinite(thresholds)
    )[0]

    if len(valid) == 0:
        print(f"Target FAR {target*100:.2f}%: No finite threshold")
        continue

    idx = valid[np.argmax(tpr[valid])]

    print(
        f"Target FAR: {target*100:6.2f}% | "
        f"Threshold: {thresholds[idx]:.6f} | "
        f"FAR: {fpr[idx]*100:6.2f}% | "
        f"FRR: {(1-tpr[idx])*100:6.2f}%"
    )

print("\nFIXED THRESHOLD EXPERIMENT")

for threshold in [
    0.80, 0.85, 0.89, 0.90,
    0.92, 0.94, 0.95, 0.96,
    0.97, 0.98, 0.99, 0.995
]:

    predictions = scores >= threshold

    far = predictions[labels == 0].mean()
    frr = (~predictions[labels == 1]).mean()

    balanced = 1 - (far + frr) / 2

    print(
        f"Threshold: {threshold:.3f} | "
        f"FAR: {far*100:6.2f}% | "
        f"FRR: {frr*100:6.2f}% | "
        f"Balanced: {balanced*100:6.2f}%"
    )

print("\nCALIBRATION COMPLETE")
