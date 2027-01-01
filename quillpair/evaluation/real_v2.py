import csv
import torch
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve
from training.dataset import SignaturePairDataset
from quillpair.models.siamese import SiameseNetwork

base = Path.home() / "QuillPairData"
root = base / "real" / "mendeley-v1"
checkpoint = base / "v2" / "checkpoints" / "20261230_232937" / "best_model.pt"

print("=" * 60)
print("QUILLPAIR V2 - V2 REAL SIGNATURE EVALUATION")
print("=" * 60)

data = torch.load(checkpoint, map_location="cpu", weights_only=True)

model = SiameseNetwork()
model.load_state_dict(data["model_state_dict"])
model.eval()

print("Loaded epoch:", data["epoch"])

dataset = SignaturePairDataset(root, "validation")

with open(root / "validation" / "images.csv",
          encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

families = np.array([r["family"] for r in rows])
embeddings = []

print("Images:", len(rows))
print("Signers:", len(set(families)))

with torch.inference_mode():
    for i in range(0, len(rows), 16):
        batch = torch.stack([
            dataset.load_tensor(r["path"])
            for r in rows[i:i+16]
        ])

        embeddings.append(model.encoder(batch))

        if i % 160 == 0:
            print("Encoded:", min(i+16, len(rows)))

embeddings = torch.cat(embeddings)

assert torch.isfinite(embeddings).all()

matrix = (embeddings @ embeddings.T).numpy()

i, j = np.triu_indices(len(rows), k=1)

scores = matrix[i, j]
labels = (families[i] == families[j]).astype(int)

positive = scores[labels == 1]
negative = scores[labels == 0]

auc = roc_auc_score(labels, scores)
fpr, tpr, thresholds = roc_curve(labels, scores)
fnr = 1 - tpr

idx = np.argmin(np.abs(fpr - fnr))
eer = (fpr[idx] + fnr[idx]) / 2

print("\nREAL DATA PERFORMANCE")
print("-" * 45)
print("Total comparisons:", len(scores))
print("Positive pairs:", len(positive))
print("Negative pairs:", len(negative))
print(f"Positive mean: {positive.mean():.6f}")
print(f"Negative mean: {negative.mean():.6f}")
print(f"Similarity gap: {positive.mean()-negative.mean():.6f}")
print(f"ROC-AUC: {auc:.6f}")
print(f"Approximate EER: {eer:.2%}")

for threshold in [0.897255, 0.95, 0.97, 0.99, 0.995]:
    far = np.mean(negative >= threshold)
    frr = np.mean(positive < threshold)

    print(f"\nThreshold: {threshold:.6f}")
    print(f"False acceptance: {far:.2%}")
    print(f"False rejection: {frr:.2%}")

print("\nBASELINE COMPLETE")

