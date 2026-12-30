import csv
from pathlib import Path
import matplotlib.pyplot as plt

root = Path.home() / "QuillPairData"

run = "20261230_035558"

history = root / "checkpoints" / run / "history.csv"

output = root / "reports" / run

with history.open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

def values(key):
    return [float(row[key]) for row in rows]

epochs = values("epoch")
train = values("train_loss")
validation = values("val_loss")
positive = values("positive_similarity")
negative = values("negative_similarity")
gap = values("similarity_gap")
lr = values("learning_rate")

best = epochs[validation.index(min(validation))]

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

fig.suptitle(
    "QuillPair | Siamese CNN Training Analysis",
    fontsize=20,
    fontweight="bold"
)

ax = axes[0, 0]

ax.plot(epochs, train, "o-", label="Training", color="#2563EB")
ax.plot(epochs, validation, "o-", label="Validation", color="#DC2626")
ax.axvline(best, linestyle="--", color="green", label="Best epoch")
ax.set_title("Contrastive Loss")
ax.set_ylabel("Loss")
ax.legend()

ax = axes[0, 1]

ax.plot(epochs, positive, "o-", label="Same family", color="#059669")
ax.plot(epochs, negative, "o-", label="Different family", color="#DC2626")
ax.set_title("Validation Similarity")
ax.set_ylabel("Cosine similarity")
ax.legend()

ax = axes[1, 0]

ax.plot(epochs, gap, "o-", color="#7C3AED")
ax.fill_between(epochs, gap, alpha=0.15, color="#7C3AED")
ax.set_title("Embedding Separation")
ax.set_ylabel("Similarity gap")

ax = axes[1, 1]

ax.step(epochs, lr, where="post", color="#D97706", linewidth=2)
ax.set_title("Learning Rate Schedule")
ax.set_ylabel("Learning rate")

for ax in axes.flat:
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.2)
    ax.set_xticks(epochs)

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    output / "training_analysis.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("Training graphs generated successfully.")
