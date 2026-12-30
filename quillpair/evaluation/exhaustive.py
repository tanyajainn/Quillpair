from pathlib import Path
from itertools import combinations
from collections import Counter
import csv

import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score,
    roc_curve
)

from training.dataset import SignaturePairDataset
from quillpair.models.siamese import SiameseNetwork
from quillpair.evaluation.evaluate import collect_scores


ROOT = Path.home() / "QuillPairData"
DATA = ROOT / "synthetic" / "v1"
RUN_ID = "20261230_035558"

MODEL = ROOT / "checkpoints" / RUN_ID / "best_model.pt"
OUTPUT = ROOT / "reports" / RUN_ID

OUTPUT.mkdir(parents=True, exist_ok=True)


def main():

    checkpoint = torch.load(
        MODEL,
        map_location="cpu",
        weights_only=True
    )

    model = SiameseNetwork(
        embedding_dim=checkpoint["embedding_dim"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    val_labels, val_scores = collect_scores(
        model, "validation"
    )

    fpr, tpr, thresholds = roc_curve(
        val_labels,
        val_scores,
        drop_intermediate=False
    )

    finite = np.isfinite(thresholds)

    threshold = thresholds[finite][
        np.argmax((tpr - fpr)[finite])
    ]

    dataset = SignaturePairDataset(DATA, "test")

    files = sorted((DATA / "test").glob("*/*.png"))

    if len(files) != 80:
        raise ValueError(f"Expected 80 images, found {len(files)}")

    embeddings = []

    with torch.no_grad():

        for start in range(0, len(files), 16):

            batch_files = files[start:start + 16]

            images = torch.stack([
                dataset.load_tensor(
                    p.relative_to(DATA).as_posix()
                )
                for p in batch_files
            ])

            embeddings.append(model.encoder(images))

    embeddings = torch.cat(embeddings)

    similarity = (
        embeddings @ embeddings.T
    ).clamp(-1, 1).numpy()

    labels = []
    scores = []
    false_matches = []
    false_rejections = []
    confusion_counts = Counter()

    for i, j in combinations(range(len(files)), 2):

        signer_a = files[i].parent.name
        signer_b = files[j].parent.name

        label = int(signer_a == signer_b)

        score = float(similarity[i, j])

        labels.append(label)
        scores.append(score)

        if label == 0 and score >= threshold:

            false_matches.append((
                files[i].relative_to(DATA).as_posix(),
                files[j].relative_to(DATA).as_posix(),
                score
            ))

            confusion_counts[
                tuple(sorted((signer_a, signer_b)))
            ] += 1

        if label == 1 and score < threshold:

            false_rejections.append((
                files[i].relative_to(DATA).as_posix(),
                files[j].relative_to(DATA).as_posix(),
                score
            ))

    labels = np.array(labels)
    scores = np.array(scores)

    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    print("=" * 60)
    print("QUILLPAIR - EXHAUSTIVE EVALUATION")
    print("=" * 60)

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Test images:", len(files))
    print("Embedding shape:", embeddings.shape)
    print("Total comparisons:", len(labels))
    print("Positive pairs:", int(labels.sum()))
    print("Negative pairs:", int((labels == 0).sum()))
    print(f"Threshold: {threshold:.6f}")

    print("\nPERFORMANCE")

    print(f"Accuracy: {accuracy_score(labels, predictions)*100:.2f}%")

    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy_score(labels, predictions)*100:.2f}%"
    )

    print(
        f"Precision: "
        f"{precision_score(labels, predictions, zero_division=0)*100:.2f}%"
    )

    print(f"Recall: {recall_score(labels, predictions)*100:.2f}%")

    print(
        f"F1: "
        f"{f1_score(labels, predictions, zero_division=0)*100:.2f}%"
    )

    print(f"ROC-AUC: {roc_auc_score(labels, scores):.6f}")

    print(f"FAR: {fp/(fp+tn)*100:.2f}%")
    print(f"FRR: {fn/(fn+tp)*100:.2f}%")

    print("\nCONFUSION MATRIX")
    print("True positives:", tp)
    print("True negatives:", tn)
    print("False positives:", fp)
    print("False negatives:", fn)

    print("\nSIMILARITY STATISTICS")
    print(f"Positive mean: {scores[labels == 1].mean():.6f}")
    print(f"Negative mean: {scores[labels == 0].mean():.6f}")
    print(f"Positive minimum: {scores[labels == 1].min():.6f}")
    print(f"Negative maximum: {scores[labels == 0].max():.6f}")

    print("\nMOST CONFUSED SIGNER FAMILIES")

    for pair, count in confusion_counts.most_common(10):
        print(f"{pair[0]} vs {pair[1]}: {count} false matches")

    print("\nTOP FIVE FALSE MATCHES")

    false_matches.sort(key=lambda x: x[2], reverse=True)

    for left, right, score in false_matches[:5]:
        print(f"{left} vs {right}: {score:.6f}")

    for filename, rows in [
        ("false_matches.csv", false_matches),
        ("false_rejections.csv", false_rejections)
    ]:

        with (OUTPUT / filename).open(
            "w", newline="", encoding="utf-8"
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "image_a", "image_b", "similarity"
            ])

            writer.writerows(rows)

    plt.figure(figsize=(12, 10))

    plt.imshow(
        similarity,
        cmap="viridis",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(label="Cosine similarity")

    plt.title(
        "QuillPair - Exhaustive Signature Similarity Matrix"
    )

    ticks = list(range(0, len(files), 8))

    names = [
        files[i].parent.name
        for i in ticks
    ]

    centers = [i + 3.5 for i in ticks]

    plt.xticks(centers, names, rotation=45)
    plt.yticks(centers, names)

    for boundary in range(8, len(files), 8):

        plt.axhline(
            boundary - 0.5,
            color="white",
            linewidth=0.5
        )

        plt.axvline(
            boundary - 0.5,
            color="white",
            linewidth=0.5
        )

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "similarity_matrix.png",
        dpi=200
    )

    plt.close()

    print("\nEVALUATION COMPLETE")
    print("Reports:", OUTPUT)


if __name__ == "__main__":
    main()
