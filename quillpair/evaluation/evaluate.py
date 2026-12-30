from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from training.dataset import SignaturePairDataset
from quillpair.models.siamese import SiameseNetwork


ROOT = Path.home() / "QuillPairData"

DATA = ROOT / "synthetic" / "v1"

RUN = ROOT / "checkpoints" / "20261230_035558"

MODEL_PATH = RUN / "best_model.pt"

REPORTS = ROOT / "reports" / RUN.name
REPORTS.mkdir(parents=True, exist_ok=True)


def collect_scores(model, split):

    dataset = SignaturePairDataset(DATA, split)

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    scores = []
    labels = []

    model.eval()

    with torch.no_grad():

        for a, b, y in loader:

            emb_a, emb_b = model(a, b)

            similarity = model.similarity(
                emb_a,
                emb_b
            )

            scores.extend(similarity.tolist())
            labels.extend(y.tolist())

    return np.array(labels), np.array(scores)


def main():

    checkpoint = torch.load(
        MODEL_PATH,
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

    print("=" * 60)
    print("QUILLPAIR - MODEL EVALUATION")
    print("=" * 60)

    print("Loaded epoch:", checkpoint["epoch"])

    val_labels, val_scores = collect_scores(
        model,
        "validation"
    )

    vfpr, vtpr, thresholds = roc_curve(
        val_labels,
        val_scores,
        drop_intermediate=False
    )

    finite = np.isfinite(thresholds)

    best_index = np.argmax(
        (vtpr - vfpr)[finite]
    )

    threshold = thresholds[finite][best_index]

    print(f"Validation threshold: {threshold:.6f}")

    labels, scores = collect_scores(
        model,
        "test"
    )

    predictions = (scores >= threshold).astype(int)

    accuracy = accuracy_score(labels, predictions)

    precision = precision_score(
        labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0
    )

    auc = roc_auc_score(labels, scores)

    cm = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    far = fp / (fp + tn)
    frr = fn / (fn + tp)

    fpr, tpr, _ = roc_curve(
        labels,
        scores,
        drop_intermediate=False
    )

    fnr = 1 - tpr

    eer_index = np.argmin(np.abs(fpr - fnr))

    eer = (fpr[eer_index] + fnr[eer_index]) / 2

    positive = scores[labels == 1]
    negative = scores[labels == 0]

    print("\nTEST RESULTS")
    print("-" * 45)

    print("Total pairs:", len(labels))
    print(f"Accuracy:          {accuracy*100:.2f}%")
    print(f"Precision:         {precision*100:.2f}%")
    print(f"Recall:            {recall*100:.2f}%")
    print(f"F1 Score:          {f1*100:.2f}%")
    print(f"ROC-AUC:           {auc:.6f}")
    print(f"FAR:               {far*100:.2f}%")
    print(f"FRR:               {frr*100:.2f}%")
    print(f"Approximate EER:   {eer*100:.2f}%")

    print("\nCONFUSION MATRIX")
    print("True positives:", tp)
    print("True negatives:", tn)
    print("False positives:", fp)
    print("False negatives:", fn)

    print("\nSIMILARITY ANALYSIS")
    print(f"Positive mean: {positive.mean():.6f}")
    print(f"Negative mean: {negative.mean():.6f}")
    print(f"Positive min:  {positive.min():.6f}")
    print(f"Negative max:  {negative.max():.6f}")

    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 5)
    )

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Different", "Same"]
    ).plot(ax=axes[0], cmap="Blues")

    axes[0].set_title("Confusion Matrix")

    axes[1].plot(
        fpr,
        tpr,
        color="darkgreen",
        label=f"AUC = {auc:.4f}"
    )

    axes[1].plot([0, 1], [0, 1], "k--")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC Curve")
    axes[1].legend()

    bins = np.linspace(-1, 1, 41)

    axes[2].hist(
        positive,
        bins=bins,
        alpha=0.65,
        label="Same family",
        color="green"
    )

    axes[2].hist(
        negative,
        bins=bins,
        alpha=0.65,
        label="Different family",
        color="red"
    )

    axes[2].axvline(
        threshold,
        color="black",
        linestyle="--",
        label="Validation threshold"
    )

    axes[2].set_title("Similarity Distribution")
    axes[2].set_xlabel("Cosine Similarity")
    axes[2].set_ylabel("Pair Count")
    axes[2].legend()

    fig.suptitle(
        "QuillPair - Synthetic Test Evaluation",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        REPORTS / "evaluation.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    np.savetxt(
        REPORTS / "test_scores.csv",
        np.column_stack([labels, scores, predictions]),
        delimiter=",",
        header="label,similarity,prediction",
        comments=""
    )

    print("\nReports saved:", REPORTS)


if __name__ == "__main__":
    main()
