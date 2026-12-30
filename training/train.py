import csv
import time
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader

from training.dataset import SignaturePairDataset
from quillpair.models.siamese import SiameseNetwork
from quillpair.models.loss import ContrastiveLoss


SEED = 42
EPOCHS = 20
BATCH_SIZE = 16
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
PATIENCE = 5

ROOT = Path.home() / "QuillPairData"
DATA = ROOT / "synthetic" / "v1"


def run_epoch(model, loader, criterion, optimizer=None):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_samples = 0

    positive_scores = []
    negative_scores = []

    with torch.set_grad_enabled(training):

        for step, (a, b, labels) in enumerate(loader, 1):

            if training:
                optimizer.zero_grad(set_to_none=True)

            emb_a, emb_b = model(a, b)

            loss = criterion(emb_a, emb_b, labels)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss detected.")

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                    error_if_nonfinite=True
                )

                optimizer.step()

            scores = model.similarity(
                emb_a.detach(),
                emb_b.detach()
            )

            positive_scores.extend(
                scores[labels == 1].tolist()
            )

            negative_scores.extend(
                scores[labels == 0].tolist()
            )

            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)

            if training and step % 20 == 0:
                print(
                    f"  Batch {step}/{len(loader)} "
                    f"| Loss: {loss.item():.5f}",
                    flush=True
                )

    return (
        total_loss / total_samples,
        float(np.mean(positive_scores)),
        float(np.mean(negative_scores))
    )


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    torch.set_num_threads(
        min(8, torch.get_num_threads())
    )

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    output = ROOT / "checkpoints" / run_id
    output.mkdir(parents=True, exist_ok=False)

    train_dataset = SignaturePairDataset(DATA, "train")
    val_dataset = SignaturePairDataset(DATA, "validation")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = SiameseNetwork(embedding_dim=128)

    criterion = ContrastiveLoss(margin=1.0)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0

    print("=" * 60)
    print("QUILLPAIR - TRAINING RUN")
    print("=" * 60)
    print("Device: CPU")
    print("Training pairs:", len(train_dataset))
    print("Validation pairs:", len(val_dataset))
    print("Output:", output)
    print("Maximum epochs:", EPOCHS)

    start = time.perf_counter()

    with (output / "history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "epoch", "train_loss", "val_loss",
            "positive_similarity", "negative_similarity",
            "similarity_gap", "learning_rate", "seconds"
        ])

        for epoch in range(1, EPOCHS + 1):

            epoch_start = time.perf_counter()

            print(f"\nEPOCH {epoch}/{EPOCHS}", flush=True)

            lr = optimizer.param_groups[0]["lr"]

            train_loss, _, _ = run_epoch(
                model, train_loader, criterion, optimizer
            )

            val_loss, positive, negative = run_epoch(
                model, val_loader, criterion
            )

            gap = positive - negative

            scheduler.step(val_loss)

            elapsed = time.perf_counter() - epoch_start

            print(f"Training loss:       {train_loss:.6f}")
            print(f"Validation loss:     {val_loss:.6f}")
            print(f"Positive similarity: {positive:.6f}")
            print(f"Negative similarity: {negative:.6f}")
            print(f"Similarity gap:      {gap:.6f}")
            print(f"Learning rate:       {lr:.7f}")
            print(f"Epoch time:          {elapsed:.2f}s")

            writer.writerow([
                epoch, train_loss, val_loss,
                positive, negative, gap, lr, elapsed
            ])

            file.flush()

            if val_loss < best_loss - 0.00001:

                best_loss = val_loss
                best_epoch = epoch
                stale_epochs = 0

                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "validation_loss": val_loss,
                    "embedding_dim": 128,
                    "seed": SEED
                }, output / "best_model.pt")

                print("BEST MODEL SAVED")

            else:

                stale_epochs += 1

                print(
                    f"No improvement: {stale_epochs}/{PATIENCE}"
                )

                if stale_epochs >= PATIENCE:
                    print("EARLY STOPPING")
                    break

    total_time = time.perf_counter() - start

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print("Best epoch:", best_epoch)
    print(f"Best validation loss: {best_loss:.6f}")
    print(f"Total training time: {total_time / 60:.2f} minutes")
    print("Saved model:", output / "best_model.pt")
    print("Training history:", output / "history.csv")


if __name__ == "__main__":
    main()
