import csv
import random
import time
import torch
import numpy as np

from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader

from training.dataset import SignaturePairDataset
from training.train import run_epoch

from quillpair.models.siamese import SiameseNetwork
from quillpair.models.loss import ContrastiveLoss


SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(8, torch.get_num_threads()))

base = Path.home() / "QuillPairData"
root = base / "real" / "mendeley-v1"

checkpoint = (
    base / "v2" / "checkpoints" /
    "20261230_232937" / "best_model.pt"
)

mining = base / "v2" / "mining" / "hard_negatives.csv"

output = (
    base / "v2_3" / "checkpoints" /
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

output.mkdir(parents=True, exist_ok=False)

print("=" * 65)
print("QUILLPAIR V2.3 - HARD NEGATIVE FINE-TUNING")
print("=" * 65)

data = torch.load(
    checkpoint,
    map_location="cpu",
    weights_only=True
)

model = SiameseNetwork()
model.load_state_dict(data["model_state_dict"])

train = SignaturePairDataset(root, "train")
validation = SignaturePairDataset(root, "validation")

positive = [
    p for p in train.pairs
    if float(p["label"]) == 1
]

negative = [
    p for p in train.pairs
    if float(p["label"]) == 0
]

hard = []
seen = set()

with mining.open(encoding="utf-8-sig", newline="") as f:

    for row in csv.DictReader(f):

        score = float(row["similarity"])

        if not 0.95 <= score < 0.995:
            continue

        left = row["left"]
        right = row["right"]

        if Path(left).parent == Path(right).parent:
            continue

        key = tuple(sorted((left, right)))

        if key in seen:
            continue

        seen.add(key)

        hard.append({
            "left": left,
            "right": right,
            "label": "0"
        })

print("Loaded V2 epoch:", data["epoch"])
print("Available positives:", len(positive))
print("Available random negatives:", len(negative))
print("Eligible hard negatives:", len(hard))

assert len(hard) >= 1200
assert len(positive) >= 3000
assert len(negative) >= 1800

criterion = ContrastiveLoss(margin=1.0)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0001,
    weight_decay=0.0001
)

val_loader = DataLoader(
    validation,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

print("\nEvaluating original V2 checkpoint...")

baseline, pos, neg = run_epoch(
    model, val_loader, criterion
)

print(f"Original validation loss: {baseline:.6f}")
print(f"Original similarity gap: {pos-neg:.6f}")

best_loss = baseline
best_epoch = 0

start = time.perf_counter()

with (output / "history.csv").open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "epoch", "train_loss", "val_loss",
        "positive", "negative", "gap", "seconds"
    ])

    for epoch in range(1, 4):

        print(f"\nEPOCH {epoch}/3", flush=True)

        epoch_start = time.perf_counter()

        selected_hard = random.sample(hard, 1200)

        hard_keys = {
            tuple(sorted((p["left"], p["right"])))
            for p in selected_hard
        }

        eligible_random = [
            p for p in negative
            if tuple(sorted(
                (p["left"], p["right"])
            )) not in hard_keys
        ]

        train.pairs = (
            random.sample(positive, 3000)
            + random.sample(eligible_random, 1800)
            + selected_hard
        )

        loader = DataLoader(
            train,
            batch_size=16,
            shuffle=True,
            num_workers=0
        )

        train_loss, _, _ = run_epoch(
            model, loader, criterion, optimizer
        )

        val_loss, pos, neg = run_epoch(
            model, val_loader, criterion
        )

        elapsed = time.perf_counter() - epoch_start

        print(f"Training loss:       {train_loss:.6f}")
        print(f"Validation loss:     {val_loss:.6f}")
        print(f"Positive similarity: {pos:.6f}")
        print(f"Negative similarity: {neg:.6f}")
        print(f"Similarity gap:      {pos-neg:.6f}")
        print(f"Epoch time:          {elapsed:.2f}s")

        writer.writerow([
            epoch, train_loss, val_loss,
            pos, neg, pos-neg, elapsed
        ])

        file.flush()

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_loss": val_loss,
            "embedding_dim": 128,
            "seed": SEED,
            "parent_checkpoint": str(checkpoint)
        }

        torch.save(
            state,
            output / f"epoch_{epoch}.pt"
        )

        if val_loss < best_loss:

            best_loss = val_loss
            best_epoch = epoch

            torch.save(
                state,
                output / "best_model.pt"
            )

            print("NEW BEST MODEL SAVED")

        else:
            print("Original or previous model remains better.")

print("\n" + "=" * 65)
print("FINE-TUNING COMPLETE")
print("=" * 65)

print(f"Original loss: {baseline:.6f}")
print(f"Best loss: {best_loss:.6f}")
print("Best epoch:", best_epoch)

if best_epoch == 0:
    print("Original V2 remains the validation-loss winner.")

print("Output:", output)

print(
    "Total minutes:",
    round((time.perf_counter()-start)/60, 2)
)
