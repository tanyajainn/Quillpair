from pathlib import Path
import csv
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path.home() / "QuillPairData"

DATA = ROOT / "synthetic" / "v1"

REPORTS = ROOT / "reports" / "20261230_035558"

with (REPORTS / "false_matches.csv").open(
    encoding="utf-8"
) as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise ValueError("No false matches available.")

selected = []
seen = set()

for row in rows:

    family_a = Path(row["image_a"]).parent.name
    family_b = Path(row["image_b"]).parent.name

    pair = tuple(sorted((family_a, family_b)))

    if pair not in seen:
        seen.add(pair)
        selected.append(row)

    if len(selected) == 10:
        break

fig, axes = plt.subplots(
    len(selected),
    2,
    figsize=(12, 2.5 * len(selected)),
    squeeze=False
)

fig.suptitle(
    "QuillPair - Highest Scoring False Matches",
    fontsize=18,
    fontweight="bold"
)

for i, row in enumerate(selected):

    left = DATA / row["image_a"]
    right = DATA / row["image_b"]

    score = float(row["similarity"])

    for col, path in enumerate([left, right]):

        with Image.open(path) as img:

            axes[i, col].imshow(
                img.convert("L"),
                cmap="gray_r",
                vmin=0,
                vmax=255
            )

        axes[i, col].set_title(
            f"{path.parent.name} / {path.name}"
            f" | Similarity: {score:.6f}"
        )

        axes[i, col].axis("off")

plt.tight_layout(rect=[0, 0, 1, 0.97])

plt.savefig(
    REPORTS / "false_match_analysis.png",
    dpi=160,
    bbox_inches="tight"
)

plt.close()

print("FALSE MATCH VISUALISATION COMPLETE")
