"""Fixed V2.4 feature recipe and advisory review policy."""
import hashlib

RECIPE = "adaptive-256x128/global128+centered4x8@0.5/v1"
# Rounded validation settings, advisory only. No automatic assignment.
SCORE = 0.936268
GAP = 0.0175


def binding(checkpoint_hash):
    return hashlib.sha256(f"{RECIPE}/{checkpoint_hash}".encode()).hexdigest()


def embed(encoder, x):
    import torch
    import torch.nn.functional as F

    maps = encoder.features(x)
    global_part = F.normalize(encoder.embedding(encoder.pool(maps).flatten(1)), dim=1)
    grid = F.adaptive_avg_pool2d(maps, (4, 8))
    centered = grid - grid.mean((2, 3), keepdim=True)
    local = F.normalize(centered.flatten(1), dim=1)
    return F.normalize(torch.cat((global_part, 0.5 * local), dim=1), dim=1)


def review(rows, groups, spatial):
    """Exact recurrence is separate from the ranking of non-identical samples."""
    if not rows:
        return dict(status="empty", margin=None)
    if rows[0]["duplicate"]:
        return dict(status="repeat", margin=None)
    if not spatial or len(rows) < 2:
        return dict(status="limited", margin=None)
    gap = rows[0]["score"] - rows[1]["score"]
    # Experiment used five examples per writer and 30 profiles. Never assign
    # an operating error rate to smaller or differently populated collections.
    if rows[0]["score"] < SCORE:
        status = "unresolved"
    elif gap < GAP:
        status = "close"
    elif any(len(g["samples"]) < 5 for g in groups):
        status = "limited"
    else:
        status = "review"
    return dict(status=status, margin=gap, threshold=SCORE, minimum_gap=GAP)
