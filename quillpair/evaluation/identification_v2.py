import numpy as np
import torch
from quillpair.evaluation.real_v2 import embeddings, families

print("\n" + "=" * 60)
print("QUILLPAIR V2 - IDENTIFICATION BENCHMARK")
print("=" * 60)

writers = np.unique(families)
vectors = embeddings.cpu().numpy()

results = []

for seed in range(10):
    rng = np.random.default_rng(seed)

    gallery = []
    queries = []
    truth = []

    for writer in writers:
        indices = np.where(families == writer)[0]
        indices = rng.permutation(indices)

        if len(indices) < 6:
            continue

        references = vectors[indices[:5]]
        centroid = references.mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-12)

        gallery.append((writer, centroid))

        for idx in indices[5:]:
            queries.append(vectors[idx])
            truth.append(writer)

    names = np.array([x[0] for x in gallery])
    database = np.stack([x[1] for x in gallery])
    queries = np.stack(queries)
    truth = np.array(truth)

    scores = queries @ database.T
    ranking = np.argsort(-scores, axis=1)
    ranked_names = names[ranking]

    ranks = np.argmax(
        ranked_names == truth[:, None], axis=1
    ) + 1

    top1 = np.mean(ranks <= 1)
    top3 = np.mean(ranks <= 3)
    top5 = np.mean(ranks <= 5)
    mrr = np.mean(1 / ranks)

    results.append([top1, top3, top5, mrr])

    print(
        f"Run {seed+1:02d} | "
        f"Top-1: {top1:.2%} | "
        f"Top-3: {top3:.2%} | "
        f"Top-5: {top5:.2%}"
    )

results = np.array(results)

print("\nFINAL IDENTIFICATION RESULTS")
print("-" * 45)
print("Registered profiles:", len(gallery))
print("References per profile: 5")
print("Queries per run:", len(queries))
print("Repeated experiments:", len(results))

for i, metric in enumerate(["Top-1", "Top-3", "Top-5"]):
    print(
        f"{metric}: {results[:, i].mean():.2%}"
        f" +/- {results[:, i].std():.2%}"
    )

print(f"MRR: {results[:, 3].mean():.6f}")
print("\nIDENTIFICATION BENCHMARK COMPLETE")
