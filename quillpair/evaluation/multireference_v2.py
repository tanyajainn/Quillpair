import numpy as np
from sklearn.metrics import roc_auc_score
from quillpair.evaluation.real_v2 import embeddings, families

print("\n" + "=" * 70)
print("QUILLPAIR V2.2 - MULTI-REFERENCE BENCHMARK")
print("=" * 70)

vectors = embeddings.cpu().numpy()

writers = np.array([
    w for w in np.unique(families)
    if np.sum(families == w) >= 6
])

assert len(writers) == 40

methods = ["Centroid", "Maximum", "Top3", "Mean"]

results = {
    m: {"known": [], "unknown": [], "correct": []}
    for m in methods
}

for seed in range(5):

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(writers)

    for fold in range(4):

        unseen = shuffled[fold*10:(fold+1)*10]
        enrolled = np.setdiff1d(writers, unseen)

        gallery = []
        queries = []
        truth = []

        for writer in enrolled:

            idx = rng.permutation(
                np.where(families == writer)[0]
            )

            gallery.append(vectors[idx[:5]])

            queries.extend(vectors[idx[5:]])
            truth.extend([writer] * len(idx[5:]))

        gallery = np.stack(gallery)
        queries = np.stack(queries)
        truth = np.array(truth)

        unknown = vectors[np.isin(families, unseen)]

        combined = np.vstack([queries, unknown])
        n = len(queries)

        centroid = gallery.mean(axis=1)

        centroid /= np.maximum(
            np.linalg.norm(
                centroid, axis=1, keepdims=True
            ), 1e-12
        )

        individual = (
            combined @ gallery.reshape(-1,128).T
        ).reshape(len(combined), len(enrolled), 5)

        scores = {
            "Centroid": combined @ centroid.T,
            "Maximum": individual.max(axis=2),
            "Top3": np.sort(
                individual, axis=2
            )[:, :, -3:].mean(axis=2),
            "Mean": individual.mean(axis=2)
        }

        for method, matrix in scores.items():

            best = matrix.max(axis=1)

            predicted = enrolled[
                matrix[:n].argmax(axis=1)
            ]

            results[method]["known"].extend(best[:n])
            results[method]["unknown"].extend(best[n:])
            results[method]["correct"].extend(
                predicted == truth
            )

    print(f"Completed rotation {seed+1}/5")

print("\nFINAL RESULTS")

for method in methods:

    known = np.array(results[method]["known"])
    unknown = np.array(results[method]["unknown"])
    correct = np.array(results[method]["correct"])

    labels = np.concatenate([
        np.ones(len(known)),
        np.zeros(len(unknown))
    ])

    all_scores = np.concatenate([known, unknown])

    auc = roc_auc_score(labels, all_scores)

    print("\n" + "=" * 60)
    print("METHOD:", method)
    print(f"Top-1 accuracy: {correct.mean():.2%}")
    print(f"Open-set ROC-AUC: {auc:.6f}")
    print(f"Known mean: {known.mean():.6f}")
    print(f"Unknown mean: {unknown.mean():.6f}")

    for limit in [0.01, 0.02, 0.05, 0.10]:

        ordered = np.sort(unknown)[::-1]
        index = int(limit * len(unknown))

        threshold = np.nextafter(
            ordered[index],
            np.float32(np.inf)
        )

        accepted = known >= threshold

        print(f"\nUnknown acceptance limit: {limit:.0%}")
        print(f"Threshold: {threshold:.6f}")
        print(f"Correct ID: {np.mean(accepted & correct):.2%}")
        print(f"Wrong ID: {np.mean(accepted & ~correct):.2%}")
        print(f"Rejected: {np.mean(~accepted):.2%}")
        print(f"Unknown accepted: {np.mean(unknown >= threshold):.2%}")

print("\nMULTI-REFERENCE BENCHMARK COMPLETE")
