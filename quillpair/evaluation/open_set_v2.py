import numpy as np
from sklearn.metrics import roc_auc_score

from quillpair.evaluation.real_v2 import embeddings, families

print("\n" + "=" * 65)
print("QUILLPAIR V2 - OPEN SET IDENTIFICATION")
print("=" * 65)

vectors = embeddings.cpu().numpy()

writers = np.array([
    w for w in np.unique(families)
    if np.sum(families == w) >= 6
])

assert len(writers) == 40

known_scores = []
unknown_scores = []
correct_matches = []
known_margins = []
unknown_margins = []

for seed in range(5):

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(writers)

    for fold in range(4):

        unknown = shuffled[fold*10:(fold+1)*10]
        enrolled = np.setdiff1d(writers, unknown)

        gallery = []
        queries = []
        truth = []

        for writer in enrolled:

            idx = rng.permutation(
                np.where(families == writer)[0]
            )

            centroid = vectors[idx[:5]].mean(axis=0)
            centroid /= max(np.linalg.norm(centroid), 1e-12)

            gallery.append(centroid)

            for i in idx[5:]:
                queries.append(vectors[i])
                truth.append(writer)

        gallery = np.stack(gallery)
        queries = np.stack(queries)
        truth = np.array(truth)

        scores = queries @ gallery.T
        ordered = np.sort(scores, axis=1)

        predictions = enrolled[np.argmax(scores, axis=1)]

        known_scores.extend(ordered[:, -1])
        known_margins.extend(ordered[:, -1] - ordered[:, -2])
        correct_matches.extend(predictions == truth)

        unknown_idx = np.isin(families, unknown)
        unseen = vectors[unknown_idx]

        scores = unseen @ gallery.T
        ordered = np.sort(scores, axis=1)

        unknown_scores.extend(ordered[:, -1])
        unknown_margins.extend(
            ordered[:, -1] - ordered[:, -2]
        )

    print(f"Completed rotation {seed+1}/5")

known = np.array(known_scores)
unknown = np.array(unknown_scores)
correct = np.array(correct_matches)

labels = np.concatenate([
    np.ones(len(known)),
    np.zeros(len(unknown))
])

scores = np.concatenate([known, unknown])

print("\nOPEN SET RESULTS")
print("-" * 65)
print("Enrolled profiles per experiment: 30")
print("Unknown profiles per experiment: 10")
print("Total experiments: 20")
print("Known attempts:", len(known))
print("Unknown attempts:", len(unknown))

print(f"Known mean score: {known.mean():.6f}")
print(f"Unknown mean score: {unknown.mean():.6f}")
print(f"Known mean margin: {np.mean(known_margins):.6f}")
print(f"Unknown mean margin: {np.mean(unknown_margins):.6f}")
print(f"Open-set ROC-AUC: {roc_auc_score(labels,scores):.6f}")
print(f"Known Top-1 accuracy: {correct.mean():.2%}")

print("\nTHRESHOLD ANALYSIS")
print("-" * 65)

for t in [0.85, 0.90, 0.93, 0.95, 0.97,
          0.98, 0.99, 0.995, 0.999]:

    accepted = known >= t

    identification = np.mean(accepted & correct)
    wrong_identity = np.mean(accepted & ~correct)
    rejection = np.mean(~accepted)
    false_acceptance = np.mean(unknown >= t)

    print(f"\nThreshold: {t}")
    print(f"Correct identification: {identification:.2%}")
    print(f"Wrong identification:   {wrong_identity:.2%}")
    print(f"Known rejected:         {rejection:.2%}")
    print(f"Unknown accepted:       {false_acceptance:.2%}")

print("\nOPEN SET BENCHMARK COMPLETE")
