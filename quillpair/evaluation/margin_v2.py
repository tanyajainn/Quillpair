import numpy as np

from quillpair.evaluation.open_set_v2 import (
    known, unknown, correct,
    known_margins, unknown_margins
)

km = np.asarray(known_margins)
um = np.asarray(unknown_margins)

print("\n" + "=" * 72)
print("QUILLPAIR V2.1 - MARGIN CALIBRATION")
print("=" * 72)

results = []

thresholds = np.arange(0.85, 1.0, 0.001)
margins = np.arange(0.0, 0.151, 0.0025)

for threshold in thresholds:
    for margin in margins:

        accepted = (
            (known >= threshold) &
            (km >= margin)
        )

        unknown_accepted = (
            (unknown >= threshold) &
            (um >= margin)
        )

        identification = np.mean(accepted & correct)
        wrong = np.mean(accepted & ~correct)
        rejected = np.mean(~accepted)
        far = np.mean(unknown_accepted)

        results.append((
            threshold,
            margin,
            identification,
            wrong,
            rejected,
            far
        ))

results = np.asarray(results)

print("Configurations tested:", len(results))

for limit in [0.01, 0.02, 0.05, 0.10]:

    print("\n" + "-" * 65)
    print(f"UNKNOWN ACCEPTANCE LIMIT: {limit:.0%}")

    for name, use_margin in [
        ("SCORE ONLY", False),
        ("SCORE + MARGIN", True)
    ]:

        valid = results[
            (results[:, 5] <= limit) &
            (results[:, 3] <= limit)
        ]

        if not use_margin:
            valid = valid[valid[:, 1] == 0]

        if len(valid) == 0:
            print(name, "- No eligible configuration")
            continue

        best = valid[np.argmax(valid[:, 2])]

        print(f"\n{name}")
        print(f"Threshold:              {best[0]:.4f}")
        print(f"Minimum margin:         {best[1]:.4f}")
        print(f"Correct identification: {best[2]:.2%}")
        print(f"Wrong identification:   {best[3]:.2%}")
        print(f"Known rejected:         {best[4]:.2%}")
        print(f"Unknown accepted:       {best[5]:.2%}")

print("\nCALIBRATION COMPLETE")
