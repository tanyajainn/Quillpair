# Engineering and evaluation notes

## A. Profile comparison

The local interface sends a selected crop to the loopback service. It checks file type and dimensions, flattens transparency, applies the existing QuillPair adaptive threshold and crop modules and resizes ink to 256 by 128 pixels. The user selects the signature region manually. Crops containing text, stamps, underlines or multiple signatures can produce misleading results. The original full page is never written into a profile.

The encoder uses the existing SiameseNetwork with a trusted local weights-only checkpoint. Only tests can use the fallback ink grid. The launcher requires a model. Each saved record contains normalized previews, document aliases, timestamps, vectors and user-entered fields. Scores are cosine similarities to normalized profile centroids. A separate thumbnail shows the closest single example. Exact copies are flagged by equality of the normalized image digest. Slightly modified copies may still score highly.

## B. Online evidence

Wikipedia text lookup supports twelve language editions. The Google button opens a separate search tab. These services receive the query, IP address and standard client information. The optional catalog reader makes a direct HTTPS request for one specified JSON document from raw.githubusercontent.com. Prefer an immutable commit identifier. No redirects or nested fetches. It sends no query image, embedding or profile. Only explicitly authorized public reference collections belong here. Never publish private signature images to create a catalog. Access to a public link does not establish permission. The server cannot verify the truth of author-supplied consent flags or aliases.

Use quillpair/studio/demo.json as a synthetic schema example. A catalog uses format quillpair-catalog-v1 and records containing alias, permitted set to true and png as base64-encoded PNG bytes. The maximum is 24 entries, 1 MB per catalog and 0.5 MP per mark. Only the top five local results appear. Remote results are temporary and cannot silently update training labels. No catalog was uploaded or published with this build. There is no global person index or automatic inference of addresses, employment or authorship.

## C. Memory and learning

Unknown groups get persistent IDs, independent of personal labels. Each human-confirmed link changes the centroid. A manual assignment promotes the group to a profile. The connection diagram shows explicit assignments only. To undo a mistaken assignment remove a sample and rescan the original crop into the correct group. Only promote a group after verifying all its samples.

On eligible named groups a multi-class ridge head is refit from up to 12 recent examples per profile. The main CNN stays frozen. With L2-normalized vectors X and one-hot labels Y, the fitted weight matrix is X transpose times the inverse of (X X transpose + 0.1 I) times Y. A leave-one-out comparison with normalized nearest centroids uses the same eligible samples. Only strictly better top-one counts enable an extra suggestion beside the main ranking. The check is exploratory and reuses known people. It cannot estimate accuracy on new identities. Removing a record or disabling learning removes its effect on subsequent learned rankings. A small collection may never activate a better head. Anonymous samples do not train this classifier. There is no automatic merge or training on model guesses.

## Threat model

Single-user desktop pilot. Trust the host OS, browser, Python installation, installed dependencies, local model files and trusted catalog publishers. No shared hosting. No intended protection against malware, privileged users, compromised browser extensions or a person with access to an unlocked desktop.

- SQLite holds one encrypted collection outside the source tree under ~/QuillPairData/studio-v25, partitioned by checkpoint fingerprint. Scrypt derives a key from the passphrase and a random salt. AES-GCM authenticates the encrypted record and revision with a fresh nonce per save. A different checkpoint opens a separate vault. Back up the closed vault and matching model together. Losing the passphrase or original model can prevent access.
- The application uses a one-use launch ticket and a signed browser session, loopback host and origin checks, explicit confirmations, no-store responses, a restrictive content policy and a ten-minute request inactivity lock. Closing the browser does not stop the service. Lock and quit. No general telemetry. The last 100 change events live inside the encrypted record. This is a local activity history, not an independently protected audit trail.
- Deletion removes active state. Old encrypted pages, prior backups, browser caches, swap, screenshots and crash dumps may remain. No guaranteed secure erasure or protection against rollback of a whole database. File decoding and live online integrations should be treated as experimental. Keep dependencies current.
- Each group holds at most 30 samples, with up to 200 records. This design prioritizes a small personal collection. Every change rewrites the vault. No claim of production scale.

## What the research actually showed

The user-reported epoch 7 evaluation on 80 synthetic samples gave 280 true positives, 567 false positives, 2,313 true negatives and zero false negatives at a 0.897255 threshold. That means 33.06% precision and a 19.69% false-match rate on the 2,880 different-family pairs. Those pairs share images. These are pairwise results, not measurements of the studio's profile ranking. This is why the app shows candidates and requires review. No real handwriting verification, forgery detection or high-stakes identity decisions are supported.

Tests exercise classification logic, profile persistence, confirmation checks, edits, model binding, encrypted-record integrity, host and origin checks, idle lock, conflicting writes and controlled external responses. The test checkpoint contains random weights matching the CNN architecture. It tests the integration only. Review results independently with consented data before drawing conclusions.
