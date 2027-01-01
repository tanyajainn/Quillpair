# QuillPair Studio 3.4 · Start here

A single-user Windows companion for reviewing permitted signature images. This launcher uses your existing Python environment, V2 weights and encrypted Studio vault. Stop the old server before starting another. Back up the closed vault directory and its matching model separately before making changes. Never put either in Git.

## Start

From this directory in PowerShell choose one command.

| Command | Behavior |
| --- | --- |
| ` .\Start-QuillPair.cmd ` | Offline. Local comparison, learning, bundled catalog and security watch. |
| ` .\Start-QuillPair.cmd online ` | Allow approved Wikimedia, public text and catalog requests. No API key. |
| ` .\Start-QuillPair.cmd gemini ` | Online with optional text suggestions. See GEMINI.md for limits. |

The launcher uses the existing Python 3.11 environment at `%USERPROFILE%\.venvs\quillpair` and the trusted local model at `%USERPROFILE%\QuillPairData\v2\checkpoints\20261230_232937\best_model.pt`. Only the public demo ships with weights. No passwords or personal examples ship here. Start checks 4,224 features and a temporary vault before opening a browser. The real vault directory under QuillPairData/studio-v25 depends on your checkpoint and feature recipe. A previous encrypted revision can retain deleted data. Keep your original passphrase.

## Try all three workflows

1. **A · Compare.** Select A1, Compare signature, New profile. Add a fictional name and optionally a LinkedIn slug or GitHub username. Confirm. Compare A1 again for a normalized repeat with the saved details. Handles are entered by you and never validated as account ownership. Multiple independently confirmed marks can be linked to the same record. The optional personal card in Collection is separate.
2. **B · Discover.** In online mode compare a permitted mark and choose Search public references. Approve the collection request once. No enrollment is required. The public pages are downloaded independently of the crop and ranked locally. Stop after current page halts the batch. For just 12 records choose More search options, approve and select Search public references. A batch requests up to 120 records. Only usable thumbnails count. Choose LinkedIn listed to limit the collection before approving. Discover only displays public profile links for an exact normalized image repeat. The image may have been copied. A fresh handwritten signature can differ even when the same person signed it.

   **Check a specific account** queries Wikidata for a signature associated with the public handle you approve. The lookup is case-sensitive and limited to 12 rows per request. Wikidata receives the provider and handle. No subscription or Gemini key is needed. Missing data does not imply the account is absent. QuillPair does not search private social media data.

   **Personal test** · Compare your image, then open Collection → My profile card. Enter your own handles and save the mark. Scan the same crop again to see the self-reported links in Compare and Discover. This works offline. To cover variations, enroll up to five distinct samples. A new variant may still yield no exact match.

3. **C · Memory.** Compare A2 and Save unknown. Compare it again to log a sighting without duplicating a training example. Under Collection, choose an existing profile and Resolve group only after verifying every sample. The profile receives the distinct samples, sighting history and any new source URLs. The old group is removed. Separate moves an individual mark and its sightings back into a new anonymous group. Source citations remain on the profile and can be removed separately. For mixed groups, separate the mismatched samples first.

Learning & log shows when an optional ranking model beats the centroid baseline in an internal comparison. It needs at least two named profiles with three distinct examples each. It refits from confirmed marks locally. It does not retrain the CNN, use unknowns as labels or learn from online suggestions. Five marks per group support the experimental review rule. No score authenticates a person or detects forgeries.

## Boundaries and testing

The local server listens only at 127.0.0.1:48731. Do not expose it through a public tunnel. Use one trusted browser profile. Lock on exit and stop the process with Ctrl+C. The passive decoys count selected HTTP requests in memory during the current run. They do not monitor filesystem access.

The Wikimedia service sees your IP and public collection request. Text search sends the approved query. Optional external websites have separate privacy terms. An exported preview is unencrypted outside the vault. Do not upload private signatures or documents. Ordinary online mode needs no paid service. Online availability, coverage and results vary. A network error leaves local comparison available.

Run the tests from this directory with the QuillPair virtual environment active.

    python -B -m unittest discover -s tests

## Evaluation protocols

Use the existing V2 epoch 7 checkpoint and original normalized Mendeley split. Keep raw data, checkpoints and local reports outside Git. The earlier [validation measurement](README.md#real-signature-validation-after-adaptive-cleanup) is published.

1. Run `python -B -m quillpair.evaluation.coverage` to check train and validation writer IDs and duplicate masks. Five seeded rotations compare the existing rule to a validation-only search over minimum margins and scores adjusted by the lead over fifth place. A candidate must improve correct suggestions, lower rejection, stay below or equal to 1% unknown acceptance and avoid increases in either error count. Otherwise the original is retained. The 1% target applies to candidate selection only. Results are estimates on the tuning set. The file under ~/QuillPairData/reports freezes this first choice. Studio keeps its existing rule.
2. Only if the original test set is untouched and the protocol is final, run `python -B -m quillpair.evaluation.coverage --final` once. It checks all three splits and compares the two fixed policies on 40 test writers without fitting. It shares the original heldout report location and refuses a second run. Do not also run the older heldout command. This evaluates normalized masks, without photo correction. It is a writer-disjoint internal test. Independent external replication is still outstanding.
3. For targeted imitation testing, use an authorized local [CEDAR](https://cedar.buffalo.edu/signature/) dataset with 55 writers and 24 genuine and 24 skilled imitation samples per writer. See [dataset summary](https://arxiv.org/abs/1705.05787). Run `python -B -m quillpair.evaluation.cedar "C:\path\to\signatures"` with full_org/original_1_1.png and full_forg/forgeries_1_1.png through writer 55, sample 24. The runner uses five genuine references per writer, calibrates a score threshold on imitations of writers 1–20 targeting at most 1% acceptance there, and evaluates writers 21–55 with 665 genuine probes and 840 imitation probes. It reports ROC-AUC, genuine rejection and skilled acceptance. It stops on bad inputs. This is claimed-writer verification, separate from the multi-profile review rule. No CEDAR files or measurements are bundled.

Keep dependencies reviewed and current. A prior developer audit flagged Pillow 13.0.0 (CVE-2026-137940). Studio does not use ImageMath arithmetic. Recheck before deployment.

## Reading a legible name without a profile

Run Setup-Lettering.cmd from this folder once. It installs the optional reader dependencies into the existing QuillPair environment and downloads Microsoft TrOCR Small Handwritten (about 247 MB) from Hugging Face. The model files are checked against pinned hashes and kept under ~/QuillPairData/trocr-small-v1 outside Git. No model or personal data is included in this archive.

Run Start-Online.cmd. In Compare select a single full word, leaving some whitespace around the flourishes. Choose Compare signature and then Discover → Read lettering locally. Check the suggested spelling. Find public sources sends approved text to Wikipedia, then checks the returned item IDs on Wikidata. Website and social links come from public claims. Check their ownership independently. It does not send the image. Local reading also works in offline mode after setup.

This is transcription, not signer identification. The model can misread handwriting or invent words from scribbles. A text result is a lead even when its name looks correct. The Wikimedia image-copy check is separate. Its default collection filters by linked accounts, and its sample does not cover the web. For copies elsewhere, use the optional Google Lens mode only with permission.

Model source and terms: https://huggingface.co/microsoft/trocr-small-handwritten
