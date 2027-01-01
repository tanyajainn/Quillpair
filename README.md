# QuillPair Studio 3.4 · Review build

Compare a handwritten mark with permitted examples, check public references and record where the same mark appears again. QuillPair runs on one computer. A match is a lead for review. Even identical pixels can come from a copied image.

| Workspace | What happens |
| --- | --- |
| A · Profiles | Select a single signature, compare it locally, then confirm any association with a record. |
| B · Discovery | Approve a public reference download and compare locally. Catalogs can supply LinkedIn or GitHub links. A signature alone cannot establish an account owner. |
| C · Memory | Save an unnamed group, log repeated marks and correct earlier links. Only confirmed examples inform local learning. |

## Photo correction and public search

Use **Try tilt and border correction** on a dark mark against light paper. It estimates sheet angle where possible, suppresses edges and shows three nearby shapes for inspection. The regular crop and vault records stay unchanged. Correction can lose dots or alter intentional slant. Check the preview. In Discover, choose one of 12 Wikipedia editions before sharing a reviewed name. Wikidata provides links only when available. No account is inferred from an image.

[Evaluation instructions](START-HERE.md#evaluation-protocols) cover the candidate review rule, the single final test and a separate CEDAR benchmark. No improvement on real writers or skilled forgery performance has been established for these additions.

### Synthetic photo stress tests

Run `python -B -m quillpair.evaluation.photo_benchmark` with the public CNN. The gallery stays unchanged. Each row uses 100 known queries and 50 unknown queries. Top 1 measures the known writer ranking, while AUC measures separation of known and unknown best scores. Neither figure measures acceptance at the Studio threshold.

| Seed and rotation | Border | Top 1 original → corrected | Open-set AUC original → corrected |
| --- | --- | --- | --- |
| 3402 ±10° | White | 31% → 70% | 0.5154 → 0.6826 |
| 3402 ±10° | Extended | 75% → 91% | 0.6596 → 0.7614 |
| 3519 ±8° | White | 39% → 69% | 0.4510 → 0.6970 |
| 3519 ±8° | Extended | 88% → 94% | 0.9032 → 0.9464 |

Seed 3402 informed development. Seed 3519 was run after choosing the correction. The generator makes similar types of curves in both sets. Results from camera images may differ.

## Real signature validation after adaptive cleanup

**The correct writer ranked first on 80.61% of known queries both before and after cleanup.** The filter left all 1,093 scans unchanged. This run shows no difference on this collection. It cannot tell us whether filtering improves recognition on noisy scans.

The [paired evaluation](STUDIO-NOTES.md#raw-validation-after-cleanup) used the private V2 epoch 7 checkpoint and the 4 × 8 spatial representation. It covered 40 of 41 validation writers. One writer had four scans, fewer than the five enrollment references plus one query required. Each trial enrolled 30 writers and treated ten as unknown. Repeated queries share writers and images.

| Outcome | Count per run | Before | After |
| --- | ---: | ---: | ---: |
| Correct writer ranked first | 10,749 / 13,335 known | 80.61% | 80.61% |
| Correct suggestion after review rule | 3,711 / 13,335 known | 27.83% | 27.83% |
| Wrong suggestion | 62 / 13,335 known | 0.46% | 0.46% |
| No suggestion | 9,562 / 13,335 known | 71.71% | 71.71% |
| Unknown accepted | 55 / 5,445 unknown | 1.01% | 1.01% |

These are validation results with a fixed review rule. The final held-out test is separate. The public demo below uses different weights and generated examples.

## Try the public CNN without a private checkpoint

After the [Windows setup](#windows-setup), run these commands from the project root. Linux and macOS users can run them in a Python environment with the same packages.

```sh
python -B -m quillpair.evaluation.demo_benchmark
python -B -m quillpair.studio.server --demo
```

Choose a demo passphrase and compare fictional A1 twice after saving it once. This mode stays offline, stores demo records separately under ~/QuillPairData/synthetic-demo and disables the private model's calibrated review rule. It loads [synthetic weights](quillpair/studio/synthetic.npz) with pickle disabled. No real signatures went into training it.

### Synthetic retrieval results

Each cell counts correct rankings out of 100 queries. Top 3 includes the first result.

| Condition | Shape top 1 | CNN top 1 | Shape top 3 | CNN top 3 |
| --- | ---: | ---: | ---: | ---: |
| Original | 100 | 100 | 100 | 100 |
| Tilted 10°, extended edges | 75 | 75 | 89 | 94 |
| Tilted 10°, white border | 16 | 31 | 31 | 59 |

The CNN tied the simpler baseline on first choice with extended edges. White padding introduced a visible boundary against shaded paper and both methods struggled. We added the extended-edge comparison after seeing that failure. The next experiment should measure border artifacts in the threshold mask. These ranking counts cover only enrolled synthetic families. They do not measure real writers or forgeries.

The [training script](training/demo_weights.py) used 48 generated families, six samples each, seed 3401 and seven CPU epochs. To train a separate copy run `python -B -m training.demo_weights my-demo.npz` outside published artifacts. The shipped loader checks the bundled file's SHA-256. The benchmark uses seed 3402 and 20 new enrolled families with five references and five queries each. Ten other families supply five unknown queries each. It ranks normalized family means using cosine similarity. Both tilted conditions reuse the same queries with alternating +10° and −10° rotation. We ran this on Linux with PyTorch 2.16.0+cpu. Results may vary with library versions.

### Can the demo distinguish unfamiliar marks?

For each condition we compared the best gallery score of 100 enrolled queries against the best score of 50 queries from ten families absent from the gallery. Open-set ROC-AUC measures their separation, giving ties half credit. A known query can score highly even if the wrong profile wins. These results do not set a decision threshold.

| Condition | Shape AUC | CNN AUC |
| --- | ---: | ---: |
| Original | 0.9748 | 0.9960 |
| Tilted 10°, extended edges | 0.6826 | 0.6596 |
| Tilted 10°, white border | 0.4870 | 0.5154 |

The same families recur across conditions. White borders bring both methods near chance. See the [raw validation procedure](STUDIO-NOTES.md#raw-validation-after-cleanup) for the separate private model.

Run `Check-Release.cmd` on Windows to print the PyTorch version, run the unit suite, reproduce the benchmark and smoke-test the private checkpoint if available. The optional [held-out evaluation](START-HERE.md) requires separate test data and is never run automatically.

## Read lettering in Studio 3.4

[Setup and limits](START-HERE.md#reading-a-legible-name-without-a-profile) · Transcribe a word on the device and review the spelling before looking up public articles. A readable name does not authenticate a signer.

## Google Lens mode

Open `quillpair/lens.html` in Chrome or run `Start-Lens.cmd` to open the local editor in your default browser. No Playwright installation is needed for this path. Use a permitted public or fictional sample. Select the crop and review it. Right-click the preview in Chrome and choose **Search with Google Lens** if available. [Google's image search instructions](https://support.google.com/websearch/answer/1325808?hl=en) also explain manual upload. Google receives the shared crop and connection information. A similar image cannot prove authorship.

**Optional experimental handoff** · Review [Google's terms](https://policies.google.com/terms?hl=en) and applicable machine-readable instructions before using automation. Only use it when permitted. Google restricts automated access that conflicts with these instructions. The helper uses a changing website interface and can fail without notice. It has no guarantee of authorization or availability.

Install `python -m pip install -r requirements-lens.txt` and run `Start-Lens.cmd --automated` with Chrome or Edge. After approval, the helper tries to fill Google's upload control. Keep the editor open. Closing it closes the results tab. The helper does not scrape results or save them to Studio. If the page changes, use the manual option above. Do not bypass service restrictions.

## Try it in a minute

Download [the fictional demo](docs/index.html) using GitHub’s Download raw file button and open it locally. You can compare six pairs without signing in, installing Python or sharing a file. The demo uses a shape baseline. Studio uses a separately trained CNN.

![Studio comparing a fictional mark with a saved profile in a temporary vault](docs/studio.png)

**Feedback wanted** · When you reveal a score, is it clear what you can conclude from it? Which result should Studio leave unresolved? Please use fictional examples in [feedback](https://github.com/tanyajainn/Quillpair/issues/new).

## How it works

```mermaid
flowchart TD
  Q[Selected crop] --> G[Grayscale and stroke analysis]
  W[Approved Wikimedia images] --> G
  G --> T{Thin or uncertain?}
  T --> |Yes| P[Preserve original]
  T --> |No| I{Significant impulse noise?}
  I --> |No| P
  I --> |Yes| M[3 × 3 median filter]
  P --> N[Threshold, crop and normalize]
  M --> N
  N --> E[Shared spatial CNN]
  E --> R[Compare embeddings and check pixel fingerprints]
  R --> A[A · Registered profiles]
  R --> B[B · Published image copies]
  R --> C[C · Recurring unknowns]
  A --> H[Human review]
  B --> H
  C --> H
  H --> S[Confirmed links in encrypted storage]
  Q --> |Separate approval| L[Google Lens in browser]
```

The four convolution blocks learn local patterns. Each uses batch normalization, ReLU and max pooling. Global pooling and a linear layer produce 128 values. A centered 4 × 8 grid adds 4,096 spatial features. L2 normalization lets us compare vector directions. A high similarity cannot establish identity. The web search sends an approved crop to Google separately. It never sends CNN vectors to Google.

[Studio guide](START-HERE.md) · [Discord companion](connect/README.md) · [Security](SECURITY.md) · [MIT license](LICENSE)

## Windows setup


```powershell
py -3.11 -m venv "$HOME\.venvs\quillpair"
& "$HOME\.venvs\quillpair\Scripts\Activate.ps1"
python -m pip install -r requirements.txt -r requirements-studio.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip check
python -B -m unittest discover -s tests
```

Tests use temporary data. The full personal workspace requires a trusted V2 checkpoint. Private weights, training images and vaults stay outside this repository. See [the importer](training/import_mendeley_v2.py) and [the trainer](training/train_v2.py) for the local data layout. For a different training run use the following command with its actual path.

```powershell
python -B -m quillpair.studio.server --checkpoint "C:\path\to\best_model.pt"
```


### Interpreting test counts

Run `python -B -m quillpair.evaluation.verify_release` after installing PyTorch. The [CPU verification workflow](.github/workflows/cnn.yml) runs this check on pushes and pull requests, followed by the public benchmark. Check [GitHub Actions](https://github.com/tanyajainn/Quillpair/actions) for the outcome on your commit.

Plain discovery without PyTorch can show three skipped entries. Two are entire modules covering four public model tests and five spatial tests. The third is the training-path test. **All ten checks must pass** for release verification. Missing PyTorch, missing required tests and unexpected skips fail verification. Only the optional local Tesseract OCR test may skip. The public run tests the bundled synthetic model and temporary checkpoints. It does not require or validate the private checkpoint.
