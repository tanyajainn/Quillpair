# QuillPair Studio 3.4 · Review build

Compare a handwritten mark with permitted examples, check public references and record where the same mark appears again. QuillPair runs on one computer. A match is a lead for review. Even identical pixels can come from a copied image.

| Workspace | What happens |
| --- | --- |
| A · Profiles | Select a single signature, compare it locally, then confirm any association with a record. |
| B · Discovery | Approve a public reference download and compare locally. Catalogs can supply LinkedIn or GitHub links. A signature alone cannot establish an account owner. |
| C · Memory | Save an unnamed group, log repeated marks and correct earlier links. Only confirmed examples inform local learning. |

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

The CNN tied the simpler baseline on first choice with extended edges. White padding introduced a visible boundary against shaded paper and both methods struggled. We added the extended-edge comparison after seeing that failure. The next experiment should measure border artifacts in the threshold mask. These tests use only enrolled synthetic families and say nothing about real writers, forgeries or unknown rejection.

The [training script](training/demo_weights.py) used 48 generated families, six samples each, seed 3401 and seven CPU epochs. To train a separate copy run `python -B -m training.demo_weights my-demo.npz` outside published artifacts. The shipped loader checks the bundled file's SHA-256. The benchmark uses seed 3402 and 20 new families with five references and five queries each. It ranks normalized family means using cosine similarity. Both tilted conditions reuse the same queries with alternating +10° and −10° rotation. We ran this on Linux with PyTorch 2.16.0+cpu. Results may vary with library versions.

Run `Check-Release.cmd` on Windows to print the PyTorch version, run the unit suite, reproduce the benchmark and smoke-test the private checkpoint if available. The optional [held-out evaluation](START-HERE.md) requires separate test data and is never run automatically.

## Read lettering in Studio 3.4

[Setup and limits](START-HERE.md#reading-a-legible-name-without-a-profile) · Transcribe a word on the device and review the spelling before looking up public articles. A readable name does not authenticate a signer.

## Google Lens mode

Run `python -m pip install -r requirements-lens.txt` in your QuillPair Python environment, then `.\Start-Lens.cmd` on Windows. Chrome or Edge must be installed. This mode opens a separate editor without a vault, checkpoint or saved profile. Paste, drop or select an image. Drag a rectangle, review the preview and explicitly approve sharing it. Only then does the helper try to populate Google's image search upload control. Google receives the crop and connection information. The helper neither scrapes results nor saves them to Studio. Keep the editor open while viewing Google. Closing the editor also closes the results tab.

Google may require consent or change its interface. In Chrome, right-click the preview and choose **Search with Google Lens** if available. Studio also offers this manual preview directly on Compare in online mode. Chrome's own Lens functionality is external to QuillPair. Review results on the source website. A similar image alone cannot establish who signed a document or who owns an account.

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

**Adaptive cleanup** · See [the stroke test](STUDIO-NOTES.md#adaptive-cleanup). The original trained weights are unchanged. The historical validation below predates this cleanup change.

**Validation** · With 30 enrolled writers, the correct profile ranked first for 80.61% of known queries. After the stricter review rule, 27.83% received a correct suggestion and 71.71% received none. See [experiment notes](STUDIO-NOTES.md) for the errors, split and limits.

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
