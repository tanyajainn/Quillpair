# QuillPair Studio 3.0 · Review build

Compare a handwritten mark with permitted examples, check public references and record where the same mark appears again. QuillPair runs on one computer. A match is a lead for review. Even identical pixels can come from a copied image.

| Workspace | What happens |
| --- | --- |
| A · Profiles | Select a single signature, compare it locally, then confirm any association with a record. |
| B · Discovery | Approve a public reference download and compare locally. Catalogs can supply LinkedIn or GitHub links. A signature alone cannot establish an account owner. |
| C · Memory | Save an unnamed group, log repeated marks and correct earlier links. Only confirmed examples inform local learning. |

## Try it in a minute

Download [the fictional demo](docs/index.html) using GitHub’s Download raw file button and open it locally. You can compare six pairs without signing in, installing Python or sharing a file. The demo uses a shape baseline. Studio uses a separately trained CNN.

![Studio comparing a fictional mark with a saved profile in a temporary vault](docs/studio.png)

**Feedback wanted** · When you reveal a score, is it clear what you can conclude from it? Which result should Studio leave unresolved? Please use fictional examples in [feedback](https://github.com/tanyajainn/Quillpair/issues/new).

## How it works

```mermaid
flowchart LR
  A[Selected crop] --> B[Local normalization]
  B --> C[Spatial CNN]
  C --> D[Rank candidates]
  E[Approved public references] --> C
  F[Unlocked local groups] --> D
  D --> G[Human review]
  G --> H[Save or correct a link]
  H --> F
```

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

Tests use temporary data. Studio requires a trusted V2 checkpoint. Weights, training images and vaults are separate from this repository. See [the importer](training/import_mendeley_v2.py) and [the trainer](training/train_v2.py) for the local data layout. For a different training run use the following command with its actual path.

```powershell
python -B -m quillpair.studio.server --checkpoint "C:\path\to\best_model.pt"
```
