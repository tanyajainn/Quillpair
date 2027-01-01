# QuillPair Studio

Compare a handwritten mark with permitted examples, check public references and record where the same mark appears again. QuillPair runs on one computer. A match is a lead for review. Even identical pixels can come from a copied image.

| Workspace | What happens |
| --- | --- |
| A · Profiles | Select a single signature, compare it locally, then confirm any association with a record. |
| B · Discovery | Approve a public reference download and compare locally. Catalogs can supply LinkedIn or GitHub links. A signature alone cannot establish an account owner. |
| C · Memory | Save an unnamed group, log repeated marks and correct earlier links. Only confirmed examples inform local learning. |

## Run on Windows

From the repository root with the existing Python 3.11 environment and V2 checkpoint, run the following in PowerShell.

```powershell
& "$HOME\.venvs\quillpair\Scripts\Activate.ps1"
python -B -m unittest discover -s tests
.\Start-QuillPair.cmd
```

The launcher checks a temporary vault and opens your default browser. Use a unique passphrase stored in a password manager. Stop Studio with Ctrl+C. If startup fails, check the checkpoint path in [the launcher](Start-QuillPair.cmd). [Try a fictional example](START-HERE.md) before working with private material.

### New environment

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

## What the scores mean

The spatial model combines 128 global features with a 4 × 8 grid of 128 features per cell. In the reported validation experiment, the correct enrolled profile ranked first for 80.61% of known queries. The review rule also checks the similarity score and the lead over the next candidate.

| Validation outcome | Share |
| --- | ---: |
| Known query, correct candidate passed | 27.83% |
| Known query, wrong candidate passed | 0.46% |
| Known query, withheld | 71.71% |
| Unknown query, any candidate passed | 0.99% |

These results use the validation data that informed model selection and calibration. They do not establish a deployment error rate. The experiment used five references per profile. A small personal vault can behave differently. Do not use these scores for authentication, forgery verdicts or automated identity decisions.

## Security and recovery

- Studio listens on HTTP at 127.0.0.1 only. Keep it off shared networks, public tunnels and Discord. One browser profile shares a session across tabs. Lock before leaving your computer.
- The one-use startup ticket expires after two minutes. A signed HttpOnly cookie replaces it. Explicit lock and unlock rotate the browser session. The server locks the vault after ten minutes of inactivity.
- Network features use HTTPS. Providers can see the request and IP address. Review every search term and catalog URL. Keep private identifiers out of queries. Never paste launch URLs, keys or passphrases into tickets.
- The vault lives under `~/QuillPairData/studio-v25/<model fingerprint>/`. Each edit keeps one encrypted prior revision in `collection.sqlite3.previous`, which may contain deleted records. It cannot recover a lost passphrase.
- Stop Studio before copying the entire vault folder and matching checkpoint to separate protected storage. To restore a prior revision, preserve the current folder first, then copy the previous file as `collection.sqlite3` in a clean matching folder and reopen with the same model and password.
- Before updates, checkpoint tracked changes in Git and back up the vault separately. Review dependency changes, run `python -m pip check`, audit the installed environment with pip-audit and rerun tests. Keep private files out of commits.

See [engineering notes](STUDIO-NOTES.md) for assumptions and limitations. [MIT license](LICENSE).

## Studio 2.7

[Try the security watch and personal card](START-HERE.md#security-watch). Seven passive HTTP decoys return 404. Activity counters reset on restart. Discover can compare up to 120 public records per collection, subject to availability. Self-declared links on the personal card are kept separate from public results.

The dependency audit during development flagged Pillow 13.0.0 (CVE-2026-137940) with no listed fix at the time. Studio's upload route accepts PNG, JPEG and WebP. No use of the affected ImageMath operations was found in this checkout. Recheck dependencies before release.
