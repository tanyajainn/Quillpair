# QuillPair Studio 0.3

An experimental local workspace for comparing permitted signature samples and keeping track of human-reviewed links. This snapshot builds on tanyajainn/Quillpair at ee26c56. Your repository and saved model are untouched.

## Start on Tanya's laptop

1. Extract the entire ZIP to a fresh folder under Development. Keep the existing repository and QuillPairData as they are.
2. Double-click Start-QuillPair.cmd. It uses your existing quillpair virtual environment. It installs the extra packages from requirements-studio.txt into that environment if imports are missing. Initial package installation requires internet. Keep the terminal open.
3. Look for **Siamese CNN / epoch 7**. The launcher looks for the specific run 20261230_035558 under your home folder in QuillPairData/checkpoints. It opens a separate shape-only sandbox if that checkpoint is missing. If the browser does not open, use the private URL printed by the launcher. Never share the URL.
4. Choose a unique passphrase of at least 12 characters. Use a password manager. There is no recovery. Keep one tab open. Lock the vault before walking away. Exit with Ctrl+C in the terminal.

## First walkthrough

1. In Compare, click A1, Compare signature, Save unknown. This creates an anonymous group. No names are required.
2. Select Compare again, A2, Compare signature. The comparison shows cosine similarity against the group average alongside the nearest saved image. A1 and A2 are intentionally related generated drawings. Confirm the link for this demonstration. Use independent evidence for real assignments.
3. In Collection, expand View document links. Assign a fictional name such as Sky Quinn, organization and location. Lock and reopen to see persistence. Remove a sample to undo a mistaken link. Delete a group to remove its active record.
4. Compare B1. Choose New profile to enroll a different alias. Never infer identity from a high score. Selecting a candidate makes no change until you confirm.
5. To use your own permitted image, choose a file or drop one on the canvas. Drag a tight rectangle over one mark. On a whole page, selecting a region is essential. The raw image is decoded in your browser. Only the chosen crop goes to the loopback app. Reset clears the current comparison.
6. Research works in two modes. To test retrieval, compare the included examples/test_signature.png and select Research then Try local demo. One catalog entry repeats that mark. The catalog is external to the personal vault. For public context, crop an institution heading and use Read selected text locally. Tesseract with English data is optional and must be on PATH or in the usual Program Files directory. If absent, enter a public organization or place manually. Copy only a public clue into the exact-text field and approve it. A Google results tab or Wikipedia search contacts that provider. Do not include personal details. You can manually save a verified source URL in Notes.
7. Learning & log shows the internal comparison between a profile centroid and an optional local ridge classifier. Two named profiles with at least three distinct confirmed marks each enable the check. A cold start with fewer examples uses the group averages. Scores are not calibrated probabilities.

## Run from PowerShell

With the existing environment active and the extracted folder as the working directory, the equivalent commands are

~~~powershell
python -m pip install -r requirements-studio.txt
python -B -m unittest discover -s tests -v
python -B -m quillpair.studio.server --checkpoint "$HOME\QuillPairData\checkpoints\20261230_035558\best_model.pt"
~~~

For the shape-only sandbox, omit --checkpoint. The local server binds to 127.0.0.1 port 48731. Stop an earlier instance before starting another. A clean Python environment also needs requirements.txt. Install torch separately for CNN inference. Training and existing evaluation scripts require PyTorch, scikit-learn and matplotlib. The original evaluation script targets one specific run.

## Integrate with the existing checkout

After trying the standalone build, copy only the following new paths into the same relative locations in the existing checkout. Review for conflicts first. No source replacement is required.

- quillpair/studio/ including static assets and demo.json
- tests/test_studio.py
- requirements-studio.txt
- Start-QuillPair.cmd
- START-HERE.md and STUDIO-NOTES.md

Run the unit tests again. Never add the SQLite vault, passphrases, checkpoints, raw documents or private catalog data to Git. The provided example files contain synthetic marks only.
