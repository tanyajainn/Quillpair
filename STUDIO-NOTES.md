# What can a signature comparison tell us?

The hardest case is a writer missing from the collection. Even then, one candidate always ranks first. QuillPair shows evidence for a person to inspect and leaves linking to the reviewer.

## Data and protocol

These are development results reported from the original local experiments. The import retained 11,048 images in 406 writer folders from 12,600 files across 420 folders. The importer screened for duplicates, cross-folder conflicts and unexpected counts. Folder labels serve as writer labels. Their correctness is an assumption.

| Split | Writers | Images | Purpose |
| --- | ---: | ---: | --- |
| Training | 325 | 8,843 | Fit the encoder |
| Validation | 41 | 1,093 | Choose the model and review rule |
| Test | 40 | 1,112 | Reserved for the fixed evaluation |

## Experiments

1. On 596,778 validation pairs, the synthetic model reached ROC-AUC 0.6270 and approximate equal error rate 40.83%. Training on real images reduced that error rate to 11.62% and raised ROC-AUC to 0.9540. Pair verification asks whether two marks have the same label.
2. In the identification experiment, 40 validation writers were divided into four folds across five rotations. Each trial enrolled 30 writers with five references each and withheld ten as unknowns. The highest ranking centroid identified 74.14% of known queries with V2. Hard-negative fine-tuning dropped this to 68.00%, 67.06% and 66.26% over three epochs. We kept the V2 epoch 7 checkpoint.
3. Adding a centered 4 × 8 feature grid to the global embedding produced 4,224 values. Scaling the normalized grid by 0.5 before final normalization raised known top-1 to 80.61% and open-set ROC-AUC from 0.79459 to 0.82221. The 2 × 2 alternative achieved higher AUC (0.83151) but fewer correct suggestions at the selected risk target.

## Review policy and earlier calibration

Require cosine similarity of at least 0.936268 and a lead of at least 0.0175 over the runner-up. Studio also checks reference counts. Exact normalized repeats are handled separately.

| Validation outcome | Percentage | Denominator |
| --- | ---: | --- |
| Correct suggestion | 27.83% | Known queries |
| Wrong suggestion | 0.46% | Known queries |
| No suggestion | 71.71% | Known queries |
| Unknown accepted | 0.99% | Unknown queries |

Repeated queries share writers and images. These percentages were tuned on validation. They do not measure web search, forgery detection, account ownership or performance on a new population. A bigger gallery may increase false matches. The static demo uses a simpler shape representation and has no calibrated threshold.

## Reproduction

Inspect training/import_mendeley_v2.py for the expected local archive and labels. Use only data you have permission to process. Run training.train_v2 as a module and record the checkpoint hash. Historical experiments in quillpair/evaluation use specific run directories. Adjust those paths for a reproduction. The current feature definition is in quillpair/studio/spatial.py.

For an untouched test split follow [the final evaluation instructions](START-HERE.md). Record the run once and retain the aggregate report outside Git. No held-out performance claim is made here.

## Adaptive cleanup

Studio uses a preliminary Otsu mask to estimate whether a 3 × 3 neighborhood fits inside the ink. A connected narrow segment of at least eight pixels can veto filtering. The actual image stays unchanged during this check. A median filter runs only with enough isolated outliers. The thresholds are experimental. A thin line or a mixed-width signature can preserve background noise too.

A saved normalized fingerprint takes priority when the original processing matches a vault entry. Existing vaults, weights and stored vectors are left intact. Imported training masks and historical validation numbers stay frozen. If a newly filtered image differs from a stored one, inspect the preview before linking.

Run `python -B -m unittest discover -s tests -p test_cleanup.py` for regression checks. A separate development run used the fixture from tests/test_cleanup.py, 50 seeds from 0 through 49 per stroke width and 2.5% black plus 2.5% white impulse assignments.

| Width | Filtered out of 50 | Mean original ink retained | Mean pixel error reduction |
| --- | ---: | ---: | ---: |
| 1 px | 0 | 97.67% | 0% |
| 2 px | 0 | 97.46% | 0% |
| 3 px | 0 | 97.47% | 0% |
| 4 px | 45 | 97.98% | 87.04% |
| 5 px | 50 | 98.31% | 96.67% |
| 7 px | 50 | 98.87% | 96.63% |

Ink retention includes damage caused by the injected noise itself. These measurements describe one synthetic stroke pattern. They do not measure recognition accuracy or web coverage.

## Raw validation after cleanup

The Windows run of the [paired evaluator](quillpair/evaluation/cleanup_validation.py) at commit `7e3b092` used the original grayscale scans. Of 1,093 validation scans, 1,045 followed the thin-stroke branch and 48 the clean branch. Neither pipeline rejected an input. The median filter ran zero times and zero normalized masks changed. Of the original 41 writers, 40 had enough samples for ranking (1,089 scans). This is evidence of preservation on these scans only. See the [full before and after table](README.md#real-signature-validation-after-adaptive-cleanup).

All five metric deltas were 0.00 percentage points. The current run accepted 55 of 5,445 unknown queries (1.01%) both times. The earlier 0.99% calibration estimate above is a separate measurement. Comparing those two percentages would not isolate cleanup. The [stroke experiment](#adaptive-cleanup) measures pixel changes on synthetic noise, a different outcome.

On the original Windows machine keep the trusted source ZIP under Downloads, the imported validation split in QuillPairData/real/mendeley-v1 and the V2 epoch 7 checkpoint in its existing location. Use the original import environment with rarfile and 7-Zip. Run from the repository root.

```powershell
& "$HOME\.venvs\quillpair\Scripts\python.exe" -B -u -m quillpair.evaluation.cleanup_validation
```

The importer temporarily unpacks archive contents on local disk. Only validation rows are selected for scoring. The runner checks 1,093 records from 41 writers and compares accepted unfiltered masks with the frozen originals. It reports input rejections separately and uses the same samples accepted by both paths for recognition. Both references and queries are processed under each condition. No prior vault fingerprints or learned ranking are used. The experiment isolates filtering for full scans and does not test manual crop selection.

Every manifest scan must be present. Only writers with at least six usable paired scans enter either ranking run. Five scans enroll a writer and at least one remains for querying. The report lists exclusions and distinguishes sparse source records from losses during screening. Counts for input rejections and changed masks cover all available pairs before writer filtering. Recognition metrics apply only to the eligible subset.

Five seeded rotations each split the same eligible writers into four groups. Each group takes one turn as unknown. With 40 eligible writers this leaves 30 enrolled writers with five references each. Score and gap stay fixed. Compare the two columns from the same run. The historical 30-writer validation used a different protocol. Repeated queries are correlated. If no masks change, the paired results should agree. Keep the aggregate report at ~/QuillPairData/reports/cleanup-validation.json outside Git. A rerun replaces this validation report. The final held-out report is separate.
