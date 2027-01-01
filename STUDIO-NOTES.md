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

## Review policy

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
