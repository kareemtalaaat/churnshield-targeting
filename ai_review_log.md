# AI review log

The suggestions below were recorded in the original project. The review uses the current code and generated evidence. The results in the reports come from the pipeline.

| Suggestion | Review | Evidence |
| --- | --- | --- |
| Lead with accuracy | Reject. A majority-class prediction can appear accurate while finding no churners. | `outputs/model_comparison.csv` and `outputs/test_metrics.json` |
| Choose the threshold by F1 | Reject for this decision. The two error costs differ. | `outputs/threshold_scan.csv` |
| Scale before splitting | Reject. Fit preprocessing within each training fold. | `src/models.py` |
| Include age in the model | Reject. Keep age for the fairness audit. | `src/data.py` and `outputs/fairness_by_age.csv` |
| Choose the threshold on validation | Reject. The threshold uses out-of-fold training scores. | `src/run_all.py` |
| Report recall at the cost threshold | Accept with context. The share of customers called also matters. | `outputs/test_metrics.json` and `outputs/capacity_analysis.csv` |
| Apply isotonic calibration | Accept only when the held-out Brier score improves. | `outputs/report_context.json` |
| Bootstrap recall over all segment rows | Reject. Recall is calculated among actual churners, and the bootstrap uses that denominator. | `src/evaluate.py` and `outputs/segment_errors.csv` |
| Compare tree contributions with the raw margin | Accept for the raw-margin contributions used here. The units must match. | `outputs/shap_units.json` |

The data is synthetic. Suggestions were checked against the code and outputs.
