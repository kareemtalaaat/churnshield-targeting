# AI review log

Every suggestion the assistant made for this version was checked against the repository before it was
used. This file records what was proposed, what was tested, and what happened.

**What was shared:** the brief's requirements, the column list and the design of the previous version.
No real customer data was involved, because none exists: the table is generated.

| # | Suggestion | What was done with it | Evidence |
| --- | --- | --- | --- |
| 1 | Give the generator a silent-churn share so the model has a ceiling that comes from the data | **Accepted.** 10% of customers are redrawn at a constant rate, and the ceiling is stated in `data_card.md`, `model_selection_report.md` and `README.md` | `data_card.md`, section 13 of the report |
| 2 | Put a step in the outage effect and make the price rise interact with short tenure | **Accepted.** The outage step is at 240 minutes and the price shock applies inside 18 months; both are in the generator's rule and both appear at the top of the permutation table | `outputs/permutation_importance.csv` |
| 3 | Oversample the minority class with SMOTE before fitting | **Rejected after testing.** Random oversampling to 1:2 gained 0.0012 PR-AUC for LightGBM and 0.0003 for the logistic, both inside one fold's standard deviation, and it changes the probability scale for nothing | `outputs/imbalance_experiment.csv`, `outputs/imbalance_decision.csv` |
| 4 | Weight the classes by the cost ratio, 10 to 1 | **Rejected after testing.** Class weights moved the LightGBM mean out-of-fold probability from 0.255 to 0.608 without improving the ranking, which would have broken the calibration section | `outputs/imbalance_experiment.csv` |
| 5 | Tune the random forest and keep the tree model as the winner | **Not adopted.** The random forest reached 0.4865 cross-validated PR-AUC against 0.5126 for the elastic-net logistic on the same folds, and the tuned pair were 0.0114 apart inside a 0.0263 fold spread, so the tie rule gave the logistic | `outputs/model_comparison.csv`, `outputs/tuned_candidates.csv`, `outputs/model_paired_comparison.csv` |
| 6 | Report accuracy as the headline number | **Rejected.** With a 25% positive class, accuracy rewards calling nobody; the report leads with recall at a fixed call budget and PR-AUC against a constant score | `outputs/test_metrics.json` |
| 7 | Use the break-even probability itself as the cutoff | **Rejected as the decision, kept as the bound.** The break-even probability is 0.0909 and the churn rate is 25.7%, so the rule calls everybody; the report states that and switches the decision to a capacity budget | `outputs/threshold_summary.json`, `outputs/unconstrained_rule.json` |
| 8 | Add isotonic calibration on the validation rows | **Not used, because it was not needed.** The validation Brier score is reported per contract type and the probabilities are already close to the observed rates; recalibrating would add a moving part without a measured gain | `outputs/calibration_by_contract.csv` |

## What the log does not claim

The suggestions above are design proposals, not analysis. No number in the repository comes from the
assistant: every figure in the documents is generated from `outputs/` by `src/report_numbers.py`, and
`python -m src.report_numbers --check` fails if a document and the evidence disagree.
