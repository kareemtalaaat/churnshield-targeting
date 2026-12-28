# ChurnShield: the brief's requirements as a checklist

Written from `c3-t10-ip6-churnshield-telecom-retention-targeting.pdf` before any code was written,
so the build can be walked against the specification rather than against memory. Every line is a
requirement the brief states. The status column is filled in before a hand-in, with the evidence.

## The data (functional requirements 1 to 4)

| # | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| 1 | A generator script creates **10,000** customers with **seed 42** |  |  |
| 1a | Columns: `customer_id`, `age_group` (18-30, 31-50, 51+), `region` (Cairo, Alexandria, Delta, Upper Egypt), `plan_type` (prepaid, postpaid), `contract` (month-to-month, one-year, two-year), `tenure_months` (1 to 72), `monthly_charges` (EGP), `data_usage_gb`, `support_calls_90d`, `late_payments_6m`, `random_noise` (pure noise), `churn` (0 or 1) |  |  |
| 2 | The churn label comes from a documented rule: risk rises with month-to-month contracts, support calls, late payments and monthly charges, and falls with tenure and longer contracts; the overall churn rate is between 15% and 30% |  |  |
| 3 | Three design choices in the data card: age_group has different base rates and is correlated with plan_type or data usage (a proxy is possible); age_group is never a model feature; one segment (prepaid) has a weaker or noisier signal |  |  |
| 4 | One stratified split: train 60%, validation 20%, test 20%, fixed seed; age_group and the original categorical columns kept beside each split |  |  |

## The model (functional requirements 5 to 10)

| # | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| 5 | Baseline, scaled logistic regression, random forest and LightGBM (or XGBoost) on the same 5 stratified folds of the training set, with all preprocessing inside the cross-validation |  |  |
| 6 | Class imbalance handled with class weights or resampling inside each fold, and compared with a plain model in the report |  |  |
| 7 | The boosted model tuned with a cross-validated randomized search on the training set, with the tree count chosen by early stopping on the validation set |  |  |
| 8 | Calibration measured with a reliability diagram and the Brier score; a calibration method applied only if it improves them, fitted without touching the test set |  |  |
| 9 | The threshold chosen by minimising expected cost (600 per missed churner, 60 per unnecessary contact) on out-of-fold training predictions, with a sensitivity check at 300 and at 1200 |  |  |
| 10 | The frozen model evaluated once on the test set: PR-AUC, ROC-AUC, precision, recall, confusion matrix, expected cost |  |  |

## The reading of the model (functional requirements 11 to 14)

| # | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| 11 | Permutation importance on the test set, SHAP with a tree explainer, bar plot, beeswarm plot and waterfall plots for three different customers |  |  |
| 12 | Fairness by age_group: per-group n, base rate, selection rate, TPR, FPR, plus demographic parity difference, disparate impact ratio and equal opportunity difference |  |  |
| 13 | Segment error analysis on the validation predictions: n, churn rate, error rate, recall, precision for region, contract and a binned tenure column, with bootstrap 95% intervals |  |  |
| 14 | A retention call list CSV from the test set, and a discussion of at least five false negatives |  |  |

## Non-functional

| # | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| N1 | Fixed seeds everywhere, a pinned `requirements.txt`, and a README with the exact commands, including environment activation |  |  |
| N2 | No leakage: scaling, fitted encoding, resampling and calibration inside training folds only; the test set never chooses a model, a parameter or a threshold |  |  |
| N3 | One operating rule used for the call list, the fairness table and the segment tables |  |  |

## Deliverables (the brief's eight)

| # | File | Status |
| --- | --- | --- |
| D1 | `README.md` |  |
| D2 | `requirements.txt` |  |
| D3 | `data_card.md` |  |
| D4 | `model_selection_report.md` |  |
| D5 | `error_analysis_notes.md` |  |
| D6 | `ai_review_log.md` |  |
| D7 | `retention_call_list.csv` |  |
| D8 | `figures/` with every figure the report references |  |

## Figures the brief names

| # | Figure | Status |
| --- | --- | --- |
| F1 | Reliability diagram (uncalibrated, and calibrated if used) |  |
| F2 | Permutation importance on the test set, with `random_noise` near zero |  |
| F3 | SHAP bar plot |  |
| F4 | SHAP beeswarm plot |  |
| F5 | Three SHAP waterfall plots, for three different flagged customers |  |
| F6 | Cost curve on out-of-fold predictions with the chosen threshold marked |  |

## Commands the README must carry

| # | Requirement | Status |
| --- | --- | --- |
| C1 | Environment creation and activation, then `pip install -r requirements.txt` |  |
| C2 | One command that rebuilds the table, the models, the outputs and the documents |  |
| C3 | The drift check command, reading the CSVs rather than fixed text |  |

## Walk before hand-in (28 Dec)

Every row was checked against the files on disk after the rebuild, not against memory.

| # | Met? | Evidence |
| --- | --- | --- |
| 1 | met | `python -m src.generate_data` prints `10,000 customers, seed 42`; `data/customers.csv` has 10,000 rows; `src/config.py` sets `SEED = 42` and `N_CUSTOMERS = 10_000` |
| 1a | met | The column list in `data/customers.csv` is exactly the brief's twelve columns, in the brief's order |
| 2 | met | `src/generate_data.py` `CHURN_RULE`; observed churn rate 25.4%, inside the 15% to 30% band; the rule text in `data_card.md` is generated from `CHURN_RULE` |
| 3 | met | Age to plan-type table in `data_card.md` (75% / 55% / 40% prepaid); `age_group` excluded in `src/features.py` with an assertion; prepaid log-odds scaled by 0.55 with added noise, and the plan-type row of `outputs/segment_errors_validation.csv` shows the effect |
| 4 | met | `outputs/split_check.txt`, 60/20/20 stratified, seed 42, `age_group` and the categorical columns kept on every split |
| 5 | met | `outputs/model_comparison.csv`: five candidates on the same five stratified folds, preprocessing inside the pipeline |
| 6 | met | `outputs/imbalance_experiment.csv` and `imbalance_decision.csv`, and section 4 of the report |
| 7 | met | `outputs/tuned_candidates.csv` for the randomized search; `outputs/selection.json` records `trees: 41` from early stopping on the validation rows |
| 8 | met | `figures/reliability_diagram.png`, Brier score in `outputs/calibration_val.csv`, and the decision stated in section 8 |
| 9 | met | `outputs/threshold_scan.csv` on out-of-fold rows; `outputs/cost_sensitivity.csv` at 300, 600 and 1200; the flat-0.5 cost is in section 7 |
| 10 | met | `outputs/test_metrics.json`: PR-AUC, ROC-AUC, precision, recall, confusion matrix, expected cost |
| 11 | met with a deviation | Permutation importance and SHAP bar, beeswarm and three waterfalls exist (`figures/`). The frozen model is the logistic elasticnet, so the chosen model is explained with the linear explainer; the tree explainer is used on the tuned LightGBM in `outputs/explanation_comparison.csv`. The brief assumes the boosted model wins; it did not, and the report says so |
| 12 | met | `outputs/fairness_by_age.csv` and `fairness_gaps.json`: selection-rate gap 3.9 points, disparate impact ratio 0.96, recall gap 3.4 points, false-positive-rate gap 3.8 points |
| 13 | met | `outputs/segment_errors_validation.csv` for region, contract, plan type and named tenure bands, with bootstrap intervals and small segments flagged |
| 14 | met | `retention_call_list.csv` (1,888 test customers at the 0.10 cutoff) and section 13 with five named false negatives |
| N1 | met | `requirements.txt` pinned; README carries the venv creation, the activation line for both platforms, the install and the run command |
| N2 | met | Preprocessing, resampling and calibration inside folds; the test rows scored once at the frozen threshold |
| N3 | met | One rule (the cost threshold) drives the call list, the fairness table and the segment tables; the capacity view is a separate secondary table |
| D1-D8 | met | All eight present at the repo root, `figures/` holds eleven PNGs |
| F1-F6 | met | Reliability diagram, permutation importance with `random_noise` at -0.0004, SHAP bar, beeswarm, three waterfalls for flagged customers 1761, 442 and 303, and the cost curve with the chosen threshold marked |
| C1-C3 | met | README commands; `python -m src.report_numbers --check` regenerates every document from `outputs/` and fails on any drift |
