# ChurnShield: telecom retention targeting

ChurnShield ranks synthetic telecom customers for a retention call. The cost assumptions are 600 EGP per missed churner and 60 EGP per unnecessary call.

## Result

The selected model is **random_forest_tuned**. On 2,000 test customers, PR-AUC (average precision) is **0.5060**, compared with **0.2710** for a constant-score baseline on the same test rows. At threshold 0.09, the policy calls 1,827 customers, with precision 29.2% and recall 98.5%.

Test PR-AUC exceeds the constant-score test baseline by **+0.2350**. The policy costs **82,380 EGP**. Calling nobody costs 325,200 EGP and calling everyone costs 87,480 EGP on the same rows. The saving against the cheaper reference is **5,100 EGP**.

The capacity policy uses a cutoff chosen on validation data. Its test list can contain a different number of customers than the validation target.

## Run locally

Run these commands from the repository root.

On macOS or Linux

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.run_all
python -m src.report_numbers --check
~~~

On Windows PowerShell

~~~powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m src.run_all
.venv\Scripts\python.exe -m src.report_numbers --check
~~~

The pipeline generates the data if it is missing, trains the models, writes evidence and figures, and refreshes the reports. A GitHub Actions workflow also runs the checks on Linux.

The recorded run used Python 3.11.9 on Windows. The seed was 42. Model timings and small numerical differences can vary by platform.

## Data and method

The generated table has 10,000 customers and a churn rate of 27.1%. The training, validation and test splits contain 6,000, 2,000 and 2,000 rows. The age group is excluded from model features and retained for fairness checks.

Candidates use the same 5 stratified training folds. Preprocessing is fitted inside each fold. Thresholds use out-of-fold training probabilities, calibration is checked on a held-out part of validation, and the test set is scored after selection.

## Candidate comparison

| Model | Weighting | CV PR-AUC mean ± SD | CV ROC-AUC mean ± SD | Fit time (s) |
| --- | --- | --- | --- | --- |
| baseline_prior | plain | 0.2708 ± 0.0000 | 0.5000 ± 0.0000 | 0.02 |
| logistic | plain | 0.5086 ± 0.0275 | 0.7208 ± 0.0125 | 0.03 |
| random_forest | plain | 0.5038 ± 0.0221 | 0.7162 ± 0.0161 | 0.95 |
| lightgbm | plain | 0.4695 ± 0.0265 | 0.6889 ± 0.0137 | 0.26 |
| baseline_prior | class_weight | 0.2708 ± 0.0000 | 0.5000 ± 0.0000 | 0.02 |
| logistic | class_weight | 0.5036 ± 0.0275 | 0.7208 ± 0.0120 | 0.03 |
| random_forest | class_weight | 0.5026 ± 0.0239 | 0.7163 ± 0.0165 | 0.91 |
| lightgbm | class_weight | 0.4667 ± 0.0256 | 0.6848 ± 0.0138 | 0.26 |

## Files

| File | Purpose |
| --- | --- |
| `PLAN.md` | Original project plan |
| `data_card.md` | Synthetic data and generation rule |
| `model_selection_report.md` | Comparison, cost, calibration and fairness |
| `error_analysis_notes.md` | Exploratory segment results and missed customers |
| `ai_review_log.md` | Review of assistant suggestions |
| `src/run_all.py` | End-to-end pipeline |
| `src/report_numbers.py` | Generates and checks the reports |
| `outputs/` | Evidence used by the reports |
| `figures/` | Calibration and explanation plots |

The reports are generated from `outputs/`. Edit the generator to change their wording. The check compares each complete document with its generated version and exits with an error if any differs.

## Limits

These are synthetic customers and assumed costs. The policy has not been tested in a live retention campaign. Age is excluded from the features, but other features may act as proxies. Review the fairness and segment results before using a policy.
