# ChurnShield: telecom retention targeting

ChurnShield ranks synthetic telecom customers for a retention call. The cost assumptions are 600 EGP per missed churner and 60 EGP per unnecessary call.

## Result

The selected model is **random_forest_tuned**. On 2,000 test customers, PR-AUC (average precision) is **0.5060**, compared with **0.2710** for a constant-score baseline on the same test rows. At threshold 0.09, the policy calls 1,827 customers, with precision 29.2% and recall 98.5%.

Test PR-AUC exceeds the constant-score test baseline by **+0.2350**. The policy costs **82,380 EGP**. Calling nobody costs 325,200 EGP and calling everyone costs 87,480 EGP on the same rows. The saving against the cheaper reference is **5,100 EGP**.

The capacity policy uses a cutoff chosen on validation data. Its test list can contain a different number of customers than the validation target.

## Run locally

Run these commands from the repository root, in this order. The first trains the models and writes the evidence, the second explains the frozen model, and the third rebuilds the reports from the evidence.

On macOS or Linux

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.run_all
python -m src.explain
python -m src.report_numbers
python -m src.report_numbers --check
~~~

On Windows PowerShell

~~~powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m src.run_all
.venv\Scripts\python.exe -m src.explain
.venv\Scripts\python.exe -m src.report_numbers
.venv\Scripts\python.exe -m src.report_numbers --check
~~~

The pipeline generates the data if it is missing, trains the models, writes evidence and figures, and the last step refreshes the reports. A GitHub Actions workflow runs the same commands on Linux.

The full run took 1.9 minutes on one core, inside the brief's 15-minute budget. The committed evidence was produced with Python 3.10.12 on Linux; an earlier run on Windows with Python 3.11.9 gave the same metrics to four decimals, and only the fit times differ. The seed is 42.

## Data and method

The generated table has 10,000 customers and a churn rate of 27.1%. The training, validation and test splits contain 6,000, 2,000 and 2,000 rows, with churn rates of 27.08%, 27.05% and 27.10%. 0 customer ids are shared between the splits. The age group is excluded from model features and retained for fairness checks. The split check is saved in `outputs/split_check.txt`.

Candidates use the same 5 stratified training folds. Preprocessing is fitted inside each fold. Thresholds use out-of-fold training probabilities, calibration is checked on a held-out part of validation, and the test set is scored after selection.

## Candidate comparison

| Model | Weighting | CV PR-AUC mean ± SD | CV ROC-AUC mean ± SD | Fit time (s) |
| --- | --- | --- | --- | --- |
| baseline_prior | plain | 0.2708 ± 0.0000 | 0.5000 ± 0.0000 | 0.01 |
| logistic | plain | 0.5086 ± 0.0275 | 0.7208 ± 0.0125 | 0.01 |
| random_forest | plain | 0.5038 ± 0.0221 | 0.7162 ± 0.0161 | 0.96 |
| lightgbm | plain | 0.4695 ± 0.0265 | 0.6889 ± 0.0137 | 0.55 |
| baseline_prior | class_weight | 0.2708 ± 0.0000 | 0.5000 ± 0.0000 | 0.01 |
| logistic | class_weight | 0.5036 ± 0.0275 | 0.7208 ± 0.0120 | 0.01 |
| random_forest | class_weight | 0.5026 ± 0.0239 | 0.7163 ± 0.0165 | 1.00 |
| lightgbm | class_weight | 0.4667 ± 0.0256 | 0.6848 ± 0.0138 | 0.54 |

## Retention call list

`retention_call_list.csv` holds the 1,827 test customers scored at or above the chosen threshold of 0.09, sorted by churn probability, with the plan, contract and tenure the manager needs to prepare the call.

## Files

| File | Purpose |
| --- | --- |
| `PLAN.md` | Original project plan |
| `data_card.md` | Synthetic data and generation rule |
| `model_selection_report.md` | Question, comparison, cost, calibration, fairness, segments and limitations |
| `error_analysis_notes.md` | Exploratory segment results and missed customers |
| `retention_call_list.csv` | Test customers at or above the chosen threshold, sorted by probability |
| `ai_review_log.md` | Review of assistant suggestions |
| `EXPLAIN_YOUR_WORK.md` | Written explanation of the work, its decisions and its limits |
| `src/run_all.py` | End-to-end pipeline: data, comparison, tuning, cost, test, fairness |
| `src/explain.py` | Permutation importance and SHAP for the frozen model |
| `src/report_numbers.py` | Generates and checks the reports |
| `outputs/` | Evidence used by the reports, including `split_check.txt` |
| `figures/` | Calibration and explanation plots |

The reports are generated from `outputs/`. Edit the generator to change their wording. The check compares each complete document with its generated version and exits with an error if any differs.

## Limits

These are synthetic customers and assumed costs. The policy has not been tested in a live retention campaign. Age is excluded from the features, but other features may act as proxies. Review the fairness and segment results before using a policy.
