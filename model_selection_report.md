# Model selection report

## Decision

The selected model is **random_forest_tuned**. On 2,000 test customers, PR-AUC (average precision) is **0.5060**, compared with **0.2710** for a constant-score baseline on the same test rows. At threshold 0.09, the policy calls 1,827 customers, with precision 29.2% and recall 98.5%.

Test PR-AUC exceeds the constant-score test baseline by **+0.2350**. The policy costs **82,380 EGP**. Calling nobody costs 325,200 EGP and calling everyone costs 87,480 EGP on the same rows. The saving against the cheaper reference is **5,100 EGP**.

## Protocol

The data is synthetic. The stratified split contains 6,000 training, 2,000 validation and 2,000 test customers. Preprocessing is fitted within the training folds. The comparison uses 5 folds. Model search uses training data, boosted early stopping uses validation, and the threshold is chosen from out-of-fold training scores.

## Comparison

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

Plain to weighted CV PR-AUC was baseline_prior 0.2708 to 0.2708; logistic 0.5086 to 0.5036; random_forest 0.5038 to 0.5026; lightgbm 0.4695 to 0.4667. Weighting can change score calibration as well as ranking, so the cost threshold is assessed separately.

Paired differences use the same folds. The spread is descriptive and does not establish statistical significance.

| Comparison | Mean difference | Fold SD | Minimum | Maximum |
| --- | --- | --- | --- | --- |
| logistic − random_forest | 0.0048 | 0.0083 | -0.0094 | 0.0126 |
| logistic − lightgbm | 0.0391 | 0.0114 | 0.0286 | 0.0524 |
| random_forest − lightgbm | 0.0343 | 0.0087 | 0.0221 | 0.0430 |

## Tuning and selection

| Candidate | CV PR-AUC | Parameters |
| --- | --- | --- |
| random_forest_tuned | 0.5120 | {"n_estimators": 300, "min_samples_leaf": 20, "max_features": "sqrt", "max_depth": 16} |
| logistic | 0.5086 | {} |
| lightgbm_tuned | 0.4928 | {"subsample": 0.9, "num_leaves": 15, "n_estimators": 300, "min_child_samples": 20, "learning_rate": 0.05, "colsample_bytree": 0.9} |

The highest candidate CV score was 0.5120 for random_forest_tuned. The forest score was 0.5120; the paired spread used by the tie rule was 0.0114. The selected model was **random_forest_tuned**, with CV PR-AUC 0.5120.

## Threshold and cost

The cost function is missed churners × 600 EGP plus false calls × 60 EGP. The sensitivity results use out-of-fold training rows.

| Miss cost | False-call cost | Threshold | Share called | Recall | OOF cost |
| --- | --- | --- | --- | --- | --- |
| 300 | 60 | 0.18 | 69.5% | 88.4% | 220,860 |
| 600 | 60 | 0.09 | 91.2% | 98.5% | 246,720 |
| 1,200 | 60 | 0.07 | 94.2% | 99.4% | 254,340 |

The capacity table uses validation scores. Its costs and counts refer to validation.

| Validation calls | Share | Precision | Recall | Cost (EGP) | Cutoff |
| --- | --- | --- | --- | --- | --- |
| 250 | 12.5% | 58.0% | 26.8% | 243,900 | 0.4206 |
| 500 | 25.0% | 48.8% | 45.1% | 193,560 | 0.3485 |
| 1000 | 50.0% | 39.9% | 73.8% | 121,260 | 0.2503 |
| 2000 | 100.0% | 27.1% | 100.0% | 87,540 | 0.0189 |
| 1798 | 89.9% | 29.5% | 98.2% | 82,020 | 0.0900 |

## Test result

| Metric | Test value |
| --- | --- |
| PR-AUC | 0.5060 |
| Baseline PR-AUC | 0.2710 |
| ROC-AUC | 0.7189 |
| Precision | 0.2923 |
| Recall | 0.9852 |
| TP / FP / FN / TN | 534 / 1293 / 8 / 165 |
| Policy cost (EGP) | 82,380 |
| Cost per customer (EGP) | 41.19 |
| Cost at threshold 0.50 | 262,860 |

Test PR-AUC exceeds the constant-score test baseline by **+0.2350**. The policy costs **82,380 EGP**. Calling nobody costs 325,200 EGP and calling everyone costs 87,480 EGP on the same rows. The saving against the cheaper reference is **5,100 EGP**.

The capacity cutoff of 0.3485 selected 531 test customers. Test precision was 49.3% and recall was 48.3%. The cutoff was chosen on validation data, so the test list need not have the same length.

## Calibration

On the held-out validation portion, the uncalibrated Brier score was 0.1716 and the isotonic score was 0.1727. Calibration applied: **False**. The fit and check portions contained 1,000 and 1,000 rows.

## Fairness

| Policy | Threshold | Age group | n | Base rate | Selection | TPR | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cost_optimal | 0.0900 | 18-30 | 627 | 0.255 | 0.959 | 0.975 | 0.953 |
| cost_optimal | 0.0900 | 31-50 | 903 | 0.298 | 0.907 | 0.993 | 0.871 |
| cost_optimal | 0.0900 | 51+ | 470 | 0.240 | 0.866 | 0.982 | 0.829 |
| capacity_500 | 0.3485 | 18-30 | 627 | 0.255 | 0.225 | 0.381 | 0.171 |
| capacity_500 | 0.3485 | 31-50 | 903 | 0.298 | 0.299 | 0.535 | 0.199 |
| capacity_500 | 0.3485 | 51+ | 470 | 0.240 | 0.255 | 0.504 | 0.176 |

| Policy | Threshold | Parity difference | Impact ratio | Opportunity difference |
| --- | --- | --- | --- | --- |
| cost_optimal | 0.0900 | 0.0926 | 0.9034 | 0.0176 |
| capacity_500 | 0.3485 | 0.0741 | 0.7521 | 0.1541 |

The age group is excluded from features. Selection and error gaps can still arise through other features. These summaries do not establish the cause of a gap.

At the capacity cutoff, TPR ranged from 0.381 for 18-30 (n=627) to 0.535 for 31-50 (n=903). The table includes each group's base rate.

## Explanations

The permutation table explains the scored model. SHAP plots explain lightgbm_tuned in log-odds. The maximum additivity gap was 0.0000000000000016 across 2,000 rows. The scored model was random_forest_tuned.

| Feature | PR-AUC drop | SD |
| --- | --- | --- |
| contract | 0.0981 | 0.0104 |
| plan_type | 0.0355 | 0.0065 |
| support_calls_90d | 0.0311 | 0.0055 |
| late_payments_6m | 0.0235 | 0.0057 |
| monthly_charges | 0.0229 | 0.0033 |
| tenure_months | 0.0203 | 0.0054 |
| data_usage_gb | 0.0085 | 0.0057 |
| region | 0.0067 | 0.0031 |
| random_noise | 0.0002 | 0.0018 |

## Limitations

The costs are planning assumptions. Results describe the synthetic generator and do not measure the effect of a retention offer. Segment findings are exploratory. The earlier submission already reported test results, so this rerun checks reproducibility and cannot provide a new blind test. A controlled campaign would be needed to measure actual retention impact.
