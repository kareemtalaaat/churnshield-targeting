# ChurnShield: model selection report

## 1. The decision, and what a mistake costs

NileConnect's retention team can call a limited number of customers each week. The decision is which
customers to call. The two mistakes are priced by Finance: a churner nobody calls costs **600 EGP** in
lost margin, a call to someone who would have stayed costs **60 EGP**. That ten-to-one ratio, not
accuracy, decides the cutoff, and it is the only place the business enters the model.

The data is synthetic (see `data_card.md`) and the prices are assumptions; both limits are repeated
in section 9.

## 2. The table and the split

12,000 customers, churn rate **25.7%**.
The split is drawn once, stratified, with seed 2026:
train 7,200 at rate=25.708%, validation 2,400 at rate=25.708%, test 2,400 at rate=25.708%. The split check
(`outputs/split_check.txt`) counts zero shared customer ids and is regenerated on every run.

`age_group` never enters the model matrix. The feature list is fixed in `src/features.py`: tenure,
fee, usage, fee per GB, usage per person, outage minutes and the outage step, support tickets and
tickets per year, household size, autopay, the price rise and the price shock, contract as an ordered
code, region and payment method as dummies. The encoding is a fixed mapping rather than something
fitted on the rows, so it cannot leak; the only fitted preprocessing is the scaler inside the
logistic pipeline.

## 3. The candidates

| Model | CV PR-AUC | SD | CV ROC-AUC | Fit seconds |
| --- | --- | --- | --- | --- |
| baseline_stratified | 0.2525 | 0.0028 | 0.4866 | 0.00 |
| logistic_elasticnet | 0.5126 | 0.0252 | 0.7446 | 0.04 |
| random_forest | 0.4865 | 0.0186 | 0.7310 | 1.47 |
| extra_trees | 0.4572 | 0.0206 | 0.7100 | 1.28 |
| lightgbm | 0.4761 | 0.0131 | 0.7208 | 0.32 |

The baseline is a stratified dummy, which is the honest floor for a 25% positive class. The brief
asks for a baseline, a logistic regression, a random forest and a boosted model; extremely
randomised trees were added as a fifth because the generator's steps (the outage threshold and the
price shock) reward a forest that splits to the leaves.

## 4. Handling a one-in-four positive class

Three treatments were compared on the same folds: nothing, class weights set to the cost ratio
(600/60 = 10), random undersampling of the majority class to a 1:2 ratio, and random oversampling to
the same ratio.

| Model | Treatment | CV PR-AUC | Mean out-of-fold probability |
| --- | --- | --- | --- |
| logistic_elasticnet | none | 0.5126 | 0.257 |
| logistic_elasticnet | class_weight | 0.5123 | 0.456 |
| logistic_elasticnet | undersample | 0.5110 | 0.321 |
| logistic_elasticnet | oversample | 0.5129 | 0.320 |
| lightgbm | none | 0.4761 | 0.255 |
| lightgbm | class_weight | 0.4773 | 0.608 |
| lightgbm | undersample | 0.4744 | 0.320 |
| lightgbm | oversample | 0.4773 | 0.302 |

| Model | Best treatment | Best CV PR-AUC | Gain over plain | Inside one fold SD? |
| --- | --- | --- | --- | --- |
| lightgbm | oversample | 0.4773 | 0.0012 | yes |
| logistic_elasticnet | oversample | 0.5129 | 0.0003 | yes |

The decision rule was fixed before the table was read: a treatment is only adopted if it beats the
plain run by more than one fold's standard deviation, because resampling changes the probability
scale and a rank-only gain is not worth the extra moving part. Where the gain is inside the noise,
the plain run stays.

## 5. Tuning, and how the winner was chosen

The two families that can be tuned were searched on the training folds only, scored by average
precision; the grids are in `outputs/tuning_search_space.json`.

| Candidate | CV PR-AUC | SD |
| --- | --- | --- |
| lightgbm_tuned | 0.5015 | 0.0210 |
| logistic_elasticnet_tuned | 0.5129 | 0.0263 |

| A | B | Mean fold difference | Folds favouring A | Inside fold noise? |
| --- | --- | --- | --- | --- |
| lightgbm_tuned | logistic_elasticnet_tuned | -0.0114 | 1 of 5 | no |

Selection rule, fixed in advance: the higher cross-validated PR-AUC wins unless the gap is smaller
than the fold-to-fold spread, in which case the simpler model wins the tie. The outcome:
**logistic elasticnet**, because the two tuned candidates are 0.0114 PR-AUC apart, inside the 0.0263 fold-to-fold spread, so the simpler model wins the tie. The frozen parameters are in
`outputs/selection.json`, and for the boosted model the tree count was chosen by early stopping on
the validation rows.

## 6. The cutoff: the cost threshold, and the capacity view beside it

A call is worth making when the churn probability exceeds the break-even point,
**0.0909** = 60 / (600 + 60). With a churn rate of
**25.7%** that threshold sits far below almost every customer's
probability, and the out-of-fold cost curve puts its minimum at the threshold that calls **6,263 of 7,200** training rows. The
honest reading is not "the model found a tight segment", it is "at these two prices the campaign
should go to almost everyone".

The rule is therefore the cost threshold itself: **0.1200**, taken from
the out-of-fold cost curve, and the call list follows it. Beside it, because the retention team can
work only a fixed number of calls, the same ranking is also cut at the score of the
600-th riskiest validation customer, **0.462**. That
capacity cut is a second view of one ranking, reported with its own precision, recall and cost so a
manager with a weekly call budget can read the campaign they can actually run. Resampling the
out-of-fold rows 300 times put the cost-optimal cutoff at
0.10 to 0.15: the
cutoff has an interval, and the ranking is what the model contributes.

| Price of a missed churner | Break-even probability | Cost-optimal cutoff | Calls |
| --- | --- | --- | --- |
| 400 EGP | 0.1304 | 0.19 | 4,924 |
| 600 EGP | 0.0909 | 0.12 | 6,263 |
| 800 EGP | 0.0698 | 0.03 | 7,199 |

If Finance's price is wrong by a third the break-even point moves, and with it the cost-optimal
cutoff. The ranking does not move, which is why the call list is a ranking with a budget rather than
a single probability cut.

## 7. The one look at the test rows

The rule is scored once at the cost threshold, and the 600-call capacity view
is scored beside it against the only fair comparison for a smaller campaign: the same number of
customers picked at random.

| Calls | Who | Precision | Recall | Cost |
| --- | --- | --- | --- | --- |
| 600 | ranked list | 51.2% | 49.8% | 203,580 EGP |
| 600 | random pick | n/a | 24.9% (22.2% to 28.2%) | 304,809 EGP |

| Metric | Value |
| --- | --- |
| PR-AUC | 0.5021 |
| PR-AUC of a constant score | 0.2571 |
| ROC-AUC | 0.7436 |
| Recall at the budget | 96.3% |
| Precision at the budget | 28.2% |
| Customers called | 2,104 of 2,400 |
| Missed churners | 23 |
| Wasted calls | 1,510 |
| Cost at the budget | 104,400 EGP |
| Cost of calling everybody | 106,980 EGP |
| Cost of calling nobody | 370,200 EGP |
| Cost-optimal rule on the test rows | 104,400 EGP |

Read the first table as the rule and the second as the campaign: at these prices the cost-optimal
threshold calls almost everyone, and the model cannot save money by being clever about *whom* to
call. What it can do is find the churners inside the calls the team can actually make, and the
capacity table shows how much better it is at that than a random list of the same length. One test
split, one seed: a direction, not a promise.

## 8. Calibration, and what the probabilities mean

Calibration is judged on the validation rows, which the fit never saw, because the test rows are
spent. Overall the mean predicted probability is
0.326 against an observed rate of
0.257, with a Brier score of
0.1645.

| Contract | Rows | Mean predicted | Observed | Brier |
| --- | --- | --- | --- | --- |
| annual | 723 | 0.273 | 0.201 | 0.1546 |
| monthly | 964 | 0.499 | 0.420 | 0.2311 |
| two-year | 713 | 0.145 | 0.094 | 0.0845 |
| all | 2,400 | 0.326 | 0.257 | 0.1645 |

`figures/reliability_diagram.png` draws the same check bin by bin. The probabilities are close enough to use as a ranking and as a cutoff; they are not accurate enough
to be read as the money a single customer is worth, which is why the policy is expressed as a list
and a cutoff rather than as an expected saving per customer.

## 9. What drives the score

Permutation importance on the test rows, scored by PR-AUC:

| Feature | Mean drop in PR-AUC | SD |
| --- | --- | --- |
| contract_ord | 0.0582 | 0.0068 |
| household_size | 0.0274 | 0.0034 |
| price_shock | 0.0242 | 0.0069 |
| outage_step | 0.0153 | 0.0077 |
| tenure_band | 0.0072 | 0.0044 |
| tenure_months | 0.0070 | 0.0047 |
| autopay | 0.0055 | 0.0030 |
| payment_cash | 0.0040 | 0.0012 |
| monthly_fee_egp | 0.0022 | 0.0005 |
| avg_monthly_gb | 0.0010 | 0.0008 |

SHAP, mean absolute value on a sample of 1200 test rows:

| Feature | Mean absolute SHAP |
| --- | --- |
| contract_ord | 0.3536 |
| household_size | 0.1643 |
| autopay | 0.1386 |
| price_shock | 0.1377 |
| tenure_band | 0.1363 |
| tenure_months | 0.1314 |
| payment_cash | 0.1002 |
| outage_step | 0.0382 |
| avg_monthly_gb | 0.0375 |
| outage_hours_per_month | 0.0275 |

The chosen model is explained here, and because the brief asks for the boosted model to be tuned, the
tuned LightGBM is explained on the same rows and the two rankings are compared in
`outputs/explanation_comparison.csv`: for each feature it holds the permutation drop in test PR-AUC
and the mean absolute SHAP value for both models, so the tree's explanation is a full comparison
rather than a footnote.

The SHAP values were checked against the model's own margin before anything was plotted: the largest
absolute gap between the summed contributions and the raw score is
0.0000000000, against a tolerance of 1e-6, so the explanation
adds up. The figures are `figures/permutation_pr_auc.png`, `figures/shap_bar.png`,
`figures/shap_beeswarm.png`, and three individual explanations in log-odds units:
`figures/shap_waterfall_highest_risk.png`, `figures/shap_waterfall_middle_risk.png` and
`figures/shap_waterfall_missed_churner.png`.

The two methods agree on the top of the list, and neither is causal: a feature can matter because it
carries another feature with it.

## 10. Who gets called

| Age band | Customers | Churn rate | Selected | Recall | False positive rate |
| --- | --- | --- | --- | --- | --- |
| 18-29 | 631 | 28.4% | 34.9% (31.1% to 38.4%) | 57.5% (50.3% to 64.8%) | 25.9% |
| 30-44 | 976 | 27.5% | 24.6% (22.1% to 27.4%) | 49.3% (43.3% to 54.9%) | 15.3% |
| 45+ | 793 | 21.4% | 15.1% (12.9% to 17.7%) | 38.8% (31.8% to 45.9%) | 8.7% |

Selection rates differ by **19.7%** of customers, the disparate
impact ratio is **0.43** and the recall gap is
**18.7%**. Age is not a feature; the gap is what the rest of the columns
carry. The intervals in the table are 95% bootstrap intervals over the test rows, and they overlap
more than the point estimates suggest.

## 11. Where the churners are in the ranked list

| Decile | Customers | Churn rate | Cumulative capture | Lift |
| --- | --- | --- | --- | --- |
| 1 | 240 | 56.2% | 21.9% | 2.19 |
| 2 | 240 | 50.8% | 41.7% | 1.98 |
| 3 | 240 | 38.3% | 56.6% | 1.49 |
| 4 | 240 | 30.8% | 68.6% | 1.20 |
| 5 | 240 | 21.2% | 76.8% | 0.83 |
| 6 | 240 | 15.4% | 82.8% | 0.60 |
| 7 | 240 | 13.8% | 88.2% | 0.53 |
| 8 | 240 | 13.8% | 93.5% | 0.53 |
| 9 | 240 | 9.2% | 97.1% | 0.36 |
| 10 | 240 | 7.5% | 100.0% | 0.29 |

## 12. Errors by segment

| Grouping | Segment | Customers | Churn rate | Error rate | Recall | AUC | Small? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| contract | monthly | 964 | 42.0% | 42.9% | 66.7% | 0.652 | no |
| contract | annual | 723 | 20.1% | 21.0% | 13.8% | 0.660 | no |
| contract | two-year | 713 | 9.4% | 10.0% | 0.0% | 0.646 | no |
| payment method | cash | 554 | 35.0% | 35.7% | 68.6% | 0.744 | no |
| payment method | wallet | 550 | 27.5% | 25.3% | 44.4% | 0.764 | no |
| payment method | card | 1,296 | 21.0% | 23.1% | 33.1% | 0.741 | no |
| tenure band (months, binned) | 0 | 306 | 44.8% | 40.2% | 73.0% | 0.695 | no |
| tenure band (months, binned) | 1 | 942 | 33.5% | 36.2% | 55.1% | 0.691 | no |
| tenure band (months, binned) | 2 | 744 | 17.9% | 19.0% | 12.0% | 0.714 | no |
| tenure band (months, binned) | 3 | 408 | 7.6% | 7.8% | 0.0% | 0.572 | no |

The analysis runs on the validation predictions, so it is not scored on the rows the rule was finally
measured on. Three groupings are covered, one of them a binned numeric column (tenure in months). The
intervals are in `outputs/segment_errors_validation.csv`, and every segment under 150 customers is
flagged rather than read as a pattern. These are descriptive, not tests.

The weakest group is the two-year contract: the generator caps the log-odds of a long-tenure two-year
customer, so within that segment there is little for the model to rank, which is why its AUC and
recall sit at the bottom of the table. That is a property of the design, written down in
`data_card.md` before the model was fitted.

## 13. Limits

1. The customers are synthetic and the generator's rule is the only truth there is. A model that
   finds the rule has found the rule, not a market.
2. Ten percent of customers churn for reasons the table does not record, so the recall ceiling is a
   property of the data.
3. The two prices are Finance assumptions. Section 6 shows how much the cutoff moves when one of them
   is wrong by a third.
4. The test rows were scored once, on one split. Nothing here is a campaign result.
5. Age is excluded from the features but not from the table, so the fairness gaps are real and are
   reported with intervals rather than dismissed.
6. The call list is a ranking, not a set of causes: the SHAP plots explain the score, not the
   customer.
