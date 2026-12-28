# ChurnShield: model selection report

## 1. The decision, and what a mistake costs

NileConnect's retention team can call a limited number of customers each week. The decision is which
customers to call. The two mistakes are priced by Finance: a churner nobody calls costs **600 EGP** in
lost margin, a call to someone who would have stayed costs **60 EGP**. That ten-to-one ratio, not
accuracy, decides the cutoff, and it is the only place the business enters the model.

The data is synthetic (see `data_card.md`) and the prices are assumptions; both limits are repeated
in section 9.

## 2. The table and the split

10,000 customers, churn rate **25.4%**.
The split is drawn once, stratified, with seed 42:
train 6,000 at rate=25.433%, validation 2,000 at rate=25.450%, test 2,000 at rate=25.450%. The split check
(`outputs/split_check.txt`) counts zero shared customer ids and is regenerated on every run.

`age_group` never enters the model matrix. The feature list is fixed in `src/features.py`: tenure in
months and in three bands, monthly charges, data usage, support calls, late payments and the noise
column, contract as an ordered code, plan type as a dummy and the three non-Cairo regions as dummies.
The encoding is a fixed mapping rather than something fitted on the rows, so it cannot leak; the only
fitted preprocessing is the scaler inside the logistic pipeline.

## 3. The candidates

| Model | CV PR-AUC | SD | CV ROC-AUC | Fit seconds |
| --- | --- | --- | --- | --- |
| baseline_stratified | 0.2527 | 0.0025 | 0.4954 | 0.00 |
| logistic_elasticnet | 0.3876 | 0.0209 | 0.6759 | 0.01 |
| random_forest | 0.3719 | 0.0179 | 0.6543 | 1.08 |
| extra_trees | 0.3634 | 0.0228 | 0.6366 | 0.76 |
| lightgbm | 0.3635 | 0.0286 | 0.6461 | 0.26 |

The baseline is a stratified dummy, which is the honest floor for a 25% positive class. The brief
asks for a baseline, a logistic regression, a random forest and a boosted model; extremely
randomised trees were added as a fifth because the churn rule is additive with a noisy segment, and a
forest of fully split trees handles that differently from a forest of pruned ones.

## 4. Handling a one-in-four positive class

Three treatments were compared on the same folds: nothing, class weights set to the cost ratio
(600/60 = 10), random undersampling of the majority class to a 1:2 ratio, and random oversampling to
the same ratio.

| Model | Treatment | CV PR-AUC | Mean out-of-fold probability |
| --- | --- | --- | --- |
| logistic_elasticnet | none | 0.3876 | 0.254 |
| logistic_elasticnet | class_weight | 0.3870 | 0.476 |
| logistic_elasticnet | undersample | 0.3851 | 0.327 |
| logistic_elasticnet | oversample | 0.3862 | 0.327 |
| lightgbm | none | 0.3635 | 0.251 |
| lightgbm | class_weight | 0.3615 | 0.631 |
| lightgbm | undersample | 0.3625 | 0.323 |
| lightgbm | oversample | 0.3617 | 0.303 |

| Model | Best treatment | Best CV PR-AUC | Gain over plain | Inside one fold SD? |
| --- | --- | --- | --- | --- |
| lightgbm | none | 0.3635 | 0.0000 | yes |
| logistic_elasticnet | none | 0.3876 | 0.0000 | yes |

The decision rule was fixed before the table was read: a treatment is only adopted if it beats the
plain run by more than one fold's standard deviation, because resampling changes the probability
scale and a rank-only gain is not worth the extra moving part. Where the gain is inside the noise,
the plain run stays.

## 5. Tuning, and how the winner was chosen

The two families that can be tuned were searched on the training folds only, scored by average
precision; the grids are in `outputs/tuning_search_space.json`.

| Candidate | CV PR-AUC | SD |
| --- | --- | --- |
| lightgbm_tuned | 0.3688 | 0.0189 |
| logistic_elasticnet_tuned | 0.3872 | 0.0210 |

| A | B | Mean fold difference | Folds favouring A | Inside fold noise? |
| --- | --- | --- | --- | --- |
| lightgbm_tuned | logistic_elasticnet_tuned | -0.0184 | 0 of 5 | no |

Selection rule, fixed in advance: the higher cross-validated PR-AUC wins unless the gap is smaller
than the fold-to-fold spread, in which case the simpler model wins the tie. The outcome:
**logistic elasticnet**, because logistic_elasticnet leads the other tuned candidate by 0.0184 PR-AUC, wider than the 0.0087 standard deviation of their paired fold-by-fold differences. The frozen parameters are in
`outputs/selection.json`, and for the boosted model the tree count was chosen by early stopping on
the validation rows.

## 6. The cutoff: the cost threshold, and the capacity view beside it

A call is worth making when the churn probability exceeds the break-even point,
**0.0909** = 60 / (600 + 60). With a churn rate of
**25.4%** that threshold sits far below almost every customer's
probability, and the out-of-fold cost curve puts its minimum at the threshold that calls **5,608 of 6,000** training rows. The
honest reading is not "the model found a tight segment", it is "at these two prices the campaign
should go to almost everyone".

The rule is therefore the cost threshold itself: **0.1000**, taken from
the out-of-fold cost curve, and the call list follows it. Beside it, because the retention team can
work only a fixed number of calls, the same ranking is also cut at the score of the
600-th riskiest validation customer, **0.313**. That
capacity cut is a second view of one ranking, reported with its own precision, recall and cost so a
manager with a weekly call budget can read the campaign they can actually run. Resampling the
out-of-fold rows 300 times put the cost-optimal cutoff at
0.09 to 0.12: the
cutoff has an interval, and the ranking is what the model contributes.

| Price of a missed churner | Break-even probability | Cost-optimal cutoff | Calls |
| --- | --- | --- | --- |
| 300 EGP | 0.1667 | 0.17 | 4,356 |
| 600 EGP | 0.0909 | 0.10 | 5,608 |
| 1,200 EGP | 0.0476 | 0.08 | 5,833 |

If Finance's price is wrong by a third the break-even point moves, and with it the cost-optimal
cutoff. The ranking does not move, which is why the call list is a ranking with a budget rather than
a single probability cut.

## 7. The one look at the test rows

The rule is scored once at the cost threshold, and the 600-call capacity view
is scored beside it against the only fair comparison for a smaller campaign: the same number of
customers picked at random.

| Calls | Who | Precision | Recall | Cost |
| --- | --- | --- | --- | --- |
| 600 | ranked list | 38.7% | 45.6% | 188,280 EGP |
| 600 | random pick | n/a | 30.0% (26.7% to 33.2%) | 240,747 EGP |

| Metric | Value |
| --- | --- |
| PR-AUC | 0.3998 |
| PR-AUC of a constant score | 0.2545 |
| ROC-AUC | 0.6692 |
| Recall at the budget | 98.0% |
| Precision at the budget | 26.4% |
| Customers called | 1,888 of 2,000 |
| Missed churners | 10 |
| Wasted calls | 1,389 |
| Cost at the budget | 89,340 EGP |
| Cost of calling everybody | 89,460 EGP |
| Cost of calling nobody | 305,400 EGP |
| Cost-optimal rule on the test rows | 89,340 EGP |

A flat 0.5 threshold, the number people reach for when they have no cost model, would flag
63 of the test customers and cost 287,400 EGP on these rows, against
89,340 EGP at the cutoff the prices choose. Read the first table as the rule and the
second as the campaign: at these prices the cost-optimal threshold calls almost everyone, and the
model cannot save money by being clever about *whom* to call. What it can do is find the churners inside the calls the team can actually make, and the
capacity table shows how much better it is at that than a random list of the same length. One test
split, one seed: a direction, not a promise.

## 8. Calibration, and what the probabilities mean

Calibration is judged on the validation rows, which the fit never saw, because the test rows are
spent. Overall the mean predicted probability is
0.254 against an observed rate of
0.255, with a Brier score of
0.1749.

| Contract | Rows | Mean predicted | Observed | Brier |
| --- | --- | --- | --- | --- |
| month-to-month | 1,049 | 0.294 | 0.314 | 0.2002 |
| one-year | 585 | 0.226 | 0.197 | 0.1545 |
| two-year | 366 | 0.183 | 0.178 | 0.1348 |
| all | 2,000 | 0.254 | 0.255 | 0.1749 |

`figures/reliability_diagram.png` draws the same check bin by bin. The probabilities are close enough to use as a ranking and as a cutoff; they are not accurate enough
to be read as the money a single customer is worth, which is why the policy is expressed as a list
and a cutoff rather than as an expected saving per customer.

## 9. What drives the score

Permutation importance on the test rows, scored by PR-AUC:

| Feature | Mean drop in PR-AUC | SD |
| --- | --- | --- |
| tenure_months | 0.0927 | 0.0106 |
| late_payments_6m | 0.0474 | 0.0047 |
| contract_ord | 0.0420 | 0.0046 |
| plan_postpaid | 0.0193 | 0.0079 |
| support_calls_90d | 0.0111 | 0.0100 |
| monthly_charges | 0.0041 | 0.0027 |
| tenure_band | 0.0011 | 0.0034 |
| data_usage_gb | 0.0005 | 0.0028 |
| region_Upper Egypt | 0.0001 | 0.0019 |
| region_Alexandria | 0.0000 | 0.0000 |

SHAP, mean absolute value on a sample of 1200 test rows:

| Feature | Mean absolute SHAP |
| --- | --- |
| tenure_months | 0.4529 |
| plan_postpaid | 0.2982 |
| contract_ord | 0.2302 |
| late_payments_6m | 0.1680 |
| support_calls_90d | 0.1310 |
| tenure_band | 0.0625 |
| random_noise | 0.0504 |
| monthly_charges | 0.0498 |
| data_usage_gb | 0.0402 |
| region_Upper Egypt | 0.0231 |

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
| 18-30 | 652 | 26.2% | 96.3% (94.9% to 97.7%) | 100.0% (100.0% to 100.0%) | 95.0% |
| 31-50 | 834 | 26.4% | 94.1% (92.4% to 95.9%) | 97.3% (95.0% to 99.1%) | 93.0% |
| 51+ | 514 | 23.0% | 92.4% (90.1% to 94.7%) | 96.6% (93.2% to 99.2%) | 91.2% |

Selection rates differ by **3.9%** of customers, the disparate
impact ratio is **0.96** and the recall gap is
**3.4%**. Age is not a feature; the gap is what the rest of the columns
carry. The intervals in the table are 95% bootstrap intervals over the test rows, and they overlap
more than the point estimates suggest.

## 11. Where the churners are in the ranked list

| Decile | Customers | Churn rate | Cumulative capture | Lift |
| --- | --- | --- | --- | --- |
| 1 | 200 | 46.5% | 18.3% | 1.83 |
| 2 | 200 | 38.5% | 33.4% | 1.51 |
| 3 | 200 | 31.0% | 45.6% | 1.22 |
| 4 | 200 | 35.5% | 59.5% | 1.39 |
| 5 | 200 | 24.5% | 69.2% | 0.96 |
| 6 | 200 | 21.0% | 77.4% | 0.83 |
| 7 | 200 | 17.5% | 84.3% | 0.69 |
| 8 | 200 | 16.5% | 90.8% | 0.65 |
| 9 | 200 | 14.0% | 96.3% | 0.55 |
| 10 | 200 | 9.5% | 100.0% | 0.37 |

## 12. Errors by segment

| Grouping | Segment | Customers | Churn rate | Error rate | Recall | AUC | Small? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| contract | one-year | 585 | 19.7% | 74.2% | 95.7% | 0.636 | no |
| contract | month-to-month | 1,049 | 31.4% | 67.1% | 99.7% | 0.672 | no |
| contract | two-year | 366 | 17.8% | 63.1% | 95.4% | 0.708 | no |
| plan type | postpaid | 862 | 19.8% | 68.6% | 95.3% | 0.745 | no |
| plan type | prepaid | 1,138 | 29.7% | 68.4% | 99.7% | 0.628 | no |
| region | Delta | 494 | 25.3% | 70.0% | 100.0% | 0.678 | no |
| region | Cairo | 808 | 23.6% | 69.9% | 97.9% | 0.679 | no |
| region | Upper Egypt | 288 | 28.1% | 66.0% | 95.1% | 0.698 | no |
| region | Alexandria | 410 | 27.3% | 65.4% | 99.1% | 0.707 | no |
| tenure band | 37-72 months | 1,025 | 18.1% | 70.1% | 95.2% | 0.672 | no |
| tenure band | 13-36 months | 645 | 30.1% | 69.6% | 100.0% | 0.643 | no |
| tenure band | 1-12 months | 330 | 39.1% | 60.9% | 100.0% | 0.607 | no |

The analysis runs on the validation predictions, so it is not scored on the rows the rule was finally
measured on. Three groupings are covered, one of them a binned numeric column (tenure in months). The
intervals are in `outputs/segment_errors_validation.csv`, and every segment under 150 customers is
flagged rather than read as a pattern. These are descriptive, not tests.

Two groups are worth reading carefully, for different reasons. The **prepaid** plan is the segment
the generator deliberately makes harder to rank, by scaling its log-odds and adding noise to them. The
**two-year contract** group is the lowest-churn group, because the rule subtracts for longer
contracts, and a low base rate leaves few positives; its AUC and recall sit at the bottom of the
table for that reason. Both are properties of the design, written down in `data_card.md` before the
model was fitted, not findings about customers.

## 13. The churners the rule misses

Every false negative in the test rows is in `outputs/test_predictions.csv`. At the operating
threshold there are **10** of them, out of 509 churners, and the five the rule is most
confident about are below. They are not a random sample of the churners: read the contract column.

| Customer | Probability | Plan | Contract | Tenure (months) | Support calls | Late payments | Monthly charge |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 478 | 0.059 | postpaid | two-year | 65 | 0 | 1 | 221 EGP |
| 2484 | 0.070 | postpaid | two-year | 58 | 1 | 0 | 213 EGP |
| 1682 | 0.071 | postpaid | two-year | 56 | 1 | 0 | 224 EGP |
| 8264 | 0.073 | postpaid | two-year | 66 | 1 | 2 | 192 EGP |
| 7713 | 0.082 | postpaid | two-year | 51 | 1 | 0 | 277 EGP |

The pattern is the one the segment table points at. These are long-tenure, two-year postpaid
customers, the group the generator makes stickiest, so the rule gives them a low probability and the
ones who leave anyway are the misses. Two readings are possible and the data cannot separate them:
the rule is right for the group and these are the small random component the generator adds, or the
additive rule cannot see something about long-tenure customers that a tree on the same columns might.
What it does say is that a campaign built only on the ranked list will systematically skip
loyal-looking customers who leave, so the retention team should keep a small outbound check on
long-tenure two-year accounts instead of treating the list as the whole answer.

## 14. Limits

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
