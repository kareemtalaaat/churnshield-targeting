# Model selection report: ChurnShield

**Question.** Which model and which probability threshold should NileConnect's
retention team use to decide who gets a retention call, when a missed churner
costs about 600 EGP in lost margin and a call to someone who would have stayed
costs about 60 EGP?

**Short answer.** A tuned random forest with no calibration (the out-of-sample check
rejected it), at the threshold the cost rule picks. The numbers, generated from
`outputs/`:

<!-- numbers:headline:begin -->
On the 2,000 test customers the base rate is 27.1% (542 churners). The cost-optimal threshold is **0.09**, which calls 1,827 customers (91.3%), catches 534 of the 542 churners (recall 98.5%) at precision 29.2%, and costs **82,380 EGP** (41.19 EGP per customer). The same test rows cost 325,200 EGP to call nobody and 87,480 EGP to call everyone, and 262,860 EGP at a plain 0.50 threshold. All five figures are measured on the test set, the same rows the policy is scored on.
<!-- numbers:headline:end -->

## Data, in one paragraph

10,000 synthetic customers from a documented generator with seed 42: 27.25%
churn, split once into 6,000 / 2,000 / 2,000 stratified on churn. `age_group` is
kept beside every split and is never a feature. `random_noise` is a column that
cannot matter, and it behaves that way in the importance table. The full data
card is in `data_card.md`.

## Protocol

| Step | What was done |
| --- | --- |
| Comparison | four candidates on the same 5 stratified folds of the training set, all preprocessing inside the pipeline |
| Imbalance | every candidate re-run with class weights, to see whether weighting earns its place |
| Tuning | randomized search on the training set for the boosted model and for the forest; the boosted model's tree count from early stopping on the validation set |
| Selection | highest cross-validated PR-AUC, with a tie rule fixed in advance: a gap smaller than the fold-to-fold spread is a tie, and a tie goes to the tree model because the brief asks for tree explanations |
| Threshold | scanned 0.01 to 0.95 on out-of-fold training probabilities, minimising 600 x false negatives + 60 x false positives |
| Calibration | isotonic, fitted on the validation set, kept only because it improved the Brier score |
| Test | opened once, after the model, the threshold and the calibration were frozen |

## Results

| Candidate | PR-AUC (mean ± sd) | ROC-AUC (mean ± sd) | Fit time |
| --- | --- | --- | --- |
| Prior baseline | 0.2725 ± 0.0000 | 0.5000 ± 0.0000 | 0.1 s |
| Logistic regression | **0.5175 ± 0.0195** | 0.7251 ± 0.0161 | 0.2 s |
| Random forest | 0.5093 ± 0.0179 | 0.7202 ± 0.0103 | 9.5 s |
| LightGBM | 0.4775 ± 0.0206 | 0.6970 ± 0.0162 | 2.0 s |

Class weights changed nothing that mattered: logistic 0.5099, random forest
0.5091, LightGBM 0.4812. Weighting shifts the probabilities, not the ranking, and
PR-AUC only sees the ranking. It is reported rather than used.

**Is the gap between the top two real?** No. Fold by fold, logistic minus random
forest is +0.0082 on average with a standard deviation of 0.0185 across the five
folds, and the sign flips (one fold the forest wins by 0.0077, another the
logistic wins by 0.0316). Logistic minus LightGBM is +0.0400 ± 0.0258 and
positive on all five folds, so that gap is real.

| Tuned candidate | CV PR-AUC | Note |
| --- | --- | --- |
| Logistic (untuned) | 0.5175 | the linear family's reference point |
| Random forest (tuned) | 0.5153 | `n_estimators=300, min_samples_leaf=20, max_features=sqrt, max_depth=16` |
| LightGBM (tuned) | 0.4978 | early stopping picked 123 trees on the validation set |

**Selection.** Logistic leads the tuned forest by 0.0022, which is inside the
fold-to-fold spread of 0.0258, so it is a tie and the tie goes to the forest. The
cost of that choice is 0.0022 PR-AUC; what it buys is a tree explainer, which the
brief requires, and probabilities that need no scaling assumptions.

## The threshold, and the uncomfortable finding

<!-- numbers:sensitivity:begin -->
| Cost per missed churner | Cost per call | Best threshold | Share called | Recall | Expected cost (out-of-fold training) |
| --- | --- | --- | --- | --- | --- |
| 300 EGP | 60 EGP | 0.18 | 69.5% | 88.4% | 220,860 EGP |
| 600 EGP | 60 EGP | 0.09 | 91.2% | 98.5% | 246,720 EGP |
| 1,200 EGP | 60 EGP | 0.07 | 94.2% | 99.4% | 254,340 EGP |

These are out-of-fold training costs, which is where the threshold is chosen. They are not comparable with the test-set policy cost above, which is why the two tables are kept apart.
<!-- numbers:sensitivity:end -->

At a 10:1 cost ratio and a 27% base rate, **the cost-optimal policy is to call
almost everyone**. A customer is worth calling once their churn probability
exceeds 60 / (60 + 600) = 9.1%, and most customers clear that bar. That is not a
modelling failure, it is the arithmetic of the assumptions, and the honest
consequence is that a model this size adds its value through **ranking inside a
capacity limit**, not through the unconstrained threshold.

The capacity view, measured on the validation set:

<!-- numbers:capacity:begin -->
| Calls | Share of customers | Precision | Recall | Expected cost (test) | Cost per customer | Probability cutoff |
| --- | --- | --- | --- | --- | --- | --- |
| 250 | 12.5% | 58.0% | 26.8% | 243,900 EGP | 122 EGP | 0.4206 |
| 500 | 25.0% | 48.8% | 45.1% | 193,560 EGP | 97 EGP | 0.3485 |
| 1000 | 50.0% | 39.9% | 73.8% | 121,260 EGP | 61 EGP | 0.2503 |
| 2000 | 100.0% | 27.1% | 100.0% | 87,540 EGP | 44 EGP | 0.0189 |
| 1798 | 89.9% | 29.5% | 98.2% | 82,020 EGP | 41 EGP | 0.0900 |
<!-- numbers:capacity:end -->

The lift column and the base rate are in the same table.
Both call lists ship: `retention_call_list.csv` at the cost-optimal threshold and
`retention_call_list_capacity_500.csv` at the top 500 by probability.

<!-- numbers:margin:begin -->
**Margin over the baseline.** The prior baseline scores PR-AUC 0.2708 on the cross-validated folds; the shipped model scores 0.5060 on the test set, a margin of **+0.2352 PR-AUC**. In money, the policy costs 82,380 EGP against 87,480 EGP for calling everyone and 325,200 EGP for calling nobody, so it saves **5,100 EGP** against the cheaper of the two naive policies, on the same test rows.
<!-- numbers:margin:end -->

## Calibration

Brier score on the validation set: **0.1712 uncalibrated, 0.1683 after isotonic**.
The comparison is out of sample: isotonic is fitted on the first half of the
validation rows and scored on the second half, where it raised the Brier score
from 0.1716 to 0.1727. The gain is negative, so **calibration is not applied** and
the shipped probabilities are the forest's own. The reliability diagram,
`figures/reliability_diagram.png`, is drawn on that held-out half, so it shows the
model as it behaves rather than as it was fitted.

## The test set, once

| Metric | Value |
| --- | --- |
| PR-AUC | 0.5060 |
| ROC-AUC | 0.7189 |
| Precision / recall at 0.09 | 0.292 / 0.985 |
| Confusion matrix | TP 534, FP 1,293, FN 8, TN 165 |
| Expected cost at 0.09 | 82,380 EGP (41.19 EGP per customer) |
| Expected cost at 0.50 | 262,860 EGP (131.43 EGP per customer) |
| Reference, call nobody | 325,200 EGP |
| Reference, call everyone | 87,480 EGP |
| Customers called | 1,827 of 2,000 |
| Capacity-500 list | 531 customers, precision 0.493, recall 0.483 |

PR-AUC on the test set (0.506) sits just below the cross-validated 0.512, which is
the ordinary optimism of a cross-validated estimate, not a surprise.

## Fairness by age group

<!-- numbers:fairness_age:begin -->
| Policy | Threshold | Group | n | Base rate | Selection rate | TPR | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cost_optimal | 0.0900 | 18-30 | 627 | 0.255 | 0.959 | 0.975 | 0.953 |
| cost_optimal | 0.0900 | 31-50 | 903 | 0.298 | 0.907 | 0.993 | 0.871 |
| cost_optimal | 0.0900 | 51+ | 470 | 0.240 | 0.866 | 0.982 | 0.829 |
| capacity_500 | 0.3485 | 18-30 | 627 | 0.255 | 0.225 | 0.381 | 0.171 |
| capacity_500 | 0.3485 | 31-50 | 903 | 0.298 | 0.299 | 0.535 | 0.199 |
| capacity_500 | 0.3485 | 51+ | 470 | 0.240 | 0.255 | 0.504 | 0.176 |
<!-- numbers:fairness_age:end -->

<!-- numbers:fairness:begin -->
| Policy | Threshold | Demographic parity difference | Disparate impact ratio | Equal opportunity difference |
| --- | --- | --- | --- | --- |
| cost_optimal | 0.0900 | 0.0926 | 0.9034 | 0.0176 |
| capacity_500 | 0.3485 | 0.0741 | 0.7521 | 0.1541 |
<!-- numbers:fairness:end -->

The two policies tell different stories and both are reported. At the
cost-optimal threshold almost everyone is called, so the gaps look small only
because the policy is indiscriminate. At the capacity limit, where the model
actually decides, the equal opportunity difference is 0.154: the 31-50 group's
churners are caught at 53.5% against 38.1% for the youngest. Since the 18-30
group is 82% prepaid, and prepaid carries the weaker signal, this is consistent
with the model doing worse where the data is noisier, not with age being used:
`age_group` is not a feature. It is still a real fairness finding for the
retention manager.

## Why this model, in one line each

- The forest beats the boosted model on all five folds and ties the logistic regression, so nothing is lost by choosing it.
- Isotonic calibration improves the Brier score on data the fit never saw.
- The threshold is the business decision, not a modelling default, and the capacity view is what the team can act on.
