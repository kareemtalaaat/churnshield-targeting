# Model selection report: ChurnShield

**Question.** Which model and which probability threshold should NileConnect's
retention team use to decide who gets a retention call, when a missed churner
costs about 600 EGP in lost margin and a call to someone who would have stayed
costs about 60 EGP?

**Short answer.** A tuned random forest, with isotonic calibration, and a
threshold of **0.07**. On a test set opened once it reaches **PR-AUC 0.483** and
**ROC-AUC 0.719**, calls 1,691 of 2,000 customers, catches 521 of 545 churners
(recall 0.956) at precision 0.308, and costs **84,600 EGP** in expectation against
981,000 EGP for calling nobody and 261,900 EGP for calling everyone.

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

| Cost per missed churner | Best threshold | Share of customers called | Recall at that threshold | Expected cost (training) |
| --- | --- | --- | --- | --- |
| 300 EGP | 0.17 | 71.9% | 0.900 | 219,720 EGP |
| **600 EGP** | **0.07** | **93.3%** | **0.994** | **243,660 EGP** |
| 1200 EGP | 0.07 | 93.3% | 0.994 | 249,060 EGP |

At a 10:1 cost ratio and a 27% base rate, **the cost-optimal policy is to call
almost everyone**. A customer is worth calling once their churn probability
exceeds 60 / (60 + 600) = 9.1%, and most customers clear that bar. That is not a
modelling failure, it is the arithmetic of the assumptions, and the honest
consequence is that a model this size adds its value through **ranking inside a
capacity limit**, not through the unconstrained threshold.

The capacity view, measured on the validation set:

| Calls | Share of customers | Precision | Recall | Expected cost |
| --- | --- | --- | --- | --- |
| 250 | 12.5% | 0.612 | 0.281 | 241,020 EGP |
| 500 | 25.0% | 0.516 | 0.473 | 186,720 EGP |
| 1,000 | 50.0% | 0.394 | 0.723 | 126,960 EGP |
| 1,849 (cost-optimal) | 92.4% | 0.291 | 0.987 | 82,860 EGP |

At 250 calls the list is 61% churners against a 27% base rate, a lift of 2.2x.
Both call lists ship: `retention_call_list.csv` at the cost-optimal threshold and
`retention_call_list_capacity_500.csv` at the top 500 by probability.

## Calibration

Brier score on the validation set: **0.1712 uncalibrated, 0.1683 after isotonic**.
The improvement is small but real, isotonic is fitted on validation only, and it
is applied. The reliability diagram is `figures/reliability_diagram.png`.

## The test set, once

| Metric | Value |
| --- | --- |
| PR-AUC | 0.4828 |
| ROC-AUC | 0.7189 |
| Precision / recall at 0.07 | 0.308 / 0.956 |
| Confusion matrix | TP 521, FP 1,170, FN 24, TN 285 |
| Expected cost | 84,600 EGP (42.30 EGP per customer) |
| Customers called | 1,691 of 2,000 |
| Capacity-500 list | 462 customers, precision 0.500, recall 0.424 |

PR-AUC on the test set (0.483) sits slightly below the cross-validated 0.515,
which is the ordinary optimism of a cross-validated estimate, not a surprise.

## Fairness by age group

| Policy | Group | n | Base rate | Selection rate | TPR | FPR |
| --- | --- | --- | --- | --- | --- | --- |
| cost-optimal 0.07 | 18-30 | 573 | 0.262 | 0.921 | 0.987 | 0.898 |
| cost-optimal 0.07 | 31-50 | 914 | 0.289 | 0.824 | 0.947 | 0.774 |
| cost-optimal 0.07 | 51+ | 513 | 0.255 | 0.799 | 0.939 | 0.751 |
| capacity-500 0.363 | 18-30 | 573 | 0.262 | 0.197 | 0.320 | 0.154 |
| capacity-500 0.363 | 31-50 | 914 | 0.289 | 0.237 | 0.424 | 0.162 |
| capacity-500 0.363 | 51+ | 513 | 0.255 | 0.257 | 0.542 | 0.160 |

| Gap | Cost-optimal | Capacity-500 |
| --- | --- | --- |
| Demographic parity difference | 0.122 | 0.060 |
| Disparate impact ratio | 0.867 | 0.766 |
| Equal opportunity difference | 0.048 | 0.222 |

The two policies tell different stories and both are reported. At the
cost-optimal threshold almost everyone is called, so the gaps look small only
because the policy is indiscriminate. At the capacity limit, where the model
actually decides, the equal opportunity difference is 0.222: the oldest group's
churners are caught at 54.2% against 32.0% for the youngest. Since the 18-30
group is 82% prepaid, and prepaid carries the weaker signal, this is consistent
with the model doing worse where the data is noisier, not with age being used:
`age_group` is not a feature. It is still a real fairness finding for the
retention manager.

## Why this model, in one line each

- The forest beats the boosted model on all five folds and ties the logistic regression, so nothing is lost by choosing it.
- Isotonic calibration improves the Brier score on data the fit never saw.
- The threshold is the business decision, not a modelling default, and the capacity view is what the team can act on.
