# ChurnShield: the plan, written before any model was fitted

Written 16 December 2026, before the first fit. Nothing below was changed after
the test set was opened.

## The question

NileConnect loses about one in five customers a year. The retention team can
phone only a limited number of customers a week, and every call carries an
offer. Two planning figures from Finance, treated as assumptions to confirm:

| Outcome | Cost |
| --- | --- |
| A churner the team fails to contact (false negative) | about **600 EGP** in lost margin |
| A retention call and offer to a customer who would have stayed (false positive) | about **60 EGP** |

So a missed churner costs ten times a wasted call. That ratio, not accuracy,
decides the threshold.

## Design decisions, fixed now

| Decision | Value |
| --- | --- |
| Customers generated | 10,000, seed 42 |
| Churn rate target | between 15% and 30%, checked by the generator |
| Split | stratified 60% train, 20% validation, 20% test, seed 42, once |
| Cross-validation | 5 stratified folds on the training set, all preprocessing inside the folds |
| Models compared | prior baseline, scaled logistic regression, random forest, LightGBM |
| Boosted tuning | early stopping on the validation set plus a small cross-validated search on the training set |
| Threshold | chosen from **out-of-fold** probabilities on the training set by minimising expected cost at 600 EGP per false negative and 60 EGP per false positive |
| Test set | opened once, after the model and the threshold are frozen |
| Age group | **never a model feature**; kept beside every split for the fairness check only |
| Fairness | recall, false-positive rate and calibration by age group, with bootstrap intervals |
| Explanations | permutation importance plus SHAP, with SHAP additivity checked against the model's own margin |
| Segment errors | per-segment recall and false-positive rate with bootstrap intervals, reported as exploratory |

## The three deliberate design choices in the data

1. `age_group` has different churn base rates and is correlated with `plan_type` and `data_usage_gb`, so a model that never sees age can still pick up a **proxy** for it. The fairness check is there to see whether it did.
2. `age_group` is **excluded from the features**. It appears in the outputs only as a grouping column.
3. The **prepaid** segment has a weaker and noisier churn signal, so the segment analysis has something real to find: a model trained mostly on postpaid behaviour should do worse there, and that should be visible rather than averaged away.

## What would make this project fail its own standard

- Choosing the threshold on the test set, or looking at test once per model.
- Reporting accuracy on a 20%-positive problem as if it were the headline.
- Leaving `age_group` in the feature list, even indirectly through a derived column.
- Reporting a fairness gap or a segment finding without a confidence interval.
- Presenting a SHAP explanation without checking that the values add up to the model's margin.
