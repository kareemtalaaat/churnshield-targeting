# ChurnShield: the plan, written before the first fit

Written 27 December 2026, before this version's first fit. Nothing below changed after the test rows
were opened; where a decision was reversed, the reversal is recorded at the bottom with its reason.

## The question

NileConnect loses about a quarter of its customers. The retention team can phone a fixed number of
them each week, and every call carries an offer. Finance gives two planning prices, treated as
assumptions to confirm:

| Outcome | Cost |
| --- | --- |
| A churner nobody calls | about **600 EGP** in lost margin |
| A call to a customer who would have stayed | about **60 EGP** |

That ten-to-one ratio, not accuracy, is the only place the business enters the model.

## Design decisions, fixed now

| Decision | Value |
| --- | --- |
| Customers generated | 12,000, seed 2026 |
| Churn mechanism | written in `data_card.md`: contract and tenure baseline, a price shock inside 18 months, an outage step at 240 minutes, tickets only without autopay, and a 10% silent-churn share the table cannot explain |
| Churn rate | asserted by the generator to sit between 15% and 30% |
| Split | stratified 60% train, 20% validation, 20% test, seed 2026, drawn once, with a zero-overlap check |
| Cross-validation | 5 stratified folds on the training rows, every model on the same folds |
| Candidates | stratified baseline, elastic-net logistic, random forest, LightGBM, plus extremely randomised trees |
| Imbalance treatments | none, class weights at the cost ratio, random undersampling to 1:2, random oversampling to 1:2; a treatment is adopted only if it beats the plain run by more than one fold's standard deviation |
| Tuning | a small randomised search on the training folds (3 folds for the search, 5 for the verdict), scored by average precision |
| Winner | the higher cross-validated PR-AUC, unless the gap is smaller than the fold-to-fold spread, in which case the simpler model wins |
| Cutoff | the expected cost on out-of-fold probabilities at 600 EGP per miss and 60 EGP per wasted call |
| Capacity | if the cost-optimal cutoff calls more customers than the team can work, the decision becomes a ranked list under a call budget of 300, 600 or 1,200, and the cost-optimal rule is reported as a bound |
| Test rows | scored once, after the model, the cutoff and the list are frozen |
| Age group | never a feature; kept for the fairness section, with bootstrap intervals |
| Explanations | permutation importance and SHAP, with the SHAP values checked against the model's own margin |
| Documents | every number generated from `outputs/`, with a `--check` that fails on drift |
| Tests | contract tests over the data, the feature list, the split, the break-even arithmetic, the call list and the documents |

## Three deliberate properties of the data

1. **A silent-churn share.** Ten percent of customers leave for reasons the table cannot record, so
   recall has a ceiling that no model can pass. A report that hides that would be lying about its
   own error.
2. **A step and an interaction.** The outage effect is a step at 240 minutes rather than a slope,
   and the price rise only bites inside eighteen months. That gives tree models something to find
   and gives the permutation and SHAP sections something to explain.
3. **Age correlates with the rest.** Contract mix, payment method and household size differ by age
   band, so a model that never sees age can still carry a proxy for it. The fairness section exists
   to show how much.

## What would make this project fail its own standard

- Choosing the cutoff, the model or the list on the test rows.
- Reporting accuracy on a 25%-positive problem as the headline.
- Leaving `age_group` in the feature list, or in a derived column.
- Reporting a fairness gap or a segment difference without an interval.
- Presenting a SHAP explanation without checking that the values add up.
- Quoting a number in prose that no file in `outputs/` contains.

## Reversals, recorded

- **The cutoff as the decision.** The plan assumed the cost-optimal cutoff would be the decision.
  With a churn rate of 25.7% against a break-even probability of 0.0909 it calls almost everybody,
  which is not a decision a team can run. The capacity rule replaced it as the decision, and the
  cost-optimal rule is still computed and reported as the bound. This was decided after the
  out-of-fold curve was seen and before the test rows were opened.
- **A tuned random forest as the likely winner.** The plan expected the tree models to win. On the
  same folds the elastic-net logistic came first, and the tie rule kept it. The plan's expectation
  is recorded here rather than quietly dropped.
