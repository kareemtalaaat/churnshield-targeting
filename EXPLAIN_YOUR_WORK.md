# Explain your work: ChurnShield

A short written explanation of the work, the decisions behind it and its limits.

## What the project does

It ranks synthetic telecom customers by how likely they are to leave, so a retention team can spend
a limited number of calls where they do the most good. It is not a model of why people leave: the
customers are generated from a written rule, and the job is to find that rule, price the mistakes and
put a defensible cutoff on the list.

## The decisions that matter

- **The cutoff comes from the money, not from accuracy.** A missed churner costs 600 EGP and a wasted
  call 60 EGP, so a call is worth making above a break-even probability of
  0.0909. The actual cutoff, 0.12, is read
  from the out-of-fold cost curve and comes with an interval of
  0.10 to 0.15.
- **The winner is chosen on the same folds, with a tie rule.** The tuned candidates were compared
  fold by fold; the two tuned candidates are 0.0114 PR-AUC apart, inside the 0.0263 fold-to-fold spread, so the simpler model wins the tie.
- **Resampling has to earn its place.** Class weights, undersampling and oversampling were all tried
  against the plain run. Where the gain was inside one fold's spread, the plain run stayed: that is
  0 of the three families tested.
- **The test rows are scored once.** The cutoff, the model and the calibration decision were all
  fixed on training and validation rows before the test set was opened.

## The numbers that matter

- **PR-AUC 0.5021** on 2,400 test customers, against
  0.2571 for a constant score.
- **Recall 96.3%** while calling 2,104 customers, with
  23 churners missed and 1,510 wasted calls.
- **104,400 EGP** to run the rule, against 370,200 EGP
  for calling nobody.
- **19.7%** gap in selection rates between age bands, which is
  reported rather than argued away.

## How the AI was used

An assistant was asked for suggestions on the data design, the imbalance treatment and the threshold
story. Every suggestion was checked against the numbers before use; `ai_review_log.md` records what
was kept, what was changed and what was rejected, with the reason.

## Limitations, stated plainly

- The customers are synthetic, and the churn rule in `data_card.md` is the only truth in the file.
- Ten percent of customers leave for reasons the table cannot record, so recall has a ceiling that no
  model can pass.
- The two prices are assumptions, not measurements, and section 6 of the report shows how far the
  cutoff moves when one of them is wrong by a third.
- The rule has been scored on one split of one synthetic table. It has not been run as a campaign.
