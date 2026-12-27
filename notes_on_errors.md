# Notes on the errors

Exploratory notes on where the rule is wrong, written from `outputs/segment_errors.csv`,
`outputs/lift_deciles.csv` and `outputs/fairness_by_age.csv`. Nothing here changes the model or the
cutoff; it is the material a reviewer should read before trusting the list.

## The size of the error

At the cutoff, the rule misses **316** churners and makes **279** wasted calls on
2,400 test customers. Misses are the expensive side: at 600 EGP each they carry
189,600 EGP of the bill, against 16,740 EGP for the wasted calls.

## The worst segments

| Segment | Customers | Churn rate | Error rate | Recall | Missed |
| --- | --- | --- | --- | --- | --- |
| monthly | 969 | 42.2% | 39.2% | 68.2% | 130 |
| Upper Egypt | 273 | 24.2% | 28.2% | 54.5% | 30 |
| Delta | 499 | 28.1% | 26.1% | 47.1% | 74 |
| Greater Cairo | 1,007 | 24.4% | 25.0% | 47.2% | 130 |

The small segments carry the widest intervals; anything under 150 customers is flagged in the CSV and
should not be read as a pattern.

## The top of the list

The first decile of the ranked list is 56.2% churners
(2.2x the base rate), and the top three deciles hold
56.6% of every churner in the test rows. That is the part of the
list the team should work first.

## The age bands

| Age band | Selected | Recall | False positive rate |
| --- | --- | --- | --- |
| 18-29 | 34.9% (31.1% to 38.4%) | 57.5% (50.3% to 64.8%) | 25.9% |
| 30-44 | 24.6% (22.1% to 27.4%) | 49.3% (43.3% to 54.9%) | 15.3% |
| 45+ | 15.1% (12.9% to 17.7%) | 38.8% (31.8% to 45.9%) | 8.7% |

The intervals overlap, which is not the same as no difference: it means this split cannot settle the
question either way.

## What is not in this file

There is no reason code for a cancellation, so the notes can say where the rule is wrong but never
why the customer left. The silent-churn share in the generator puts a hard floor under that, and it
is the first thing to fix if this were ever built on real data.
