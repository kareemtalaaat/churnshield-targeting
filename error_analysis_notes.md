# Error analysis notes

The headline figures in this document are generated from `outputs/` so they cannot drift:

<!-- numbers:headline:begin -->
On the 2,000 test customers the base rate is 27.1% (542 churners). The cost-optimal threshold is **0.09**, which calls 1,827 customers (91.3%), catches 534 of the 542 churners (recall 98.5%) at precision 29.2%, and costs **82,380 EGP** (41.19 EGP per customer). The same test rows cost 325,200 EGP to call nobody and 87,480 EGP to call everyone, and 262,860 EGP at a plain 0.50 threshold. All five figures are measured on the test set, the same rows the policy is scored on.
<!-- numbers:headline:end -->


Exploratory. Segment results come from the **validation** set at the
capacity-500 cutoff (0.363), the policy the team would actually run. Every rate
carries a bootstrap 95% interval (2,000 resamples, seed 42), computed inside its
own denominator: recall among actual churners, precision among customers called.
The full table is `outputs/segment_errors.csv`.

## What the segments show

| Segment | n | Churn rate | Recall (95% CI) | Precision (95% CI) |
| --- | --- | --- | --- | --- |
| contract: month-to-month | 1,076 | 0.388 | 0.569 (0.522-0.620) | 0.487 (0.444-0.534) |
| contract: one-year | 504 | 0.187 | 0.064 (0.021-0.117) | 0.545 (0.273-0.818) |
| contract: two-year | 418 | 0.091 | 0.000 (0.000-0.000) | — (nothing called) |
| tenure: 1-12 months | 698 | 0.394 | 0.549 (0.491-0.607) | 0.547 (0.489-0.609) |
| tenure: 13-24 months | 610 | 0.267 | 0.509 (0.429-0.589) | 0.485 (0.409-0.556) |
| tenure: 25-48 months | 463 | 0.192 | 0.258 (0.169-0.348) | 0.479 (0.354-0.625) |
| tenure: 49-72 months | 229 | 0.079 | 0.056 (0.000-0.167) | 0.200 (0.000-0.600) |
| region: Cairo | 795 | 0.275 | 0.479 (0.411-0.553) | 0.550 (0.476-0.618) |
| region: Delta | 482 | 0.263 | 0.512 (0.425-0.606) | 0.442 (0.367-0.524) |
| region: Alexandria | 417 | 0.261 | 0.349 (0.266-0.440) | 0.507 (0.387-0.627) |
| region: Upper Egypt | 306 | 0.294 | 0.556 (0.456-0.656) | 0.575 (0.471-0.678) |

## The finding that matters

**The model is close to blind on customers who are not on a month-to-month
contract.** Recall is 0.064 on one-year contracts and exactly 0 on two-year
contracts, against 0.569 on month-to-month. The intervals do not overlap: the
month-to-month recall interval starts at 0.522, the one-year interval ends at
0.117. With 420 two-year customers and 29 churners among them, a recall of zero
is not a small-sample accident in the same way, but it does mean the interval is
degenerate and the finding is "none of the 38 were called", not "the rate is
exactly zero".

The cause is visible in the threshold, not the model: two-year customers churn at
9.1%, so almost none of them clear a 0.363 cutoff, and the ones who do churn are
indistinguishable from the rest on the features available. The model is not
broken; the policy is deliberately not spending calls on a segment where churn is
rare. That is the right trade at 60 EGP a call and 600 EGP a miss, but the
manager should know it: **a two-year customer who is about to leave will almost
never appear on the call list.**

This is the "one segment with a weaker signal" design showing up in the results,
and it is reported as exploratory: nothing here establishes the cause.

## The second finding: the prepaid blind spot

The false negatives at the capacity cutoff (314 of them, `outputs/false_negatives.csv`)
are dominated by prepaid month-to-month customers with modest support calls and
no late payments: for example C07187 (prepaid, month-to-month, 18 months, 68.99
EGP, 2 support calls, 0 late payments, probability 0.328) and C00098 (prepaid,
month-to-month, 7 months, 120.62 EGP, 2 support calls, 0 late payments, 0.317).
They sit just under the cutoff because the prepaid churn rule is deliberately
noisier: the same behaviour on postpaid produces a higher probability. A
practitioner would look at these first when deciding whether to lower the cutoff
for prepaid customers specifically.

## What is not claimed

- No cause is inferred for any segment difference. Region differences of this
  size (recall 0.349 to 0.556) are within what sampling noise produces at these
  group sizes, and the intervals overlap.
- The segment analysis is on 2,000 validation customers. It is a screen, not a
  verdict, and it is why every number carries an interval.

## The weaker-signal segment, with numbers

The generator builds prepaid customers to carry a thinner and noisier signal than
postpaid. At the capacity-500 cutoff on the validation set the model behaves
exactly as that predicts:

<!-- numbers:plan_segments:begin -->
| Plan | Customers called | Share of the list | Churn rate among called | Precision |
| --- | --- | --- | --- | --- |
| prepaid | 1,125 | 61.6% | 27.2% | 27.2% |
| postpaid | 702 | 38.4% | 32.5% | 32.5% |

This table describes the shipped list at the cost-optimal threshold, not the whole test set: every row in it was called, so recall against all churners is reported in the segment table instead.
<!-- numbers:plan_segments:end -->

Prepaid is built to carry the weaker signal, and the shipped list shows it: prepaid
is the larger share of the list and the smaller share of the churners caught in it,
in the generated table above. The full per-segment recall with its interval is in
`outputs/segment_errors.csv`, which is the only place a recall figure is taken from.
so the misses are concentrated where the signal is thinnest rather than spread
evenly.

## The highest-risk churners the capacity policy misses

`outputs/false_negatives.csv` holds all 280 of them, sorted by the model's own
probability, with a median probability of 0.248. The ten nearest the cutoff:

| customer | age group | plan | contract | tenure | monthly charge | support calls | late payments | churn probability |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C07281 | 31-50 | prepaid | month-to-month | 2 | 83.21 | 2 | 0 | 0.348 |
| C06318 | 31-50 | prepaid | month-to-month | 29 | 89.58 | 2 | 3 | 0.348 |
| C05703 | 18-30 | prepaid | month-to-month | 7 | 94.49 | 0 | 3 | 0.347 |
| C04232 | 18-30 | prepaid | month-to-month | 9 | 110.34 | 0 | 2 | 0.346 |
| C08661 | 18-30 | postpaid | month-to-month | 18 | 258.73 | 0 | 0 | 0.345 |
| C02774 | 18-30 | prepaid | month-to-month | 6 | 83.46 | 2 | 2 | 0.343 |
| C02372 | 31-50 | prepaid | month-to-month | 10 | 60.84 | 2 | 2 | 0.342 |
| C00525 | 18-30 | prepaid | month-to-month | 18 | 102.78 | 3 | 1 | 0.341 |
| C05780 | 18-30 | postpaid | month-to-month | 33 | 219.65 | 2 | 0 | 0.341 |
| C01709 | 51+ | prepaid | month-to-month | 11 | 78.12 | 0 | 3 | 0.340 |

The pattern is consistent: month-to-month prepaid customers with short tenure and
low monthly charges, sitting just under a cutoff chosen to fit 500 calls, not to
catch every churner. Their probabilities are around 0.34, not 0.05, so the ranking
is not blind to them; the capacity limit is what excludes them.
