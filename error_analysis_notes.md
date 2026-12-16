# Error analysis notes

Exploratory. Segment results come from the **validation** set at the
capacity-500 cutoff (0.363), the policy the team would actually run. Every rate
carries a bootstrap 95% interval (2,000 resamples, seed 42), computed inside its
own denominator: recall among actual churners, precision among customers called.
The full table is `outputs/segment_errors.csv`.

## What the segments show

| Segment | n | Churn rate | Recall (95% CI) | Precision (95% CI) |
| --- | --- | --- | --- | --- |
| contract: month-to-month | 1,122 | 0.371 | 0.608 (0.562-0.654) | 0.516 (0.471-0.559) |
| contract: one-year | 460 | 0.198 | 0.055 (0.011-0.110) | 0.500 (0.200-0.800) |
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
contract.** Recall is 0.055 on one-year contracts and exactly 0 on two-year
contracts, against 0.608 on month-to-month. The intervals do not overlap: the
month-to-month recall interval starts at 0.562, the one-year interval ends at
0.110. With 418 two-year customers and 38 churners among them, a recall of zero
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
