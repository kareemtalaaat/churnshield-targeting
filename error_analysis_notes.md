# Error analysis notes

Exploratory notes on where the rule is wrong. The segment analysis runs on the **validation**
predictions at the capacity cutoff of 0.313, so it is not scored on the test
rows the rule was finally measured on. Everything here is descriptive: the segments were not
pre-registered, small ones are flagged, and the intervals are in
`outputs/segment_errors_validation.csv`.

## The size of the error

On the test rows at the 600-call budget the rule misses **10**
churners and makes **1,389** wasted calls out of 2,000 customers. Misses carry
6,000 EGP of the bill at 600 EGP each; wasted calls carry 83,340 EGP.

## Three segmentations, one of them a binned numeric column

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

Two of the groupings are categorical (contract, payment method) and one is a numeric column binned
into four tenure bands. Each row carries its own recall interval and a small-segment flag in the CSV.

## The weak segment, and why it is weak

The segment the generator deliberately weakens is the **prepaid** plan: its log-odds are scaled by
0.55 and given a normal(0, 0.90) term, so
its risk varies less and there is less for the model to rank. The two-year contract group is a
different case - the lowest churn rate in the table (17.8% on 366 validation customers, error rate 63.1%, recall 95.4%) - and a low base rate means few positives to learn from. Both are properties of the design written down in `data_card.md` before the fit, not surprises found afterwards.

The rule never calls a two-year customer at the 0.313 cutoff, and it calls
almost nobody past 37 months of tenure. That is defensible on the numbers and it is still a policy
question: those customers rarely churn, so a call there buys little, but a team that wants coverage
of its long-standing customers would need a second, deliberately different list.

## Where the churners sit in the ranked list

The first decile of the ranked test list is 46.5% churners
(1.8x the base rate), and the top three deciles hold
45.6% of every churner in the test rows.

## The age bands

| Age band | Selected | Recall | False positive rate |
| --- | --- | --- | --- |
| 18-30 | 96.3% (94.9% to 97.7%) | 100.0% (100.0% to 100.0%) | 95.0% |
| 31-50 | 94.1% (92.4% to 95.9%) | 97.3% (95.0% to 99.1%) | 93.0% |
| 51+ | 92.4% (90.1% to 94.7%) | 96.6% (93.2% to 99.2%) | 91.2% |

Selection rates differ by 3.9% points between age bands, and the
disparate-impact ratio is 0.96. The intervals overlap on the
recall column, which is not the same as no difference: it means one test split cannot settle it.

## Limitations of these notes

- There is no reason code for a cancellation, so the notes can say where the rule is wrong but never
  why the customer left.
- The generator's silent-churn share puts a floor under the error that no model can pass.
- Segments under 150 customers are flagged and should not be read as patterns.
- One test split, one seed: the segment numbers are a direction, not a measurement.
