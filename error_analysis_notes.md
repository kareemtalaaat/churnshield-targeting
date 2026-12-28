# Error analysis notes

Exploratory notes on where the rule is wrong. The segment analysis runs on the **validation**
predictions at the capacity cutoff of 0.462, so it is not scored on the test
rows the rule was finally measured on. Everything here is descriptive: the segments were not
pre-registered, small ones are flagged, and the intervals are in
`outputs/segment_errors_validation.csv`.

## The size of the error

On the test rows at the 600-call budget the rule misses **23**
churners and makes **1,510** wasted calls out of 2,400 customers. Misses carry
13,800 EGP of the bill at 600 EGP each; wasted calls carry 90,600 EGP.

## Three segmentations, one of them a binned numeric column

| Grouping | Segment | Customers | Churn rate | Error rate | Recall | AUC | Small? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| contract | monthly | 964 | 42.0% | 42.9% | 66.7% | 0.652 | no |
| contract | annual | 723 | 20.1% | 21.0% | 13.8% | 0.660 | no |
| contract | two-year | 713 | 9.4% | 10.0% | 0.0% | 0.646 | no |
| payment method | cash | 554 | 35.0% | 35.7% | 68.6% | 0.744 | no |
| payment method | wallet | 550 | 27.5% | 25.3% | 44.4% | 0.764 | no |
| payment method | card | 1,296 | 21.0% | 23.1% | 33.1% | 0.741 | no |
| tenure band (months, binned) | 0 | 306 | 44.8% | 40.2% | 73.0% | 0.695 | no |
| tenure band (months, binned) | 1 | 942 | 33.5% | 36.2% | 55.1% | 0.691 | no |
| tenure band (months, binned) | 2 | 744 | 17.9% | 19.0% | 12.0% | 0.714 | no |
| tenure band (months, binned) | 3 | 408 | 7.6% | 7.8% | 0.0% | 0.572 | no |

Two of the groupings are categorical (contract, payment method) and one is a numeric column binned
into four tenure bands. Each row carries its own recall interval and a small-segment flag in the CSV.

## The weak segment, and why it is weak

The two-year contract group is the weak one: 9.4% churn on 713 validation customers, error rate 10.0%, recall 0.0%. The generator caps the log-odds of a
long-tenure two-year customer, so inside that group there is very little for the model to rank; the
low churn rate also means few positives to learn from. The design is written down in `data_card.md`
before the fit, so this is a property of the data, not a surprise found afterwards.

The rule never calls a two-year customer at the 0.462 cutoff, and it calls
almost nobody past 37 months of tenure. That is defensible on the numbers and it is still a policy
question: those customers rarely churn, so a call there buys little, but a team that wants coverage
of its long-standing customers would need a second, deliberately different list.

## Where the churners sit in the ranked list

The first decile of the ranked test list is 56.2% churners
(2.2x the base rate), and the top three deciles hold
56.6% of every churner in the test rows.

## The age bands

| Age band | Selected | Recall | False positive rate |
| --- | --- | --- | --- |
| 18-29 | 34.9% (31.1% to 38.4%) | 57.5% (50.3% to 64.8%) | 25.9% |
| 30-44 | 24.6% (22.1% to 27.4%) | 49.3% (43.3% to 54.9%) | 15.3% |
| 45+ | 15.1% (12.9% to 17.7%) | 38.8% (31.8% to 45.9%) | 8.7% |

Selection rates differ by 19.7% points between age bands, and the
disparate-impact ratio is 0.43. The intervals overlap on the
recall column, which is not the same as no difference: it means one test split cannot settle it.

## Limitations of these notes

- There is no reason code for a cancellation, so the notes can say where the rule is wrong but never
  why the customer left.
- The generator's silent-churn share puts a floor under the error that no model can pass.
- Segments under 150 customers are flagged and should not be read as patterns.
- One test split, one seed: the segment numbers are a direction, not a measurement.
