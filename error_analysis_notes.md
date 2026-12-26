# Error analysis notes

## Scope

The segment table uses validation predictions at the validation capacity cutoff. Recall intervals resample actual churners and precision intervals resample called customers. These findings are exploratory. A missing interval means the denominator was empty.

| Segment | n | Churn rate | Error rate | Recall (95% CI) | Precision (95% CI) |
| --- | --- | --- | --- | --- | --- |
| region: Delta | 513 | 0.251 | 0.306 | 0.457 (0.372–0.543) | 0.404 (0.322–0.479) |
| region: Cairo | 734 | 0.279 | 0.281 | 0.449 (0.380–0.522) | 0.497 (0.427–0.568) |
| region: Upper Egypt | 318 | 0.289 | 0.258 | 0.576 (0.478–0.674) | 0.552 (0.448–0.646) |
| region: Alexandria | 435 | 0.264 | 0.248 | 0.348 (0.261–0.443) | 0.548 (0.425–0.658) |
| contract: month-to-month | 1076 | 0.388 | 0.401 | 0.569 (0.522–0.620) | 0.487 (0.444–0.534) |
| contract: one-year | 504 | 0.187 | 0.185 | 0.064 (0.021–0.117) | 0.545 (0.273–0.818) |
| contract: two-year | 420 | 0.069 | 0.069 | 0.000 (0.000–0.000) | n/a |
| tenure_band: 1-12 | 679 | 0.362 | 0.374 | 0.585 (0.524–0.642) | 0.486 (0.429–0.544) |
| tenure_band: 13-24 | 569 | 0.286 | 0.297 | 0.436 (0.356–0.515) | 0.480 (0.399–0.561) |
| tenure_band: 25-48 | 510 | 0.222 | 0.218 | 0.248 (0.168–0.327) | 0.519 (0.389–0.648) |
| tenure_band: 49-72 | 242 | 0.079 | 0.079 | 0.053 (0.000–0.158) | 0.500 (0.000–1.000) |
| plan_type: prepaid | 1115 | 0.284 | 0.327 | 0.278 (0.230–0.328) | 0.393 (0.326–0.455) |
| plan_type: postpaid | 885 | 0.253 | 0.212 | 0.696 (0.634–0.754) | 0.565 (0.507–0.623) |

No segment in this table has fewer than 100 rows, so the small-sample flag is not set anywhere; the smallest is tenure_band 49-72 with n=242. A zero recall with a degenerate bootstrap interval means no observed churners were called in that sample. It does not prove the population recall is zero.

The lowest contract recall was 0.000 for two-year (n=420); the highest was 0.569 for month-to-month (n=1076). Review how the cutoff affects these groups before changing the policy.

Plan results were prepaid recall 0.278 (0.230–0.328), n=1115; postpaid recall 0.696 (0.634–0.754), n=885. These differences are exploratory and can reflect the generated signal and the policy cutoff.

## Test policy misses

The test capacity cutoff was 0.3485. The saved false-negative file contains 280 missed test churners at that cutoff. The highest-scored examples are below.

| Customer | Plan | Contract | Tenure | Charges | Probability |
| --- | --- | --- | --- | --- | --- |
| C07281 | prepaid | month-to-month | 2 | 83.21 | 0.3484 |
| C06318 | prepaid | month-to-month | 29 | 89.58 | 0.3479 |
| C05703 | prepaid | month-to-month | 7 | 94.49 | 0.3466 |
| C04232 | prepaid | month-to-month | 9 | 110.34 | 0.3463 |
| C08661 | postpaid | month-to-month | 18 | 258.73 | 0.3453 |

The examples are descriptive. Changing a cutoff for a segment would require a new validation exercise and a fairness review.

## Interpretation

Compare the plan and contract rows with their intervals. Differences may reflect the synthetic generation rule, the cutoff and sampling variation. The test examples should not be used to tune the policy.
