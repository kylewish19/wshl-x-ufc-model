# November 30 — Chronological method and selection research checkpoint

Research only. No model promotion, coefficient changes to official models, actual new event forecasts, or new prospective sample. All 2022–2026 and 2024–2026 cohorts have been previously inspected. Do not treat them as untouched tests.

## Verified research
- Calibration, run 46498083069: 2,479 test fights. Current-style winner log loss .746484 -> .676747, historical .654128 -> .654205, unified .667948 -> .664311. Hierarchical method calibration reduced submission recognition; no exact gain. Retain winner calibration as research, reject hierarchy for selection.
- Global method decision utility, run 46498964737: improved submission recall at cost of exact accuracy across all three views. Reject blanket multipliers.
- Four-state matchup stack, run 46507993513: original unified 825/2479 exact, probability stack 811/2479, context stack 800/2479. Probability stack perfect Top2 45/185 vs 36/185 original, but submission recall worse. No promotion; ranking diagnostic only.
- Fixed original pick reliability, run 46509553954: original Top2 169/370, minimum of three joint probabilities 172/370, learned rank 159/370. No ranking met earlier calibration criterion of >=30 picks and >=60% observed hit rate. No strict selection rule.
- Error decomposition, run 46509830293: unified 825 both correct, 723 correct winner/wrong method, 445 wrong winner/correct method, 486 both wrong. Existing three calls cover 1,033/2,479 exact outcomes in hindsight; none correct for 1,446. Not an executable selector. November 21 expanded seven-arm hindsight coverage 9/12 compared with core 6/12, one event only (separate archived report).

## Matched method arm selector
Verified run 46514512274, job 142186382112, success. Artifact 15423649688, sha256:9e7686339f2c49afe5f6fc103a67572c079b3f6e9850c8434385261daa7ec176, expires 2027-02-28T21:13:57Z; metadata checked, archive bytes not independently downloaded here.
Source V11 run 45494717295, artifact 14968411827, sha256:ee47346b3f1d81552206489f400a951404771ca70f4b1d2ffad79383d7e0222f. Forecast file digest checked by benchmark, identical winner marginal across six arms.
Earlier-year-only hard selection, 100-bout shrinkage to global, minimum 80 group training rows. 2024 trains 2025 (513); 2024–25 train 2026 (488). No actual observed unknown-activity subgroup in these evaluation cohorts.

| Arm | 2025 exact | 2026 exact | Total exact | Exact SUB |
|---|---:|---:|---:|---:|
| Regional v5 |173|158|331|27|
| Bilateral70 |187|153|340|25|
| Round86 |177|158|335|23|
| Regional Round118 |183|156|339|24|
| Adjusted163 |184|151|335|26|
| Hierarchical163 |183|157|340|21|
| Earlier-year global selector |173|153|326|27|
| Earlier-year group selector |179|153|332|24|

Winner hits 314+303 for every arm. Group selector vs v5 exact difference 2025 +1.17pp, event bootstrap 95% interval [-0.77,+3.00]pp; 2026 -1.02pp [-3.48,+1.03]pp. Both intervals include zero. Paired log loss differences -0.01444/-0.00905, both intervals include zero.
Round86 higher grappling proxy 58/147 and 45/125 versus regional v5 48/147 and 43/125; bilateral70 limited-history 83/228 and 75/231 vs v5 79/228 and 75/231. These are posthoc observations, not validated future routing. Six-arm hindsight exact union 224/513 +195/488 =419/1001; not attainable selection performance and not comparable directly to the core 2479-bout cohort.

## Decision
Reject new matchup-based hard selector for promotion. Preserve all six original challenger arms and previously registered December 5 research configuration; do not add another arbitrarily tuned selector to the upcoming card. Existing evidence does not meet 70% winner+method or perfect two-to-five target. No validated conservative price floor. Stop reusing the same historical cohort for incremental tuning unless a distinct new data or modeling hypothesis is documented. Prioritize verified lineup, independent pre-event publication, actual prospective grading and durable artifact retention. The 72-hour lineup window does not permit a November 30 official freeze for reported December 5 15:00 UTC start; official source and actual times must still be verified. Visual tape not completed. 
