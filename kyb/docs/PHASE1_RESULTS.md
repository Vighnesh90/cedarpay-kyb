# CedarPay KYB · Phase 1 live results

## Controlled serial comparison

On 6 December 2026 SGT, all 11 supported CedarLens configurations processed the same 23 documents with **one request in flight**. The comparison contains 17 genuine documents and six fictional specimens. Candidate order rotated across documents. The run used Standard service tier, disabled SDK retries, and allowed one request-level retry for eligible failures. The comparison recorded **253 of 253 valid, priced responses**, zero service failures, zero invalid outputs, and zero retries. All 77 comparison translation judgments returned a verdict on the first attempt. All ranks were recomputed from this run's receipts. [Controlled run and request receipts](../../runs/kyb-phase1/2026-12-06-cedarlens-controlled-serial-v1.json) · [Methods and reproduction](PHASE1.md)

**GPT‑6.2 Sol with medium reasoning ranked first at 75.88/100 overall.** It scored 84.99/100 on accuracy, passing 106/111 extraction checks, 81/92 classification checks, and 5/7 translation checks. It had zero critical comparison failures. Its P50 was 9.112 s, P90 was 10.694 s, and estimated cost was $0.01608 per document. Its lead was 1.90 composite points. One translation verdict is worth 3.81 composite points when the other scores stay fixed, so the ranking is sensitive to the seven translation checks. Some Spanish references are provisional pending bilingual review. [Dataset and label provenance](../data/phase1/README.md)

### Ranked model matrix

Accuracy contributes 80%, latency contributes 10%, and cost contributes 10%. Latency combines normalized P50 at 75% and P90 at 25%. Scores are out of 100.

| Rank | Model | Reasoning | Accuracy | Latency score | Cost score | Overall |
|---:|---|---|---:|---:|---:|---:|
| 1 | gpt-6.2-sol | medium | 84.99 | 63.96 | 14.94 | **75.88** |
| 2 | gpt-6-luna | low | 69.08 | 87.59 | 99.60 | 73.98 |
| 3 | gpt-6.2-sol | low | 80.47 | 71.78 | 18.85 | 73.44 |
| 4 | gpt-6-luna | none | 66.73 | 100.00 | 100.00 | 73.38 |
| 5 | gpt-6-luna | high | 71.73 | 40.85 | 95.68 | 71.04 |
| 6 | gpt-6.1-terra | low | 68.29 | 76.95 | 73.06 | 69.63 |
| 7 | gpt-6.2-sol | high | 80.83 | 46.12 | 0.00 | 69.27 |
| 8 | gpt-6.1-terra | medium | 66.24 | 60.47 | 66.40 | 65.68 |
| 9 | gpt-6-luna | medium | 59.13 | 73.72 | 97.92 | 64.47 |
| 10 | gpt-6.1-terra | none | 60.09 | 86.65 | 76.38 | 64.38 |
| 11 | gpt-6.1-terra | high | 63.41 | 0.00 | 46.39 | 55.36 |

### Underlying measurements

Each configuration had 23 valid, priced answers. A wrong answer here is a valid document response with at least one incorrect applicable check. The strict case-level count was 60 wholly correct cases and 193 cases with an error. The ranking accuracy averages check-level extraction, classification, and translation percentages. Service failures and invalid outputs each have their own recorded counts, both zero in this run. Retry recovery rate requires at least one retry.

| Model | Reasoning | Extraction | Classification | Translation | P50 s | P90 s | US$ per case | Wrong answers |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-6.2-sol | medium | 95.50% | 88.04% | 71.43% | 9.112 | 10.694 | 0.016078 | 14 |
| gpt-6-luna | low | 92.79% | 85.87% | 28.57% | 5.335 | 9.512 | 0.000676 | 19 |
| gpt-6.2-sol | low | 97.30% | 86.96% | 57.14% | 8.119 | 8.877 | 0.015366 | 14 |
| gpt-6-luna | none | 90.09% | 81.52% | 28.57% | 4.095 | 4.762 | 0.000602 | 17 |
| gpt-6-luna | high | 96.40% | 90.22% | 28.57% | 11.679 | 18.100 | 0.001388 | 15 |
| gpt-6.1-terra | low | 89.19% | 72.83% | 42.86% | 7.019 | 10.132 | 0.005503 | 22 |
| gpt-6.2-sol | high | 97.30% | 88.04% | 57.14% | 11.319 | 15.159 | 0.018797 | 14 |
| gpt-6.1-terra | medium | 91.89% | 78.26% | 28.57% | 8.940 | 14.910 | 0.006715 | 21 |
| gpt-6-luna | medium | 93.69% | 83.70% | 0.00% | 7.404 | 11.026 | 0.000980 | 20 |
| gpt-6.1-terra | none | 90.99% | 75.00% | 14.29% | 6.035 | 6.507 | 0.004899 | 20 |
| gpt-6.1-terra | high | 95.50% | 80.43% | 14.29% | 16.760 | 28.177 | 0.010356 | 17 |

After ranking, Sol medium returned answers for all three holdout documents and passed 10/10 extraction checks, 11/12 classification checks, and 1/2 translation checks. Holdout results are separate from the ranking. Total estimated spend was **$2.19355** against the $10 cap, including smoke checks, grader calibration, grading, and holdout. The six historical reports and attempt records retain their original SHA-256 hashes.

## Historical pooled retest

The original sweep and four-configuration retest ran under different concurrency and retry conditions. The pooled historical scores below use seven configurations from the original sweep and four from the retest. [Recorded pooled measurements and traces](../../runs/kyb-phase1/agent1-phase1-retest-v2-complete.json)

| Model | Reasoning effort | Accuracy score | Latency score | Cost score | Overall score | Rank |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gpt-6.2-sol | low | 84.20 | 68.09 | 19.75 | 76.15 | 1 |
| gpt-6-luna | none | 68.78 | 100.00 | 100.00 | 75.02 | 2 |
| gpt-6-luna | low | 67.39 | 95.14 | 99.55 | 73.38 | 3 |
| gpt-6-luna | high | 68.72 | 43.94 | 96.33 | 69.00 | 4 |
| gpt-6.2-sol | high | 79.44 | 34.38 | 0.00 | 66.99 | 5 |
| gpt-6-luna | medium | 62.57 | 67.70 | 98.01 | 66.62 | 6 |
| gpt-6.1-terra | low | 63.95 | 76.72 | 73.60 | 66.19 | 7 |
| gpt-6.2-sol | medium | 74.14 | 53.46 | 14.55 | 66.11 | 8 |
| gpt-6.1-terra | none | 61.12 | 83.75 | 76.09 | 64.88 | 9 |
| gpt-6.1-terra | medium | 64.85 | 35.54 | 63.19 | 61.76 | 10 |
| gpt-6.1-terra | high | 63.89 | 0.00 | 50.62 | 56.18 | 11 |

**Provisional leader.** GPT-6.2 Sol at low reasoning achieved 84.20 accuracy, including 107/111 extraction checks, 78/92 classification checks and 5/7 translation checks. Luna with no reasoning achieved 68.78 accuracy, reached 4.583 s P50 versus Sol's 8.216 s and cost about US$0.000603 per document versus US$0.015240. The 15.42-point accuracy lead was enough to outweigh the latency and cost differences in the pooled score. Luna at high reasoning fabricated a registration identifier in one case. Sol at low reasoning had zero recorded critical development errors and a service failure on one holdout case. Route selection remains provisional.

**Worked example.** Sol's accuracy is 100 × (107/111 + 78/92 + 5/7) ÷ 3 = 84.202526. Its 8.216 s P50 normalizes to 64.881585 between 4.583 and 14.928 s. Its 9.4342 s P90 normalizes to 77.734005 between 5.1048 and 24.5488 s. The weighted latency score is 68.094690. The US$0.01524026087 average normalizes to 19.749526 between US$0.00060314174 and US$0.01884243478. The overall score is 0.80 × 84.202526 + 0.10 × 68.094690 + 0.10 × 19.749526 = 76.15. Rounding occurs after scoring.

## Concurrency investigation

The original run used one shared pool capped at 11 workers, and the retest used one pool capped at four. Each scheduled a single document across its candidates and waited for that round to finish. The bounds therefore applied both to the sweep process and to each document. They are configured maxima. Actual overlap and provider-side queueing were not instrumented.

| Retested configuration | Original P50 / P90 (s) | Retest P50 / P90 (s) |
| --- | ---: | ---: |
| Terra low | 7.614 / 10.344 | 7.034 / 9.394 |
| Terra medium | 11.243 / 15.619 | 11.654 / 15.372 |
| Terra high | 16.108 / 29.284 | 14.928 / 24.549 |
| Sol low | 8.613 / 9.334 | 8.216 / 9.434 |

- The original development sweep recorded four connection errors in 253 attempts. The errors affected four configurations, each with one failed document, and left four costs unknown. No development request was retried and no rate-limit error was recorded. The retest recorded 92 first-attempt responses, all priced, with zero retries and zero recorded service failures or rate-limit errors.
- The original Luna holdout returned three answers. Sol's later holdout returned two of three. The Spanish notice exhausted a technical retry in 105.607 s and the terminal error was a timeout. Both exchanges lacked billing usage. The retry delay was unavailable in this historical receipt. The shared protocol now records a 0.5 s technical delay.
- The retest references the original file digest and identical dataset and request-contract digests. All 92 paired first-request views match, including instructions, schema, model, effort, token limit, service tier and input image descriptors. The receipt views record image metadata in place of raw bytes. The matching source-code fingerprints and frozen document hashes establish the expected rendering path and case bytes. Provider-side execution remained unobserved.
- Across the 22 matched priced cases per Terra configuration, mean input stayed at 4,399.32 tokens and mean cached input moved from 1,712.00 tokens to 1,634.18 in the retest. Sol's matched mean input stayed at 4,493.32 with zero cache hits in both runs. Mean billed output changed in every retested configuration. For example, Terra medium rose from 858.50 to 902.59 tokens and Sol low fell from 636.41 to 625.23.

Some percentiles improved while others worsened. The repeat used a selected subset in a different execution window, with changed cache and output usage. These historical runs leave the effect of the worker limit on latency and reliability unresolved. [Fixed-concurrency protocol and cost estimate](PHASE1.md#fixed-concurrency-reproduction)

The recorded original, subset retest and later holdout total US$3.03144 in known estimated API spend. Another US$1.182 was reserved for unknown usage, so full spend remains unknown. Retesting added US$0.92065 in known estimated spend and the further holdout added US$0.02816. Retained comparison and current holdout translation-grading receipts total US$0.15420, separate from operational cost. The original run also retains superseded candidate grades.

## Original comparison

Live Agent 1 evaluation on 6 December 2026 SGT. 11 configurations attempted 23 shared comparison cases. 7 configurations had the measurements needed for the overall ranking.

Agent 1 now extracts original values and separate issue and expiry dates, semantically classifies the document, and translates relevant evidence in one strict Responses API call. CedarPay applies the eligibility policy in Python. Evaluation Lab shows the Phase 1 rankings with underlying measurements and preserves the earlier downstream comparisons.

[Methods and reproduction](PHASE1.md) · [Full wire requests and schemas](PHASE1_API_REQUEST.json) · [Dataset and provenance](../data/phase1/README.md) · [Local raw trace and report](../../runs/kyb-phase1/agent1-phase1-v1.json) · [Aggregate JSON](../../output/phase1/agent1-phase1-v1-summary.json)

## Frozen dataset

| Dataset | Data type | Comparison | Holdout |
| --- | --- | --- | --- |
| Boletín Oficial del Registro Mercantil | genuine | 5 | 1 |
| Canada Gazette Part I, official French notices | genuine | 2 | 1 |
| CedarPay fictional specimens | synthetic | 6 | 0 |
| Companies House public filing history | genuine | 7 | 1 |
| Oregon Secretary of State Active Businesses – ALL | genuine | 3 | 0 |

Comparison denominators per configuration are **111 extraction checks, 92 classification checks, and 7 translation checks**. The holdout has **10 extraction checks, 12 classification checks, and 2 translation checks**. All inputs replay saved source snapshots, including three Oregon registry rows rendered as organization-only PDFs. The French heading references come from official English parallel notices. The Spanish heading references are provisional and were prepared before candidate inference. The translation judge passed four authored calibration examples. The answer selection and translation labels lack independent bilingual human adjudication.

## Model comparison

Scores are out of 100. Accuracy contributes 80%, latency 10%, and estimated cost 10%.

GPT-6.2 Sol at `none` was unsupported according to the model documentation.

| Model | Reasoning effort | Accuracy | Latency score | Cost score | Overall | Rank |
| --- | --- | --- | --- | --- | --- | --- |
| gpt-6-luna | none | 68.78 | 100.00 | 100.00 | 75.02 | 1 |
| gpt-6-luna | low | 67.39 | 92.80 | 99.55 | 73.15 | 2 |
| gpt-6-luna | high | 68.72 | 16.97 | 96.33 | 66.30 | 3 |
| gpt-6-luna | medium | 62.57 | 52.31 | 98.01 | 65.09 | 4 |
| gpt-6.1-terra | none | 61.12 | 76.09 | 76.09 | 64.11 | 5 |
| gpt-6.2-sol | medium | 74.14 | 31.45 | 14.55 | 63.91 | 6 |
| gpt-6.2-sol | high | 79.44 | 3.12 | 0.00 | 63.86 | 7 |
| gpt-6.1-terra | high | 61.42 | — | — | — | — |
| gpt-6.1-terra | low | 60.34 | — | — | — | — |
| gpt-6.1-terra | medium | 58.17 | — | — | — | — |
| gpt-6.2-sol | low | 72.03 | — | — | — | — |

4 attempts across 4 configurations had no usage receipt. Failed requests count against the applicable accuracy denominators. Complete per-attempt cost and the overall rank are unavailable for those configurations. Raw latency measurements remain visible.

## Underlying measurements

| Model | Reasoning | Extraction % | Classification % | Translation % | P50 s | P90 s | Input tokens avg | Output tokens avg | Reasoning tokens avg | API cost / doc US$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt-6-luna | none | 91.89 | 85.87 | 28.57 | 4.583 | 5.105 | 4404.0 | 633.7 | 0.0 | 0.00060 |
| gpt-6-luna | low | 90.99 | 82.61 | 28.57 | 5.055 | 6.223 | 4404.0 | 799.1 | 174.2 | 0.00069 |
| gpt-6-luna | high | 92.79 | 84.78 | 28.57 | 10.056 | 17.844 | 4404.0 | 1971.3 | 1326.9 | 0.00127 |
| gpt-6-luna | medium | 91.89 | 81.52 | 14.29 | 8.047 | 10.691 | 4404.0 | 1358.7 | 721.5 | 0.00097 |
| gpt-6.1-terra | none | 91.89 | 77.17 | 14.29 | 6.497 | 6.948 | 4404.0 | 437.3 | 0.0 | 0.00496 |
| gpt-6.2-sol | medium | 93.69 | 85.87 | 42.86 | 9.964 | 10.964 | 4498.0 | 719.2 | 71.2 | 0.01619 |
| gpt-6.2-sol | high | 96.40 | 84.78 | 57.14 | 11.657 | 16.256 | 4498.0 | 984.7 | 340.3 | 0.01884 |
| gpt-6.1-terra | high | 92.79 | 77.17 | 14.29 | 16.108 | 29.284 | — | — | — | — |
| gpt-6.1-terra | low | 82.88 | 69.57 | 28.57 | 7.614 | 10.344 | — | — | — | — |
| gpt-6.1-terra | medium | 87.39 | 72.83 | 14.29 | 11.243 | 15.619 | — | — | — | — |
| gpt-6.2-sol | low | 92.79 | 80.43 | 42.86 | 8.613 | 9.334 | — | — | — | — |

## Original comparison findings and failures

**GPT-6 Luna at `none` reasoning** ranked first with **75.02/100**. It measured 68.78/100 accuracy and US$0.00060 estimated cost per attempted document. **GPT-6.2 Sol at high reasoning** achieved the highest measured accuracy at **79.44/100**, with 11.657 s median latency and US$0.01884 estimated cost per document. Luna was the historical leader among the seven priced configurations. The small holdout and weak translation results limit the strength of the recommendation.

| Source type | Extraction | Classification | Translation |
| --- | --- | --- | --- |
| genuine | 69/76 | 59/68 | 2/7 |
| synthetic | 33/35 | 20/24 | — |

Luna at high reasoning recorded the comparison’s sole critical failure. It supplied a business registration number for the Canada Gazette KOHO notice, where the gold label specified an absent value. Luna at `none` reasoning recorded zero critical failures in the comparison and holdout.

Luna at `none` passed **2/2 official parallel French checks** and **0/5 provisional Spanish checks** on the comparison panel. On the Spanish notices it translated the Gazette masthead. The labels specify the notice titles inside that page. The same source-selection issue appeared on the Spanish holdout. Future calibration should adjudicate heading targets with bilingual reviewers and include more independent translations of business fields.

## Untouched holdout

| Model | Reasoning | Extraction | Classification | Translation | Accuracy score | Critical failures |
| --- | --- | --- | --- | --- | --- | --- |
| gpt-6-luna | none | 7/10 | 9/12 | 1/2 | 65.00 | 0 |

## Token cap and spend

Agent 1 used the 6,000 initial cap and 12,000 retry cap for this comparison. Maximum observed output was **4,338 tokens per measured attempt**. Maximum observed reasoning usage was **3,624 tokens**. The development and holdout sets incurred **0 cap retries**. Retain the measured finite caps for the current demo and revisit them with a wider range of multi-page documents.

Known estimated API usage in the recorded run was **US$2.0826** against a **US$10.00** budget. Unpriced attempts retained **US$0.5500** of budget reservation. A separate preliminary protocol check on a fictional specimen used an estimated US$0.00079.

Evaluation-only charges are separate from candidate production measurements. Compatibility smoke calls cost an estimated US$0.0861. Judge calibration cost US$0.0065 and grading calls cost US$0.1505.

## Implementation and verification

- Production Agent 1 and eligibility policy are in `kyb/agents.py`, `kyb/core.py`, and `kyb/data/policies.json`.
- Frozen fixtures and exact scoring are in `kyb/data/phase1/`, `kyb/phase1_eval.py`, and `kyb/phase1_grading.py`.
- Evaluation Lab sections and data-backed tooltips are in `kyb/app.py` and `kyb/phase1_results.py`.
- The original run recorded 60 passing KYB tests and 16 refund regression tests. Its browser check used recorded results.

[Results screenshot](../../output/phase1/results.jpg) · [Expanded measurements screenshot](../../output/phase1/measurements.jpg) · [Full measurement table screenshot](../../output/phase1/measurements-full.jpg)
