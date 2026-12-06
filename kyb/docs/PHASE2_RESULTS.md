# CedarGuard evaluation results

Run date **6 December 2026**. [Evaluation methods and reproduction](PHASE2.md) · [Executed OpenAI request and schema](PHASE2_API_REQUEST.json)

**CedarGuard outcome.** GPT-6.1 Terra with reasoning set to `none` led the comparison at **68.74/100**. It detected **17 of 50** manipulated receipts and missed the other **33**. Use it as the lead configuration for further evaluation. The measured miss rate calls for human review before production routing. CedarGuard’s fictional demo route remains GPT-6 Luna at low reasoning.

## Comparison panel

All 11 eligible configurations completed the same 100-receipt comparison panel. It contained **50 manipulated** and **50 unmanipulated** samples from distinct original groups. The publisher’s separate test split supplied **20 holdout receipts**, 10 from each class. The source images are scans of actual receipts. The benchmark’s alterations were constructed by volunteers, and its negative examples include legitimate annotations. The published labels stayed outside every request. Receipt-level accuracy measures a proxy for visual manipulation on this benchmark. Business registration certificates have different layouts and alteration patterns. [Find it again! research release](https://l3i-share.univ-lr.fr/2023Finditagain/) · [Provenance and reuse details](../data/phase2/README.md) · [Frozen manifest](../data/phase2/manifest.json)

All 11 configurations passed the live vision and Structured Outputs smoke test. The evaluated model IDs and settings appear in the table. GPT-6.2 Sol supports low, medium and high reasoning in this comparison. [Preflight receipts](../../runs/kyb-phase2/cedarguard-preflight-phase2.json) · [Sol model documentation](https://developers.openai.com/api/docs/models/gpt-6.2-sol)

## Model comparison

Overall score weights balanced detection accuracy at **80%**, latency at **10%**, and cost at **10%**. The latency score combines normalized P50 at 75% and normalized P90 at 25%. Scores are out of 100. All 11 rows have complete measured cost and timing. [Final report and case-level receipts](../../runs/kyb-phase2/cedarguard-find-it-again-v1-retest.json)

| Rank | Model | Reasoning | Accuracy | Latency | Cost | Overall |
|---:|---|---|---:|---:|---:|---:|
| 1 | gpt-6.1-terra | none | 63.00 | 86.08 | 97.28 | **68.74** |
| 2 | gpt-6.2-sol | medium | 69.00 | 72.41 | 20.95 | 64.54 |
| 3 | gpt-6.2-sol | low | 65.00 | 73.53 | 28.55 | 62.21 |
| 4 | gpt-6-luna | none | 51.00 | 100.00 | 100.00 | 60.80 |
| 5 | gpt-6.1-terra | low | 55.00 | 84.92 | 68.30 | 59.32 |
| 6 | gpt-6.1-terra | medium | 55.00 | 74.59 | 63.24 | 57.78 |
| 7 | gpt-6.1-terra | high | 59.00 | 27.88 | 47.54 | 54.74 |
| 8 | gpt-6.2-sol | high | 66.00 | 9.39 | 0.00 | 53.74 |
| 9 | gpt-6-luna | medium | 46.00 | 69.04 | 98.58 | 53.56 |
| 10 | gpt-6-luna | high | 44.00 | 67.17 | 98.04 | 51.72 |
| 11 | gpt-6-luna | low | 40.00 | 83.63 | 99.11 | 50.27 |

### Underlying measurements

| Model | Reasoning | Manipulated detected | Unmanipulated cleared | Missed manipulations | False flags | Unable to assess | P50 (s) | P90 (s) | Cost per case (US$) | Mean tokens input / output / reasoning |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-6.1-terra | none | 17/50 | 46/50 | 33 | 4 | 0 | 2.331 | 3.418 | 0.000436 | 2047 / 62 / 0 |
| gpt-6.2-sol | medium | 30/50 | 39/50 | 20 | 10 | 1 | 2.911 | 4.680 | 0.005912 | 2097 / 172 / 48 |
| gpt-6.2-sol | low | 27/50 | 38/50 | 23 | 12 | 0 | 2.906 | 4.183 | 0.005367 | 2097 / 117 / 1 |
| gpt-6-luna | none | 8/50 | 43/50 | 42 | 3 | 4 | 1.726 | 2.264 | 0.000240 | 2047 / 71 / 0 |
| gpt-6.1-terra | low | 11/50 | 44/50 | 39 | 6 | 0 | 2.345 | 3.846 | 0.002514 | 2047 / 94 / 37 |
| gpt-6.1-terra | medium | 10/50 | 45/50 | 40 | 5 | 0 | 2.644 | 6.110 | 0.002878 | 2047 / 166 / 110 |
| gpt-6.1-terra | high | 13/50 | 46/50 | 37 | 4 | 0 | 4.192 | 14.472 | 0.004005 | 2047 / 392 / 332 |
| gpt-6.2-sol | high | 30/50 | 36/50 | 20 | 14 | 0 | 5.652 | 9.886 | 0.007415 | 2097 / 322 / 198 |
| gpt-6-luna | medium | 8/50 | 38/50 | 42 | 10 | 2 | 2.970 | 5.777 | 0.000342 | 2047 / 275 / 200 |
| gpt-6-luna | high | 6/50 | 38/50 | 44 | 12 | 0 | 2.944 | 6.931 | 0.000381 | 2047 / 352 / 280 |
| gpt-6-luna | low | 4/50 | 36/50 | 46 | 14 | 0 | 2.430 | 3.689 | 0.000304 | 2047 / 199 / 123 |

The final comparison contains **1,100 gradable responses**, zero unresolved service failures, zero invalid responses, and seven valid unable-to-assess responses. No case in the final comparison required a retry. Answer accuracy and overall task success therefore equal the accuracy column for each configuration on this balanced panel. A recovery rate requires at least one retry. Reasoning tokens are already included in the output-token charge. [Pricing used to estimate cost](https://developers.openai.com/api/docs/pricing)

### Cost remeasurement

Terra `none` initially timed out on `CG-08FA1F8A8BBD`. Its single retry returned the correct answer and its own usage receipt. The first request returned no usage receipt. That first run had 100 gradable answers and 99 fully priced cases. I preserved it, repeated all 100 cases for that configuration under the original $10 budget, and recalculated the ranking. The retest used the same concurrency ceiling with only Terra in the request cohort. This can affect measured latency. The repeat received cached pricing for 98.9% of input tokens. If all configurations are repriced at uncached rates using the same observed usage and latency, Terra still ranks first at **66.05/100**, versus **64.54** for Sol medium. Terra would then cost about **$0.00236 per receipt**. The full benchmark, smoke test, retest and both holdout runs recorded **$3.4034** in estimated known charges, plus a **$0.1076** reservation for the attempt with unknown charges. [Original sweep](../../runs/kyb-phase2/cedarguard-find-it-again-v1.json) · [Separate retest receipts](../../runs/kyb-phase2/retest-attempts/cedarguard-find-it-again-v1-retest.json)

### Detection errors and holdout

Terra `none` had a **34% manipulated detection rate** and a **92% unmanipulated clearance rate**. Its cost and latency raised its composite score above Sol medium, which had the highest accuracy at **69%** and caught **30/50** manipulations. Terra's errors included a LOW assessment on `CG-0313D5407C8C`, a publisher-labelled manipulation with text removal and copy-paste, and a HIGH assessment on `CG-0A4D0D89DD92`, a publisher-labelled unmanipulated receipt. The detailed receipts carry each supporting finding and the observed risk.

On the reserved 20-case holdout, the final leader Terra `none` scored **14/20 (70%)**, detecting **5/10** manipulated receipts and clearing **9/10** unmanipulated receipts. Its five missed manipulations and one false flag are material. Sol medium was the provisional leader before Terra was remeasured. It scored **14/20 (70%)** on the same holdout earlier, detecting **8/10** manipulations and clearing **6/10** unmanipulated receipts. The holdout was used after ranking each time. These 20 cases do not support a reliable comparison of detection rates between the two models. Keep the report's development scores separate from holdout outcomes.

All recorded comparison and holdout calls finished within the initial output allowance. The largest recorded output was **1,905 tokens**, of which **1,771** were reasoning, on Terra high. Terra `none` used at most **189 output tokens**. Start a one-page follow-up experiment at a finite **3,000-token** initial allowance, with the bounded cap retry, and keep the demo at **6,000** while collecting multi-page usage.

## Live workflow and parallel execution

Four fictional CedarPay cases ran through the current workflow using GPT-6 Luna at low reasoning. CedarLens and CedarGuard started within 3–13 ms of each other and overlapped for 1.40–2.92 seconds. The parallel wall time measures the processing window for those two stages. Overall case latency also includes ingestion and downstream checks. Estimated API cost for these four cases was **$0.00495**, and median workflow latency was **9.13 s**. The runtime policy combines the recorded results in CedarResolve. [Raw workflow timing and request receipts](../../runs/kyb/2026-12-06-phase2-parallel-smoke-v1.json)

| Case | Expected decision | Observed decision | Two-stage wall time | Shared execution time |
|---|---|---|---:|---:|
| CP-K102 | Verified | Verified | 5.52 s | 2.92 s |
| CP-K121 | Verified | Human review | 5.44 s | 1.42 s |
| CP-K126 | Rejected | Human review | 4.69 s | 1.40 s |
| CP-K129 | Human review | Human review | 9.89 s | 2.92 s |

The sample produced **2/4 exact dispositions**. In CP-K121 the eligibility check was unable to corroborate the document type, so the address lookup remained gated. In CP-K126 CedarGuard missed the alteration. A separate registration-number mismatch kept the case out of automatic approval. CP-K129 remained in human review because the document type could not be corroborated. The workflow made zero false acceptances among the two cases where approval was incorrect. These four cases demonstrate execution and policy behavior. Production FAR and FRR require a substantially larger, independently adjudicated KYB workflow set.

```sh
python -m kyb.evaluate --model gpt-6-luna --reasoning low --cases CP-K102 CP-K121 CP-K126 CP-K129
```

In a separate two-case run with the benchmark leader, Terra `none` flagged the altered registration in **CP-K126** and CedarResolve rejected it. **CP-K121** still went to human review after the eligibility gate failed, even with CedarLens using Sol low. The workflow correctly kept the address lookup gated. The separate run measured **$0.03918** estimated API cost and **9.49 s** median workflow latency. [Raw candidate workflow receipts](../../runs/kyb/2026-12-06-phase2-leader-workflow-v1.json)

## Implementation and verification

- CedarGuard's independent vision call and CedarResolve's deterministic gate live in [agents.py](../agents.py) and the [versioned KYB policy](../data/policies.json). The two vision agents use the same [document ingestion and rendering path](../core.py).
- [Shared evaluation code](../eval_shared.py) applies the retry allowance and performance accounting to CedarLens, CedarGuard, CedarMatch, CedarLocate and the end-to-end workflow. Earlier CedarLens artifacts retain their scores. Where their receipts support it, Evaluation Lab also shows their historical reliability measurements. CedarMatch and CedarLocate retain their existing business logic and historical comparison results.
- The [CedarGuard evaluator](../phase2_eval.py), [remeasurement command](../phase2_retest.py), and [Results view](../phase2_results.py) own the benchmark, budget and report presentation.
- **72 automated tests passed.** The suite includes schema and page checks, output and timeout handling, grading denominators, cost and latency aggregation, deterministic policy, and parallel execution. The browser view showed the ranked 11-row matrix and kept the Sample documents tab available. [Agent outcomes screenshot](../../output/phase2/agent-outcomes.jpg) · [CedarGuard ranking screenshot](../../output/phase2/cedarguard-comparisons.jpg)
