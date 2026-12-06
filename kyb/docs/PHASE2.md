# CedarGuard — Visual tampering detection

CedarGuard evaluates document images for material visual evidence of manipulation. It reports a risk level and page-specific observations for Risk Operations. Document manipulation serves as an evaluation proxy for fraud. The benchmark measures visual detection on its document types and cannot establish merchant fraud detection accuracy.

[Live results, ranking, and failure analysis](PHASE2_RESULTS.md)

## Request and decision flow

CedarLens and CedarGuard start independently after document ingestion. Both receive the supplied source pages, with their original page numbers. Parallel execution lets each agent use a separately selected model, reasoning setting, prompt, and schema. The two model calls add image token consumption. The workflow records each call’s timing and their observed overlap.

CedarGuard receives the total page count, the supplied page numbers, and high-detail images. It returns `LOW`, `HIGH`, or `UNABLE_TO_ASSESS`. A `HIGH` result requires a specific visual finding. Any cited page must have been supplied. The implementation retains the rendered page as the upload presents it, including visible annotations and overlays. The evaluator uses the same ingestion and rendering path. Evaluation labels and source metadata stay with the dataset records. [Complete request and executed prompt](PHASE2_API_REQUEST.json)

| CedarGuard result | CedarResolve action |
|---|---|
| `LOW` | The visual check passes. Apply the remaining eligibility, coverage, field match, and expiry rules. |
| `HIGH` | Reject under the visual verification rule. Retain the observed evidence for review. |
| `UNABLE_TO_ASSESS` or unavailable result | Send the case for human review. |

CedarResolve produces its disposition using versioned Python policy. CedarMatch handles merchant information validation, and CedarLocate handles independent address verification when policy permits a lookup.

## Evaluation and ranking

The golden labels define manipulated and unmanipulated documents. The balanced accuracy score averages the HIGH detection rate across all manipulated documents and the LOW detection rate across all unmanipulated documents. A refusal, invalid output, or service failure contributes no correct detection. The separately reported reliability measures distinguish those outcomes from an incorrect classification.

The frozen Find it again! panel contains 100 comparison receipts, balanced 50/50, and 20 holdout receipts, balanced 10/10. The holdout comes from the publisher's separate test split. Full original images are used. Independent publisher labels distinguish benchmark-created manipulations from legitimate annotations. The corpus documentation records the pinned archive, screening procedure, and available reuse information. [Benchmark provenance](../data/phase2/README.md) · [Frozen manifest](../data/phase2/manifest.json)

The model selection weights are **80% accuracy, 10% latency, and 10% cost**. The latency score consists of 75% normalized P50 and 25% normalized P90. The cost score uses the measured token charges across attempted documents, including cached input and billable reasoning within output. Keep missing usage explicit and preserve the raw request receipts. Each configuration receives the same frozen cases, independent labels, and grading method. [Shared retry and reliability assumptions](../README.md#evaluation-retry-policy)

Evaluation Lab shows matrices by default. **Underlying Measurements** contains the class rates, reliability counts, timings, and estimated token charges. **Request and Response Traces** contains request inputs, instructions, schemas, and model outputs. Estimates use recorded usage and pricing. Actual charges appear on the invoice.

The intended sweep covers GPT-6 Luna and GPT-6.1 Terra at none, low, medium, and high reasoning, and GPT-6.2 Sol at low, medium, and high. These are deployment candidates for the expected workload. The relative suitability hypothesis is tested against the same data. [Luna model documentation](https://developers.openai.com/api/docs/models/gpt-6-luna) · [Terra model documentation](https://developers.openai.com/api/docs/models/gpt-6.1-terra) · [Sol model documentation](https://developers.openai.com/api/docs/models/gpt-6.2-sol)

The saved cost-coverage retest combines different scheduling windows, so the ranking is provisional. Terra with no reasoning led on cost and latency despite lower balanced accuracy than Sol medium. It missed 33 of 50 manipulated receipts and requires routing review. [Recorded matrices and decision rationale](EVALUATION_RESULTS.md)

## Reproduction

Configure the project key in the local environment. Preserve the frozen manifest, prompt version, source hash, and recorded outputs when comparing runs. Start with the small compatibility test before evaluating the benchmark.

```sh
python -m kyb.phase2_eval --preflight-only --out runs/kyb-phase2/preflight.json
python -m kyb.phase2_eval --dataset kyb/data/phase2/manifest.json \
  --preflight-report runs/kyb-phase2/preflight.json \
  --out runs/kyb-phase2/cedarguard-v1.json --workers 33 --budget-usd 10
python -m unittest discover -s kyb/tests -v
```

To recover missing usage coverage after a completed comparison, rerun the affected configurations on the frozen panel and save the new result under a separate name. The retest preserves the original artifact, keeps the original budget, and runs the reserved holdout for a newly selected leader.

```sh
python -m kyb.phase2_retest --source runs/kyb-phase2/cedarguard-v1.json \
  --out runs/kyb-phase2/cedarguard-v1-retest.json --run-new-holdout
```

## Reviewer feedback and future work

Risk Operations can adjudicate samples with the original document, page-specific findings, a reviewer decision and rationale, and any subsequently confirmed outcome. Reviewer approval alone provides insufficient evidence to label a source unmanipulated. Use independently adjudicated samples to investigate missed manipulations and false tampering flags. Keep training examples and prompt development cases separate from the final holdout.

A future experiment can test whether additional contextual evidence improves detection. Compare identical documents under the visual-only and contextual conditions, observing missed manipulation, false flags, confirmation bias, latency, and estimated cost.
