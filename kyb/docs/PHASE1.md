# Phase 1 · Agent 1 evaluation

[Live model comparison and completion report](PHASE1_RESULTS.md)

Agent 1 reads the selected page images once to transcribe KYB information, classify what the document is, and translate relevant non-English evidence. The merchant upload and isolated model evaluation use the same image preparation, instructions, and response schema. CedarPay evaluates eligibility in Python against its jurisdiction and verification-purpose policy. The application retains the preexisting fraud, validation, address, and decision workflow.

## Request and evidence

Agent 1 receives its field definitions, page count, original page numbers, and rendered images. It returns original printed values, separate issue and expiry dates, source excerpts and page references, semantic classification, and targeted English translations. Required values stay null when they cannot be established. Readability, conflicting readings, and skipped pages are represented explicitly.

The Responses API uses strict Structured Outputs and `store: false`. The default Agent 1 cap is 6,000 output tokens, with one retry at 12,000 after a response reports output-token-limit truncation. Use `KYB_MAX_OUTPUT_TOKENS_EXTRACTION` and `KYB_RETRY_MAX_OUTPUT_TOKENS_EXTRACTION` to override these limits. The evaluation adds both attempts to production latency and cost. An incomplete response cannot provide approval evidence. [Complete request and response schema](PHASE1_API_REQUEST.json)

## Golden cases and scoring

The frozen manifest identifies the origin, revision or retrieval date, file digest, evidence mode, answer provenance, and selection or holdout split for each case. The live candidate reads the document images. Python uses the gold labels to score its answers separately. The same selected inputs and grading contract apply to every eligible configuration. [Corpus provenance and local snapshots](../data/phase1/README.md) · [Frozen dataset manifest](../data/phase1/manifest.json)

The 23 development documents include seven UK Companies House filings, five Spanish Boletín Oficial del Registro Mercantil notices, three Oregon registry records rendered as PDFs, two Canada Gazette French notices and six synthetic CedarPay specimens. The three genuine holdout documents were reserved before inference. The holdout assesses the selected development configuration and stays outside ranking. Its size limits conclusions about performance across jurisdictions and languages.

| Accuracy metric | Weight | Development checks | Holdout checks | What counts as a pass |
|---|---:|---:|---:|---|
| Extraction | ⅓ | 111 | 10 | The original extracted value equals the gold string after collapsing whitespace. Punctuation, leading zeros and spelling must match. An absent value passes when the answer provides an explicit null for the required field. |
| Classification | ⅓ | 92 | 12 | Match the canonical document type, issuer, language or jurisdiction. The issuing authority comparator normalizes case and punctuation and uses predefined aliases. Each labeled attribute contributes one check. |
| Translation | ⅓ | 7 | 2 | A fixed GPT-5.4 judge compares the candidate translation, original source meaning and independent English reference. Substantively equivalent wording passes. Material omissions, additions, mistranslations and factual changes fail. Only annotated headings contribute checks. French references come from official parallel notices. Spanish references are provisional and lack independent bilingual review. |

Each percentage divides correct checks by applicable checks. Accuracy is the arithmetic mean of the three percentages. Equal weights preserve the influence of classification and translation when extraction has more checks. Missing or unusable responses lose the applicable checks. An unavailable judge verdict or a missing metric denominator makes the ranking incomplete.

P50 is the median document processing time. P90 accounts for slower documents and corresponds to the time by which about 90% finish. The benchmark separately normalizes P50 and P90 using 100 × (maximum − candidate) ÷ (maximum − minimum), assigning 100 to every candidate for an equal-value metric. Latency combines 75% normalized P50 with 25% normalized P90. Zero is the slowest observed member of the comparison, regardless of whether the requests succeeded.

Estimated cost per attempted document sums known billable usage across requests and retries. Uncached input tokens are total input minus cached input. Uncached input, cached input and billed output each use their applicable rate. Billed output already includes reasoning tokens. Incomplete usage leaves the full estimate unknown. The estimate uses recorded usage and rate assumptions, so invoiced charges can differ. Normalize average cost using the same lower-is-better formula and full credit for ties. Pricing differences can materially affect operating expenses at scale.

All three scores range from 0 to 100. The overall score adds 80% accuracy, 10% latency and 10% cost. Accuracy matters most because incorrect document understanding can lead to incorrect KYB decisions. Latency affects the merchant experience and cost affects scalability. [Recorded worked example and comparison matrix](PHASE1_RESULTS.md#provisional-model-comparison)

## Retry and failure accounting

The evaluator disables automatic SDK retries. It allows one initial attempt and one retry for predefined technical failures. A technical retry waits 0.5 seconds. Output-token truncation shares the same retry allowance and raises the stage cap from 6,000 to 12,000 by default. Grade the final answer and include elapsed time and known charges across both attempts. A valid incorrect answer receives its grading result on its first attempt. The translation judge separately retries eligible technical failures under its fixed grading contract. Judge timing and expenditure are recorded separately outside operational measurements.

The primary accuracy denominator keeps all applicable checks. Report technical service failures, incomplete or invalid responses, refusals and retry recovery separately from wrong answers. Report answer accuracy as correct documents over gradable documents and overall task success as correct documents over attempted documents. A correct document passes every applicable check. The service failure rate is service failures over attempted documents. The retry rate is retried documents over attempted documents and the recovery rate is usable responses after retry over retried documents. Terminal time includes failed cases. Diagnostic latency additionally compares usable responses and failures.

## Candidate scope

| Model | Requested reasoning to evaluate | Standard short-context input / cached input / output per million tokens |
|---|---|---:|
| GPT-6 Luna | None, low, medium, high | US$0.10 / 0.01 / 0.50 |
| GPT-6.1 Terra | None, low, medium, high | US$1.00 / 0.05 / 5.00 |
| GPT-6.2 Sol | Low, medium, high | US$2.00 / 0.10 / 10.00 |

The project can retrieve all three model IDs. The model catalog lists vision input and Structured Outputs support for all three, and explicitly says GPT-6.2 Sol rejects `none`. The live smoke checks exercise the requested combinations using the application contract. Smoke failures are diagnostic. The development cohort retains all 11 supported configurations. Pricing uses measured usage and published rates. [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna) · [GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra) · [GPT-6.2 Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol) · [OpenAI pricing](https://developers.openai.com/api/docs/pricing)

Luna tests the low-cost route for routine work. Terra tests whether a middle tier provides a better trade-off. Sol tests whether higher accuracy justifies more latency and cost. Astra was excluded to keep the comparison focused on the high-volume workload and control evaluation spend. Its incremental performance is unmeasured. [Measured findings and concurrency investigation](PHASE1_RESULTS.md)

## Fixed-concurrency reproduction

CedarLens defaults to one request at a time for isolated latency. Interleave configurations within each frozen development document in deterministic rotated order. Finish the document before the next one. A single worker pool applies globally within the candidate phase, so the limit also bounds each document round. Reuse the same rendering pathway, prompt, response schema, scoring, service tier and retry rules. Benchmark translation judging after document requests and exclude its time from CedarLens latency. Confirm the development leader on the separate holdout. Each full run normalizes measurements only across its own comparable cohort.

Choose a new output path and confirm that other paid sweeps on the same API project are idle before launching. The CLI cannot observe benchmarks running in unrelated processes or on other machines. Run the offline estimate first. It validates the corpus and reports maximum call counts and rolling reservations without API access.

~~~sh
python -m unittest discover -s kyb/tests -v
python -m kyb.phase1_eval --validate-dataset
python -m kyb.phase1_eval --estimate-only
~~~

Based on recorded receipts, budget about US$2.15–2.30 for a fresh full sweep before new retries, depending on caching. The 253 recorded development call latencies sum to about 39 minutes. Allow roughly 43 minutes for sequential calls under similar performance, plus local processing and retries. The plan allows up to 350 inference tasks, including compatibility checks, reference judging and the holdout. One retry per task yields at most 700 inference attempts, excluding model-catalog reads. The client uses a 90-second timeout and a 0.5-second delay for eligible technical retries.

The rolling US$10 default budget checks each document round or judge batch. The largest recorded-panel development reservation is US$1.144 per round and total development reservations sum to US$26.312 across 23 rounds. Reservations roll forward to measured cost, retaining a conservative allowance for unknown charges. The totals therefore reflect bounded exposure assumptions across rounds and do not forecast spend or guarantee full coverage.

~~~sh
python -m kyb.phase1_eval --workers 1 --budget-usd 10 \
  --out runs/kyb-phase1/fixed-concurrency-comparison.json
~~~

If the time budget requires multiple workers, use one fixed limit for the full cohort and record it. The resulting latency characterizes that concurrency condition. Production throughput and load are separate measurements. Keep earlier reports for audit. Historical subset retests and runs with incomplete comparable candidate coverage are provisional.

## Expanded translation evaluation proposal

`cedarlens-translation-v2.0.0-draft` is a separate annotation panel on the existing frozen documents. It augments the versioned answer key while preserving the original manifest, candidate outputs, judge receipts, and rankings. The existing documents provided enough distinct targets for this expansion. [Translation answer key and calibration controls](../data/phase1/translation_targets_v2.json) · [Frozen corpus provenance](../data/phase1/README.md) · [Controlled v1 results](PHASE1_RESULTS.md)

| Split and language | Documents | Translation checks | Reference provenance |
|---|---:|---:|---|
| Comparison, Spanish | 5 | 23 | 1 official institutional term, 22 provisional AI translations |
| Comparison, French | 2 | 10 | 10 official publisher parallels |
| Holdout, Spanish | 1 | 6 | 6 provisional AI translations |
| Holdout, French | 1 | 3 | 3 official publisher parallels |

The 33 comparison checks include short titles, an agenda label and issuer terminology, plus clauses covering corporate form, ownership, registered offices, voting, filing obligations, capital, regulator authority and the distinction between a proposed application and an approval. The examples cover dates and deadlines, conditional language, negation and materially limiting qualifiers. Any business name or identifier inside a passage is preserved verbatim. The offline audit found zero repeated normalized source excerpts. Rights clauses with different documents or conditions are independently checked. The corpus still represents corporate notices from two publishers. Several checks share each source document, so 33 checks are seven document observations with repeated measurements.

The French references come from the official English notice printed beside the French source. The source spans in all three rasterized French snapshots were checked visually against the original publisher pages. The Spanish original excerpts were matched against the text on the frozen PDF pages. The publisher provides official English wording for the BORME institutional term. I found no official English translations of the six Spanish notices. Their 28 remaining references were drafted from the Spanish pages independently of CedarLens responses and cross-checked by a separate AI reviewer. They remain provisional. The panel contains zero independently human-validated references. A bilingual human review of the provisional labels would establish independently human-validated status before an authoritative v2 model comparison. EU translations provide terminology context for concepts such as registered office and conversion. [Canada Gazette KOHO](https://gazette.gc.ca/rp-pr/p1/2026/2026-03-28/pdf/g1-16013.pdf#page=32) · [Canada Gazette Cidel](https://gazette.gc.ca/rp-pr/p1/2013/2013-05-18/pdf/g1-14720.pdf#page=24) · [Canada Gazette Firstcan](https://gazette.gc.ca/rp-pr/p1/2004/2004-09-11/pdf/g1-13837.pdf#page=33) · [BORME English terminology](https://www.boe.es/diario_borme/ayuda.php?lang=en) · [EU company-law terminology](https://eur-lex.europa.eu/eli/dir/2019/2121/oj/eng)

### Saved-response coverage

The 11 saved configurations have 363 possible target and configuration pairs under the new comparison panel. Only **26/363** have a stored English translation with matching source text and cited page. This includes 23 heading matches and three issuer-term matches. One target has matching output from every configuration. All 308 pairs for the other 28 source spans lack a corresponding output slot in v1, and 29 additional pairs use a different or missing source. The saved winner has 1/9 matching holdout targets. These counts measure reuse eligibility. Semantic translation accuracy requires a judge verdict on the matched translation. The unsupported passages cannot be graded fairly from the v1 responses. [Saved controlled report](../../runs/kyb-phase1/2026-12-06-cedarlens-controlled-serial-v1.json)

The offline command verifies the base manifest and document hashes, checks selected pages and available source text, counts aligned saved translations and validates the proposed calibration request payloads. Its output contains no scores for the draft panel.

```sh
python -m kyb.translation_eval_audit
```

### Proposed CedarLens request and grading

Use one new versioned image request per configuration and document. Preserve the extraction and classification fields, specify the primary title as the notice title printed inside the document, and add a bounded `translated_evidence` list. Each item has `category`, `original_page_number`, `source_text`, and `english_translation`. Ask for up to eight short, single-purpose KYB passages on supplied pages. Prioritize entity status and ownership, filing or regulatory action, addresses where context needs translation, dates, and material conditions or exceptions. Require a verbatim original quote and keep legal names, identifiers, and street names intact inside the English translation. An English-only document returns an empty evidence list. The candidate receives the same task instructions and document images across configurations. Held-out answers, English references, source highlights and annotation IDs remain offline.

Freeze the matching rule before a sweep. Match the source page and full target text after harmless normalization. Require each evidence item to cover the complete target. Keep missing or mismatched source passages separate from semantic errors for diagnostics. Send only a source-aligned answer to the fixed judge and record the exact source excerpt, vetted reference and candidate translation. The candidate identity and reasoning settings stay outside the judge request. Use `gpt-5.4-2026-03-05` at low reasoning for every configuration. Equivalent wording passes when it preserves material meaning. Changes to legal effect, facts, dates, numbers, conditions, or negation fail. When publishing the v2 matrix, include all applicable targets in translation accuracy, including missing answers, and report official/provisional reference counts, per-language accuracy and source coverage as diagnostics. Keep the existing equal one-third accuracy components, overall 80/10/10 weights, and request-level retry rules. [Fixed judge model](https://developers.openai.com/api/docs/models/gpt-5.4)

The four original calibration examples passed in the controlled v1 run. The draft adds a separate 14-control calibration suite covering exact answers, faithful paraphrases, and paired material errors. The offline check confirms seven matched pass/fail sets and the blinded judge input. Live validation of these new controls is pending. Run them with the fixed judge before grading the v2 panel and stop if the results disagree with the expected controls. The historical Evaluation Lab now shows the measured French and Spanish counts and reference provenance for its own run. [Calibration controls](../data/phase1/translation_targets_v2.json) · [Controlled v1 receipts](../../runs/kyb-phase1/2026-12-06-cedarlens-controlled-serial-v1.json)

### Budget before a paid run

The comparable v2 matrix requires 253 fresh development candidate requests, 11 compatibility requests, and three candidate holdout requests after selection. Budget for up to 363 development judgments, nine holdout judgments, and 14 calibration calls when all targets are aligned. The 2026-12-06 control cost $2.19355 and took 44 minutes. Its 77 development judgments averaged $0.00190 and 1.65 seconds. For longer passages, allow approximately $0.0021–$0.0031 per judgment and 1.7–2.6 seconds, including the fixed judge's billed output. Allow about $2.20–$2.60 for fresh candidate requests and compatibility checks. The combined estimate is **$3.00–$3.80 in additional API spend and 55–70 minutes at one request in flight**, excluding unusual retry or service delays. Token use and provider caching can move the estimate. This work prepared the panel, audit and reporting only. The proposed candidate contract and expanded judge controls have no live v2 results. [Historical measured costs](../../runs/kyb-phase1/2026-12-06-cedarlens-controlled-serial-v1.json) · [Judge token pricing](https://developers.openai.com/api/docs/models/gpt-5.4)

## Production monitoring

Sample real submissions and adjudicate them asynchronously, including missing, multilingual, and reviewed cases. Use bilingual reviewers periodically to check a slice of translation judgments. Track exact field accuracy, critical identifier and fabrication errors, classification errors, and the impact on final decisions by language, document type, served model version, and policy version. Pair accuracy with measured retry rates, cost, and latency before considering runtime routing changes. Citation and abstention behavior are covered by safety regressions and can be independently scored in a later phase.
