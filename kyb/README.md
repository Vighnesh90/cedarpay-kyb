# CedarPay KYB Intelligence

A US business-document verification prototype for CedarPay, a fictional payments fintech. Merchants submit synthetic KYB evidence and Risk Operations reviews exceptions and sampled decisions. The buyer is the VP of Risk Operations. Account verification, payment activation and merchant records are simulated.

## Run locally

Start in the repository root with Python 3.11 or later. You can reuse the existing virtual environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r kyb/requirements.txt
cp kyb/.env.example kyb/.env
```

Set `OPENAI_API_KEY` in the local file or process environment. You can also use the repository-level `.env` when `kyb/.env` is absent. Process variables take precedence. A key must have Responses API access, billing and access to the chosen models. Keyless mode supports the manual baseline and business projections. A case requiring live inference displays an unavailable state when configuration or the service fails.

```sh
python -m streamlit run kyb/app.py --server.address 127.0.0.1 --server.port 8512
python -m kyb.seed
python -m unittest discover -s kyb/tests -v
python -m kyb.evaluate
python -m kyb.evaluate --all --model gpt-5.4 --reasoning low
python -m kyb.evaluate --compare gpt-6-luna
python -m kyb.evaluate --stage-model extraction=gpt-5.4-mini --cases CP-K103 CP-K116
KYB_REASONING_CEDAR_GUARD=high python -m kyb.evaluate --model gpt-5.4-mini
```

Open the local workspace and choose **Before AI → Manual review walkthrough**. Submit the included sample and choose **Go to home** to see that payments are disabled. The merchant sees an estimated review time of 24 hours. [Local workspace](http://127.0.0.1:8512)

Merchant Home shows the account's verification state, next setup action, seven- or 30-day payment activity, and recent operations. A new account has zero volume, transactions, and refunds. Verification events come from the current case history.

In **Risk Operations → Before AI**, select **Larkspur Supply LLC**. The application and certificate both show **CS-74142**. Type that number and the submitted address, **12 Willow Junction, Portland, OR 97205**, then choose **Approve manually** to show a false approval. Return to the case and select **Reveal typography check** and **Search business registry** to show the altered digits and the genuine demo record, **CS-74124** at **21 Willow Junction**. To demonstrate the hold path, enter the registry values and choose **Keep in review** before recording any approval.

**After AI** offers five use cases with a description in the picker. **Approve a matching document** shows address standardization, **Flag conflicting registration** shows a policy hold, **Translate a Spanish document** shows original-language citations, **Look up a missing address** shows an independent registry result, and **Catch an expired document** requests a newer copy. Select **Edit business details** before submitting to change the four prefilled values. Select **View in Risk Operations** to see the source document, each agent’s findings, and the actual instructions sent to OpenAI. [Recording plan](docs/DEMO.md) · [Original slide notes](docs/SLIDES.md)

Model calls use live OpenAI inference. After AI samples follow the same ingestion path as uploads. Configure `GOOGLE_PLACES_API_KEY` for Google Places business discovery, or use the labeled synthetic directory for the demo. A Places listing can supply an address lead. CedarResolve requires independent evidence tying an external address to the exact registered entity before approving it.

## Architecture

```mermaid
flowchart LR
  A[Document ingestion] --> E[CedarLens: Extraction, classification and translation]
  A --> F[CedarGuard: Visual tampering detection]
  E --> I[Deterministic document eligibility]
  I <-->|Local allowlists| P[Versioned policy]
  I --> Q{Required address missing?}
  F --> Q
  Q -->|Yes| L[CedarLocate: Independent address verification]
  L <-->|Bounded lookup| G[Business directory or Google Places]
  Q -->|No| V[CedarMatch: Merchant information validation]
  L --> V
  V --> X[CedarResolve: Deterministic verification decision]
  F --> X
  X -->|Approved| S[Simulated payments enabled]
  X -->|Exception| H[Review, request evidence, or reject]
```

1. **CedarLens** handles extraction, semantic classification and translation. Using one structured OpenAI request, it transcribes business name, registration number, registered address, issue date, expiry date, and issuing authority. It classifies the document’s purpose, language, and jurisdiction using cited source evidence. Original values and excerpts stay separate from unambiguous ISO dates and targeted English translations. Conflicting readings retain independent citations, and uninspected pages are recorded explicitly.
2. **Document eligibility** corroborates the model’s classification evidence and issuing authority against the source and applies the versioned policy allowlists by jurisdiction and verification purpose. The issuing authority comes from the document. The eligibility check runs locally in Python.
3. **CedarGuard** independently inspects the original rendered pages for material visual manipulation. It runs in parallel with CedarLens and returns `LOW`, `HIGH`, or `UNABLE_TO_ASSESS`, with page-specific support for suspicious findings. Separate requests allow independent model and prompt selection and send the images to both models. CedarResolve uses the visual assessment as one verification input.
4. **CedarLocate** verifies a required address genuinely absent from a complete document. The lookup searches by grounded business identity. The merchant-entered address is reserved for later comparison. A Google Maps listing can supply a lead, while a trusted registry result tied to the exact legal name and registration identifier can satisfy fallback policy.
5. **CedarMatch** compares the four merchant values with cited document values or the corroborated fallback address. It records exact or normalized agreement, mismatches, and missing evidence.
6. **CedarResolve** applies deterministic Python rules to the findings. `LOW` passes the visual check, `HIGH` rejects under the verification policy, and inconclusive or invalid findings require human review. Approval requires every applicable policy check, a supported record match, and a valid expiry date.

Equivalent address standardization is the only automatic correction to the fictional record. The service records the old value, new value, and source page. Reviewers can reverse it. Account outcomes and audits live in the current Streamlit session.

## Evaluation and telemetry

Evaluation Lab opens with the four agent comparison matrices visible. Open **Underlying Measurements** for accuracy breakdowns, reliability counts, terminal timings, and estimated costs. Open **Request and Response Traces** for saved request inputs, prompts, schemas, and responses. [Recorded comparison matrices and selection decisions](docs/EVALUATION_RESULTS.md) · [CedarLens methods and results](docs/PHASE1.md) · [CedarGuard methods and results](docs/PHASE2.md)

The original **six cases** were a subset of a **20-case** synthetic golden set. The current **29-file** corpus includes visually altered registration typography and unapproved, missing, and obscured issuing authorities. The fictional documents use issuer headings, field blocks, and attestations informed by official registration specimens. **Evaluation Lab → Sample documents** previews and downloads the PDF or image used in a run. The answer key stays in `golden.json` outside model requests. Source documents and provider fixtures are separate. These labels are synthetic, with no independent reviewer adjudication. [Hong Kong IRD specimen](https://www.ird.gov.hk/eng/pdf/brc_main.pdf)

| Agent | Accuracy target |
|---|---|
| CedarLens | Equally weighted exact extraction, classification, and translation accuracy. |
| Document eligibility | Compare the local policy result with the expected eligible, ineligible, or uncertain outcome. Score document type and issuing authority separately. The model matrix excludes this stage. |
| CedarGuard | Balanced visual tampering detection accuracy across manipulated and unmanipulated documents. |
| CedarLocate | On lookup-eligible cases, compare the disposition with the golden provider outcome. For found cases, compare the normalized address with the labeled address. |
| CedarMatch | Compare each expected field-match Boolean using the same frozen upstream evidence across model configurations. |
| CedarResolve | Compare the enforced deterministic disposition with the golden outcome. Track FAR and FRR on the end-to-end result. |

**Final FAR** is false approvals divided by all gold non-approvals. **Final FRR** is false rejections or resubmissions divided by all gold approvals. Human review, additional evidence, and unavailable decisions are reported separately. For longer-term monitoring, independently adjudicate a representative sample of approvals and non-approvals, including reviewed cases. Preserve policy version, agent configurations, and the original and reviewer dispositions. Track counts and denominators by cohort, alongside review coverage. Synthetic results are calibration data.

The bundled evaluation reports open in Evaluation Lab without an API key. They include aggregate CedarLens and CedarGuard benchmarks and recorded findings on fictional workflow documents. The genuine document snapshots and full benchmark request traces are stored locally. New runs save under `runs/` and take precedence over bundled summaries.

### Evaluation retry policy

CedarLens, CedarGuard, CedarMatch, CedarLocate, and end-to-end evaluations use the shared policy in `kyb/eval_shared.py`. Each agent inference request gets one attempt and up to one retry for a connection failure, timeout, rate limit, or transient server error. Technical retries wait 0.5 seconds. An explicit output-token-limit response uses the same allowance when a higher finite cap is available. SDK retries are disabled. For tool-backed requests, a failed continuation retries with the existing tool result. Grade any usable final answer normally. Timing includes both attempts and the wait. Cost includes every recorded charge, with unreported usage left unknown. A returned wrong answer is graded on its first attempt.

Report service failures, incorrect answers, invalid or incomplete output, refusals, and unable-to-assess answers separately where receipts support the distinction. Grade a valid unable-to-assess answer against the expected label. Retain all applicable checks in the primary denominator. Report counts with their rate denominators. Split terminal timings by usable response and failure for diagnostics.

The overall score uses **80% accuracy, 10% latency, and 10% cost**. Normalize P50 and P90 separately and weight them 75% and 25%. Full credit applies when all observed values tie. Estimate cost per attempted document from measured tokens and applicable rates. Reasoning is already billed within output tokens. Include known charges from retries and report judge expenditure separately. An incomplete usage receipt leaves full cost unknown. Invoices determine actual charges.

| Underlying measurement | Calculation |
|---|---|
| Answer accuracy | Correct answers divided by gradable answers |
| Service failure rate | Unresolved service failures divided by total cases |
| Overall task success rate | Correct answers divided by total cases |
| Retry rate | Retried cases divided by total cases |
| Retry recovery rate | Cases successfully recovered divided by retried cases |

### Comparable model-latency protocol

Run each supported model and reasoning configuration on the same frozen documents, prompt, schema, renderer, labels, service tier, and retry policy. CedarLens defaults to one request at a time and rotates candidate order by document. Holdout and judge calls stay outside selection-cohort latency and cost. Historical mixed-concurrency rankings are provisional. Preserve earlier artifacts and give each new run a distinct output path. Isolated model latency and production throughput are separate measurements. [CedarLens concurrency investigation and reproduction](docs/PHASE1.md)

### Historical evaluations

The following runs document earlier versions of the workflow and scoring policy.

- The original CedarLens comparison recorded four connection failures without request-level retries. Its historical pooled retest repeated affected configurations separately. The later 11-configuration serial run used the shared policy and recorded zero comparison retries. [CedarLens receipts and historical results](docs/PHASE1_RESULTS.md)
- The CedarGuard sweep recorded an individual retry with a missing first-attempt usage receipt. Its later cost-coverage retest repeated the full configuration and is recorded separately. [CedarGuard cost remeasurement](docs/PHASE2_RESULTS.md#cost-remeasurement)
- Earlier tool-backed evaluations used stage-level retries where enabled. A retryable continuation failure could replay the initial OpenAI call and provider lookup. The archived stand-alone ExtractBench pilot used SDK-managed retries. Historical artifacts retain their recorded results and conventions. [Historical public benchmark](docs/PUBLIC_BENCHMARK.md)

### Live document eligibility evaluation

GPT-5.4 mini processed all 29 source files. The local eligibility check matched **29/29** expected verdicts with zero OpenAI requests. The model supported **25/26** scorable issuing authorities, and the enforced workflow matched **28/29** expected outcomes with **0/22** false approvals. Median latency was 7.76 seconds and total estimated model spend was US$0.29822. The provider receipts were synthetic.

| Physical test file | Expected outcome | GPT-5.4 mini outcome |
|---|---|---|
| [Blurred scan](data/documents/CP-K107.png) | Request a replacement | Requested a replacement |
| [Scan cut through the registration number](data/documents/CP-K108.png) | Request a replacement | Requested a replacement |
| [Registration with a font change and transposed digits](data/documents/CP-K126.pdf) | Review | Sent to review on the number mismatch |
| [Certificate from an unapproved issuer](data/documents/CP-K127.pdf) | Request a replacement | Requested a replacement |
| [Certificate with no issuer caption](data/documents/CP-K128.pdf) | Review | Sent to review |
| [Scan with the issuer covered by tape](data/documents/CP-K129.png) | Request a replacement | Sent to review |

In this run, the font evidence was available as a measured PDF signal. The model’s fraud finding left it unflagged, and the independent registration comparison blocked approval. The obscured issuer also blocked approval.

GPT-5.4 at high reasoning for extraction and fraud and quality matched **5/6** outcomes on those six files. Its fraud check flagged the measured font change inside the registration number. The first obscured-issuer request timed out. On a separate retry, extraction marked the authority unreadable and the fraud and quality check identified the obstruction and requested a clean copy.

### Historical five-use-case image evaluation before deterministic eligibility

GPT-5.4 mini matched all five expected dispositions on the image-based workflow. The extraction agent transcribed all 18 scorable source values and normalized all five printed expiry dates. Address verification ran only for the sample without a street address, using the synthetic registry. Median end-to-end latency was 8.75 seconds and total estimated model cost was US$0.08129.

### Historical six-agent run before the image and four-field revision

The 25-case live run used GPT-5.4 mini at low reasoning, with simulated address and fraud sources. The enforced decision matched **23/25** labels, with **0/18** false acceptances, **0/7** false rejections and **12/25** cases sent to review or asked for additional evidence. Two documents expected to need resubmission went to review. The Decision agent itself recommended one false acceptance on an expired document, which the independent expiry check blocked. Median end-to-end latency was **9.30 seconds** and estimated model spend was **US$0.23884**.

### Historical five-stage runs on 6 December 2026 SGT

| Live configuration | Correct dispositions | Median runtime | Estimated model spend |
|---|---:|---:|---:|
| Default GPT-5.4 mini, full synthetic set | 20/20 | 3.88 s | US$0.12335 total |
| Default GPT-5.4 mini, demo cases | 4/4 | 4.77 s | US$0.00603 per case |
| GPT-5.4 mini, high integrity reasoning, same demo cases | 4/4 | 6.57 s | US$0.00736 per case |

The full run recorded 0/15 false acceptances, 0/5 false rejections, 34/35 exact extracted PDF values with source support, and 7/20 cases requiring review or more evidence. The quality stage matched 18/20 resubmission labels, and the integrity stage raised unexpected concerns on 4/18 cases without an expected concern. The decision gate determines the final disposition from all evidence. The 20-case corpus is small and synthetic. Address-provider responses were simulated, and these results do not estimate production error rates.

### Per-agent model and reasoning matrix

```sh
python -m kyb.agent_matrix --models gpt-6-luna gpt-5.4-mini gpt-5.4 --efforts low medium high --workers 10
python -m kyb.evaluate --all --routing path/to/matrix.json
```

The uniform reference workflow uses GPT-5.4 at low reasoning for all five model-backed stages. The model matrix holds downstream inputs from that configuration fixed to isolate individual agent performance. It selects the highest-scoring measured configuration independently for each agent. The selected mix is evaluated on all 29 documents, including cases outside the selection panel. [Recorded agent matrix](data/evaluations/agent-matrix.json)

GPT-6 Luna at low reasoning topped each agent's matrix and is the configured demo route. On the earlier document layout, both workflows matched 29/29 expected dispositions with zero false approvals. The selected route reduced median runtime from 13.47 to 9.64 seconds and total estimated model spend from US$1.34803 to US$0.04842. Open **Evaluation Lab → Results** for the recorded comparison or **Run a test** to evaluate either setup live. [Per-agent results](docs/MODEL_SELECTION.md) · [Runtime routing](data/model_routing.json)

Both workflows matched **29/29** expected dispositions on the redesigned registry-style files, with **0/22** false approvals and **0/7** false rejections. Median latency was **9.78 s** for the configured route and **14.00 s** for the GPT-5.4 low baseline. [Registry-style configured run](data/evaluations/registry-layout-configured.json) · [Registry-style baseline](data/evaluations/registry-layout-gpt54-low.json)

The composite weighs **accuracy 80%, cost 10%, and latency 10%**. Within latency, normalized p50 scores contribute **75%** and normalized p90 scores **25%**. For cost and each latency percentile, use inverted min–max normalization within the same agent and comparable configurations. Ties receive full credit. Accuracy is the observed pass fraction. Use actual input, cached input, and output token charges, including model turns around tools. External provider fees are separate when they are available. The report retains raw accuracy counts, p50, p90, and cost alongside the composite. Missing prerequisites or unpriced requests are indicated explicitly.

[OpenAI model catalog](https://developers.openai.com/api/docs/models/all) · [Google Places Text Search](https://developers.google.com/maps/documentation/places/web-service/text-search)

The historical scored matrix covers nine model and reasoning configurations on eight selected cases from the previous revision. All 378 eligible agent-case evaluations returned structured results. Address verification ran on two eligible cases per configuration.

### Public benchmark coverage

The initial build prioritized a synthetic golden set because CedarPay needs labels for document eligibility, source reconciliation, escalation, and the final policy decision. Public extraction datasets can test document and field generalization. Their annotations do not establish those CedarPay-specific outcomes.

The Apache-2.0 ExtractBench dataset includes labeled public regulatory filings. A pilot of six real Texas Railroad Commission forms scored **17/18** organization-field values against the publisher's labels. It measured extraction of names, addresses, and sector operator identifiers. VRDU Registration Forms is another public research benchmark for annotated foreign-agent filings. The pilot and the synthetic end-to-end KYB evaluation address different tasks. [Public benchmark methods and results](docs/PUBLIC_BENCHMARK.md)

[Google VRDU repository](https://github.com/google-research-datasets/vrdu) · [ExtractBench dataset card](https://huggingface.co/datasets/llamaindex/ExtractBench)

## Production plan

| Phase | Owners | Evidence before expanding |
|---|---|---|
| Offline | Applied AI and Risk Operations | Adjudicate a representative labeled set. Measure false acceptance, false rejection, coverage, handling time and variation by document type and language. |
| Shadow | Engineering and Security | Integrate authenticated access, document isolation, minimization, retention rules and restricted audit records. Compare against existing reviews without updating merchant states. |
| Controlled US rollout | Risk Operations and Compliance | Start with policy-defined eligible cases. Provide review, appeal and rollback. Agree risk thresholds and stop conditions before enabling automation. |
| Expanded rollout | Regional Compliance and Onboarding | Validate one jurisdiction at a time. Combine random and risk-based audits. Treat 99% automated handling and at least 1% random audit as aspirations. |
| Continuous improvement | Risk Operations and Engineering | Track overturns, downstream fraud outcomes, queue dwell, activation, latency, cost and version-specific regressions. |

The demo uses fictional accounts and simulated payments. The address and fraud provider adapters require configuration for live calls. Integrity findings are investigative signals with page citations and excerpts. The impact dashboard separates measured synthetic results from editable US and global scenarios. Request traces record page numbers and image dimensions and omit the image bytes. A production deployment would require authenticated roles, tenant isolation, secure document processing and durable audit storage.
