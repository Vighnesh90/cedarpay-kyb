# Public document benchmark

CedarPay’s configured extraction model, **GPT-6 Luna with low reasoning**, matched **17 of 18 labels (94.4%)** in a live pilot on six genuine Texas Railroad Commission filings. The pilot tested three organization fields on the visible top section of each filing. It used a separate, task-specific extraction prompt and the app’s effective model routing.

| ExtractBench field | Matches | Labeled fields |
|---|---:|---:|
| Operator organization name | 6 | 6 |
| Operator mailing or business address | 6 | 6 |
| Railroad Commission operator number | 5 | 6 |
| **Total** | **17** | **18** |

All six requests returned usable responses. The missed field was the operator number on `short/P4-83-211_35`. The publisher’s comparator and the stricter whitespace-only exact comparison both gave 17 of 18. The Railroad Commission assigns its own P-5 operator identifier, which is separate from Texas Secretary of State company registration. [Texas Railroad Commission’s Organization Report instructions](https://www.rrc.texas.gov/media/j3ahbj2z/section_a.pdf#page=14)

## Data and method

ExtractBench v1.1 contains 370 documents across 67 types, including 325 real documents. The pilot selected three H-12 enhanced recovery applications, two P-4 compliance and transportation forms, and one W-1 drilling application. All are tagged `source:real` and have publisher labels for three organization fields. This small, selected sample from one agency provides evidence about model transcription on those excerpts. Separate evaluation is required for the app’s full five-field extraction prompt, company registration, expiry, issuer recognition, document fraud, and merchant eligibility. [Dataset and Apache-2.0 license](https://huggingface.co/datasets/llamaindex/ExtractBench#copyright-statement) · [Pinned v1.1 revision](https://huggingface.co/datasets/llamaindex/ExtractBench/commit/51bf3a03eb7feeaef8952be1fc2fc7f924ee72dc)

The program verifies the label split and individual source PDF hashes against the publisher’s manifest. It renders only the visually inspected organization sections of page one for inference, with no signature blocks or personal identification fields. The output keeps case IDs, effective model settings, provider receipt IDs, timing, token counts, and field-level match flags. Source PDFs, extracted values, gold values, and request images are kept in memory during the run. The script uses `store=False` for the API requests. [Publisher manifest](https://huggingface.co/datasets/llamaindex/ExtractBench/blob/main/harbor-manifest.json)

Each case contributes one score per field, including unsuccessful requests. The adapted comparator uses each field’s published evidence values and its `case_insensitive` or `address` rule. Both rules normalize punctuation, case, and whitespace and use a 0.90 Jaro-Winkler threshold for nonidentical strings. The script also counts equality after that normalization and equality after collapsing whitespace only. The score is a count of correct scalar fields divided by all requested scalar fields. [Pinned publisher comparator](https://github.com/run-llama/ExtractBench/blob/2f27f100730afc7c395602e26a2a87e07ea66b31/src/extract_bench/evaluation/metrics/field_grounding/evidence_comparator.py)

Run from the repository root with the KYB dependencies and an OpenAI API key configured. The command saves the results locally to the supplied path.

```bash
python -m pip install rapidfuzz==3.14.3
python -m kyb.public_benchmark --out runs/kyb-public/extractbench-rrc-pilot.json
```

## Sources for registration and licensing layouts

| Source | Coverage and use |
|---|---|
| Hong Kong Inland Revenue Department | Six official specimens across business registration and branch registration variants. Bilingual labels, certificate number, address, explicit expiry and a separate receipt line provide realistic layout patterns. [Valid certificates and specimens](https://www.ird.gov.hk/eng/tax/bre_vbr.htm) |
| Singapore ACRA | The first page of the sample Business Profile shows the issuing authority, business name, UEN, principal address, distinct registration and expiry dates, and a verification section. ACRA limits website copying and distribution, so use it as a linked visual reference. [ACRA Business Profile specimen](https://www.acra.gov.sg/docs/default-source/bp-and-bc/business-profile---business-v12.pdf#page=1) · [ACRA terms](https://www.acra.gov.sg/terms-of-use/) |
| Minnesota Secretary of State | The state describes ordinary good-standing certificates with a filing date and certificate issuance date. Its published description does not list expiry. Keep issue dates distinct from expiring licenses when designing specimens and labeling missing dates. [Certificate field descriptions](https://www.sos.mn.gov/business-liens/business-copies-and-certificates/) |
| QFIN FCMBench v1.1 | 5,198 images and 13,806 annotated prompts across 26 types, including business licenses. The benchmark uses fabricated identities and credentials that researchers printed and photographed to recreate real capture conditions. The code repository is MIT-licensed. The dataset’s separate redistribution terms are unconfirmed. [Dataset card](https://huggingface.co/datasets/QFIN/FCMBench-Data) · [Generation method](https://arxiv.org/html/2601.00150v2#S4.SS2) · [Repository license](https://github.com/QFIN-tech/FCMBench/blob/main/LICENSE) |
| Google VRDU Registration Form | 1,915 genuine U.S. foreign-agent filings. Its six labeled fields include registrant name and FARA registration ID. Address, issuing authority and expiry are outside the label schema. The data publication's reuse license is unconfirmed. [Paper and schema](https://arxiv.org/html/2211.15421#S4.SS1.SSS2) · [Dataset repository](https://github.com/google-research-datasets/vrdu/tree/main/registration-form) |
| NYC DCWP Issued Licenses | Public tabular records with legal business name, license number, organization-versus-individual indicator, address, status, and license expiry. These are useful as a cross-check on same-agency license documents where the corresponding certificates are separately available. [Issued Licenses](https://data.cityofnewyork.us/d/w7w3-xahh) · [NYC Open Data use terms](https://www.nyc.gov/opendata/get-started/FAQs) |

An end-to-end accuracy estimate would need a held-out collection of authorized, genuine certificates and licenses from the jurisdictions the policy supports. Annotate the five fields and their evidence independently, capture whether each credential type can have a printed expiry, and record eligibility and downstream decisions separately. Keep fictional identifiers, seals, and issuing authorities on generated fixtures based on the form-layout references.
