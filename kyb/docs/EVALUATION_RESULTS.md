# Recorded Evaluation Lab results

The matrices below reproduce the saved reports. CedarLens has a completed fixed-worker comparison. CedarGuard's historical ranking pools different scheduling windows and is provisional. CedarMatch and CedarLocate use a historical synthetic stage matrix.

## CedarLens — Document understanding

The frozen comparison ran all 11 configurations on the same 23 documents with one request in flight. It returned 253 valid, priced comparison responses and recorded zero service failures or retries. GPT-6.2 Sol with medium reasoning led at **75.88 overall** and **84.99 accuracy**. It passed 106/111 extraction, 81/92 classification, and 5/7 translation checks. Its P50/P90 were 9.112/10.694 seconds and estimated cost was $0.01608 per document. Sol medium returned all three holdout answers. Total estimated spend was $2.19355, including preflight, translation grading, and holdout. [Controlled run, measurements, and historical comparison](PHASE1_RESULTS.md) · [Saved controlled report](../../runs/kyb-phase1/2026-12-06-cedarlens-controlled-serial-v1.json)

| Model | Reasoning effort | Accuracy score | Latency score | Cost score | Overall score | Rank |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gpt-6.2-sol | medium | 84.99 | 63.96 | 14.94 | 75.88 | 1 |
| gpt-6-luna | low | 69.08 | 87.59 | 99.60 | 73.98 | 2 |
| gpt-6.2-sol | low | 80.47 | 71.78 | 18.85 | 73.44 | 3 |
| gpt-6-luna | none | 66.73 | 100.00 | 100.00 | 73.38 | 4 |
| gpt-6-luna | high | 71.73 | 40.85 | 95.68 | 71.04 | 5 |
| gpt-6.1-terra | low | 68.29 | 76.95 | 73.06 | 69.63 | 6 |
| gpt-6.2-sol | high | 80.83 | 46.12 | 0.00 | 69.27 | 7 |
| gpt-6.1-terra | medium | 66.24 | 60.47 | 66.40 | 65.68 | 8 |
| gpt-6-luna | medium | 59.13 | 73.72 | 97.92 | 64.47 | 9 |
| gpt-6.1-terra | none | 60.09 | 86.65 | 76.38 | 64.38 | 10 |
| gpt-6.1-terra | high | 63.41 | 0.00 | 46.39 | 55.36 | 11 |

## CedarGuard — Visual tampering detection

GPT-6.1 Terra with no reasoning leads the saved mixed-window retest. It achieved 63.00 balanced accuracy at P50/P90 of 2.331/3.418 seconds and US$0.00044 per document. GPT-6.2 Sol medium achieved 69.00 accuracy at 2.911/4.680 seconds and US$0.00591. Terra’s lower cost and latency offset its lower accuracy in the weighted score. It missed 33/50 manipulated receipts in the comparison and 5/10 in the holdout. It remains a candidate for review, with no routing change supported by this evaluation. The 33-worker ceiling stayed fixed while the scheduling window changed from three documents to 33 for the narrower retest. Known estimated expenditure was US$3.40344, with US$0.10761 reserved for unknown charges. [Benchmark and methods](PHASE2.md) · [Saved pooled report](../../runs/kyb-phase2/cedarguard-find-it-again-v1-retest.json)

| Model | Reasoning effort | Accuracy score | Latency score | Cost score | Overall score | Rank |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gpt-6.1-terra | none | 63.00 | 86.08 | 97.28 | 68.74 | 1 |
| gpt-6.2-sol | medium | 69.00 | 72.41 | 20.95 | 64.54 | 2 |
| gpt-6.2-sol | low | 65.00 | 73.53 | 28.55 | 62.21 | 3 |
| gpt-6-luna | none | 51.00 | 100.00 | 100.00 | 60.80 | 4 |
| gpt-6.1-terra | low | 55.00 | 84.92 | 68.30 | 59.32 | 5 |
| gpt-6.1-terra | medium | 55.00 | 74.59 | 63.24 | 57.78 | 6 |
| gpt-6.1-terra | high | 59.00 | 27.88 | 47.54 | 54.74 | 7 |
| gpt-6.2-sol | high | 66.00 | 9.39 | 0.00 | 53.74 | 8 |
| gpt-6-luna | medium | 46.00 | 69.04 | 98.58 | 53.56 | 9 |
| gpt-6-luna | high | 44.00 | 67.17 | 98.04 | 51.72 | 10 |
| gpt-6-luna | low | 40.00 | 83.63 | 99.11 | 50.27 | 11 |

## CedarMatch and CedarLocate

The bundled 12-document stage matrix uses frozen synthetic inputs. GPT-6 Luna low achieved 44/44 applicable field checks for CedarMatch and 4/4 eligible lookup outcomes for CedarLocate. All ranked configurations tie on accuracy in both stages, so lowest measured latency and model cost determined the two leads. The matrix covers Luna, GPT-5.4 mini and GPT-5.4. The newer Luna, Terra and Sol sweep does not establish Terra or Sol performance on these stages. External provider cost and live network latency were outside the simulated lookup measurements. [Bundled agent matrix](../data/evaluations/agent-matrix.json)

### CedarMatch — Information validation

| Model | Reasoning effort | Accuracy score | Latency score | Cost score | Overall score | Rank |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gpt-6-luna | low | 100.00 | 100.00 | 100.00 | 100.00 | 1 |
| gpt-6-luna | medium | 100.00 | 93.32 | 99.90 | 99.32 | 2 |
| gpt-6-luna | high | 100.00 | 92.52 | 99.64 | 99.22 | 3 |
| gpt-5.4-mini | low | 100.00 | 97.08 | 80.68 | 97.78 | 4 |
| gpt-5.4-mini | medium | 100.00 | 92.22 | 76.33 | 96.86 | 5 |
| gpt-5.4-mini | high | 100.00 | 73.95 | 70.57 | 94.45 | 6 |
| gpt-5.4 | low | 100.00 | 80.95 | 32.13 | 91.31 | 7 |
| gpt-5.4 | medium | 100.00 | 50.68 | 22.15 | 87.28 | 8 |
| gpt-5.4 | high | 100.00 | 0.00 | 0.00 | 80.00 | 9 |

### CedarLocate — Address verification

| Model | Reasoning effort | Accuracy score | Latency score | Cost score | Overall score | Rank |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gpt-6-luna | low | 100.00 | 100.00 | 100.00 | 100.00 | 1 |
| gpt-6-luna | high | 100.00 | 85.07 | 99.58 | 98.47 | 2 |
| gpt-6-luna | medium | 100.00 | 70.00 | 99.71 | 96.97 | 3 |
| gpt-5.4-mini | low | 100.00 | 68.38 | 79.79 | 94.82 | 4 |
| gpt-5.4-mini | medium | 100.00 | 61.82 | 73.38 | 93.52 | 5 |
| gpt-5.4 | low | 100.00 | 79.89 | 36.42 | 91.63 | 6 |
| gpt-5.4-mini | high | 100.00 | 36.26 | 71.16 | 90.74 | 7 |
| gpt-5.4 | medium | 100.00 | 42.31 | 20.89 | 86.32 | 8 |
| gpt-5.4 | high | 100.00 | 0.00 | 0.00 | 80.00 | 9 |

## End-to-end workflow evaluation

The recorded 29-document registry-layout runs matched 29/29 expected dispositions for both the configured and GPT-5.4 low routes on the synthetic corpus. Median latency was 9.78 seconds and 14.00 seconds respectively. The separate two-case Phase 2 leader workflow smoke matched 1/2 expected decisions. Its median was 9.495 seconds and its known estimated model cost was US$0.03918. This smoke does not establish performance on the 29-case cohort. Workflow comparisons report disposition accuracy, false acceptance, false rejection and measured workflow timings and charges. They have no authoritative composite ranking across different policy revisions and cohorts. [Configured run](../data/evaluations/registry-layout-configured.json) · [GPT-5.4 baseline](../data/evaluations/registry-layout-gpt54-low.json) · [Two-case smoke](../../runs/kyb/2026-12-06-phase2-leader-workflow-v1.json)
