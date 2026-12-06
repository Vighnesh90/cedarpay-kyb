# CedarPay model selection

These results use the original document artwork. The current registry-style specimens are tracked as a separate document revision in Evaluation Lab.

The matrix tested 9 model and reasoning combinations per model-backed agent on 12 synthetic document files. The two workflows each processed the same 29 files with identical policy and simulated provider fixtures. The local document eligibility step runs under policy rules and has no model ranking.

| Workflow | Correct outcomes | False approvals | False rejections | Review or more evidence | Unavailable | P50 (s) | P90 (s) | Total model spend |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT‑5.4 low baseline | 29/29 | 0/22 | 0/7 | 14/29 | 0/29 | 13.473 | 16.115 | $1.34803 |
| Highest-scoring settings per agent | 29/29 | 0/22 | 0/7 | 14/29 | 0/29 | 9.640 | 11.912 | $0.04842 |

The baseline matched 12/12 selection cases and 17/17 remaining cases. The per-agent combination matched 12/12 and 17/17, respectively. Cases sent to review or asked for more evidence are tracked separately from false acceptance and false rejection.

## Selected configurations

| Agent | Model | Reasoning | Composite (/100) |
|---|---|---|---:|
| Information extraction | gpt-6-luna | low | 99.17 |
| Fraud and quality | gpt-6-luna | low | 100.00 |
| Address verification | gpt-6-luna | low | 100.00 |
| Information validation | gpt-6-luna | low | 100.00 |
| Overall decision | gpt-6-luna | low | 93.33 |

Composite weights are 80% accuracy, 10% estimated model cost, and 10% latency. Latency uses 75% P50 and 25% P90. Cost and each latency percentile are normalized within each agent. Downstream comparisons use frozen GPT‑5.4 low inputs. Lookup evaluates four cases with independent provider receipts. Token averages use cases with recorded token usage and include model turns around tools. Only fully measured configurations on the shared inputs receive a composite.

## Information extraction

| Model | Reasoning | Completed | Accuracy | P50 (s) | P90 (s) | Mean cost | Input tokens avg | Output tokens avg | Composite (/100) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-6-luna | low | 12/12 | 56/56 | 3.396 | 4.162 | $0.00064 | 3702 | 546 | 99.17 |
| gpt-6-luna | medium | 12/12 | 56/56 | 3.572 | 3.882 | $0.00067 | 3702 | 602 | 98.99 |
| gpt-5.4-mini | low | 12/12 | 56/56 | 2.921 | 3.184 | $0.00464 | 3702 | 414 | 98.21 |
| gpt-6-luna | high | 12/12 | 55/56 | 4.786 | 5.557 | $0.00075 | 3702 | 752 | 95.57 |
| gpt-5.4 | low | 12/12 | 55/56 | 3.358 | 3.911 | $0.00890 | 3702 | 373 | 94.15 |
| gpt-5.4-mini | medium | 12/12 | 54/56 | 4.312 | 5.633 | $0.00578 | 3702 | 667 | 92.50 |
| gpt-5.4-mini | high | 12/12 | 56/56 | 6.840 | 10.669 | $0.00905 | 3702 | 1395 | 89.49 |
| gpt-5.4 | medium | 12/12 | 56/56 | 6.188 | 8.595 | $0.01862 | 3702 | 624 | 86.52 |
| gpt-5.4 | high | 12/12 | 56/56 | 8.677 | 14.553 | $0.02302 | 3702 | 976 | 80.00 |

## Fraud and quality

| Model | Reasoning | Completed | Accuracy | P50 (s) | P90 (s) | Mean cost | Input tokens avg | Output tokens avg | Composite (/100) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-6-luna | low | 12/12 | 12/12 | 2.055 | 2.575 | $0.00049 | 4447 | 229 | 100.00 |
| gpt-6-luna | medium | 12/12 | 12/12 | 2.757 | 3.839 | $0.00053 | 4447 | 325 | 99.29 |
| gpt-6-luna | high | 12/12 | 12/12 | 3.773 | 4.960 | $0.00059 | 4447 | 441 | 98.36 |
| gpt-5.4 | low | 12/12 | 12/12 | 3.804 | 4.763 | $0.00691 | 4447 | 244 | 96.15 |
| gpt-5.4-mini | medium | 12/12 | 12/12 | 6.704 | 12.986 | $0.00661 | 4447 | 727 | 93.08 |
| gpt-5.4-mini | low | 12/12 | 11/12 | 2.198 | 4.025 | $0.00462 | 4447 | 285 | 91.62 |
| gpt-5.4 | medium | 12/12 | 12/12 | 7.075 | 10.997 | $0.02024 | 4447 | 608 | 88.25 |
| gpt-5.4-mini | high | 12/12 | 11/12 | 9.258 | 25.039 | $0.01286 | 4447 | 2117 | 80.89 |
| gpt-5.4 | high | 12/12 | 12/12 | 11.665 | 17.372 | $0.02912 | 4447 | 1200 | 80.85 |

## Address verification

| Model | Reasoning | Completed | Accuracy | P50 (s) | P90 (s) | Mean cost | Input tokens avg | Output tokens avg | Composite (/100) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-6-luna | low | 4/4 | 4/4 | 1.606 | 1.720 | $0.00013 | 940 | 72 | 100.00 |
| gpt-6-luna | high | 4/4 | 4/4 | 1.800 | 2.183 | $0.00015 | 940 | 114 | 98.47 |
| gpt-6-luna | medium | 4/4 | 4/4 | 2.108 | 2.189 | $0.00014 | 940 | 102 | 96.97 |
| gpt-5.4-mini | low | 4/4 | 4/4 | 2.147 | 2.169 | $0.00115 | 940 | 99 | 94.82 |
| gpt-5.4-mini | medium | 4/4 | 4/4 | 2.248 | 2.303 | $0.00147 | 975 | 165 | 93.52 |
| gpt-5.4 | low | 4/4 | 4/4 | 1.910 | 2.166 | $0.00334 | 940 | 66 | 91.63 |
| gpt-5.4-mini | high | 4/4 | 4/4 | 2.647 | 2.819 | $0.00158 | 985 | 188 | 90.74 |
| gpt-5.4 | medium | 4/4 | 4/4 | 2.517 | 2.843 | $0.00412 | 968 | 113 | 86.32 |
| gpt-5.4 | high | 4/4 | 4/4 | 3.151 | 3.806 | $0.00517 | 986 | 180 | 80.00 |

## Information validation

| Model | Reasoning | Completed | Accuracy | P50 (s) | P90 (s) | Mean cost | Input tokens avg | Output tokens avg | Composite (/100) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-6-luna | low | 12/12 | 44/44 | 1.929 | 2.141 | $0.00023 | 966 | 269 | 100.00 |
| gpt-6-luna | medium | 12/12 | 44/44 | 2.065 | 2.630 | $0.00024 | 966 | 288 | 99.32 |
| gpt-6-luna | high | 12/12 | 44/44 | 2.083 | 2.675 | $0.00026 | 966 | 335 | 99.22 |
| gpt-5.4-mini | low | 12/12 | 44/44 | 2.010 | 2.222 | $0.00201 | 966 | 286 | 97.78 |
| gpt-5.4-mini | medium | 12/12 | 44/44 | 2.063 | 2.854 | $0.00241 | 966 | 374 | 96.86 |
| gpt-5.4-mini | high | 12/12 | 44/44 | 2.477 | 3.945 | $0.00294 | 966 | 492 | 94.45 |
| gpt-5.4 | low | 12/12 | 44/44 | 2.411 | 2.966 | $0.00648 | 966 | 271 | 91.31 |
| gpt-5.4 | medium | 12/12 | 44/44 | 3.252 | 3.828 | $0.00740 | 966 | 332 | 87.28 |
| gpt-5.4 | high | 12/12 | 44/44 | 4.362 | 7.072 | $0.00944 | 966 | 468 | 80.00 |

## Overall decision

| Model | Reasoning | Completed | Accuracy | P50 (s) | P90 (s) | Mean cost | Input tokens avg | Output tokens avg | Composite (/100) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-6-luna | low | 12/12 | 11/12 | 1.256 | 1.533 | $0.00023 | 1861 | 95 | 93.33 |
| gpt-6-luna | medium | 12/12 | 11/12 | 1.752 | 2.407 | $0.00027 | 1861 | 172 | 91.70 |
| gpt-6-luna | high | 12/12 | 11/12 | 1.964 | 2.387 | $0.00029 | 1861 | 204 | 91.21 |
| gpt-5.4-mini | low | 12/12 | 10/12 | 1.704 | 2.433 | $0.00222 | 1861 | 182 | 83.39 |
| gpt-5.4 | low | 12/12 | 11/12 | 2.966 | 3.793 | $0.00590 | 1861 | 195 | 83.15 |
| gpt-5.4-mini | medium | 12/12 | 10/12 | 2.000 | 3.503 | $0.00271 | 1861 | 292 | 81.69 |
| gpt-5.4-mini | high | 12/12 | 10/12 | 2.725 | 5.023 | $0.00387 | 1861 | 551 | 78.18 |
| gpt-5.4 | medium | 12/12 | 11/12 | 4.027 | 5.704 | $0.00932 | 1861 | 311 | 76.64 |
| gpt-5.4 | high | 12/12 | 11/12 | 4.550 | 6.179 | $0.01140 | 1861 | 450 | 73.33 |

## Recorded evidence

[Recorded per-agent matrix](../data/evaluations/agent-matrix.json) · [Registry-style baseline retest](../data/evaluations/registry-layout-gpt54-low.json) · [Registry-style configured retest](../data/evaluations/registry-layout-configured.json)
