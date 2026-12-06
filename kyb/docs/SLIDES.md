# CedarPay KYB Intelligence

Seven-slide structure for the Applied AI Architect demonstration.

## 1. KYB document reviews delay merchant activation

CedarPay is a fictional payments processor serving about 100 countries. This prototype covers US business verification. Merchants want to start accepting payments. KYB analysts handle exceptions. The VP of Risk Operations owns quality, turnaround and the review budget.

## 2. Eligible merchants could complete verification in about a minute

- **Today, illustrative** · Submit evidence, wait in the analyst queue for about 24 hours and keep payments disabled while verification is pending.
- **Target workflow** · Submit the same evidence, check it against US policy and enable simulated payments when every required check passes. A specialist handles exceptions.
- The prototype measures processing time separately. The rollout target includes the eligible end-to-end workflow.

## 3. Merchants see the outcome and analysts can inspect the evidence

Merchant onboarding shows verification status, payments capability and next steps. Risk Operations opens the source page for a disputed field, sees the original Spanish passage where available, and can review or reverse a decision. Cite the address standardization example to explain a narrow, reversible record change.

## 4. Five model stages feed one application decision gate

Use the [architecture diagram](../README.md#architecture). Classification, quality, extraction and integrity run in parallel on the source document. Matching uses extracted fields and the submitted record. The address tool receives an approved address from application code. The versioned gate controls activation, resubmission and escalation. Audits feed future evaluations.

## 5. Evaluate disposition and safety together

Show the current 20-case run, then compare the same four cases with default and high reasoning for the integrity stage. Both GPT-5.4 mini configurations matched all four expected dispositions. Median runtime was 4.77 seconds at the model default and 6.57 seconds with high integrity reasoning. Mean estimated model cost was US$0.00603 and US$0.00736 per case, respectively. This sample supports keeping the model default for the demo. The reports show stage results and denominators. Address-provider responses were simulated.

## 6. The US scenario targets 9,000 fewer manual reviews weekly

Starting from 10,000 weekly manual reviews, 90% eligible automation would leave 1,000. At 12 active minutes per review and 50 operating weeks, this frees 90,000 annual analyst hours. At US$42 per hour, gross capacity is US$3.78 million. The calculator applies a realization assumption and deducts model, tool, audit, escalation and infrastructure costs. Earlier processing revenue is a timing effect. The global scenario adds explicit non-US volume, eligibility and labor assumptions.

## 7. Start in shadow mode and expand on evidence

Engineering integrates merchant-scoped access and restricted evidence storage. Risk Operations adjudicates shadow disagreements and owns audits. Compliance approves limited US automation scope and rollback conditions. Track false acceptance and rejection, audit overturns, handling time, activation, cost and geographic variation before adding markets.
