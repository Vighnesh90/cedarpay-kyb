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

## 4. Four agents feed a deterministic policy decision

Show CedarLens and CedarGuard examining the source pages independently and in parallel. CedarLocate checks missing address evidence and CedarMatch compares the submitted fields with the available evidence. CedarResolve applies the policy and records the disposition. [Architecture diagram](../README.md#architecture)

## 5. Evaluate disposition and safety together

Show the highest-scoring CedarLens and CedarGuard configurations, then use their underlying measurements to explain the cost, latency, service reliability, and detection trade-offs. CedarGuard measures visual manipulation using independently labeled receipt images. Show the end-to-end evaluation separately with its disposition counts and provider mode. [CedarGuard evaluation](PHASE2.md)

## 6. The US scenario targets 9,000 fewer manual reviews weekly

Starting from 10,000 weekly manual reviews, 90% eligible automation would leave 1,000. At 12 active minutes per review and 50 operating weeks, this frees 90,000 annual analyst hours. At US$42 per hour, gross capacity is US$3.78 million. The calculator applies a realization assumption and deducts model, tool, audit, escalation and infrastructure costs. Earlier processing revenue is a timing effect. The global scenario adds explicit non-US volume, eligibility and labor assumptions.

## 7. Start in shadow mode and expand on evidence

Engineering integrates merchant-scoped access and restricted evidence storage. Risk Operations adjudicates shadow disagreements and owns audits. Compliance approves limited US automation scope and rollback conditions. Track false acceptance and rejection, audit overturns, handling time, activation, cost and geographic variation before adding markets.
