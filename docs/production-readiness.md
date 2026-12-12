# BimaSentinel production readiness

## Decision

Continue with a synthetic demonstration and insurer discovery. A live rollout needs an insurer partner, authorized evidence sources, a completed privacy and security review, and a measured shadow pilot. No production accuracy, fraud detection rate, time savings, or repair-estimate accuracy has been established.

Start with one insurer's private motor own-damage collision claims. The proposed product is the officer's first-review worklist. It should tell the officer what evidence is missing, which records disagree, and where to inspect the original. Keep theft, injury, litigation, and automatic settlement outside the first pilot.

## What existing systems do

- **Kenyan intake already exists.** AKI's Bima Yangu verifies motor certificates, accepts claim reports and attachments, notifies the insurer, and tracks progress. Liberty Kenya describes using AKI's IMIDS for underwriting and claims history and fraud indicators. BimaSentinel should complement authorized channels and focus on what the officer does after intake. [AKI on Bima Yangu](https://www.akinsure.com/media/aki-launches-consumer-bima-yangu-self-service-insurance-app), [Liberty Kenya integrated report](https://www.libertykenya.co.ke/documents/group/Liberty-2023-Integrated-Report.pdf#page=67)
- **Evidence requirements depend on the insurer and claim.** CIC's motor claim form asks for items such as the claim form, driver statement, police abstract, licence, and ownership evidence. IRA's claims guidance calls for documented insurer procedures, controls, and communication. A partner's approved checklist and escalation rules should drive configuration. [CIC motor claim form](https://ke.cicinsurancegroup.com/wp-content/uploads/2024/06/Motor-Insurance-Claim-Form_V062024-.pdf), [IRA claims management guidelines](https://www.ira.go.ke/images/docs/Guidelines1_on_Claims_Management.pdf)
- **Targeted automation has an operational precedent.** Aviva describes using Tractable to assist engineers with photo-based damage assessment. CarDD provides labelled damage images for testing visible damage detection. Costing, hidden damage, coverage, and fraud outcomes require different evidence and validation. [Aviva deployment announcement](https://www.aviva.com/newsroom/news-and-research-overview/news-releases/2022/04/aviva-partners-with-tractable-to-bring-the-benefits-of-ai-to-motor-claims/), [CarDD dataset paper](https://arxiv.org/abs/2211.00945)

## Agent audit

| Check | Behaviour exercised offline | Evidence needed for a partner pilot |
| --- | --- | --- |
| Vehicle | Requires a vehicle record, policy link, and theft lookup for the submitted registration. | Authoritative registration, VIN and ownership at loss date, with a permitted theft source. |
| Policy | Requires linked policy and premium records. A claimant mismatch, missing policy dates, or incident outside the recorded term goes to review. | Policy snapshot at loss time, endorsements, covered use, limits, and effective timestamps. Map rules to the insurer's actual policy wording. |
| Customer history | Requires matching customer, claims history, and customer verification records. | Insurer customer records and role separation for policyholder, claimant and driver. Validate any history feature before using it in a risk score. |
| Documents | Separates received attachments from claimed document types. Checks file-linked extraction and compares claimant names without treating the police officer as the claimant. Missing or unreadable evidence goes to review. | Insurer-specific checklist, PDF extraction, field-level source citations, labelled local document formats, and officer confirmation for authenticity. |
| Police report | Links the report to the claim's vehicle and claimant. A report dated before the incident is flagged. | Insurer-authorized verification channel, reviewer handling where the reporter and claimant differ, and a clear unverified outcome when the source is unavailable. |
| Damage | Requires a matching estimate, a usable valuation, and an estimate date consistent with the incident. | A dated quote attached to the claim ID, assessor sign-off, and local parts and labour rates. Validate visible damage separately from costs. |
| Fraud | Uses claim-linked results and exposes rules lacking supporting data. An unrelated garage cannot trigger the garage rule. | Permissioned cross-claim history, verified links, labelled outcomes, and a process for analysts to record and contest false positives. Treat flags as referrals. |

The orchestrator recommends standard or manual review. Settlement amounts and final decisions belong to the officer workflow. The live communication step no longer asks a model to draft a decision based on a risk category. The sandbox final-decision notice uses the recorded officer decision.

## What the tests establish

The targeted regressions exercise all seven parsers, wrong policy records, a loss outside the policy term, claimed documents without corresponding attachments, unchecked documents, an inconsistent police chronology, a stale repair estimate, and an unrelated garage. In the full LangGraph comparison, the specimen claim with matched evidence went to standard review. With the police abstract absent from the received-file inventory, the same claim went to manual review. The repository tools used bundled fixtures, tool selection was scripted, and image-model responses were simulated. These checks validate wiring, evidence requirements, and regression behaviour. They leave provider reliability, extraction accuracy, and insurer workflow impact open.

```bash
.venv/bin/python -m unittest discover -s backend/tests -v
.venv/bin/python graph/notebooks/test_e2e.py
PYTHONPATH=. .venv/bin/python graph/notebooks/test_deterministic.py
```

## Study and release gates

1. **Confirm the problem with an insurer.** Observe first review from receipt to routing. Record which lookups consume officer time, where cases are returned for missing evidence, and which decisions must remain with an adjuster. Agree the scope and label definitions with the claims lead.
2. **Compare three workflows.** Freeze a held-out, authorized set of claims with case-level labels from adjusters. Compare the current officer process, deterministic rules on structured records, and those same rules with AI extraction. Include unreadable files, mismatched identities, unavailable lookups, valid unusual cases, and close policy-date boundaries. Keep related claims out of both development and evaluation sets.
3. **Measure operational value and misses.** Collect officer minutes per claim, elapsed time to first usable review, evidence-return rates, recall for material issues, false referrals, unsupported findings, overrides, and cost per claim. Review error examples and confidence intervals. Agree an acceptable miss rate and minimum time saving with the partner before seeing results.
4. **Clear security and data protection before real files.** The prototype has unauthenticated claim and decision endpoints, a static upload mount, and fixture-backed registries. Add officer sign-in and claim-scoped authorization, private upload storage, audit logs, retention controls, and provider data minimization. With the insurer's data-protection lead, assess lawful access and processing, cross-border provider transfers, and the DPIA requirements before a pilot. Kenya's Data Protection Act section 35 addresses solely automated decisions with significant effects. [Kenya Data Protection Act](https://kenyalaw.org/akn/ke/act/2019/24), [ODPC DPIA guidance](https://www.odpc.go.ke/wp-content/uploads/2024/02/ODPC-guidance-note-on-Data-Protection-Impact-assessment.pdf)
5. **Pilot in shadow mode.** Keep the insurer's existing process authoritative. Let assessors review the same cases with and without the worklist under an agreed evaluation design. Limit customer-facing actions throughout the pilot. Promote only after the measured operational and safety targets are met. [Research on verifying insurance AI prototype claims](https://link.springer.com/article/10.1007/s44564-026-00054-7)
