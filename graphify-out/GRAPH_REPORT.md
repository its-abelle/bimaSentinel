# Graph Report - bimaSentinel  (2026-12-12)

## Corpus Check
- cluster-only mode — file stats not available

## Summary
- 864 nodes · 2016 edges · 54 communities (26 shown, 28 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 161 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `d4aa5bcb`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- policy_intelligence.py
- json
- Investigation.tsx
- investigation_limits.py
- graph/main.py
- fraud_investigation.py
- package.json
- police/tools.py
- customer_communication.py
- damage/tools.py
- policy/tools.py
- tool
- vehicle_intelligence.py
- vehicle/tools.py
- test_claim_workflow.py
- compilerOptions
- agent_service.py
- compilerOptions
- ClaimWorkflowTests
- investigation.py
- documents.py
- sms_service.py
- claim.py
- upload_document
- lookup_vehicle_policy
- create_claim
- VehicleOwnershipRepository
- InvestigationStreamTests
- .oxlintrc.json
- VehicleAccidentRepository
- VehicleClaimRepository
- tsconfig.json
- update-architecture.sh
- bimasential

## God Nodes (most connected - your core abstractions)
1. `invoke_with_fallback()` - 26 edges
2. `Claim` - 22 edges
3. `should_run_tools()` - 21 edges
4. `summarize_with_fallback()` - 20 edges
5. `compilerOptions` - 19 edges
6. `MainState` - 17 edges
7. `parse_output()` - 16 edges
8. `BaseRepository` - 15 edges
9. `require_evidence()` - 15 edges
10. `ClaimWorkspace()` - 15 edges

## Surprising Connections (you probably didn't know these)
- `InvestigationRun` --uses--> `InvestigationBudget`  [INFERRED]
  backend/services/agent_service.py → graph/investigation_limits.py
- `_drive_investigation()` --uses--> `InvestigationCancelled`  [INFERRED]
  backend/services/agent_service.py → graph/investigation_limits.py
- `_drive_investigation()` --uses--> `InvestigationLimitReached`  [INFERRED]
  backend/services/agent_service.py → graph/investigation_limits.py
- `_build_main_state()` --uses--> `MainState`  [INFERRED]
  backend/services/agent_service.py → graph/main.py
- `run_investigation()` --uses--> `MainState`  [INFERRED]
  backend/services/agent_service.py → graph/main.py

## Import Cycles
- None detected.

## Communities (54 total, 28 thin omitted)

### Community 0 - "policy_intelligence.py"
Cohesion: 0.06
Nodes (45): build_findings_and_evidence(), compute_confidence(), compute_risk_score(), build_findings_and_evidence(), compute_confidence(), compute_risk_score(), calculate_damage_risk(), matching_evidence_messages() (+37 more)

### Community 1 - "json"
Cohesion: 0.05
Nodes (34): BaseRepository, CustomerRepository, calculate_customer_risk(), check_customer_claims(), check_fraud_flag(), check_kyc_status(), check_license_validity(), check_payment_history() (+26 more)

### Community 2 - "Investigation.tsx"
Cohesion: 0.08
Nodes (55): App(), ClaimForm(), handleLookup(), handleSubmit(), Step, ClaimAttachment, ImageUpload(), ImageUploadProps (+47 more)

### Community 3 - "investigation_limits.py"
Cohesion: 0.05
Nodes (16): AgentEvidenceTests, scripted_model(), TestState, InvestigationLimitTests, LangGraphBudgetTests, check(), tool_request(), Config (+8 more)

### Community 4 - "graph/main.py"
Cohesion: 0.05
Nodes (30): StreamEvent, aggregate_risk(), AggregatorInputState, AggregatorOutputState, CustomerInputState, CustomerOutputState, DamageInputState, DamageOutputState (+22 more)

### Community 5 - "fraud_investigation.py"
Cohesion: 0.09
Nodes (20): BaseRepository, EntityBlacklistRepository, FraudCaseRepository, FraudRuleRepository, build_findings_and_evidence(), compute_confidence(), compute_risk_score(), FraudInputState (+12 more)

### Community 6 - "package.json"
Cohesion: 0.06
Nodes (42): dependencies, class-variance-authority@^0.7.1, clsx@^2.1.1, lucide-react@^1.23.0, react@^19.2.7, react-dom@^19.2.7, react-dropzone@^15.0.0, react-router-dom@^7.18.1 (+34 more)

### Community 7 - "police/tools.py"
Cohesion: 0.13
Nodes (10): BaseRepository, PoliceReportRepository, ValidStationRepository, calculate_police_risk(), check_report_customer_match(), check_report_date_consistency(), check_report_vehicle_match(), validate_reporting_station() (+2 more)

### Community 8 - "customer_communication.py"
Cohesion: 0.12
Nodes (12): CommunicationTemplateRepository, build_communication_plan(), CommunicationInputState, CommunicationOutputState, generate_email(), generate_sms(), agent(), CustomerCommunicationState (+4 more)

### Community 9 - "damage/tools.py"
Cohesion: 0.13
Nodes (10): BaseRepository, GarageRepository, RepairCostRepository, analyze_damage_photo(), assess_damage_severity(), check_prior_damage(), check_total_loss(), compare_garage_quotes() (+2 more)

### Community 10 - "policy/tools.py"
Cohesion: 0.13
Nodes (10): BaseRepository, PolicyRepository, calculate_policy_risk(), check_claim_filing_date(), check_policy_coverage(), check_policy_exclusions(), check_policy_gap(), check_policy_payment() (+2 more)

### Community 11 - "tool"
Cohesion: 0.09
Nodes (9): calculate_vehicle_age(), calculate_vehicle_depreciation(), lookup_high_risk_models(), lookup_vehicle_blacklist(), lookup_vehicle_financing(), lookup_vehicle_market_value(), lookup_vehicle_theft_registry(), lookup_vehicle_usage() (+1 more)

### Community 12 - "vehicle_intelligence.py"
Cohesion: 0.13
Nodes (13): agent(), _extract_tool_data(), initialize(), parse_output(), should_continue(), VehicleIntelligenceState, build_findings_and_evidence(), compute_confidence() (+5 more)

### Community 13 - "vehicle/tools.py"
Cohesion: 0.18
Nodes (10): BaseRepository, HighRiskModelRepository, PolicyVehicleRepository, VehicleBlacklistRepository, VehicleFinancingRepository, VehicleMarketValueRepository, VehicleRepository, VehicleTheftRepository (+2 more)

### Community 14 - "test_claim_workflow.py"
Cohesion: 0.12
Nodes (8): Settings, init_db(), health(), lifespan(), _load_json(), lookup_customer(), mark_interrupted_runs(), stop_active_runs()

### Community 15 - "compilerOptions"
Cohesion: 0.10
Nodes (20): compilerOptions, allowImportingTsExtensions, isolatedModules, jsx, lib, module, moduleDetection, moduleResolution (+12 more)

### Community 16 - "agent_service.py"
Cohesion: 0.20
Nodes (10): _build_main_state(), cancel_investigation(), _drive_investigation(), finish_investigation(), InvestigationRun, launch_investigation(), run_investigation(), _set_json() (+2 more)

### Community 17 - "compilerOptions"
Cohesion: 0.12
Nodes (16): compilerOptions, allowImportingTsExtensions, erasableSyntaxOnly, lib, module, moduleDetection, noEmit, noFallthroughCasesInSwitch (+8 more)

### Community 18 - "ClaimWorkflowTests"
Cohesion: 0.19
Nodes (3): ClaimWorkflowTests, track_subscription(), ControlledGraph

### Community 19 - "investigation.py"
Cohesion: 0.25
Nodes (8): Base, Claim, Document, start_investigation(), stop_investigation(), stream_investigation(), register_investigation(), stream_claim_status()

### Community 21 - "sms_service.py"
Cohesion: 0.21
Nodes (5): dashboard_claims(), make_decision(), dispatch_sms(), _normalize_phone(), notify_customer()

### Community 22 - "claim.py"
Cohesion: 0.24
Nodes (4): ClaimCreate, ClaimListSummary, ClaimResponse, DecisionCreate

### Community 23 - "upload_document"
Cohesion: 0.25
Nodes (3): download_document(), list_documents(), upload_document()

### Community 24 - "lookup_vehicle_policy"
Cohesion: 0.25
Nodes (3): lookup_vehicle(), lookup_vehicle_owner(), lookup_vehicle_policy()

### Community 25 - "create_claim"
Cohesion: 0.33
Nodes (3): create_claim(), get_claim(), list_claims()

### Community 28 - ".oxlintrc.json"
Cohesion: 0.33
Nodes (5): plugins, rules, react/only-export-components, react/rules-of-hooks, $schema

## Knowledge Gaps
- **2 isolated node(s):** `GRAPHIFY_NO_AUTO_REFRESH`, `bimasential`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 245 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **28 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Claim` connect `investigation.py` to `test_claim_workflow.py`, `agent_service.py`, `ClaimWorkflowTests`, `documents.py`, `sms_service.py`, `upload_document`, `create_claim`?**
  _High betweenness centrality (0.028) - this node is a cross-community bridge._
- **Are the 13 inferred relationships involving `Claim` (e.g. with `get_claim()` and `list_claims()`) actually correct?**
  _`Claim` has 13 INFERRED edges - model-reasoned connections that need verification._
- **What connects `GRAPHIFY_NO_AUTO_REFRESH`, `bimasential` to the rest of the system?**
  _2 weakly-connected nodes found - possible missing edges._
- **Should `policy_intelligence.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05789009697325889 - nodes in this community are weakly interconnected._
- **Why does `invoke_with_fallback()` connect `investigation_limits.py` to `policy_intelligence.py`, `json`, `fraud_investigation.py`, `customer_communication.py`, `vehicle_intelligence.py`?**
  _High betweenness centrality (0.019) - this node is a cross-community bridge._
- **Should `json` be split into smaller, more focused modules?**
  _Cohesion score 0.05365686944634313 - nodes in this community are weakly interconnected._
- **Why does `ClaimWorkflowTests` connect `ClaimWorkflowTests` to `investigation.py`, `test_claim_workflow.py`?**
  _High betweenness centrality (0.016) - this node is a cross-community bridge._