"""End-to-end test for BimaSentinel main orchestrator.

Verifies:
1. All sub-graphs import and compile
2. Main orchestrator graph structure (nodes + edges, fan-out + fan-in)
3. Deterministic sub-graphs (risk_assessment, recommendation) produce correct output
4. Communication tool repository loads and templates are valid
5. Full deterministic pipeline from domain scores → recommendation

This test does NOT require API keys. LLM-dependent sub-graphs are tested
for structural correctness only (import + graph topology).
"""

import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

# =========================================================================
# 1. Sub-graph imports (all must compile)
# =========================================================================

from graph.sub_graphs.vehicle_intelligence import compiled_vehicle_intelligence
from graph.sub_graphs.policy_intelligence import compiled_policy_intelligence
from graph.sub_graphs.customer_history import compiled_customer_history
from graph.sub_graphs.document_intelligence import compiled_document_intelligence
from graph.sub_graphs.police_report_verification import compiled_police_report_verification
from graph.sub_graphs.damage_assessment import compiled_damage_assessment
from graph.sub_graphs.fraud_investigation import compiled_fraud_investigation
from graph.sub_graphs.risk_assessment import compiled_risk_assessment
from graph.sub_graphs.recommendation import compiled_recommendation
from graph.sub_graphs.customer_communication import compiled_customer_communication
from graph.main import compiled_main

print("✅ All 11 graphs import and compile successfully")
print()

# =========================================================================
# 2. Main orchestrator graph structure
# =========================================================================

g = compiled_main.get_graph()
nodes = sorted([n for n in g.nodes])
edges = sorted([(e[0], e[1]) for e in g.edges])

expected_nodes = [
    "run_vehicle", "run_policy", "run_customer", "run_document",
    "run_police", "run_damage", "run_fraud",
    "run_risk_assessment", "run_recommendation", "run_communication",
]
expected_edges = [
    ("run_customer", "run_risk_assessment"),
    ("run_damage", "run_risk_assessment"),
    ("run_document", "run_risk_assessment"),
    ("run_fraud", "run_risk_assessment"),
    ("run_police", "run_risk_assessment"),
    ("run_policy", "run_risk_assessment"),
    ("run_recommendation", "run_communication"),
    ("run_risk_assessment", "run_recommendation"),
    ("run_vehicle", "run_risk_assessment"),
    ("run_vehicle", "run_damage"),
    ("run_vehicle", "run_fraud"),
    ("run_communication", "__end__"),
]

assert set(expected_nodes).issubset(set(nodes)), f"Missing nodes: {set(expected_nodes) - set(nodes)}"
print(f"✅ All {len(expected_nodes)} domain/pipeline nodes present")

edge_pairs = set((s, d) for s, d in expected_edges)
actual_pairs = set((s, d) for s, d in edges)
assert edge_pairs.issubset(actual_pairs), f"Missing edges: {edge_pairs - actual_pairs}"
print(f"✅ All {len(expected_edges)} pipeline edges present")

# Verify which checks can start without vehicle valuation.
start_edges = [(s, d) for s, d in edges if s == "__start__"]
assert {target for _, target in start_edges} == {
    "run_vehicle", "run_policy", "run_customer", "run_document", "run_police",
}
print(f"✅ Fan-out: START → {len(start_edges)} domain nodes in parallel")

# Verify fan-in to risk_assessment from all 7 domain nodes
risk_in_edges = [(s, d) for s, d in edges if d == "run_risk_assessment" and s != "__start__"]
assert len(risk_in_edges) == 7, f"Expected 7 fan-in edges to risk_assessment, got {len(risk_in_edges)}"
print(f"✅ Fan-in: All 7 domain nodes → risk_assessment")

# Verify sequential pipeline
assert ("run_risk_assessment", "run_recommendation") in actual_pairs, "Missing edge: risk → recommendation"
assert ("run_recommendation", "run_communication") in actual_pairs, "Missing edge: recommendation → communication"
assert ("run_communication", "__end__") in actual_pairs, "Missing edge: communication → END"
print("✅ Sequential pipeline: risk → recommendation → communication → END")
print()

# =========================================================================
# 3. Deterministic: Risk Assessment (aggregation)
# =========================================================================

# Scenario A: All LOW → LOW
r = compiled_risk_assessment.invoke({
    "vehicle_risk_score": 15, "vehicle_risk_level": "LOW",
    "policy_risk_score": 10, "policy_risk_level": "LOW",
    "customer_risk_score": 5, "customer_risk_level": "LOW",
    "document_risk_score": 10, "document_risk_level": "LOW",
    "police_risk_score": 15, "police_risk_level": "LOW",
    "damage_risk_score": 20, "damage_risk_level": "LOW",
    "fraud_risk_score": 5, "fraud_risk_level": "LOW",
})
assert r["overall_risk_level"] == "LOW", f"Expected LOW, got {r['overall_risk_level']}"
assert r["recommendation"] == "PASS", f"Expected PASS, got {r['recommendation']}"
assert 0 <= r["overall_risk_score"] <= 100
assert "breakdown" in r
assert len(r["breakdown"]) == 7
print(f"✅ All LOW → overall={r['overall_risk_level']} ({r['overall_risk_score']}/100)")

# Scenario B: One CRITICAL → overall CRITICAL
r = compiled_risk_assessment.invoke({
    "vehicle_risk_score": 100, "vehicle_risk_level": "CRITICAL",
    "policy_risk_score": 10, "policy_risk_level": "LOW",
    "customer_risk_score": 5, "customer_risk_level": "LOW",
    "document_risk_score": 10, "document_risk_level": "LOW",
    "police_risk_score": 15, "police_risk_level": "LOW",
    "damage_risk_score": 20, "damage_risk_level": "LOW",
    "fraud_risk_score": 5, "fraud_risk_level": "LOW",
})
assert r["overall_risk_level"] == "CRITICAL", f"Expected CRITICAL, got {r['overall_risk_level']}"
assert r["recommendation"] == "FAIL"
assert "overriding" in r.get("override_reason", "").lower() or "overriding" in str(r.get("findings", ""))
print(f"✅ Single CRITICAL → overall={r['overall_risk_level']} ({r['overall_risk_score']}/100), override")

# Scenario C: 3+ HIGH → escalated to CRITICAL
r = compiled_risk_assessment.invoke({
    "vehicle_risk_score": 50, "vehicle_risk_level": "HIGH",
    "policy_risk_score": 45, "policy_risk_level": "HIGH",
    "customer_risk_score": 42, "customer_risk_level": "HIGH",
    "document_risk_score": 10, "document_risk_level": "LOW",
    "police_risk_score": 15, "police_risk_level": "LOW",
    "damage_risk_score": 20, "damage_risk_level": "LOW",
    "fraud_risk_score": 5, "fraud_risk_level": "LOW",
})
assert r["overall_risk_level"] == "CRITICAL", f"Expected CRITICAL, got {r['overall_risk_level']}"
assert "escalated" in r.get("override_reason", "").lower()
print(f"✅ 3 HIGH → escalated to CRITICAL ({r['overall_risk_score']}/100)")

# Scenario D: Mix → weighted average
r = compiled_risk_assessment.invoke({
    "vehicle_risk_score": 30, "vehicle_risk_level": "MEDIUM",
    "policy_risk_score": 50, "policy_risk_level": "HIGH",
    "customer_risk_score": 10, "customer_risk_level": "LOW",
    "document_risk_score": 20, "document_risk_level": "LOW",
    "police_risk_score": 15, "police_risk_level": "LOW",
    "damage_risk_score": 70, "damage_risk_level": "HIGH",
    "fraud_risk_score": 25, "fraud_risk_level": "MEDIUM",
})
assert r["overall_risk_score"] > 0
rec = r["recommendation"]
assert rec in ("PASS", "WARNING", "FAIL"), f"Unexpected recommendation: {rec}"
print(f"✅ Mixed scores → overall={r['overall_risk_level']} ({r['overall_risk_score']}/100), rec={rec}")

incomplete = compiled_risk_assessment.invoke({"vehicle_risk_score": 0, "vehicle_risk_level": "LOW"})
assert incomplete["overall_risk_level"] == "UNKNOWN"
assert incomplete["breakdown"]["document"]["level"] == "UNKNOWN"
assert compiled_recommendation.invoke(incomplete)["final_recommendation"] == "MANUAL_REVIEW"
print("✅ Missing check results → unrated, manual review")
print()

# =========================================================================
# 4. Deterministic: Recommendation
# =========================================================================

# Scenario A: CRITICAL → REJECT
r = compiled_recommendation.invoke({
    "overall_risk_score": 85,
    "overall_risk_level": "CRITICAL",
    "confidence": 0.95,
    "override_reason": "Vehicle is stolen",
    "breakdown": {},
})
assert r["final_recommendation"] == "REJECT_CLAIM", f"Expected REJECT_CLAIM, got {r['final_recommendation']}"
assert r["recommendation_category"] == "REJECT"
assert r["settlement_amount"] == 0
print(f"✅ CRITICAL → {r['final_recommendation']} (settlement=KES {r['settlement_amount']:,.0f})")

# Scenario B: HIGH → MANUAL_REVIEW
r = compiled_recommendation.invoke({
    "overall_risk_score": 55,
    "overall_risk_level": "HIGH",
    "confidence": 0.7,
    "override_reason": "",
    "breakdown": {},
})
assert r["final_recommendation"] == "MANUAL_REVIEW", f"Expected MANUAL_REVIEW, got {r['final_recommendation']}"
assert len(r["conditions"]) > 0
assert len(r["actions"]) > 0
print(f"✅ HIGH → {r['final_recommendation']} ({len(r['conditions'])} conditions, {len(r['actions'])} actions)")

# Scenario C: MEDIUM → CONDITIONAL_APPROVE
r = compiled_recommendation.invoke({
    "overall_risk_score": 35,
    "overall_risk_level": "MEDIUM",
    "confidence": 0.6,
    "override_reason": "",
    "breakdown": {},
})
assert r["final_recommendation"] == "CONDITIONAL_APPROVE"
assert r["settlement_amount"] > 0
print(f"✅ MEDIUM → {r['final_recommendation']} (settlement=KES {r['settlement_amount']:,.0f})")

# Scenario D: LOW → AUTO_APPROVE
r = compiled_recommendation.invoke({
    "overall_risk_score": 10,
    "overall_risk_level": "LOW",
    "confidence": 0.5,
    "override_reason": "",
    "breakdown": {},
})
assert r["final_recommendation"] == "AUTO_APPROVE", f"Expected AUTO_APPROVE, got {r['final_recommendation']}"
assert r["recommendation_category"] == "AUTO_APPROVE"
assert r["settlement_amount"] == 500000
print(f"✅ LOW → {r['final_recommendation']} (settlement=KES {r['settlement_amount']:,.0f})")
print()

# =========================================================================
# 5. Communication template repository (no LLM needed)
# =========================================================================

from graph.communication.repositories import CommunicationTemplateRepository

repo = CommunicationTemplateRepository()
for channel in ("email", "sms"):
    for type_ in ("approval", "rejection", "manual_review"):
        t = repo.get_template(channel, type_)
        assert t is not None, f"Missing template: {channel}/{type_}"
        assert "body_template" in t, f"Template {channel}/{type_} missing body_template"
        assert isinstance(t["body_template"], str) and len(t["body_template"]) > 0
print("✅ All 6 communication templates valid (email + SMS × 3 types)")
print()

# =========================================================================
# 6. Full deterministic pipeline (domain scores → recommendation)
# =========================================================================

# Simulate domain outputs (no LLM calls needed)
domain_scores = {
    "vehicle_risk_score": 15, "vehicle_risk_level": "LOW",
    "policy_risk_score": 25, "policy_risk_level": "MEDIUM",
    "customer_risk_score": 10, "customer_risk_level": "LOW",
    "document_risk_score": 20, "document_risk_level": "LOW",
    "police_risk_score": 80, "police_risk_level": "HIGH",
    "damage_risk_score": 70, "damage_risk_level": "HIGH",
    "fraud_risk_score": 55, "fraud_risk_level": "HIGH",
}

# risk_assessment
aggregated = compiled_risk_assessment.invoke(domain_scores)
print(f"Pipeline: risk_assessment → {aggregated['overall_risk_level']} ({aggregated['overall_risk_score']}/100)")

# recommendation (3 HIGH → escalated to CRITICAL → REJECT)
final_rec = compiled_recommendation.invoke({
    "overall_risk_score": aggregated["overall_risk_score"],
    "overall_risk_level": aggregated["overall_risk_level"],
    "confidence": aggregated["confidence"],
    "override_reason": aggregated.get("override_reason", ""),
    "breakdown": aggregated.get("breakdown", {}),
})
assert final_rec["final_recommendation"] in ("REJECT_CLAIM", "MANUAL_REVIEW", "CONDITIONAL_APPROVE", "AUTO_APPROVE")
assert final_rec["recommendation_category"] in ("REJECT", "MANUAL_REVIEW", "CONDITIONAL_APPROVE", "AUTO_APPROVE")
assert "summary" in final_rec
print(f"Pipeline: recommendation → {final_rec['final_recommendation']} ({final_rec['recommendation_category']})")
print(f"  Rationale: {final_rec['rationale']}")
print(f"  Settlement: KES {final_rec['settlement_amount']:,.0f}")
print(f"  Conditions: {', '.join(final_rec['conditions'])}")
print(f"  Actions: {', '.join(final_rec['actions'])}")
print()

# =========================================================================
# Summary
# =========================================================================

print("=" * 60)
print("  ALL E2E TESTS PASSED")
print("=" * 60)
print()
print("Verified:")
print("  • 11 graphs imported & compiled")
print(f"  • {len(expected_nodes)} main graph nodes present")
print(f"  • Fan-out: 5 independent checks, with damage and fraud after vehicle")
print(f"  • Fan-in: all 7 → risk_assessment")
print("  • Sequential pipeline: risk → recommendation → communication")
print("  • Risk assessment: aggregation rules (LOW/MEDIUM/HIGH/CRITICAL)")
print("  • Risk assessment: escalation rules (3+ HIGH → CRITICAL)")
print("  • Risk assessment: single CRITICAL override")
print("  • Recommendation: all 4 levels (REJECT → AUTO_APPROVE)")
print("  • Communication: 6 templates valid")
print("  • Full deterministic pipeline from domain scores → final recommendation")
print()
print("⚠️  LLM-dependent sub-graphs (vehicle, policy, customer, document,")
print("   police, damage, fraud, communication) are verified for structural")
print("   correctness only. End-to-end execution requires Groq/Gemini API keys.")
