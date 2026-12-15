import json
import operator
from pathlib import Path
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from graph.evidence import require_evidence, tool_result
from graph.investigation_limits import should_run_tools
from graph.llm import invoke_with_fallback, summarize_with_fallback
from graph.pdf import is_pdf
from graph.document.state import DocumentOutputState
from graph.document.tools import (
    validate_document_format,
    check_document_expiry,
    check_claimant_name_consistency,
    identify_missing_documents,
    analyze_document_image,
    read_pdf_document,
    document_type_label,
    missing_document_types,
)
from graph.document.risk import compute_risk_score, compute_confidence, build_findings_and_evidence


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a professional document verification specialist for a motor insurance company.
Your role is to conduct a thorough investigation of all documents submitted with an insurance claim.

You must investigate the following areas systematically:

1. **Document Format Validation** — For each submitted document, call `validate_document_format` to check the document number format using the document's `doc_type` name (e.g. "ID Card", "Police Abstract", "P50 Form").
2. **Document Expiry** — For documents that have an issue/incident date (e.g. Police Abstract, P50 Form), call `check_document_expiry` to ensure the document is within its valid age limit.
3. **Name Consistency** — Call `check_claimant_name_consistency` with ALL submitted documents (pass as JSON string) to compare name fields across documents.
4. **Missing Documents** — Call `identify_missing_documents` with the list of submitted documents and the claim type to determine which required documents are absent.
5. **PDF Attachments** — For every PDF attachment, call `read_pdf_document` first. Compare the document numbers, names and dates in the text with the submitted data, validate any document number you read with `validate_document_format`, and cite the page number (e.g. "page 2") for every detail you take from a PDF.
6. **Attachment Analysis** — Call `analyze_document_image` on every document attachment, image or PDF, to extract visible details. Scanned PDFs without a text layer are rendered for the vision model. Leave damage photos to the damage assessment check.
7. **Finish** — Return after gathering the available evidence. The application computes the risk result from the recorded evidence.

For each document submitted, extract key identifying fields from its `fields` dict using the field names listed in the document data itself.

Follow this order. Do not skip steps.
Do not assume any information — rely exclusively on tool outputs.
"""

# ---------------------------------------------------------------------------
# Full state (input + runtime + output)
# ---------------------------------------------------------------------------


class DocumentIntelligenceState(TypedDict):
    customer_id: str
    policy_number: str
    vehicle_registration: str
    documents_submitted: list
    received_document_types: list[str]
    customer_name: str
    uploaded_document_paths: list[str]
    uploaded_document_types: list[str]

    messages: Annotated[list, operator.add]

    docs_submitted: int
    id_valid: bool
    police_abstract_valid: bool
    p50_form_valid: bool
    kra_pin_valid: bool
    driving_license_valid: bool
    document_id_number: str
    claimant_name_consistent: bool
    all_docs_age_valid: bool
    expired_docs: list[str]
    missing_docs: list[str]
    field_inconsistencies: list[str]
    document_risk_score: int
    document_risk_level: str
    recommendation: str
    findings: list[str]
    evidence: list[dict]
    confidence: float
    summary: str


# ---------------------------------------------------------------------------
# Tools list + model + tool map
# ---------------------------------------------------------------------------

_document_tools = [
    validate_document_format,
    check_document_expiry,
    check_claimant_name_consistency,
    identify_missing_documents,
    analyze_document_image,
    read_pdf_document,
]

_document_tool_map = {t.name: t for t in _document_tools}


# ---------------------------------------------------------------------------
# Node: initialize
# ---------------------------------------------------------------------------


def initialize(state: DocumentIntelligenceState) -> dict:
    docs_preview = json.dumps(state.get("documents_submitted", []), indent=2)
    doc_types = [d.get("doc_type", "Unknown") for d in state.get("documents_submitted", [])]
    image_paths = state.get("uploaded_document_paths", [])
    image_types = state.get("uploaded_document_types", [])
    vision_note = ""
    attachments = [(kind, path) for kind, path in zip(image_types, image_paths) if kind != "damage_photo"]
    pairs = ", ".join(f"{document_type_label(kind)}: {path}" for kind, path in attachments)
    if pairs:
        vision_note = f"\n\nUploaded document attachments:\n{pairs}\nCall `analyze_document_image` for each attachment path."
    pdfs = ", ".join(path for _, path in attachments if is_pdf(path))
    if pdfs:
        vision_note += f"\nPDF attachments: {pdfs}\nCall `read_pdf_document` for each PDF and cite page numbers."

    instruction = (
        f"Conduct a full document investigation for customer **{state['customer_id']}** "
        f"under policy **{state['policy_number']}** for vehicle **{state['vehicle_registration']}**.\n\n"
        f"Claimant name on the claim: {state.get('customer_name') or 'Unavailable'}.\n"
        f"Submitted documents ({len(doc_types)}): {', '.join(doc_types)}\n\n"
        f"Full submitted data:\n{docs_preview}{vision_note}\n\n"
        f"Proceed step by step through all investigation areas."
    )
    return {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=instruction),
        ]
    }


# ---------------------------------------------------------------------------
# Node: agent (LLM call — may return tool_calls)
# ---------------------------------------------------------------------------


def agent(state: DocumentIntelligenceState) -> dict:
    """Call the LLM with the current messages and return its response."""

    response = invoke_with_fallback(
        state["messages"], default_provider="gemini", tools=_document_tools,
    )
    return {"messages": [response] if response is not None else []}


# ---------------------------------------------------------------------------
# Router: continue to tools or finish
# ---------------------------------------------------------------------------


def should_continue(state: DocumentIntelligenceState) -> Literal["continue", "END"]:
    return "continue" if should_run_tools(state["messages"]) else "END"


# ---------------------------------------------------------------------------
# Node: parse_results
# ---------------------------------------------------------------------------


def _get_doc_valid_flag(doc_type: str, tool_messages: list) -> bool | None:
    """Look through tool messages for a validate_document_format call matching the given doc type."""
    for msg in tool_messages:
        if not isinstance(msg, ToolMessage):
            continue
        if msg.name != "validate_document_format":
            continue
        try:
            content = json.loads(msg.content)
            if content.get("doc_type", "").lower() == doc_type.lower():
                return content.get("valid", False)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return None


def _get_name_consistency(tool_messages: list) -> bool | None:
    for msg in tool_messages:
        if not isinstance(msg, ToolMessage):
            continue
        if msg.name != "check_claimant_name_consistency":
            continue
        try:
            content = json.loads(msg.content)
            if isinstance(content, dict) and not content.get("error") and content.get("name_count", 0) >= 2:
                return content.get("consistent")
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return None


def _get_docs_age_valid(tool_messages: list) -> bool:
    """Check all expiry results — if any are expired, return False."""
    any_expired = False
    for msg in tool_messages:
        if not isinstance(msg, ToolMessage):
            continue
        if msg.name != "check_document_expiry":
            continue
        try:
            content = json.loads(msg.content)
            if content.get("expired", False):
                any_expired = True
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return not any_expired


def _get_expired_docs(tool_messages: list) -> list[str]:
    expired = []
    for msg in tool_messages:
        if not isinstance(msg, ToolMessage):
            continue
        if msg.name != "check_document_expiry":
            continue
        try:
            content = json.loads(msg.content)
            if content.get("expired", False):
                expired.append(content.get("doc_type", "Unknown"))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return expired


def _extract_document_id(doc_type: str, documents: list) -> str:
    """Extract a relevant identifier for a document from the submitted documents list."""
    id_fields = {
        "ID Card": "document_id_number",
        "National ID": "document_id_number",
        "Police Abstract": "ob_number",
        "P50 Form": "form_number",
        "KRA PIN Certificate": "pin",
        "Driving License": "license_number",
    }
    field = id_fields.get(doc_type, "")
    if not field:
        return ""
    for doc in documents:
        if doc.get("doc_type", "").lower() == doc_type.lower():
            fields = doc.get("fields", {})
            return fields.get(field, "")
    return ""


def _page_list(pages) -> str:
    numbers = sorted({page for page in pages if isinstance(page, int) and page > 0}) if isinstance(pages, list) else []
    return ", ".join(str(page) for page in numbers)


def _attachment_evidence(state: DocumentIntelligenceState, tool_msgs: list) -> tuple[list[str], list[dict]]:
    """Record which registered attachments were read, citing PDF pages."""
    findings, evidence = [], []
    for kind, path in zip(state.get("uploaded_document_types", []), state.get("uploaded_document_paths", [])):
        label = document_type_label(kind)
        if is_pdf(path) and (pdf := tool_result(tool_msgs, "read_pdf_document", {"file_path": path})) is not None:
            read = f"text read from {pdf['pages_read']} of {pdf['page_count']} page(s)" if pdf.get("text_layer") else "no text layer; scanned pages need vision analysis"
            findings.append(f"{label} PDF {pdf.get('file_name', '')}: {read}")
            pages = f"pages 1-{pdf['pages_read']}" if pdf.get("pages_read", 0) > 1 else "page 1"
            evidence.append({
                "key": f"{label} PDF text", "value": read, "source": "read_pdf_document",
                "ref": f"{pdf.get('file_name', '')} {pages}" if pdf.get("text_layer") else pdf.get("file_name", ""),
                "status": "checked" if pdf.get("text_layer") else "unavailable",
            })
        analysis = tool_result(tool_msgs, "analyze_document_image", {"image_path": path})
        if analysis is not None:
            pages = _page_list(analysis.get("pages"))
            cited = f" (page {pages})" if pages else ""
            outcome = "consistent" if analysis.get("valid") and not analysis.get("suspicious") else "requires review"
            reason = analysis.get("reason") or ""
            findings.append(f"{label} attachment {outcome}{cited}{': ' + reason if reason else ''}")
            evidence.append({
                "key": f"{label} attachment analysis", "value": f"{outcome}{cited}", "source": "analyze_document_image",
                "ref": f"{Path(path).name}{' p. ' + pages if pages else ''}",
                "status": "checked" if outcome == "consistent" else "conflict",
            })
    return findings, evidence


def parse_output(state: DocumentIntelligenceState) -> dict:
    messages = state.get("messages", [])
    documents = state.get("documents_submitted", [])

    tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]

    # 1. Extract document validity flags — check against doc types actually submitted
    submitted_doc_types = {d.get("doc_type", "") for d in documents if d.get("doc_type")}
    id_valid = _get_doc_valid_flag("ID Card", tool_msgs) if "ID Card" in submitted_doc_types else None
    police_abstract_valid = _get_doc_valid_flag("Police Abstract", tool_msgs) if "Police Abstract" in submitted_doc_types else None
    p50_valid = _get_doc_valid_flag("P50 Form", tool_msgs) if "P50 Form" in submitted_doc_types else None
    kra_pin_valid = _get_doc_valid_flag("KRA PIN Certificate", tool_msgs) if "KRA PIN Certificate" in submitted_doc_types else None
    license_valid = _get_doc_valid_flag("Driving License", tool_msgs) if "Driving License" in submitted_doc_types else None

    # 2. Name consistency
    name_consistent = _get_name_consistency(tool_msgs)

    # 3. Missing docs
    received_types = set(state.get("received_document_types", submitted_doc_types))
    missing_docs = missing_document_types(received_types)

    # 4. Expiry
    docs_age_valid = _get_docs_age_valid(tool_msgs)
    expired_docs = _get_expired_docs(tool_msgs)

    # 5. Extract ID number from the first ID-type document submitted
    document_id_number = ""
    for id_doc_type in ["ID Card", "National ID"]:
        if id_doc_type in submitted_doc_types:
            document_id_number = _extract_document_id(id_doc_type, documents)
            break

    # Compute risk from recorded findings.
    data = {
        "id_valid": id_valid,
        "police_abstract_valid": police_abstract_valid,
        "p50_valid": p50_valid,
        "kra_pin_valid": kra_pin_valid,
        "license_valid": license_valid,
        "name_consistent": name_consistent if name_consistent is not None else True,
        "docs_age_valid": docs_age_valid,
        "num_missing_docs": len(missing_docs),
        "field_inconsistencies_count": 0,
        "missing_docs": missing_docs,
        "document_id_number": document_id_number,
    }

    risk_result = compute_risk_score(data)

    # 8. Build findings and evidence
    findings, evidence = build_findings_and_evidence(data)

    for f in risk_result.get("findings", []):
        if f not in findings:
            findings.append(f)
    for e in risk_result.get("evidence", []):
        if e not in evidence:
            evidence.append(e)

    findings_from_attachments, evidence_from_attachments = _attachment_evidence(state, tool_msgs)
    findings.extend(findings_from_attachments)
    evidence.extend(evidence_from_attachments)

    # 9. Compute confidence
    confidence = compute_confidence(data)

    # 10. Build a concise context for the summary LLM call
    lines = [f"Document Intelligence Summary for {state.get('customer_id', 'Unknown')}"]
    lines.append("")
    lines.append(f"Documents submitted: {len(documents)}")
    lines.append(f"ID Card valid: {id_valid}")
    lines.append(f"Police Abstract valid: {police_abstract_valid}")
    lines.append(f"P50 Form valid: {p50_valid}")
    lines.append(f"KRA PIN Certificate valid: {kra_pin_valid}")
    lines.append(f"Driving License valid: {license_valid}")
    lines.append(f"Name consistent: {name_consistent}")
    lines.append(f"All docs within valid age: {docs_age_valid}")
    lines.append(f"Missing docs: {', '.join(missing_docs) if missing_docs else 'None'}")
    lines.append(f"Expired docs: {', '.join(expired_docs) if expired_docs else 'None'}")
    lines.append("")
    lines.append(f"Risk Score: {risk_result['risk_score']} / 100")
    lines.append(f"Risk Level: {risk_result['risk_level']}")
    lines.append(f"Recommendation: {risk_result['recommendation']}")
    lines.append("")
    lines.append("Provide a concise professional document verification summary (2-3 sentences).")

    summary_prompt = "\n".join(lines)

    summary_text = summarize_with_fallback(
        [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=summary_prompt)],
    )

    if not summary_text or not summary_text.strip():
        summary_text = f"Document verification complete. Recommendation: {risk_result['recommendation']}."

    format_checks = {
        "ID Card": id_valid,
        "Police Abstract": police_abstract_valid,
        "P50 Form": p50_valid,
        "Driving License": license_valid,
    }
    gaps = [f"missing attachment: {kind}" for kind in missing_docs]
    gaps += [f"unverified document: {kind}" for kind, valid in format_checks.items()
             if kind in received_types and valid is None]
    if received_types and name_consistent is None:
        gaps.append("claimant name comparison")
    if "received_document_types" in state:
        attachments = zip(state.get("uploaded_document_types", []), state.get("uploaded_document_paths", []))
        image_checks = {
            document_type_label(kind)
            for kind, path in attachments
            if tool_result(tool_msgs, "analyze_document_image", {
                "image_path": path,
                "doc_type": document_type_label(kind),
                "customer_name": state.get("customer_name", ""),
                "valid": True,
                "name_match": True,
                "completeness": "complete",
                "suspicious": False,
            }) is not None
        }
        gaps += [f"attachment content requires review: {kind}" for kind in format_checks
                 if kind in received_types and kind not in image_checks]

    result = {
        "docs_submitted": len(documents),
        "id_valid": id_valid if id_valid is not None else False,
        "police_abstract_valid": police_abstract_valid if police_abstract_valid is not None else False,
        "p50_form_valid": p50_valid if p50_valid is not None else False,
        "kra_pin_valid": kra_pin_valid if kra_pin_valid is not None else False,
        "driving_license_valid": license_valid if license_valid is not None else False,
        "document_id_number": document_id_number,
        "claimant_name_consistent": name_consistent if name_consistent is not None else True,
        "all_docs_age_valid": docs_age_valid,
        "expired_docs": expired_docs,
        "missing_docs": missing_docs,
        "field_inconsistencies": [],
        "document_risk_score": risk_result["risk_score"],
        "document_risk_level": risk_result["risk_level"],
        "recommendation": risk_result["recommendation"],
        "findings": findings,
        "evidence": evidence,
        "confidence": confidence,
        "summary": summary_text,
    }
    return require_evidence(result, "document", gaps, tool_msgs)


# ---------------------------------------------------------------------------
# Build sub-graph
# ---------------------------------------------------------------------------

builder = StateGraph(
    DocumentIntelligenceState,
    output_schema=DocumentOutputState,
)

tool_nodes = ToolNode(tools=_document_tools)

builder.add_node("initialize", initialize)
builder.add_node("agent", agent)
builder.add_node("tools", tool_nodes)
builder.add_node("parse_output", parse_output)

builder.add_edge(START, "initialize")
builder.add_edge("initialize", "agent")
builder.add_conditional_edges(
    "agent",
    should_continue,
    {"continue": "tools", "END": "parse_output"},
)
builder.add_edge("tools", "agent")
builder.add_edge("parse_output", END)

compiled_document_intelligence = builder.compile()
compiled_document_intelligence.default_recursion_limit = 50
