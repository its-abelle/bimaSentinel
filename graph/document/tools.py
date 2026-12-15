import json
from datetime import datetime, timedelta
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from graph.document.repositories import DocumentTypeRepository
from graph.investigation_limits import attachment_error
from graph.llm import invoke_with_fallback
from graph.pdf import extract_pdf_text, is_pdf, pages_as_text
from graph.vision import analyze_image

_doc_repo = DocumentTypeRepository()


# ---------------------------------------------------------------------------
# Document format validation
# ---------------------------------------------------------------------------


@tool
def validate_document_format(doc_type: str, doc_number: str) -> str:
    """Validate a document number format against known document types. Returns whether the format is valid and the expected fields for that document type.

    Parameters:
        doc_type: Type of document (e.g. ID Card, Police Abstract, P50 Form, KRA PIN Certificate, Driving License)
        doc_number: The document number to validate
    """
    result = _doc_repo.validate_doc_number(doc_type, doc_number)
    return json.dumps(result)


# ---------------------------------------------------------------------------
# Document expiry check
# ---------------------------------------------------------------------------


@tool
def check_document_expiry(doc_type: str, document_date: str) -> str:
    """Check whether a document has expired based on its issue/incident date and the document type's maximum age.

    Parameters:
        doc_type: Type of document (e.g. Police Abstract, P50 Form)
        document_date: Date of the document in YYYY-MM-DD format
    """
    entry = _doc_repo.get_by_doc_type(doc_type)
    if not entry:
        return json.dumps({"expired": False, "doc_type": doc_type, "reason": "Unknown document type"})

    max_age_days = entry["max_age_days"]
    if max_age_days is None:
        return json.dumps({
            "expired": False,
            "doc_type": doc_type,
            "max_age_days": None,
            "reason": "No expiry limit for this document type",
        })

    try:
        doc_dt = datetime.strptime(document_date, "%Y-%m-%d")
    except (ValueError, TypeError):
        return json.dumps({
            "expired": True,
            "doc_type": doc_type,
            "reason": f"Invalid date format: {document_date}. Expected YYYY-MM-DD",
        })

    age = (datetime.now() - doc_dt).days
    expired = age > max_age_days
    return json.dumps({
        "expired": expired,
        "doc_type": doc_type,
        "document_date": document_date,
        "age_days": age,
        "max_age_days": max_age_days,
        "reason": f"Document is {age} days old (max {max_age_days} days). {'EXPIRED' if expired else 'Valid'}" if max_age_days else None,
    })


# ---------------------------------------------------------------------------
# Name consistency
# ---------------------------------------------------------------------------


@tool
def check_claimant_name_consistency(documents: str) -> str:
    """Compare name fields across all submitted documents to check for consistency. Pass a JSON string array of document objects (each with doc_type and fields dict).

    Parameters:
        documents: JSON string — array of objects with keys: doc_type, fields (dict containing name-related fields)
    """
    try:
        docs = json.loads(documents)
    except (json.JSONDecodeError, TypeError):
        return json.dumps({"consistent": False, "error": "Invalid JSON documents input"})

    if not isinstance(docs, list) or len(docs) < 2:
        return json.dumps({"consistent": True, "name_count": 0, "unique_names": [], "reason": "Need at least 2 documents to compare"})

    name_fields_per_type = {
        "ID Card": ["full_name"],
        "Police Abstract": ["reported_by_name", "claimant_name"],
        "P50 Form": ["claimant_name"],
        "KRA PIN Certificate": ["full_name"],
        "Driving License": ["full_name"],
    }

    names = []
    field_sources = []
    for doc in docs:
        doc_type = doc.get("doc_type", "")
        fields = doc.get("fields", {})
        expected = name_fields_per_type.get(doc_type, [])
        for f in expected:
            val = fields.get(f)
            if isinstance(val, str) and val.strip():
                names.append(val.strip().casefold())
                field_sources.append({"doc_type": doc_type, "field": f, "value": val.strip()})
                break

    if not names:
        return json.dumps({"consistent": True, "name_count": 0, "reason": "No name fields found to compare"})

    unique = list(set(names))
    consistent = len(unique) == 1
    return json.dumps({
        "consistent": consistent,
        "name_count": len(names),
        "unique_names": unique,
        "field_sources": field_sources,
        "reason": "All names match across documents" if consistent else f"Name mismatch detected: {unique}",
    })


# ---------------------------------------------------------------------------
# Missing documents
# ---------------------------------------------------------------------------

_REQUIRED_DOCS_BY_CLAIM_TYPE = {
    "motor_vehicle": ["ID Card", "Police Abstract", "P50 Form", "Driving License"],
    "theft": ["ID Card", "Police Abstract", "P50 Form", "Driving License"],
    "third_party": ["ID Card", "Police Abstract", "P50 Form", "Driving License"],
    "default": ["ID Card", "Police Abstract", "P50 Form"],
}

_UPLOAD_DOCUMENT_TYPES = {
    "police_abstract": "Police Abstract",
    "p50_form": "P50 Form",
    "id_card": "ID Card",
    "driving_license": "Driving License",
    "damage_photo": "Damage Photo",
}


def document_type_label(upload_type: str) -> str:
    return _UPLOAD_DOCUMENT_TYPES.get(upload_type, upload_type)


def missing_document_types(submitted_types: set[str], claim_type: str = "motor_vehicle") -> list[str]:
    required = _REQUIRED_DOCS_BY_CLAIM_TYPE.get(claim_type, _REQUIRED_DOCS_BY_CLAIM_TYPE["default"])
    return [name for name in required if name not in submitted_types]


@tool
def identify_missing_documents(documents: str, claim_type: str = "motor_vehicle") -> str:
    """Identify which required documents are missing from the submission based on claim type.

    Parameters:
        documents: JSON string — array of objects with at minimum a 'doc_type' key
        claim_type: Type of claim (motor_vehicle, theft, third_party). Defaults to motor_vehicle.
    """
    try:
        docs = json.loads(documents)
    except (json.JSONDecodeError, TypeError):
        return json.dumps({"missing_docs": [], "error": "Invalid JSON documents input"})

    if not isinstance(docs, list):
        return json.dumps({"missing_docs": [], "error": "Documents must be a JSON array"})

    submitted_types = {d.get("doc_type", "") for d in docs if d.get("doc_type")}
    required = _REQUIRED_DOCS_BY_CLAIM_TYPE.get(claim_type, _REQUIRED_DOCS_BY_CLAIM_TYPE["default"])

    missing = missing_document_types(submitted_types, claim_type)
    return json.dumps({
        "missing_docs": missing,
        "submitted_count": len(submitted_types),
        "required_count": len(required),
        "claim_type": claim_type,
        "all_required_present": len(missing) == 0,
    })


# ---------------------------------------------------------------------------
# Aggregate risk calculator
# ---------------------------------------------------------------------------


def _json_object(text: str) -> dict | None:
    """Parse a model's JSON reply, allowing a fenced code block around it."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        parsed = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


@tool
def read_pdf_document(file_path: str) -> str:
    """Read the text of a PDF attachment, page by page, so findings can cite a page number.

    Scanned PDFs have no text layer; for those, call `analyze_document_image` with the same path,
    which renders the first pages for the vision model.

    Parameters:
        file_path: Absolute filesystem path to the uploaded PDF attachment.
    """
    if not is_pdf(file_path):
        return json.dumps({"error": "Not a PDF attachment", "file_path": file_path})
    if error := attachment_error(file_path):
        return json.dumps({"error": error, "file_path": file_path})
    result = extract_pdf_text(file_path)
    if not result.get("error") and not result["text_layer"]:
        result["note"] = "No text layer (scanned document). Call analyze_document_image to read the rendered pages."
    return json.dumps({**result, "file_path": file_path, "file_name": Path(file_path).name})


@tool
def analyze_document_image(image_path: str, doc_type: str, customer_name: str) -> str:
    """Extract visible document details and flag issues for an officer to check. Accepts an image or a PDF attachment.

    Parameters:
        image_path: Absolute filesystem path to the uploaded document image or PDF.
        doc_type: Type of document (ID Card, Police Abstract, P50 Form, KRA PIN Certificate, Driving License).
        customer_name: The claimant's full name (for consistency checking).
    """
    prompt = (
        f"You are a document verification specialist. Analyze this {doc_type} "
        f"for claimant '{customer_name}'. Determine:\n"
        f"1. Is the document readable and consistent with the visible layout of a {doc_type}?\n"
        f"2. Does the name match '{customer_name}'?\n"
        f"3. Are all required fields visible and complete?\n"
        f"4. Any visible signs of tampering or forgery?\n"
        f"Return a JSON object with keys: valid (bool), name_match (bool), "
        f"extracted_name (str), document_number (str), completeness (str: complete/partial/missing), "
        f"suspicious (bool), reason (str), pages (list[int]: the page numbers that support your answer)."
    )
    source = {"image_path": image_path, "doc_type": doc_type}
    if is_pdf(image_path) and not attachment_error(image_path):
        pdf = extract_pdf_text(image_path)
        if pdf.get("error"):
            return json.dumps({"error": pdf["error"], **source})
        if pdf["text_layer"]:
            response = invoke_with_fallback([HumanMessage(content=(
                f"{prompt}\nThe document's text layer follows, marked by page. Judge layout only from the text; "
                f"cite page numbers.\n\n{pages_as_text(pdf['pages'])}"
            ))], default_provider="groq")
            result = response.text if response is not None else ""
            source |= {"pdf_mode": "text", "page_count": pdf["page_count"]}
        else:
            result = analyze_image(image_path, prompt)
            source |= {"pdf_mode": "rendered", "page_count": pdf["page_count"]}
    else:
        result = analyze_image(image_path, prompt)
    parsed = _json_object(result)
    if parsed is None:
        return json.dumps({"error": "No usable document image extraction", **source})
    return json.dumps({**parsed, **source, "customer_name": customer_name})


@tool
def calculate_document_risk(
    id_valid: bool = False,
    police_abstract_valid: bool = False,
    p50_valid: bool = False,
    kra_pin_valid: bool = False,
    license_valid: bool = False,
    name_consistent: bool = True,
    docs_age_valid: bool = True,
    num_missing_docs: int = 0,
    field_inconsistencies_count: int = 0,
) -> str:
    """Calculate the document risk score, risk level, and recommendation based on all investigation findings. Call this after gathering all document data.

    Parameters:
        id_valid: Whether the ID Card format is valid
        police_abstract_valid: Whether the Police Abstract format is valid
        p50_valid: Whether the P50 Form format is valid
        kra_pin_valid: Whether the KRA PIN Certificate format is valid
        license_valid: Whether the Driving License format is valid
        name_consistent: Whether claimant name is consistent across documents
        docs_age_valid: Whether all documents are within their age limits
        num_missing_docs: Number of required documents that are missing
        field_inconsistencies_count: Number of field-level inconsistencies found
    """
    from graph.document.risk import compute_risk_score

    data = {
        "id_valid": id_valid,
        "police_abstract_valid": police_abstract_valid,
        "p50_valid": p50_valid,
        "kra_pin_valid": kra_pin_valid,
        "license_valid": license_valid,
        "name_consistent": name_consistent,
        "docs_age_valid": docs_age_valid,
        "num_missing_docs": num_missing_docs,
        "field_inconsistencies_count": field_inconsistencies_count,
    }
    result = compute_risk_score(data)
    return json.dumps({
        "risk_score": result["risk_score"],
        "risk_level": result["risk_level"],
        "recommendation": result["recommendation"],
        "findings": result["findings"],
    })
