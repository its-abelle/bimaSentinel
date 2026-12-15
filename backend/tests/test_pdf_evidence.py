import json
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

from graph.document.tools import analyze_document_image, read_pdf_document
from graph.investigation_limits import InvestigationBudget, active_budget
from graph import pdf as graph_pdf
from graph.pdf import (
    MAX_PAGE_CHARS,
    MAX_PDF_BYTES,
    MAX_PDF_PAGES,
    MAX_TOTAL_CHARS,
    MAX_VISION_PAGES,
    PdfUnavailable,
    extract_pdf_text,
    render_pdf_pages,
)
from graph.sub_graphs import document_intelligence
from graph.vision import analyze_image


def write_pdf(path: Path, pages: list[str]) -> Path:
    """Write a synthetic PDF; an empty string makes a page without a text layer."""
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(612, 792)
        if text:
            font = DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            })
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)}),
            })
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())
            page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)
    return path


class PdfEvidenceTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        self.text_pdf = write_pdf(folder / "abstract.pdf", [
            "Police Abstract OB-2025-001 Synthetic Claimant", "Officer Synthetic Officer",
        ])
        self.scanned_pdf = write_pdf(folder / "scan.pdf", [""] * (MAX_VISION_PAGES + 2))
        self.unregistered = write_pdf(folder / "other.pdf", ["Unregistered synthetic text"])
        self.budget = InvestigationBudget(allowed_image_paths=frozenset(
            path.resolve() for path in (self.text_pdf, self.scanned_pdf)
        ))
        token = active_budget.set(self.budget)
        self.addCleanup(active_budget.reset, token)

    def test_text_is_extracted_with_page_numbers(self):
        result = extract_pdf_text(self.text_pdf)
        self.assertTrue(result["text_layer"])
        self.assertEqual([page["page"] for page in result["pages"]], [1, 2])
        self.assertIn("OB-2025-001", result["pages"][0]["text"])

        tool = json.loads(read_pdf_document.invoke({"file_path": str(self.text_pdf)}))
        self.assertEqual(tool["page_count"], 2)
        self.assertEqual(tool["file_name"], "abstract.pdf")
        self.assertIn("Synthetic Officer", tool["pages"][1]["text"])

        scanned = json.loads(read_pdf_document.invoke({"file_path": str(self.scanned_pdf)}))
        self.assertFalse(scanned["text_layer"])
        self.assertIn("analyze_document_image", scanned["note"])

    def test_only_registered_pdfs_are_read(self):
        result = json.loads(read_pdf_document.invoke({"file_path": str(self.unregistered)}))
        self.assertIn("outside the claim", result["error"])
        with patch("graph.vision.ChatGroq") as provider:
            self.assertIn("outside the claim", analyze_image(str(self.unregistered), "Synthetic test"))
        provider.assert_not_called()

    def test_scanned_pdf_pages_are_rendered_for_vision_with_a_page_cap(self):
        with patch("graph.vision.ChatGroq") as provider:
            provider.return_value.invoke.return_value = AIMessage(content=json.dumps({
                "valid": True, "name_match": True, "completeness": "complete", "suspicious": False, "pages": [1],
            }))
            result = json.loads(analyze_document_image.invoke({
                "image_path": str(self.scanned_pdf), "doc_type": "Police Abstract", "customer_name": "Synthetic Claimant",
            }))
        message = provider.return_value.invoke.call_args.args[0][0]
        images = [part for part in message.content if part["type"] == "image_url"]
        self.assertEqual(len(images), MAX_VISION_PAGES)
        self.assertTrue(all(part["image_url"]["url"].startswith("data:image/png;base64,") for part in images))
        self.assertEqual(result["pdf_mode"], "rendered")
        self.assertEqual(result["image_path"], str(self.scanned_pdf))
        self.assertEqual(self.budget.attempts, 1)

    def test_text_pdf_is_analysed_from_its_text_layer(self):
        reply = AIMessage(content='```json\n{"valid": true, "name_match": true, "completeness": "complete", '
                                  '"suspicious": false, "pages": [1], "reason": "OB number on page 1"}\n```')
        with patch("graph.document.tools.invoke_with_fallback", return_value=reply) as model, \
                patch("graph.vision.ChatGroq") as vision:
            result = json.loads(analyze_document_image.invoke({
                "image_path": str(self.text_pdf), "doc_type": "Police Abstract", "customer_name": "Synthetic Claimant",
            }))
        vision.assert_not_called()
        prompt = model.call_args.args[0][0].content
        self.assertIn("[Page 1]", prompt)
        self.assertIn("[Page 2]", prompt)
        self.assertEqual(result["pdf_mode"], "text")
        self.assertEqual(result["pages"], [1])

    def test_document_agent_cites_pdf_pages(self):
        path = str(self.text_pdf)
        read = read_pdf_document.invoke({"file_path": path})
        analysis = json.dumps({
            "valid": True, "name_match": True, "completeness": "complete", "suspicious": False,
            "pages": [2, 1], "image_path": path, "doc_type": "Police Abstract",
        })
        state = {
            "customer_id": "CUS-001", "policy_number": "POL-001", "vehicle_registration": "KCA 001A",
            "customer_name": "Synthetic Claimant",
            "documents_submitted": [{"doc_type": "Police Abstract"}],
            "received_document_types": ["Police Abstract"],
            "uploaded_document_paths": [path], "uploaded_document_types": ["police_abstract"],
            "messages": [
                ToolMessage(content=read, name="read_pdf_document", tool_call_id="read"),
                ToolMessage(content=analysis, name="analyze_document_image", tool_call_id="analysis"),
            ],
        }
        instruction = document_intelligence.initialize(state)["messages"][1].content
        self.assertIn("read_pdf_document", instruction)
        self.assertIn("read_pdf_document", {tool.name for tool in document_intelligence._document_tools})
        findings, evidence = document_intelligence._attachment_evidence(state, state["messages"])
        self.assertTrue(any("text read from 2 of 2 page(s)" in finding for finding in findings))
        self.assertTrue(any("(page 1, 2)" in finding for finding in findings))
        self.assertEqual([item["source"] for item in evidence], ["read_pdf_document", "analyze_document_image"])
        self.assertEqual(evidence[0]["ref"], "abstract.pdf pages 1-2")
        self.assertEqual(evidence[1]["ref"], "abstract.pdf p. 1, 2")
        result = document_intelligence.parse_output(state)
        self.assertEqual(result["document_risk_level"], "UNKNOWN")
        self.assertTrue(any("text read from 2 of 2 page(s)" in finding for finding in result["findings"]))
        cited = next(item for item in result["evidence"] if item["source"] == "analyze_document_image")
        self.assertEqual((cited["domain"], cited["status"]), ("document", "checked"))


def write_declared_page_count(path: Path, declared: int) -> Path:
    """A one-page PDF whose page tree claims `declared` pages."""
    writer = PdfWriter()
    writer.add_blank_page(612, 792)
    writer._root_object["/Pages"].get_object()[NameObject("/Count")] = NumberObject(declared)
    writer.write(path)
    return path


class PdfLimitTests(TestCase):
    """Untrusted PDFs are parsed in a killable worker and never crash the service."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def test_page_count_is_checked_before_extraction(self):
        claimed = write_declared_page_count(self.folder / "claimed.pdf", 100_000)
        result = extract_pdf_text(claimed)
        self.assertEqual(result["status"], "too_large")
        self.assertEqual(result["page_count"], 100_000)
        self.assertNotIn("pages", result)
        too_many = write_pdf(self.folder / "long.pdf", ["Synthetic page"] * (MAX_PDF_PAGES + 1))
        self.assertEqual(extract_pdf_text(too_many)["status"], "too_large")
        with self.assertRaises(PdfUnavailable) as raised:
            render_pdf_pages(too_many)
        self.assertEqual(raised.exception.result["status"], "too_large")

    def test_garbage_and_oversized_files_are_unavailable(self):
        garbage = self.folder / "garbage.pdf"
        garbage.write_bytes(b"%PDF-1.7\n" + bytes(range(256)) * 64)
        result = extract_pdf_text(garbage)
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("error", result)
        with self.assertRaises(PdfUnavailable):
            render_pdf_pages(garbage)
        huge = self.folder / "huge.pdf"
        with huge.open("wb") as handle:
            handle.truncate(MAX_PDF_BYTES + 1)
        self.assertEqual(extract_pdf_text(huge)["status"], "too_large")
        self.assertEqual(extract_pdf_text(self.folder / "absent.pdf")["status"], "unavailable")

    def test_worker_is_killed_at_the_time_limit(self):
        path = write_pdf(self.folder / "slow.pdf", ["Synthetic text"])
        with patch.object(graph_pdf, "PDF_TIMEOUT_SECONDS", 0.01), self.assertLogs("pyrmyd", "WARNING"):
            result = extract_pdf_text(path)
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("exceeded", result["error"])

    def test_memory_limit_stops_the_worker(self):
        path = write_pdf(self.folder / "small.pdf", ["Synthetic text"])
        with patch.object(graph_pdf, "PDF_MEMORY_BYTES", 16 * 1024 * 1024):
            result = extract_pdf_text(path)
        self.assertEqual(result["status"], "too_large")
        self.assertIn("memory", result["error"])

    def test_characters_are_capped_while_extracting(self):
        path = write_pdf(self.folder / "wordy.pdf", ["W" * 9000] * 8)
        result = extract_pdf_text(path)
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["truncated"])
        self.assertTrue(all(len(page["text"]) <= MAX_PAGE_CHARS for page in result["pages"]))
        self.assertLessEqual(sum(len(page["text"]) for page in result["pages"]), MAX_TOTAL_CHARS)
        self.assertLess(result["pages_read"], result["page_count"])

    def test_pdf_work_is_serialized(self):
        path = write_pdf(self.folder / "shared.pdf", ["Synthetic text"])
        running, peak, guard = 0, 0, threading.Lock()
        popen = subprocess.Popen

        class Tracked(popen):
            def communicate(self, *args, **kwargs):
                nonlocal running, peak
                with guard:
                    running += 1
                    peak = max(peak, running)
                try:
                    return super().communicate(*args, **kwargs)
                finally:
                    with guard:
                        running -= 1

        with patch.object(graph_pdf.subprocess, "Popen", Tracked), ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: extract_pdf_text(path), range(4)))
        self.assertEqual(peak, 1)
        self.assertTrue(all(result["status"] == "ok" for result in results))

    def test_unreadable_pdf_makes_the_document_check_a_gap(self):
        garbage = self.folder / "garbage.pdf"
        garbage.write_bytes(b"%PDF-1.7\nnot a real document")
        budget = InvestigationBudget(allowed_image_paths=frozenset({garbage.resolve()}))
        token = active_budget.set(budget)
        self.addCleanup(active_budget.reset, token)
        with patch("graph.vision.ChatGroq") as provider:
            result = json.loads(analyze_document_image.invoke({
                "image_path": str(garbage), "doc_type": "Police Abstract", "customer_name": "Synthetic Claimant",
            }))
        provider.assert_not_called()
        self.assertIn("error", result)
