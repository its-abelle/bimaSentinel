import json
from pathlib import Path
from datetime import datetime

MOCK_DATA_DIR = Path(__file__).resolve().parent.parent / "mock-data"


class BaseRepository:
    def __init__(self, filename: str):
        self._path = MOCK_DATA_DIR / filename

    def _load(self) -> list | dict:
        return json.loads(self._path.read_text())


class DocumentTypeRepository(BaseRepository):
    def __init__(self):
        super().__init__("document_types.json")

    def get_by_doc_type(self, name: str) -> dict | None:
        for d in self._load():
            if d["doc_type"].lower() == name.lower():
                return d
        return None

    def get_all_types(self) -> list[dict]:
        return self._load()

    def validate_doc_number(self, doc_type: str, number: str) -> dict:
        entry = self.get_by_doc_type(doc_type)
        number = (number or "").strip()
        if not entry:
            return {"valid": False, "doc_type": doc_type, "doc_number": number, "reason": "Unknown document type"}
        if not number:
            return {"valid": False, "doc_type": doc_type, "doc_number": "", "reason": "No document number"}
        for prefix in entry["valid_prefixes"]:
            if number.startswith(prefix):
                return {
                    "valid": True,
                    "doc_type": doc_type,
                    "doc_number": number,
                    "normalized_number": number,
                    "expected_fields": entry["expected_fields"],
                    "max_age_days": entry["max_age_days"],
                }
        return {
            "valid": False,
            "doc_type": doc_type,
            "doc_number": number,
            "reason": f"Number must start with one of {entry['valid_prefixes']}",
            "expected_prefixes": entry["valid_prefixes"],
        }
