import json
from pathlib import Path

MOCK_DATA_DIR = Path(__file__).resolve().parent.parent / "mock-data"


class BaseRepository:
    def __init__(self, filename: str):
        self._path = MOCK_DATA_DIR / filename

    def _load(self) -> list | dict:
        return json.loads(self._path.read_text())


class FraudCaseRepository(BaseRepository):
    def __init__(self):
        super().__init__("fraud_cases.json")

    def get_by_entity(self, entity_id: str, entity_type: str) -> list[dict]:
        return [
            c for c in self._load()
            if c["entity_id"] == entity_id and c["entity_type"] == entity_type
        ]

    def get_by_entity_type(self, entity_type: str) -> list[dict]:
        return [c for c in self._load() if c["entity_type"] == entity_type]


class FraudRuleRepository(BaseRepository):
    def __init__(self):
        super().__init__("fraud_rules.json")

    def get_all_rules(self) -> list[dict]:
        return self._load()

    def get_by_severity(self, severity: str) -> list[dict]:
        return [r for r in self._load() if r["severity"] == severity]


class EntityBlacklistRepository(BaseRepository):
    def __init__(self):
        super().__init__("entity_blacklist.json")

    def is_blacklisted(self, entity_id: str, entity_type: str | None = None) -> dict | None:
        for entry in self._load():
            if entry["entity_id"] == entity_id and (
                entity_type is None or entry["entity_type"].casefold() == entity_type.casefold()
            ):
                return entry
        return None

    def get_by_entity(self, entity_id: str) -> dict | None:
        return self.is_blacklisted(entity_id)
