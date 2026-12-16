import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from backend.auth import current_officer

router = APIRouter(prefix="/api/customers", tags=["customers"], dependencies=[Depends(current_officer)])

_MOCK_DIR = Path(__file__).resolve().parent.parent.parent / "graph" / "mock-data"


def _load_json(name: str) -> list[dict]:
    return json.loads((_MOCK_DIR / name).read_text())


@router.get("/{customer_id}")
async def lookup_customer(customer_id: str):
    customers = _load_json("customers.json")
    customer = next((c for c in customers if c["customer_id"] == customer_id), None)
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")

    policies = _load_json("policies.json")
    vehicles = _load_json("vehicles.json")

    customer_policies = [p for p in policies if p["policy_holder_id"] == customer_id]
    customer_vehicles = [v for v in vehicles if v["owner_id"] == customer_id]

    return {
        "customer_id": customer["customer_id"],
        "full_name": customer["full_name"],
        "phone": customer["phone"],
        "email": customer["email"],
        "id_number": customer.get("id_number", ""),
        "kyc_verified": customer.get("kyc_verified", False),
        "vehicles": [
            {
                "registration": v["registration_number"],
                "make": v["make"],
                "model": v["model"],
                "year": v.get("manufacture_year", 0),
            }
            for v in customer_vehicles
        ],
        "policies": [
            {
                "policy_number": p["policy_number"],
                "type": p["policy_type"],
                "insurance_company": p["insurance_company"],
                "vehicle_registration": p.get("vehicle_registration", ""),
                "status": p.get("status", ""),
            }
            for p in customer_policies
        ],
    }
