"""Africa's Talking SMS gateway — sandbox."""

import logging

import httpx
from backend.config import settings

SMS_URL = "https://api.sandbox.africastalking.com/version1/messaging"
logger = logging.getLogger(__name__)


async def notify_customer(phone: str, message: str) -> None:
    if not settings.AT_API_KEY:
        return
    try:
        result = await dispatch_sms(phone, message)
        if not result["success"]:
            logger.warning("SMS gateway rejected a claim notification. Status: %s", result.get("status_code"))
    except (httpx.HTTPError, ValueError):
        logger.warning("SMS gateway request failed")


def _normalize_phone(phone: str) -> str:
    phone = phone.strip()
    if phone.startswith("0"):
        phone = "+254" + phone[1:]
    elif phone.startswith("254"):
        phone = "+" + phone
    elif not phone.startswith("+"):
        phone = "+254" + phone
    return phone


async def dispatch_sms(phone: str, message: str) -> dict:
    if not phone or not message:
        return {"success": False, "error": "Missing phone or message"}

    phone = _normalize_phone(phone)

    headers = {
        "apiKey": settings.AT_API_KEY,
        "Accept": "application/json",
        "Content-Type": "application/x-www-form-urlencoded",
    }

    data = {
        "username": settings.AT_USERNAME,
        "to": phone,
        "message": message,
        "bulkSMSMode": 1,
    }

    async with httpx.AsyncClient() as client:
        resp = await client.post(SMS_URL, headers=headers, data=data)

    if resp.is_success:
        return {"success": True, "response": resp.json()}
    return {"success": False, "status_code": resp.status_code, "response": resp.text}
