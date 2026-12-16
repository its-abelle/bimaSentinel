"""Reject cross-site browser requests that would change state with the session cookie.

`SameSite=Strict` does not stop a different origin on the same site (another subdomain or
port) from sending the cookie. Browsers send `Origin` on cross-origin unsafe requests, so a
POST must come from an allowed frontend origin (`BIMA_FRONTEND_ORIGIN`) or from the API's own
origin. The Vite dev server proxies `/api` without rewriting `Host`, so its requests are
same-origin. Requests with neither `Origin` nor `Referer` come from non-browser clients, which
cannot carry a victim's cookie, and are allowed.
"""

import json
from urllib.parse import urlsplit

from backend.config import settings

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def _origin_of(url: str) -> str | None:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return None
    return f"{parts.scheme}://{parts.netloc}".lower()


def origin_allowed(origin: str | None, host: str | None) -> bool:
    if not origin:
        return False
    allowed = {item.lower() for item in settings.CORS_ORIGINS}
    if origin.lower() in allowed:
        return True
    # Same origin: the browser addressed this host directly (or through a proxy that keeps Host).
    return bool(host) and urlsplit(origin).netloc.lower() == host.lower()


class OriginCheckMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] not in SAFE_METHODS:
            headers = {key.decode("latin-1"): value.decode("latin-1") for key, value in scope["headers"]}
            origin, referer = headers.get("origin"), headers.get("referer")
            if origin is not None:
                # "null" (sandboxed frames, privacy redirects) never matches.
                allowed = origin_allowed(_origin_of(origin), headers.get("host"))
            elif referer is not None:
                allowed = origin_allowed(_origin_of(referer), headers.get("host"))
            else:
                allowed = True
            if not allowed:
                body = json.dumps({"detail": "Cross-site request rejected."}).encode()
                await send({"type": "http.response.start", "status": 403, "headers": [
                    (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                ]})
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)
