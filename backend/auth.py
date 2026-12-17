"""Optional shared-token auth for the API (AGENTBENCH_API_TOKEN).

A self-hosted server spends your model-provider key, so anything reachable from the
internet should set a token. When set, /api/* needs `Authorization: Bearer <token>`
or an `ab_token` cookie (the console sets the cookie, since EventSource can't send
headers). Left open: pages and static files, /api/health, /api/badge.svg and the
unguessable shared report links under /api/shared/.

Written as a plain ASGI middleware: Starlette's BaseHTTPMiddleware interferes with
client-disconnect detection on streamed (SSE) responses.
"""
import hmac
from http.cookies import SimpleCookie
from urllib.parse import unquote

from starlette.responses import JSONResponse

COOKIE = "ab_token"
_OPEN_EXACT = {"/api/health", "/api/badge.svg"}
_OPEN_PREFIX = ("/api/shared/",)


def _is_protected(path: str) -> bool:
    return (path.startswith("/api/") and path not in _OPEN_EXACT
            and not path.startswith(_OPEN_PREFIX))


def _supplied_token(headers: dict) -> str:
    auth = headers.get("authorization", "")
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip()
    cookie = SimpleCookie()
    try:
        cookie.load(headers.get("cookie", ""))
    except Exception:
        return ""
    return unquote(cookie[COOKIE].value) if COOKIE in cookie else ""


class TokenAuth:
    def __init__(self, app, token: str):
        if not token:
            raise ValueError("TokenAuth needs a non-empty token")
        self.app = app
        self.token = token.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] != "OPTIONS" and _is_protected(scope["path"]):
            headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
            if not hmac.compare_digest(_supplied_token(headers).encode(), self.token):
                response = JSONResponse({"detail": "unauthorized"}, status_code=401,
                                        headers={"WWW-Authenticate": "Bearer"})
                return await response(scope, receive, send)
        await self.app(scope, receive, send)
