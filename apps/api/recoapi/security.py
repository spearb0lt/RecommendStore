"""Session cookies and password hashing.

The cookie holds the visitor id and an HMAC of it. Nothing else is stored client-side, and the cookie
is http-only, so page scripts cannot read it.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

_hasher = PasswordHasher()
_ID = re.compile(r"^[0-9a-f]{32}$")
_BOT = re.compile(
    r"bot|crawl|spider|slurp|headless|lighthouse|pingdom|uptime|monitor|curl|wget|python-requests|httpx", re.I
)


def new_visitor_id() -> str:
    return secrets.token_hex(16)


def _sig(visitor_id: str, secret: str) -> str:
    mac = hmac.new(secret.encode(), visitor_id.encode(), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(mac[:18]).decode()


def sign(visitor_id: str, secret: str) -> str:
    return f"{visitor_id}.{_sig(visitor_id, secret)}"


def verify(cookie: str | None, secret: str) -> str | None:
    """The visitor id if the cookie is intact, else None."""
    if not cookie or "." not in cookie:
        return None
    visitor_id, _, sig = cookie.partition(".")
    if not _ID.match(visitor_id):
        return None
    return visitor_id if hmac.compare_digest(sig, _sig(visitor_id, secret)) else None


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def check_password(password: str, stored: str | None) -> bool:
    if not stored:
        return False
    try:
        return _hasher.verify(stored, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def is_bot(user_agent: str | None) -> bool:
    return not user_agent or bool(_BOT.search(user_agent))
