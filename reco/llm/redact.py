"""Keeping key material out of exceptions and logs.

Three layers, because any one of them can be bypassed by a library upgrade:

1. Adapters build their own error messages from the HTTP status and a scrubbed detail. They never
   format a request, a header or a URL, and they raise `from None` so the HTTP client's exception
   (which references the request) is not chained.
2. `scrub()` removes every registered secret value, and anything shaped like a token, from text that
   came back from a provider. Some providers echo a masked key in their 401 message.
3. `install_log_redaction()` wraps the logging record factory so a registered secret value cannot
   reach any handler, whichever logger emitted it (HTTP client libraries log request URLs).
"""

from __future__ import annotations

import logging
import re
import threading

_lock = threading.Lock()
_secrets: set[str] = set()
_installed = False

MIN_SECRET_LEN = 6
REDACTED = "[redacted]"

# long unbroken runs of token characters, masked keys ("sk-ab***yz"), and credentials in headers or
# query strings
_TOKENISH = re.compile(
    r"(?i)(bearer\s+\S+|\b(?:x-goog-api-key|x-api-key|api[-_]?key|key|token)\s*[=:]\s*\S+"
    r"|\S*\*{3,}\S*|[A-Za-z0-9_\-]{24,})"
)


def register_secret(value: str | None) -> None:
    """Remember a value that must never appear in an error message or a log record."""
    if value and len(value) >= MIN_SECRET_LEN:
        with _lock:
            _secrets.add(value)


def forget_secret(value: str | None) -> None:
    """Drop a value registered for one request (a visitor's own key), so it is not kept in memory."""
    if value:
        with _lock:
            _secrets.discard(value)


def _known() -> list[str]:
    with _lock:
        return sorted(_secrets, key=len, reverse=True)


def redact_known(text: str) -> str:
    """Replace registered secret values. Cheap enough to run on every log record."""
    for value in _known():
        if value in text:
            text = text.replace(value, REDACTED)
    return text


def scrub(text: str | None, limit: int = 160) -> str:
    """Make provider-supplied text safe to put in an exception: registered secrets and token-shaped
    strings are removed, control characters dropped, and the result is cut to `limit` characters."""
    if not text:
        return ""
    out = redact_known(str(text))
    out = _TOKENISH.sub(REDACTED, out)
    out = "".join(ch if ch.isprintable() else " " for ch in out)
    out = " ".join(out.split())
    return out[:limit]


def install_log_redaction() -> None:
    """Redact registered secret values in every log record. Idempotent."""
    global _installed
    with _lock:
        if _installed:
            return
        _installed = True
    previous = logging.getLogRecordFactory()

    def factory(*args, **kwargs):
        record = previous(*args, **kwargs)
        if not _secrets:
            return record
        try:
            message = record.getMessage()
        except Exception:  # a malformed log call is the logging module's problem, not ours
            return record
        clean = redact_known(message)
        if clean != message:
            record.msg = clean
            record.args = None
        return record

    logging.setLogRecordFactory(factory)
