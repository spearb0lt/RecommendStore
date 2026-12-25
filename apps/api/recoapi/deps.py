"""Request dependencies: database session, application state, the current visitor, rate limits."""

from __future__ import annotations

import hmac
import time
from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Response
from sqlalchemy.orm import Session

from recoapi import security
from recoapi.models import User
from recoapi.state import AppState


def get_state(request: Request) -> AppState:
    return request.app.state.reco


def get_db(request: Request) -> Iterator[Session]:
    """One session per request, committed when the endpoint returns.

    The dependency has function scope (see `Db` below): its exit code runs after the endpoint has
    produced its response and before that response is sent. With the default request scope the
    commit runs after the response is on the wire, so a client that acts on the response at once
    (a click event for the impression it was just shown, a cart read after a cart write) can reach
    the database before the write it depends on is committed. A failed commit also becomes an error
    response this way, not a success that was never stored.
    """
    db: Session = request.app.state.reco.db()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


State = Annotated[AppState, Depends(get_state)]
Db = Annotated[Session, Depends(get_db, scope="function")]


@dataclass
class Visitor:
    """The current visitor plus what is known about the request they came in on."""

    user: User
    is_bot: bool
    is_internal: bool

    @property
    def id(self) -> str:
        return self.user.id


def set_session_cookie(response: Response, state: AppState, visitor_id: str) -> None:
    s = state.settings
    response.set_cookie(
        s.cookie_name,
        security.sign(visitor_id, s.session_secret),
        max_age=s.cookie_max_age_days * 86400,
        httponly=True,
        samesite="lax",
        secure=s.live,
        path="/",
    )


SIMULATED_HEADER = "x-reco-simulated"


def new_anonymous(db: Session, simulated: bool = False) -> User:
    user = User(id=security.new_visitor_id(), kind="anonymous", lab={}, is_simulated=simulated)
    db.add(user)
    db.flush()
    return user


def current_visitor(request: Request, response: Response, db: Db, state: State) -> Visitor:
    s = state.settings
    visitor_id = security.verify(request.cookies.get(s.cookie_name), s.session_secret)
    user = db.get(User, visitor_id) if visitor_id else None
    if user is None:
        # A generated visitor (`reco ops traffic`) says so by sending the operator's token in
        # X-Reco-Simulated. The label is given once, when the visitor row is made, and then travels
        # with every event the visitor causes; a visitor that exists is never relabelled. Unlike
        # X-Reco-Internal it does not take the request out of experiments, canaries and shadows:
        # exercising those is what generated traffic is for.
        simulated = bool(s.internal_token) and hmac.compare_digest(
            request.headers.get(SIMULATED_HEADER, ""), s.internal_token
        )
        user = new_anonymous(db, simulated=simulated)
        # Committed at once, not with the rest of the request. Parts of the request path work in
        # transactions of their own (the experiment mirror, the bandit's settle run), and a request
        # that already holds an uncommitted write would make them wait for it: on SQLite, where one
        # writer locks the file, until the lock times out. A visitor row left by a request that fails
        # later is harmless.
        db.commit()
        set_session_cookie(response, state, user.id)
    else:
        stamp = datetime.now(UTC)
        last = user.last_seen_at if user.last_seen_at.tzinfo else user.last_seen_at.replace(tzinfo=UTC)
        if (stamp - last).total_seconds() > 300:
            user.last_seen_at = stamp
    if user.is_simulated:
        response.headers[SIMULATED_HEADER] = "1"  # the sender can check that its traffic is labelled
    internal = bool(s.internal_token) and request.headers.get("x-reco-internal") == s.internal_token
    return Visitor(user=user, is_bot=security.is_bot(request.headers.get("user-agent")), is_internal=internal)


Me = Annotated[Visitor, Depends(current_visitor)]


class RateLimiter:
    """A sliding one-minute window per key, in memory. One API process serves the demo, so no shared
    store is needed; behind several replicas this would move to Valkey."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._last_sweep = time.monotonic()

    def allow(self, key: str, limit: int) -> bool:
        t = time.monotonic()
        q = self._hits[key]
        while q and t - q[0] > 60.0:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(t)
        if t - self._last_sweep > 300.0:
            self._last_sweep = t
            for k in [k for k, v in self._hits.items() if not v or t - v[-1] > 60.0]:
                del self._hits[k]
        return True


_limiter = RateLimiter()


def _client_key(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    ip = fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")
    return ip


def rate_limit(request: Request, state: State) -> None:
    if not _limiter.allow(f"all:{_client_key(request)}", state.settings.rate_limit_per_minute):
        raise HTTPException(429, "Too many requests. Please slow down.")


def auth_rate_limit(request: Request, state: State) -> None:
    if not _limiter.allow(f"auth:{_client_key(request)}", state.settings.auth_rate_limit_per_minute):
        raise HTTPException(429, "Too many sign-in attempts. Try again in a minute.")


def assistant_rate_limit(request: Request, state: State) -> None:
    """Each assistant turn spends model calls on the owner's keys, so it gets its own, much lower
    limit. Keyed by address, like the others: a visitor cannot reset it by dropping the cookie."""
    if not _limiter.allow(
        f"assistant:{_client_key(request)}", state.settings.assistant_rate_limit_per_minute
    ):
        raise HTTPException(429, "The assistant is busy. Please wait a minute and try again.")


def llm_test_rate_limit(request: Request, state: State) -> None:
    if not _limiter.allow(f"llmtest:{_client_key(request)}", state.settings.llm_test_rate_limit_per_minute):
        raise HTTPException(429, "Too many provider tests. Try again in a minute.")
