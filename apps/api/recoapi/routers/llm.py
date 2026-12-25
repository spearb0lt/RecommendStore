"""The LLM layer in the Lab: status of the three modes and the providers, a provider test, and the
shopping assistant. The mode itself is switched with PUT /v1/lab/state (`llm_mode`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from recoapi import schemas as S
from recoapi.deps import Db, Me, State, assistant_rate_limit, llm_test_rate_limit, rate_limit
from recoapi.services import llm

router = APIRouter(prefix="/v1/lab", tags=["lab-llm"], dependencies=[Depends(rate_limit)])


@router.get("/llm", response_model=S.LlmStatus)
def llm_status(me: Me, state: State):
    """Mode in effect, every provider with its configured / not configured status and default model,
    the day's budget and the cache counters. Makes no model call."""
    return llm.status(state, me)


@router.post("/llm/test", response_model=S.LlmTestResponse, dependencies=[Depends(llm_test_rate_limit)])
def llm_test(body: S.LlmTestRequest, me: Me, state: State):
    """Send one tiny fixed prompt to a provider (or to every configured one) and report status and
    latency. 409 when the session's mode is `off`."""
    return llm.run_tests(state, me, body.provider)


@router.post("/assistant", response_model=S.AssistantResponse, dependencies=[Depends(assistant_rate_limit)])
def assistant(body: S.AssistantRequest, me: Me, db: Db, state: State):
    """One assistant turn. 409 unless the session's LLM mode is `full`. A key sent in `api_key` is
    used for this request only and is never stored or logged."""
    return llm.assistant_turn(
        db, state, me, [(m.role, m.content) for m in body.messages], body.provider, body.api_key
    )
