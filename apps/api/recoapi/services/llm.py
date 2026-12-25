"""The LLM layer as the API uses it: the session's mode, the two light-mode hooks on a
recommendation response, the Lab status page, provider tests and the assistant turn.

The layer itself (`reco.llm.layer.LlmLayer`) lives in `state.extras["llm"]`. It is installed when the
production app starts; an app built without one (tests, tools) still works: `light` serves template
explanations and the assistant reports that no provider is available. Nothing here can fail a
recommendation request: the hooks catch everything and fall back to what the engine produced.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

from fastapi import HTTPException
from sqlalchemy.orm import Session

from reco import config
from reco.llm import rerank
from reco.llm.assistant import ShopperContext, Toolbox
from reco.llm.layer import LlmLayer
from reco.llm.light import bundle_facts, facts_for
from reco.llm.settings import LlmConfig, load_config
from reco.llm.types import (
    AllProvidersFailedError,
    BudgetExceededError,
    LlmDisabledError,
    LlmError,
    NotConfiguredError,
)
from reco.serving.engine import RecContext, Slate
from recoapi.deps import Visitor
from recoapi.services.shopper import Shopper, load_shopper
from recoapi.state import AppState

log = logging.getLogger("recoapi.llm")

KEY = "llm"


# --------------------------------------------------------------------------------------
# the layer and the session's mode
# --------------------------------------------------------------------------------------


def get_layer(state: AppState) -> LlmLayer | None:
    return state.extras.get(KEY)


def install(state: AppState, layer: LlmLayer | bool) -> LlmLayer | None:
    """Attach a layer to the app. `True` builds the real one from configs/llm.yaml and the keys file;
    `False` leaves the app without one. Also registers the LLM re-ranker under the name `llm`.

    The re-ranker is given no default mode: an engine call made outside `scope()` is treated as `off`,
    so a code path that forgets the scope can skip the model but can never call it for a session that
    switched the LLM off."""
    if layer is False:
        return None
    if layer is True:
        layer = LlmLayer(state_dir=config.ARTIFACTS / "llm")
    state.extras[KEY] = layer
    rerank.register(layer.reranker)
    return layer


def shutdown(state: AppState) -> None:
    layer = state.extras.pop(KEY, None)
    if layer is not None:
        rerank.unregister()
        layer.close()


def mode_of(state: AppState, me: Visitor) -> str:
    """The LLM mode in effect for this visitor: their Lab choice, else the deployment's setting. This
    is the same rule the session endpoint reports as `llm_mode`."""
    return (me.user.lab or {}).get("llm_mode") or state.settings.llm_mode


@contextlib.contextmanager
def scope(mode: str, shopper: Shopper | None = None) -> Iterator[None]:
    """Tell the LLM re-ranker which mode and whose history the engine calls inside the block are for.
    The engine's re-ranker context carries neither."""
    with rerank.rerank_scope(mode, shopper.history if shopper is not None and mode == "full" else ()):
        yield


# --------------------------------------------------------------------------------------
# light mode: explanations and bundle names
# --------------------------------------------------------------------------------------


def decorate(
    state: AppState,
    slate: Slate,
    out: dict[str, Any],
    offers: list[Any],
    mode: str,
    anchor_item: int | None = None,
) -> dict[str, Any]:
    """Add "why this" explanations to traced items and model-written names to bundles.

    Adds no model latency: both read the cache and queue misses for a background worker. In `off`
    mode this returns at once and touches nothing. Any error leaves the response as the engine built it.
    """
    if mode == "off":
        return out
    try:
        layer = get_layer(state)
        cat = state.catalog
        if slate.traces is not None and out["items"]:
            facts = [
                facts_for(
                    cat,
                    item,
                    slate.seed_items,
                    anchor_item,
                    [s["name"] for s in trace["stages"] if s["stage"] == "retrieval"],
                    slate.policy.name,
                    slate.title,
                )
                for item, trace in zip(slate.items, slate.traces, strict=True)
            ]
            texts = layer.explainer.explain(facts, mode) if layer else [f.template() for f in facts]
            for row, text in zip(out["items"], texts, strict=True):
                row["trace"] = {**row["trace"], "explanation": text}
        if offers and layer is not None:
            names = layer.namer.names([bundle_facts(cat, o.items) for o in offers], mode)
            for bundle, name in zip(out["bundles"], names, strict=True):
                if name:
                    bundle["title"] = name
    except Exception as exc:  # the recommendation must go out whatever happens here
        log.warning("llm decoration skipped: %s", type(exc).__name__)
    return out


# --------------------------------------------------------------------------------------
# the Lab page
# --------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _config() -> LlmConfig:
    return load_config()


def status(state: AppState, me: Visitor) -> dict[str, Any]:
    out: dict[str, Any] = {"mode": mode_of(state, me), "server_default": state.settings.llm_mode}
    layer = get_layer(state)
    if layer is None:
        # no layer on this app: every provider in the config, none of them usable
        cfg = _config()
        out["providers"] = [
            {
                "id": pid,
                "name": cfg.providers[pid].name,
                "configured": False,
                "default_model": cfg.providers[pid].model,
                "supports_tools": cfg.providers[pid].supports_tools,
                "local": cfg.providers[pid].local,
                "health": None,
            }
            for pid in cfg.ordered()
        ]
        out["active_provider"] = None
        return out
    snapshot = layer.status()
    out["providers"] = snapshot["providers"]
    out["active_provider"] = snapshot["active_provider"] if out["mode"] != "off" else None
    out["budgets"] = snapshot["budgets"]
    out["cache"] = snapshot["cache"]
    return out


def run_tests(state: AppState, me: Visitor, provider: str | None) -> dict[str, Any]:
    """Send one tiny prompt to one provider, or to every configured one. Each test counts against the
    daily budget. Unconfigured providers are reported, not called."""
    if mode_of(state, me) == "off":
        raise HTTPException(409, "LLM mode is off for this session, so no provider is called.")
    layer = get_layer(state)
    if layer is None:
        raise HTTPException(503, "The LLM layer is not loaded on this deployment.")
    if provider is not None and layer.registry.get(provider) is None:
        raise HTTPException(400, "Unknown provider.")
    targets = [provider] if provider is not None else layer.registry.configured()
    results = []
    for pid in targets:
        p = layer.registry.providers[pid]
        if not p.configured:
            results.append(
                {
                    "provider": pid,
                    "model": p.model,
                    "configured": False,
                    "ok": False,
                    "error": "NotConfiguredError",
                }
            )
            continue
        try:
            layer.budget.reserve(pid)
        except BudgetExceededError:
            raise HTTPException(429, "The daily LLM budget is used up. It resets at midnight UTC.") from None
        health = layer.registry.check(pid)
        results.append(
            {
                "provider": pid,
                "model": health.model,
                "configured": True,
                "ok": health.ok,
                "latency_ms": health.latency_ms,
                "status": health.status,
                "error": health.error,
            }
        )
    return {"results": results}


# --------------------------------------------------------------------------------------
# full mode: the assistant
# --------------------------------------------------------------------------------------


def assistant_turn(
    db: Session,
    state: AppState,
    me: Visitor,
    messages: list[tuple[str, str]],
    provider: str | None,
    api_key: str | None,
) -> dict[str, Any]:
    if mode_of(state, me) != "full":
        raise HTTPException(409, "The assistant only answers in full LLM mode.")
    if not messages or messages[-1][0] != "user" or not messages[-1][1].strip():
        raise HTTPException(400, "The conversation must end with your message.")
    layer = get_layer(state)
    if layer is None:
        raise HTTPException(503, "No language model is available on this deployment.")
    api_key = (api_key or "").strip() or None
    target = layer.registry.get(provider) if provider is not None else None
    if provider is not None and target is None:
        raise HTTPException(400, "Unknown provider.")
    byok = None
    if api_key is not None:
        if provider is None:
            raise HTTPException(400, "Choose the provider your key belongs to.")
        byok = layer.registry.with_key(provider, api_key)
        if byok is None or not byok.configured:
            if byok is not None:
                byok.forget_key()
            raise HTTPException(400, "This provider cannot be used with a key from the page.")
    elif target is not None and not target.configured:
        raise HTTPException(
            400, f"{target.name} is not configured on the server. Add your own key to use it."
        )
    elif not layer.registry.configured():
        raise HTTPException(
            503, "No LLM provider is configured on the server. Add your own key to use the assistant."
        )

    shopper = load_shopper(db, state, me.user)
    now_ms = int(datetime.now(UTC).timestamp() * 1000)

    def recommend(surface: str, anchor: int | None, k: int) -> list[int]:
        ctx = RecContext(
            surface=surface, history=shopper.history, viewed=shopper.viewed, cart=shopper.cart, wishlist=shopper.wishlist,
            purchased=shopper.purchased, anchor_item=anchor, k=k, now_ms=now_ms,
        )  # fmt: skip
        # the store's default policies, and never the LLM re-ranker: a tool call must not start another model call
        with rerank.rerank_scope("off"):
            return state.engine.recommend(ctx).items

    toolbox = Toolbox(
        state.catalog,
        recommend,
        ShopperContext(history=shopper.history, viewed=shopper.viewed, cart=shopper.cart),
        max_items=layer.tool_result_items,
    )
    try:
        result = layer.assistant.reply(
            messages, toolbox, mode="full", budget=layer.request_budget(), provider=provider, byok=byok
        )
    except BudgetExceededError:
        raise HTTPException(
            429, "The assistant has used its budget for today. It resets at midnight UTC."
        ) from None
    except NotConfiguredError:
        raise HTTPException(503, "No LLM provider is configured on the server.") from None
    except LlmDisabledError:
        raise HTTPException(409, "The assistant only answers in full LLM mode.") from None
    except AllProvidersFailedError:
        raise HTTPException(502, "No language model answered. Please try again in a moment.") from None
    except LlmError as exc:
        # with a visitor's own key, say what kind of failure it was; never the provider's text
        detail = (
            f"The provider did not answer ({exc.kind})."
            if byok is not None
            else "No language model answered."
        )
        raise HTTPException(502, detail) from None
    finally:
        if byok is not None:
            byok.forget_key()  # the visitor's key lived for this request only
    cat = state.catalog
    return {
        "reply": result.reply,
        "items": cat.cards(result.items),
        "provider": result.provider,
        "model": result.model,
        "tool_calls": result.tool_calls,
        "cart_suggestions": [{"item": cat.card(i), "quantity": q} for i, q in result.cart_suggestions],
    }
