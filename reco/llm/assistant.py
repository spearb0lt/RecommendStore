"""Full mode: the shopping assistant.

The model answers by calling tools that read the store's own in-memory catalog and recommender. It
never sees or changes anything else. The loop is bounded (model calls, tool calls, tokens and wall
time), every product it names is checked against what the tools returned in this turn, and adding to
the cart is only ever a suggestion: the tool records it and the shopper confirms it in the page.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from reco.llm import safety
from reco.llm.budget import RequestBudget
from reco.llm.providers import Provider
from reco.llm.router import LlmRouter
from reco.llm.types import ChatRequest, ChatResponse, LlmError, Message, ToolCall, ToolSpec
from reco.serving.catalog import Catalog, Filters

MAX_LIMIT = 8

SYSTEM = (
    "You are the shopping assistant of RecommendStore, an online store. Help the shopper find products "
    "in this store's catalog.\n"
    "Rules:\n"
    "1. Only talk about products returned by your tools in this conversation turn. Never invent a "
    "product, a price, a rating or a feature. If the tools return nothing suitable, say so.\n"
    "2. To look something up, call a tool. Prefer one or two well-chosen calls.\n"
    "3. When you mention a product, put its id right after its name in the form [#123]. The store turns "
    "these into product tiles; do not write links or raw ids anywhere else.\n"
    "4. You cannot change the cart. If the shopper wants to buy something, call suggest_add_to_cart; "
    "the shopper confirms it with a button. Say that you have suggested it, not that it was added.\n"
    "5. Keep answers short: a few sentences, plain text, no markdown tables.\n"
    "6. Only help with shopping in this store. Politely decline anything else.\n" + safety.DATA_RULE
)

# Appended by the store, not the model, when a reply talks about the cart although no suggestion was
# recorded in the turn. A model can say "I have suggested it" without having called the tool (seen
# live on 2026-12-25); the cart is untouched either way, and this keeps the page from implying otherwise.
CART_NOTE = "Nothing has been added to your cart."
_CART_WORDS = re.compile(r"(?i)\b(cart|basket)\b")

FINAL_NUDGE = (
    "You have used all the tool calls available for this message. Answer the shopper now, using only the "
    "products already returned."
)


def _obj(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required}


_LIMIT = {"type": "integer", "description": f"How many products to return, 1 to {MAX_LIMIT}.", "minimum": 1}
_ITEM = {"type": "integer", "description": "A product id from an earlier tool result."}

TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "search_products",
        "Search the store's catalog by keywords, with optional price, rating and department filters.",
        _obj(
            {
                "query": {"type": "string", "description": "Keywords, for example 'wireless headphones'."},
                "max_price": {"type": "number", "description": "Upper price limit in US dollars."},
                "min_price": {"type": "number", "description": "Lower price limit in US dollars."},
                "min_rating": {"type": "number", "description": "Minimum average rating, 1 to 5."},
                "department": {"type": "string", "description": "A department slug from list_departments."},
                "limit": _LIMIT,
            },
            ["query"],
        ),
    ),
    ToolSpec("list_departments", "List the store's departments and their slugs.", _obj({}, [])),
    ToolSpec("get_product", "Details of one product.", _obj({"item_id": _ITEM}, ["item_id"])),
    ToolSpec(
        "recommend_for_item",
        "Products related to one product: 'similar' for alternatives, 'goes_with' for things bought with it.",
        _obj(
            {
                "item_id": _ITEM,
                "kind": {"type": "string", "enum": ["similar", "goes_with"]},
                "limit": _LIMIT,
            },
            ["item_id", "kind"],
        ),
    ),
    ToolSpec(
        "recommend_for_shopper",
        "Personal recommendations for the current shopper, from their recent activity in the store.",
        _obj({"limit": _LIMIT}, []),
    ),
    ToolSpec(
        "recently_viewed",
        "The products the shopper looked at most recently, newest first.",
        _obj({"limit": _LIMIT}, []),
    ),
    ToolSpec(
        "compare_products",
        "Compare two to four products side by side on price, rating, brand and category.",
        _obj(
            {"item_ids": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 4}},
            ["item_ids"],
        ),
    ),
    ToolSpec(
        "suggest_add_to_cart",
        "Suggest adding a product to the cart. Nothing is added: the shopper must confirm in the page.",
        _obj({"item_id": _ITEM, "quantity": {"type": "integer", "minimum": 1, "maximum": 5}}, ["item_id"]),
    ),
)


@dataclass
class ShopperContext:
    """What the tools may read about the current shopper. Item ids only; no personal data."""

    history: list[int] = field(default_factory=list)
    viewed: list[int] = field(default_factory=list)
    cart: list[int] = field(default_factory=list)


@dataclass
class AssistantResult:
    reply: str
    items: list[int]
    provider: str
    model: str
    tool_calls: list[str]
    cart_suggestions: list[tuple[int, int]]  # (item id, quantity), never executed server-side
    llm_calls: int = 0
    tokens: int = 0


class Toolbox:
    """Executes the assistant's tools. `recommend` is the engine, wrapped by the caller:
    recommend(surface, anchor_item, k) -> list of item ids."""

    def __init__(
        self,
        catalog: Catalog,
        recommend: Callable[[str, int | None, int], list[int]],
        shopper: ShopperContext,
        max_items: int = MAX_LIMIT,
    ) -> None:
        self.catalog = catalog
        self.recommend = recommend
        self.shopper = shopper
        self.max_items = max_items
        self.seen: list[int] = []  # every product id handed to the model, in order
        self.cart_suggestions: list[tuple[int, int]] = []

    # ------------------------------------------------------------------ plumbing

    def _limit(self, raw: Any) -> int:
        try:
            return max(1, min(int(raw), self.max_items))
        except (TypeError, ValueError):
            return min(5, self.max_items)

    def _item(self, raw: Any) -> int | None:
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return None
        return value if not isinstance(raw, bool) and self.catalog.valid(value) else None

    def _row(self, item: int) -> dict[str, Any]:
        card = self.catalog.card(item)
        if item not in self.seen:
            self.seen.append(item)
        return {
            "id": card["id"],
            "title": safety.clean_text(card["title"]),
            "brand": safety.clean_text(card["brand"], safety.FIELD_CHARS),
            "category": safety.clean_text(" > ".join(card["category_path"][-2:]), safety.FIELD_CHARS),
            "price_usd": card["price"],
            "rating": card["rating_avg"],
            "ratings": card["rating_count"],
        }

    def _rows(self, items: Sequence[int]) -> list[dict[str, Any]]:
        return [self._row(int(i)) for i in items]

    def run(self, call: ToolCall) -> str:
        """Execute one call and return its result as a delimited data block. Bad arguments produce
        an error result the model can read; they never raise."""
        handler = getattr(self, f"_tool_{call.name}", None)
        if handler is None or call.name not in {t.name for t in TOOLS}:
            return safety.data_block({"error": "unknown tool"})
        try:
            result = handler(call.arguments if isinstance(call.arguments, dict) else {})
        except (TypeError, ValueError, KeyError, IndexError):
            result = {"error": "invalid arguments"}
        return safety.data_block(result)

    # ------------------------------------------------------------------ tools

    def _tool_search_products(self, args: dict[str, Any]) -> dict[str, Any]:
        query = safety.clean_text(args.get("query"), 120)
        if not query:
            return {"error": "query is required"}
        cat = self.catalog
        dept = args.get("department")
        filters = Filters(
            dept=dept if isinstance(dept, str) and dept in cat.depts else None,
            min_price=_number(args.get("min_price")),
            max_price=_number(args.get("max_price")),
            min_rating=_number(args.get("min_rating")),
        )
        base = cat.mask(filters) if filters != Filters() else None
        found = cat.search(query, base=base, limit=self._limit(args.get("limit", 5)))
        return {"query": query, "count": len(found.ids), "products": self._rows(found.ids.tolist())}

    def _tool_list_departments(self, args: dict[str, Any]) -> dict[str, Any]:
        return {
            "departments": [
                {"slug": d["slug"], "name": safety.clean_text(d["name"], safety.FIELD_CHARS)}
                for d in self.catalog.department_summary()
            ]
        }

    def _tool_get_product(self, args: dict[str, Any]) -> dict[str, Any]:
        item = self._item(args.get("item_id"))
        if item is None:
            return {"error": "no product has that id"}
        row = self._row(item)
        row["new_arrival"] = bool(self.catalog.is_new[item])
        return {"product": row}

    def _tool_recommend_for_item(self, args: dict[str, Any]) -> dict[str, Any]:
        item = self._item(args.get("item_id"))
        if item is None:
            return {"error": "no product has that id"}
        kind = args.get("kind") if args.get("kind") in ("similar", "goes_with") else "similar"
        surface = "pdp_similar" if kind == "similar" else "atc_goes_with"
        ids = [i for i in self.recommend(surface, item, self._limit(args.get("limit", 5))) if i != item]
        return {"kind": kind, "for_product": self._row(item), "products": self._rows(ids)}

    def _tool_recommend_for_shopper(self, args: dict[str, Any]) -> dict[str, Any]:
        ids = self.recommend("home_for_you", None, self._limit(args.get("limit", 5)))
        return {"based_on_recent_activity": bool(self.shopper.history), "products": self._rows(ids)}

    def _tool_recently_viewed(self, args: dict[str, Any]) -> dict[str, Any]:
        recent = [i for i in reversed(self.shopper.viewed or self.shopper.history) if self.catalog.valid(i)]
        return {"products": self._rows(recent[: self._limit(args.get("limit", 5))])}

    def _tool_compare_products(self, args: dict[str, Any]) -> dict[str, Any]:
        raw = args.get("item_ids")
        ids = list(
            dict.fromkeys(
                i for i in (self._item(r) for r in (raw if isinstance(raw, list) else [])) if i is not None
            )
        )
        if len(ids) < 2:
            return {"error": "give at least two valid product ids"}
        rows = self._rows(ids[:4])
        prices = [r["price_usd"] for r in rows]
        rated = [r for r in rows if r["rating"] is not None]
        return {
            "products": rows,
            "cheapest_id": rows[int(np.argmin(prices))]["id"],
            "best_rated_id": max(rated, key=lambda r: (r["rating"], r["ratings"]))["id"] if rated else None,
        }

    def _tool_suggest_add_to_cart(self, args: dict[str, Any]) -> dict[str, Any]:
        item = self._item(args.get("item_id"))
        if item is None or item not in self.seen:
            return {"error": "look the product up first, then suggest it"}
        try:
            quantity = max(1, min(int(args.get("quantity", 1)), 5))
        except (TypeError, ValueError):
            quantity = 1
        if all(i != item for i, _ in self.cart_suggestions):
            self.cart_suggestions.append((item, quantity))
        return {
            "status": "suggested",
            "note": "Nothing was added. The shopper sees a button to confirm.",
            "product": self._row(item),
        }


def _number(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value >= 0 else None


class Assistant:
    def __init__(
        self,
        router: LlmRouter,
        max_tokens: int = 900,
        history: int = 12,
        message_chars: int = 2000,
    ) -> None:
        self.router = router
        self.max_tokens = max_tokens
        self.history = history
        self.message_chars = message_chars

    def conversation(self, messages: Sequence[tuple[str, str]]) -> list[Message]:
        """The visitor's chat history as model messages: trimmed, cleaned, starting with a user turn.
        Earlier assistant turns come from the client and are treated as untrusted text like the rest."""
        recent = list(messages)[-self.history :]
        while recent and recent[0][0] != "user":
            recent = recent[1:]
        out = [
            Message(
                "user" if role == "user" else "assistant", safety.clean_user_text(text, self.message_chars)
            )
            for role, text in recent
        ]
        return [m for m in out if m.content]

    def reply(
        self,
        messages: Sequence[tuple[str, str]],
        toolbox: Toolbox,
        *,
        mode: str,
        budget: RequestBudget,
        provider: str | None = None,
        byok: Provider | None = None,
    ) -> AssistantResult:
        """One assistant turn. Raises LlmError when no model call succeeded at all; once a call has
        succeeded, later failures end the loop and the turn is answered from what was gathered."""
        convo = self.conversation(messages)
        if not convo or convo[-1].role != "user":
            raise ValueError("the conversation must end with a message from the shopper")
        calls_made: list[str] = []
        pinned = provider
        last: ChatResponse | None = None
        nudged = False
        budget.check_llm()
        while budget.can_call_llm():
            # the tool list is sent on every step: providers reject a history with tool calls otherwise
            request = ChatRequest(
                system=SYSTEM, messages=list(convo), tools=TOOLS, max_tokens=self.max_tokens
            )
            try:
                response = self.router.complete(
                    request, mode=mode, purpose="assistant", provider=pinned, byok=byok, request_budget=budget
                )
            except LlmError:
                if last is None:
                    raise
                break
            last = response
            pinned = pinned or (None if byok is not None else response.provider)  # stay with one provider
            if not response.tool_calls:
                break
            convo.append(response.as_message())
            for call in response.tool_calls:
                if budget.can_call_tool():
                    budget.tool_calls += 1
                    calls_made.append(call.name)
                    result = toolbox.run(call)
                else:
                    result = safety.data_block({"error": "tool budget used up for this message"})
                convo.append(Message("tool", result, tool_call_id=call.id, name=call.name))
            if not budget.can_call_tool() and not nudged:
                nudged = True
                convo.append(Message("user", FINAL_NUDGE))
        assert last is not None  # check_llm and the first failed call both raise before this
        text = last.text if not last.tool_calls else ""
        reply, items = safety.cited_items(safety.clean_reply(text), toolbox.seen)
        if not reply:
            reply, items = self._fallback(toolbox)
        if not toolbox.cart_suggestions and _CART_WORDS.search(reply):
            reply = f"{reply}\n\n{CART_NOTE}"
        for item, _ in toolbox.cart_suggestions:
            if item not in items:
                items.append(item)
        return AssistantResult(
            reply=reply,
            items=items[:MAX_LIMIT],
            provider=last.provider,
            model=last.model,
            tool_calls=calls_made,
            cart_suggestions=list(toolbox.cart_suggestions),
            llm_calls=budget.llm_calls,
            tokens=budget.tokens,
        )

    @staticmethod
    def _fallback(toolbox: Toolbox) -> tuple[str, list[int]]:
        """When the loop ended without a usable answer: show what the tools found, in the store's words."""
        if toolbox.seen:
            return "Here is what I found in the store for that.", toolbox.seen[:4]
        return "I could not find anything for that in the store. Could you describe it another way?", []


def describe_tool_calls(calls: Sequence[ToolCall]) -> str:
    """Compact text form of tool calls, for traces and tests."""
    return "; ".join(f"{c.name}({json.dumps(c.arguments, sort_keys=True)})" for c in calls)
