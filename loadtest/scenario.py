"""The traffic mix of the load test: what a visitor does, and how often.

Standard library only, and no import from the project, so the same file is used by

    loadtest/locustfile.py     `uvx locust -f loadtest/locustfile.py --host http://127.0.0.1:8000`
    reco ops loadtest          the dependency-free runner in reco/ops/loadtest.py

A journey is a function of a client and a visitor's memory. The client is anything with `get`,
`post` and `delete` that takes a display name (the route template, so every product page is one
line in the results) and returns the parsed JSON body, or None when the request failed.

Every request carries USER_AGENT. It matches the API's crawler pattern, so the API flags the
traffic as a bot: it is logged with is_bot = true, is never enrolled in an experiment, a bandit or
a canary, and is not counted by any monitor.
"""

from __future__ import annotations

import random
from typing import Any, Protocol

USER_AGENT = "recommendstore-loadtest-bot/1.0"
SEARCH_TERMS = ("speaker", "lamp", "bottle", "charger", "keyboard", "kettle", "backpack", "notebook")
MAX_CART_LINES = 3


class Client(Protocol):
    def get(self, name: str, path: str, params: dict[str, Any] | None = None) -> Any: ...

    def post(self, name: str, path: str, json: dict[str, Any]) -> Any: ...

    def delete(self, name: str, path: str) -> Any: ...


class Memory:
    """What one virtual visitor remembers between requests."""

    def __init__(self, rng: random.Random | None = None) -> None:
        self.rng = rng or random.Random()
        self.departments: list[str] = []
        self.seen: list[tuple[int, str | None, int | None]] = []  # (item id, request id, position)
        self.cart: list[int] = []

    def remember(self, item_id: int, request_id: str | None = None, position: int | None = None) -> None:
        self.seen.append((int(item_id), request_id, position))
        del self.seen[:-200]

    def pick(self) -> tuple[int, str | None, int | None] | None:
        return self.rng.choice(self.seen) if self.seen else None


def _events(client: Client, events: list[dict[str, Any]]) -> None:
    if events:
        client.post("POST /v1/events", "/v1/events", {"events": events})


def home(client: Client, memory: Memory) -> None:
    """The home page: every rail in one request, then the tiles that scrolled into view."""
    doc = client.get("GET /v1/home", "/v1/home")
    events = []
    for rail in (doc or {}).get("rails", []):
        for row in rail.get("items", []):
            memory.remember(row["item"]["id"], rail.get("request_id"), row.get("position"))
        events.extend(
            {
                "type": "seen",
                "item_id": row["item"]["id"],
                "request_id": rail.get("request_id"),
                "position": row.get("position"),
            }
            for row in rail.get("items", [])[:4]
        )
    _events(client, events[:40])


def listing(client: Client, memory: Memory) -> None:
    """A department page, ordered by the recommender."""
    if not memory.departments:
        doc = client.get("GET /v1/departments", "/v1/departments")
        memory.departments = [d["slug"] for d in doc or [] if isinstance(d, dict) and d.get("slug")]
    params: dict[str, Any] = {"page": memory.rng.choice((1, 1, 1, 2)), "page_size": 24}
    if memory.departments:
        params["dept"] = memory.rng.choice(memory.departments)
    doc = client.get("GET /v1/items", "/v1/items", params)
    for position, card in enumerate((doc or {}).get("items", [])[:12]):
        memory.remember(card["id"], (doc or {}).get("request_id"), position)


def search(client: Client, memory: Memory) -> None:
    doc = client.get("GET /v1/search", "/v1/search", {"q": memory.rng.choice(SEARCH_TERMS)})
    for position, card in enumerate((doc or {}).get("items", [])[:12]):
        memory.remember(card["id"], (doc or {}).get("request_id"), position)


def product(client: Client, memory: Memory) -> None:
    """A product page: the item, its two rails, then the click that led here and a dwell."""
    picked = memory.pick()
    if picked is None:
        home(client, memory)
        picked = memory.pick()
        if picked is None:
            return
    item_id, request_id, position = picked
    client.get("GET /v1/items/{id}", f"/v1/items/{item_id}")
    for surface in ("pdp_similar", "pdp_bundle"):
        rail = client.get(
            f"GET /v1/recommendations?surface={surface}", "/v1/recommendations",
            {"surface": surface, "item_id": item_id},
        )  # fmt: skip
        for row in (rail or {}).get("items", []):
            memory.remember(row["item"]["id"], rail.get("request_id"), row.get("position"))
    events: list[dict[str, Any]] = [
        {"type": "dwell", "item_id": item_id, "dwell_ms": memory.rng.randint(800, 20_000)}
    ]
    if request_id is not None and position is not None:
        events.insert(
            0, {"type": "click", "item_id": item_id, "request_id": request_id, "position": position}
        )
    _events(client, events)


def add_to_cart(client: Client, memory: Memory) -> None:
    """Add a seen item to the cart, load the rail shown after adding, read the cart. The cart is
    kept short so a long run does not grow one visitor's cart without bound."""
    picked = memory.pick()
    if picked is None:
        home(client, memory)
        picked = memory.pick()
        if picked is None:
            return
    item_id, request_id, position = picked
    body: dict[str, Any] = {"item_id": item_id, "quantity": 1}
    if request_id is not None and position is not None:
        body.update(request_id=request_id, position=position)
    if client.post("POST /v1/cart/lines", "/v1/cart/lines", body) is not None and item_id not in memory.cart:
        memory.cart.append(item_id)
    client.get(
        "GET /v1/recommendations?surface=atc_goes_with", "/v1/recommendations",
        {"surface": "atc_goes_with", "item_id": item_id},
    )  # fmt: skip
    client.get("GET /v1/cart", "/v1/cart")
    while len(memory.cart) > MAX_CART_LINES:
        client.delete("DELETE /v1/cart/lines/{id}", f"/v1/cart/lines/{memory.cart.pop(0)}")


# (journey, weight): the mix. A product page is the most common thing a shopper loads.
JOURNEYS = ((home, 4), (listing, 3), (product, 5), (add_to_cart, 1), (search, 1))


def choose(rng: random.Random):
    """A journey drawn by weight."""
    return rng.choices([j for j, _ in JOURNEYS], weights=[w for _, w in JOURNEYS], k=1)[0]
