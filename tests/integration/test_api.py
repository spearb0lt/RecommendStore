"""The storefront API, end to end: browse, search, recommend, cart, wishlist, check out, and the
event log that all of it must leave behind."""

from __future__ import annotations

import math

import pytest
from recoapi.models import Impression, Outcome, PolicyRow, User
from sqlalchemy import func, select


def ok(resp, status: int = 200):
    assert resp.status_code == status, f"{resp.status_code}: {resp.text[:400]}"
    return resp.json()


def click(api, item_id: int, request_id: str | None = None, position: int | None = None):
    body = {"events": [{"type": "click", "item_id": item_id, "request_id": request_id, "position": position}]}
    return ok(api.post("/v1/events", json=body), 202)


# ------------------------------------------------------------------ session


def test_first_visit_creates_a_guest_and_the_cookie_keeps_them(api, db):
    s1 = ok(api.get("/v1/session"))
    assert s1["kind"] == "anonymous" and s1["display_name"] == "Guest" and s1["cart_count"] == 0
    assert s1["lab"] == {
        "enabled": False,
        "inspector": False,
        "overrides": {},
        "reward_preset": None,
        "llm_mode": None,
    }
    cookie = api.cookies.get("rs_session")
    assert cookie and cookie.startswith(s1["visitor_id"] + ".")
    assert ok(api.get("/v1/session"))["visitor_id"] == s1["visitor_id"]
    assert db.scalar(select(func.count()).select_from(User)) == 1


def test_a_forged_cookie_gets_a_new_identity_not_someone_elses(api):
    from recoapi import security

    victim = ok(api.get("/v1/session"))["visitor_id"]
    real = api.cookies.get("rs_session")
    assert security.verify(real, "test-secret-value") == victim
    assert security.verify(real, "another-secret") is None
    assert security.verify(f"{victim}.forgedsignature", "test-secret-value") is None
    assert security.verify(real[:-1] + ("A" if real[-1] != "A" else "B"), "test-secret-value") is None
    assert security.verify("not-an-id." + real.split(".")[1], "test-secret-value") is None
    api.cookies.clear()
    api.cookies.set("rs_session", f"{victim}.forgedsignature")
    assert ok(api.get("/v1/session"))["visitor_id"] != victim


def test_sign_up_keeps_history_sign_in_restores_it_sign_out_forgets(api):
    ok(api.post("/v1/cart/lines", json={"item_id": 5}))
    guest = ok(api.get("/v1/session"))
    acct = ok(
        api.post(
            "/v1/session/signup",
            json={"email": "Ada@Example.com", "password": "correct horse", "name": "Ada"},
        )
    )
    assert (
        acct["kind"] == "account"
        and acct["visitor_id"] == guest["visitor_id"]
        and acct["email"] == "ada@example.com"
    )
    assert acct["cart_count"] == 1 and acct["display_name"] == "Ada"
    ok(
        api.post(
            "/v1/session/signup", json={"email": "ada@example.com", "password": "another one", "name": "X"}
        ),
        409,
    )

    out = ok(api.post("/v1/session/signout"))
    assert out["kind"] == "anonymous" and out["visitor_id"] != guest["visitor_id"] and out["cart_count"] == 0

    ok(api.post("/v1/cart/lines", json={"item_id": 9}))
    ok(api.post("/v1/session/signin", json={"email": "ada@example.com", "password": "wrong"}), 401)
    ok(api.post("/v1/session/signin", json={"email": "nobody@example.com", "password": "whatever"}), 401)
    back = ok(api.post("/v1/session/signin", json={"email": "ada@example.com", "password": "correct horse"}))
    assert back["visitor_id"] == guest["visitor_id"]
    assert back["cart_count"] == 2  # the guest cart was merged into the account's
    assert {line["item"]["id"] for line in ok(api.get("/v1/cart"))["lines"]} == {5, 9}


def test_password_is_stored_hashed(api, db):
    ok(
        api.post(
            "/v1/session/signup", json={"email": "bo@example.com", "password": "s3cret-pass", "name": "Bo"}
        )
    )
    stored = db.scalar(select(User.password_hash).where(User.email == "bo@example.com"))
    assert stored.startswith("$argon2") and "s3cret-pass" not in stored
    ok(api.post("/v1/session/signup", json={"email": "x@example.com", "password": "short", "name": "X"}), 422)


def test_persona_changes_recommendations_and_can_be_left(api):
    personas = ok(api.get("/v1/personas"))
    assert {p["id"] for p in personas} == {4, 11} and all(p["sample_items"] for p in personas)
    s = ok(api.post("/v1/session/persona", json={"persona_id": 4}))
    assert s["kind"] == "persona" and s["persona"]["id"] == 4 and s["display_name"] == "Persona 4"
    rail = ok(api.get("/v1/recommendations", params={"surface": "home_for_you"}))
    in_group = sum(160 <= r["item"]["id"] < 200 for r in rail["items"])
    assert in_group >= 8  # persona 4 belongs to taste group 4
    ok(api.post("/v1/session/persona", json={"persona_id": 999}), 404)
    assert ok(api.post("/v1/session/persona", json={"persona_id": None}))["kind"] == "anonymous"


# ------------------------------------------------------------------ catalog and search


def test_departments_categories_and_item_detail(api):
    depts = ok(api.get("/v1/departments"))
    assert [d["slug"] for d in depts] == ["electronics", "home", "toys"] and sum(
        d["item_count"] for d in depts
    ) == 240
    tree = ok(api.get("/v1/categories", params={"dept": "home"}))
    assert len(tree) == 1 and tree[0]["children"] and tree[0]["children"][0]["children"]
    ok(api.get("/v1/categories", params={"dept": "nope"}), 404)
    item = ok(api.get("/v1/items/12"))
    assert item["id"] == 12 and item["features"] and item["images"][0]["hires"].endswith("_hd.jpg")
    assert item["details"] == {"Material": "Steel"} and set(item["rating_histogram"]) == {
        "1",
        "2",
        "3",
        "4",
        "5",
    }
    assert item["in_wishlist"] is False and item["cart_quantity"] == 0
    ok(api.get("/v1/items/99999"), 404)
    reviews = ok(api.get("/v1/items/12/reviews"))
    # the summary is for the web server: same first photo as the detail, no visitor, cacheable
    fresh = type(api)(api.app, headers={"user-agent": "pytest-web-server"})
    summary = fresh.get("/v1/items/12/summary")
    assert summary.status_code == 200 and "set-cookie" not in summary.headers
    assert summary.headers["cache-control"] == "public, max-age=300"
    first = item["images"][0]
    assert summary.json() == {
        "id": 12,
        "title": item["title"],
        "brand": item["brand"],
        "dept_name": item["dept_name"],
        "image": first["hires"] or first["large"],
    }
    assert fresh.get("/v1/items/99999/summary").status_code == 404
    assert reviews["reviews"] == [] and reviews["note"]


def test_listing_filters_sorting_paging_and_facets(api):
    page = ok(
        api.get("/v1/items", params={"dept": "home", "sort": "price_asc", "page_size": 10, "facets": True})
    )
    prices = [i["price"] for i in page["items"]]
    assert prices == sorted(prices) and all(i["dept"] == "home" for i in page["items"])
    assert page["total"] == 80 and page["request_id"] is None and page["facets"]["brands"]
    p2 = ok(api.get("/v1/items", params={"dept": "home", "sort": "price_asc", "page_size": 10, "page": 2}))
    assert not {i["id"] for i in page["items"]} & {i["id"] for i in p2["items"]}
    narrowed = ok(
        api.get(
            "/v1/items",
            params={
                "dept": "home",
                "brand": ["Acme", "Dune"],
                "min_price": 10,
                "max_price": 30,
                "sort": "rating",
            },
        )
    )
    assert narrowed["items"] and all(
        i["brand"] in ("Acme", "Dune") and 10 <= i["price"] <= 30 for i in narrowed["items"]
    )
    ok(api.get("/v1/items", params={"dept": "nope"}), 404)
    ok(api.get("/v1/items", params={"page_size": 500}), 422)


def test_recommended_listing_is_logged_and_stable_across_pages(api, db):
    first = ok(api.get("/v1/items", params={"dept": "home", "page_size": 12}))
    assert first["request_id"] and first["policy"]["id"]
    again = ok(api.get("/v1/items", params={"dept": "home", "page_size": 12}))
    assert [i["id"] for i in again["items"]] == [i["id"] for i in first["items"]]  # same visitor, same day
    seen = []
    for page in range(1, 8):
        seen += [
            i["id"]
            for i in ok(api.get("/v1/items", params={"dept": "home", "page_size": 12, "page": page}))["items"]
        ]
    assert len(seen) == 80 == len(set(seen))  # every item exactly once across the pages
    imp = db.get(Impression, first["request_id"])
    assert imp.surface == "listing_recommended" and imp.page_type == "listing"
    assert [row["item"] for row in imp.slate] == [i["id"] for i in first["items"]]
    assert all(row["sampled"] and 0 < row["propensity"] <= 1 for row in imp.slate)
    deep = ok(api.get("/v1/items", params={"dept": "home", "page_size": 12, "page": 7}))
    tail = db.get(Impression, deep["request_id"]).slate
    assert [row["position"] for row in tail] == list(range(72, 80))
    assert all(row["sampled"] is False and row["propensity"] is None for row in tail)


def test_search_finds_corrects_filters_and_suggests(api, db):
    res = ok(api.get("/v1/search", params={"q": "wireless speaker", "facets": True}))
    assert res["total"] > 0 and all(
        "wireless" in i["title"] and "speaker" in i["title"] for i in res["items"]
    )
    assert res["request_id"] and res["facets"]["departments"]
    assert db.get(Impression, res["request_id"]).context_snapshot["query"] == "wireless speaker"
    typo = ok(api.get("/v1/search", params={"q": "wirelss speakr"}))
    assert typo["corrected_query"] == "wireless speaker" and typo["total"] == res["total"]
    by_price = ok(api.get("/v1/search", params={"q": "speaker", "sort": "price_desc", "dept": "home"}))
    prices = [i["price"] for i in by_price["items"]]
    assert (
        prices == sorted(prices, reverse=True)
        and all(i["dept"] == "home" for i in by_price["items"])
        and by_price["request_id"] is None
    )
    nothing = ok(api.get("/v1/search", params={"q": "qqqqzzzz"}))
    assert nothing["total"] == 0 and nothing["items"] == [] and nothing["request_id"] is None
    assert ok(api.get("/v1/search", params={"q": ""}))["total"] == 0
    sugg = ok(api.get("/v1/search/suggest", params={"q": "ket"}))["suggestions"]
    assert any(s["kind"] == "item" for s in sugg)


# ------------------------------------------------------------------ recommendations and the event log


def test_every_impression_is_logged_with_propensities(api, db):
    click(api, 42)
    rail = ok(api.get("/v1/recommendations", params={"surface": "pdp_similar", "item_id": 42, "k": 6}))
    assert len(rail["items"]) == 6 and rail["policy"]["id"] == "similar_blend"
    assert all(r["trace"] is None for r in rail["items"])  # the inspector is off
    imp = db.get(Impression, rail["request_id"])
    assert imp is not None and imp.visitor_id == ok(api.get("/v1/session"))["visitor_id"]
    assert imp.surface == "pdp_similar" and imp.anchor_item_id == 42 and imp.page_type == "product"
    assert [row["item"] for row in imp.slate] == [r["item"]["id"] for r in rail["items"]]
    assert all(0 < row["propensity"] <= 1 for row in imp.slate)
    assert imp.exploration["epsilon"] >= 0.005 and imp.rng_seed > 0
    assert set(row["item"] for row in imp.slate) <= set(imp.candidates["ids"])
    assert imp.is_bot is False and imp.is_simulated is False and imp.dataset_version == "synthetic"
    # the slate's probability can be recomputed from the log alone
    from reco.explore.sampler import ExploreConfig, slate_log_prob

    pos = {i: j for j, i in enumerate(imp.candidates["ids"])}
    order = [pos[row["item"]] for row in imp.slate]
    logp = slate_log_prob(imp.candidates["scores"], order, ExploreConfig(**imp.exploration))
    assert logp == pytest.approx(sum(math.log(row["propensity"]) for row in imp.slate), rel=1e-6)


def test_policy_configurations_are_snapshotted(api, db):
    rows = db.scalars(select(PolicyRow)).all()
    assert {r.policy_id for r in rows} >= {"for_you", "similar", "complements", "trending"}
    assert all(r.config["exploration"]["epsilon"] >= 0.005 for r in rows)


def test_home_rails_do_not_repeat_items_and_hide_when_empty(api):
    cold = ok(api.get("/v1/home"))
    surfaces = [r["surface"] for r in cold["rails"]]
    assert "home_trending" in surfaces and "home_because_viewed" not in surfaces
    click(api, 42)
    warm = ok(api.get("/v1/home"))
    assert [r["surface"] for r in warm["rails"]][:2] == ["home_for_you", "home_because_viewed"]
    assert warm["rails"][1]["title"].startswith("Because you viewed")
    # item rails never repeat each other; a bundle block is a different offer and may reuse an item
    ids = [r["item"]["id"] for rail in warm["rails"] if not rail["bundles"] for r in rail["items"]]
    assert len(ids) == len(set(ids))


def test_surface_validation(api):
    ok(api.get("/v1/recommendations", params={"surface": "pdp_similar"}), 400)
    ok(api.get("/v1/recommendations", params={"surface": "pdp_similar", "item_id": 99999}), 404)
    ok(api.get("/v1/recommendations", params={"surface": "listing_recommended"}), 400)
    ok(api.get("/v1/recommendations", params={"surface": "not_a_surface"}), 422)
    empty = ok(api.get("/v1/recommendations", params={"surface": "cart_complete"}))
    assert empty["items"] == []


def test_outcomes_join_to_the_impression_and_cannot_be_forged(api, db):
    rail = ok(api.get("/v1/recommendations", params={"surface": "home_trending"}))
    rid, first = rail["request_id"], rail["items"][0]["item"]["id"]
    batch = {"events": [
        {"type": "seen", "item_id": first, "request_id": rid, "position": 0},
        {"type": "seen", "item_id": first, "request_id": rid, "position": 0},  # duplicate
        {"type": "click", "item_id": first, "request_id": rid, "position": 0},
        {"type": "dwell", "item_id": first, "dwell_ms": 4200},
        {"type": "purchase", "item_id": first},  # not accepted from the browser
        {"type": "click", "item_id": 99999},  # not in the catalog
        {"type": "click", "item_id": 3, "request_id": "f" * 32, "position": 1},  # a request that was never served
    ]}  # fmt: skip
    assert ok(api.post("/v1/events", json=batch), 202) == {"accepted": 4}
    rows = db.scalars(select(Outcome).order_by(Outcome.id)).all()
    assert [(r.event_type, r.item_id, r.request_id, r.position) for r in rows] == [
        ("seen", first, rid, 0), ("click", first, rid, 0), ("dwell", first, None, None), ("click", 3, None, None),
    ]  # fmt: skip
    assert rows[2].dwell_ms == 4200

    # another visitor cannot attach their click to this visitor's request
    api.cookies.clear()
    click(api, first, request_id=rid, position=0)
    with api.factory() as fresh:
        last = fresh.scalars(select(Outcome).order_by(Outcome.id.desc())).first()
    assert last.request_id is None and last.visitor_id != rows[0].visitor_id
    ok(api.post("/v1/events", json={"events": [{"type": "click", "item_id": 1}] * 101}), 422)


def test_bots_are_flagged_not_dropped(api, db):
    rail = ok(
        api.get(
            "/v1/recommendations",
            params={"surface": "home_trending"},
            headers={"user-agent": "Googlebot/2.1"},
        )
    )
    assert db.get(Impression, rail["request_id"]).is_bot is True


# ------------------------------------------------------------------ cart, bundles, coupons, orders


def test_cart_arithmetic_and_free_shipping(api):
    cart = ok(api.post("/v1/cart/lines", json={"item_id": 0, "quantity": 2}))  # 5.00 each
    assert cart["subtotal"] == 10.0 and cart["shipping"] == 4.99 and cart["total"] == 14.99
    assert (
        cart["free_shipping_threshold"] == 35.0
        and cart["free_shipping_remaining"] == 25.0
        and cart["item_count"] == 2
    )
    cart = ok(api.post("/v1/cart/lines", json={"item_id": 16}))  # 53.00
    assert cart["subtotal"] == 63.0 and cart["shipping"] == 0.0 and cart["free_shipping_remaining"] == 0.0
    cart = ok(api.patch("/v1/cart/lines/0", json={"quantity": 5}))
    assert cart["subtotal"] == 78.0 and cart["item_count"] == 6
    cart = ok(api.patch("/v1/cart/lines/16", json={"quantity": 0}))
    assert [line["item"]["id"] for line in cart["lines"]] == [0]
    ok(api.patch("/v1/cart/lines/16", json={"quantity": 1}), 404)
    ok(api.post("/v1/cart/lines", json={"item_id": 99999}), 404)
    ok(api.post("/v1/cart/lines", json={"item_id": 1, "quantity": 0}), 422)
    assert ok(api.delete("/v1/cart/lines/0"))["lines"] == []
    assert ok(api.delete("/v1/cart/lines/0"))["total"] == 0.0  # removing twice is harmless


def test_coupons(api):
    ok(api.post("/v1/cart/lines", json={"item_id": 1, "quantity": 2}))  # 8.00 each
    ok(api.post("/v1/cart/coupon", json={"code": "NOPE"}), 400)
    cart = ok(api.post("/v1/cart/coupon", json={"code": "welcome10"}))
    assert (
        cart["coupon"] == "WELCOME10"
        and cart["discount"] == 1.6
        and cart["total"] == round(16 - 1.6 + 4.99, 2)
    )
    cart = ok(api.post("/v1/cart/coupon", json={"code": "FREESHIP"}))
    assert (
        cart["coupon"] == "FREESHIP"
        and cart["discount"] == 0.0
        and cart["shipping"] == 0.0
        and cart["total"] == 16.0
    )
    cart = ok(api.delete("/v1/cart/coupon"))
    assert cart["coupon"] is None and cart["shipping"] == 4.99


def test_home_offers_a_bundle_on_what_was_looked_at_last(api):
    click(api, 42)
    rail = None
    for _ in range(8):  # the add-ons are sampled, so allow a few draws
        home = ok(api.get("/v1/home"))
        rail = next((r for r in home["rails"] if r["surface"] == "home_bundles"), None)
        if rail and any(b["anchor"]["id"] == 42 for b in rail["bundles"]):
            break
    assert rail and rail["title"] == "Bundle deals" and "demo pricing" in rail["subtitle"]
    b = next(b for b in rail["bundles"] if b["anchor"]["id"] == 42)
    assert [i["id"] for i in b["items"]] == [43] and b["discount_pct"] == 5.0
    assert b["savings"] == round(b["list_total"] - b["bundle_total"], 2)
    # the offer can be taken straight from the home page
    cart = ok(api.post("/v1/cart/bundle", json={"bundle_id": b["bundle_id"]}))
    assert sorted(line["item"]["id"] for line in cart["lines"]) == [42, 43]


def test_bundle_discount_holds_only_while_the_bundle_is_complete(api, db):
    block = None
    for _ in range(8):  # the add-on is sampled, so allow a few draws
        block = ok(api.get("/v1/recommendations", params={"surface": "pdp_bundle", "item_id": 42}))
        if block["bundles"]:
            break
    assert block and block["bundles"], "expected a bundle for a planted pair"
    b = block["bundles"][0]
    assert b["anchor"]["id"] == 42 and [i["id"] for i in b["items"]] == [43]
    assert (
        b["discount_pct"] == 5.0
        and b["savings"] == round(b["list_total"] - b["bundle_total"], 2)
        and "demo" in b["demo_pricing_note"]
    )
    cart = ok(
        api.post("/v1/cart/bundle", json={"bundle_id": b["bundle_id"], "request_id": block["request_id"]})
    )
    assert {line["item"]["id"] for line in cart["lines"]} == {42, 43}
    assert cart["discount"] == b["savings"] and sum(
        line["discount"] for line in cart["lines"]
    ) == pytest.approx(b["savings"])
    assert cart["subtotal"] == b["list_total"]
    broken = ok(api.delete("/v1/cart/lines/43"))
    assert broken["discount"] == 0.0 and broken["lines"][0]["discount"] == 0.0
    ok(api.post("/v1/cart/bundle", json={"bundle_id": "bdoesnotexist"}), 404)
    adds = db.scalars(select(Outcome).where(Outcome.event_type == "add_to_cart")).all()
    assert {a.item_id for a in adds} == {42, 43} and all(a.request_id == block["request_id"] for a in adds)


def test_checkout_records_purchases_attributed_to_the_rail_that_caused_them(api, db):
    ok(
        api.post(
            "/v1/orders", json={"address": {"name": "A", "line1": "1 St", "city": "X", "postal_code": "1"}}
        ),
        400,
    )
    rail = ok(api.get("/v1/recommendations", params={"surface": "home_trending"}))
    target = rail["items"][2]
    ok(
        api.post(
            "/v1/cart/lines",
            json={"item_id": target["item"]["id"], "request_id": rail["request_id"], "position": 2},
        )
    )
    # the rail is sampled, so its third item can be any item: the organic line must be another one
    organic = 200 if target["item"]["id"] != 200 else 201
    ok(api.post("/v1/cart/lines", json={"item_id": organic, "quantity": 3}))
    ok(api.post("/v1/cart/coupon", json={"code": "WELCOME10"}))
    before = ok(api.get("/v1/cart"))
    address = {
        "name": "Ada Lovelace",
        "line1": "12 Analytical Way",
        "city": "London",
        "postal_code": "N1 9GU",
        "country": "GB",
    }
    order = ok(api.post("/v1/orders", json={"address": address, "delivery": "express"}))
    assert (
        order["number"].startswith("RS-") and order["status"] == "placed" and order["delivery"] == "express"
    )
    assert (
        order["subtotal"] == before["subtotal"]
        and order["discount"] == before["discount"]
        and order["shipping"] == 14.99
    )
    assert order["total"] == round(order["subtotal"] - order["discount"] + 14.99, 2)
    assert order["address"]["city"] == "London" and len(order["lines"]) == 2
    assert ok(api.get("/v1/cart"))["lines"] == [] and ok(api.get("/v1/cart"))["coupon"] is None
    assert [o["id"] for o in ok(api.get("/v1/orders"))["orders"]] == [order["id"]]
    assert ok(api.get(f"/v1/orders/{order['id']}"))["number"] == order["number"]

    buys = {r.item_id: r for r in db.scalars(select(Outcome).where(Outcome.event_type == "purchase")).all()}
    rec = buys[target["item"]["id"]]
    assert (
        rec.request_id == rail["request_id"]
        and rec.position == 2
        and rec.revenue_cents == round(target["item"]["price"] * 100)
    )
    assert buys[organic].request_id is None and buys[organic].quantity == 3

    # purchased items stop being recommended, and seed the "next" rail
    nxt = ok(api.get("/v1/recommendations", params={"surface": "order_next"}))
    assert nxt["items"] and not {r["item"]["id"] for r in nxt["items"]} & set(buys)
    ok(api.post("/v1/orders", json={"address": address, "payment": "card"}), 422)  # there is no card payment

    api.cookies.clear()
    ok(api.get(f"/v1/orders/{order['id']}"), 404)  # someone else's order is not visible


def test_wishlist_round_trip_and_rail(api):
    assert ok(api.get("/v1/wishlist"))["items"] == []
    ok(api.post("/v1/wishlist", json={"item_id": 82}))
    wl = ok(api.post("/v1/wishlist", json={"item_id": 82}))  # idempotent
    assert [i["id"] for i in wl["items"]] == [82] and ok(api.get("/v1/items/82"))["in_wishlist"] is True
    assert ok(api.get("/v1/session"))["wishlist_count"] == 1
    more = ok(api.get("/v1/recommendations", params={"surface": "wishlist_more"}))
    assert more["items"] and 82 not in [r["item"]["id"] for r in more["items"]]
    saved = ok(api.get("/v1/items/82"))
    cheaper = ok(api.get("/v1/recommendations", params={"surface": "wishlist_cheaper"}))
    assert cheaper["title"] == "Cheaper alternatives"
    assert all(
        r["item"]["category_id"] == saved["category_id"] and r["item"]["price"] <= saved["price"] * 0.9
        for r in cheaper["items"]
    )
    assert ok(api.delete("/v1/wishlist/82"))["items"] == []
    ok(api.post("/v1/wishlist", json={"item_id": 99999}), 404)


def test_cart_rails_react_to_the_cart(api):
    ok(api.post("/v1/cart/lines", json={"item_id": 34}))  # 5.00, well under the free-shipping threshold
    complete = ok(api.get("/v1/recommendations", params={"surface": "cart_complete"}))
    ids = [r["item"]["id"] for r in complete["items"]]
    assert 35 in ids and 34 not in ids
    filler = ok(api.get("/v1/recommendations", params={"surface": "cart_shipping_filler"}))
    gap = ok(api.get("/v1/cart"))["free_shipping_remaining"]
    assert gap == 30.0
    assert filler["items"] and all(gap <= r["item"]["price"] <= gap * 1.6 for r in filler["items"])
    ok(api.post("/v1/cart/lines", json={"item_id": 16, "quantity": 2}))
    assert ok(api.get("/v1/recommendations", params={"surface": "cart_shipping_filler"}))["items"] == []


def test_reset_history_deletes_the_visitors_trail(api, db):
    rail = ok(api.get("/v1/recommendations", params={"surface": "home_trending"}))
    click(api, rail["items"][0]["item"]["id"], rail["request_id"], 0)
    ok(api.post("/v1/cart/lines", json={"item_id": 3}))
    ok(api.post("/v1/wishlist", json={"item_id": 4}))
    s = ok(api.post("/v1/session/reset-history"))
    assert s["cart_count"] == 0 and s["wishlist_count"] == 0
    assert db.scalar(select(func.count()).select_from(Outcome)) == 0
    assert db.scalar(select(func.count()).select_from(Impression)) == 0


def test_history_lists_what_the_store_holds_and_reset_empties_it(api):
    empty = {"since": None, "recommendations_shown": 0, "events": {}, "recent_events": [], "recent_shown": []}
    assert ok(api.get("/v1/session/history")) == empty
    rail = ok(api.get("/v1/recommendations", params={"surface": "home_trending"}))
    first = rail["items"][0]["item"]["id"]
    seen = {"type": "seen", "item_id": first, "request_id": rail["request_id"], "position": 0}
    ok(api.post("/v1/events", json={"events": [seen]}), 202)
    click(api, first, rail["request_id"], 0)
    ok(api.post("/v1/cart/lines", json={"item_id": 3}))

    h = ok(api.get("/v1/session/history"))
    assert h["since"] is not None and h["recommendations_shown"] == 1
    assert h["events"] == {"seen": 1, "click": 1, "add_to_cart": 1}
    # newest first; an item scrolling into view is counted but not listed
    assert [e["type"] for e in h["recent_events"]] == ["add_to_cart", "click"]
    added, clicked = h["recent_events"]
    assert clicked["item"]["id"] == first and clicked["from_rail"] == "Trending now"
    assert added["item"]["id"] == 3 and added["from_rail"] is None
    (shown,) = h["recent_shown"]
    assert shown["surface"] == "home_trending" and shown["title"] == "Trending now"
    assert shown["items"] == len(rail["items"])
    assert (shown["policy_id"], shown["policy_name"]) == (rail["policy"]["id"], rail["policy"]["name"])

    mine = api.cookies.get_dict() if hasattr(api.cookies, "get_dict") else dict(api.cookies)
    api.cookies.clear()  # somebody else: none of it is theirs
    assert ok(api.get("/v1/session/history")) == empty
    api.cookies.clear()
    for name, value in mine.items():
        api.cookies.set(name, value)
    ok(api.post("/v1/session/reset-history"))
    assert ok(api.get("/v1/session/history")) == empty


# ------------------------------------------------------------------ lab and ops


def test_lab_overrides_apply_only_while_the_lab_is_on(api):
    listing = ok(api.get("/v1/lab/policies"))
    by_id = {p["id"]: p for p in listing["policies"]}
    assert by_id["als"]["available"] is False and by_id["similar"]["available"] is True
    assert (
        listing["defaults"]["home_trending"] == "trending"
        and "home_trending" in by_id["trending"]["surfaces"]
    )
    assert "floor" in by_id["for_you"]["exploration"]

    state = ok(api.put("/v1/lab/state", json={"overrides": {"home_trending": "popular"}, "inspector": True}))
    assert state["enabled"] is False and state["overrides"] == {"home_trending": "popular"}
    off = ok(api.get("/v1/recommendations", params={"surface": "home_trending"}))
    assert off["policy"]["id"] == "trending" and off["items"][0]["trace"] is None

    ok(api.put("/v1/lab/state", json={"enabled": True, "reward_preset": "revenue"}))
    on = ok(api.get("/v1/recommendations", params={"surface": "home_trending"}))
    assert on["policy"]["id"] == "popular" and on["reward_preset"] == "revenue"
    trace = on["items"][0]["trace"]
    assert trace["stages"][-1]["stage"] == "explore" and 0 < trace["propensity"] <= 1
    assert any(s["stage"] == "rerank" and "revenue" in (s["note"] or "") for s in trace["stages"])

    ok(api.put("/v1/lab/state", json={"overrides": {"home_trending": "no-such-policy"}}), 400)
    ok(api.put("/v1/lab/state", json={"overrides": {"no_such_surface": "popular"}}), 400)
    cleared = ok(api.put("/v1/lab/state", json={"reward_preset": None, "overrides": {}}))
    assert cleared["reward_preset"] is None and cleared["overrides"] == {} and cleared["enabled"] is True
    assert ok(api.get("/v1/lab/state")) == cleared


def test_compare_shows_two_policies_and_logs_nothing(api, db):
    click(api, 42)
    before = db.scalar(select(func.count()).select_from(Impression))
    res = ok(
        api.get(
            "/v1/lab/compare",
            params={"surface": "home_for_you", "policy_a": "itemknn", "policy_b": "popular", "k": 8},
        )
    )
    assert res["a"]["policy"]["id"] == "itemknn" and res["b"]["policy"]["id"] == "popular"
    assert len(res["a"]["items"]) == 8 and res["a"]["items"][0]["trace"] is not None
    assert 0 <= res["jaccard"] <= res["overlap_at_k"] <= 1 and res["metrics_a"]["avg_price"] > 0
    with api.factory() as fresh:
        assert fresh.scalar(select(func.count()).select_from(Impression)) == before
    ok(
        api.get(
            "/v1/lab/compare", params={"surface": "home_for_you", "policy_a": "itemknn", "policy_b": "zzz"}
        ),
        400,
    )


def test_lab_documents(api, tmp_path):
    ok(api.get("/v1/lab/leaderboard"), 404)
    ok(api.get("/v1/lab/docs/ope"), 404)
    ok(api.get("/v1/lab/docs/..%2Fsecrets"), 404)
    ok(api.get("/v1/lab/docs/unknown_kind"), 404)
    (tmp_path / "ope.json").write_text('{"generated_at": "2026-01-01T00:00:00Z", "data": {"blocks": []}}')
    doc = ok(api.get("/v1/lab/docs/ope"))
    assert doc["kind"] == "ope" and doc["data"] == {"blocks": []}
    health = ok(api.get("/v1/lab/docs/health"))
    assert health["data"]["blocks"][0]["type"] == "cards"


def test_ops_endpoints(api):
    h = ok(api.get("/healthz"))
    assert (
        h["status"] == "ok"
        and h["db"] is True
        and h["policies_loaded"] > 0
        and h["dataset_version"] == "synthetic"
    )
    assert ok(api.get("/readyz")) == {"ready": True}
    ok(api.get("/v1/recommendations", params={"surface": "home_trending"}))
    text = api.get("/metrics").text
    assert "reco_slates_total" in text and "reco_http_requests_total" in text
    assert "/v1/recommendations" in text  # the route template, never a raw path with ids in it


def test_visitors_offered_the_same_bundle_at_the_same_moment_all_get_their_page(api):
    """A bundle's id is a hash of its contents, so concurrent first visits write the same rows. Found
    by simulated traffic on Postgres: the second commit failed and its visitor got a 500."""
    from concurrent.futures import ThreadPoolExecutor

    from fastapi.testclient import TestClient
    from recoapi.models import BundleOffer
    from sqlalchemy import func, select

    def first_visit(_: int) -> tuple[int, list[str]]:
        client = TestClient(api.app, headers={"user-agent": "pytest-browser"})  # its own cookie jar
        block = client.get("/v1/recommendations", params={"surface": "pdp_bundle", "item_id": 42})
        return block.status_code, [b["bundle_id"] for b in block.json().get("bundles") or []]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(first_visit, range(32)))
    assert [status for status, _ in results] == [200] * 32
    offered = [bundle_id for _, ids in results for bundle_id in ids]
    # the same bundle went to several visitors, or the test did not exercise what it is about
    assert len(offered) > len(set(offered)) > 0
    offered = set(offered)
    with api.factory() as session:
        stored = session.execute(
            select(BundleOffer.bundle_id, func.count()).group_by(BundleOffer.bundle_id)
        ).all()
    assert offered <= {row[0] for row in stored} and all(n == 1 for _, n in stored)


def test_two_taps_on_add_to_cart_make_one_line(api):
    from concurrent.futures import ThreadPoolExecutor

    item = api.get("/v1/home").json()["rails"][0]["items"][0]["item"]["id"]

    def tap(_: int) -> int:
        return api.post("/v1/cart/lines", json={"item_id": item, "quantity": 1}).status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        statuses = list(pool.map(tap, range(4)))
    assert set(statuses) == {200}
    lines = api.get("/v1/cart").json()["lines"]
    assert [line["item"]["id"] for line in lines] == [item] and 1 <= lines[0]["quantity"] <= 4


def test_generated_visitors_are_labelled_only_with_the_operator_token(api):
    """`reco ops traffic` sends the operator's token in X-Reco-Simulated. The gateway labels the
    visitor it creates, the label travels with the visitor's events, and nobody else can set it."""
    from fastapi.testclient import TestClient
    from recoapi.models import Impression, User
    from sqlalchemy import select

    def visitor(headers: dict[str, str]) -> TestClient:
        return TestClient(api.app, headers={"user-agent": "pytest-browser", **headers})

    generated = visitor({"x-reco-simulated": "test-internal-token"})
    first = generated.get("/v1/home")
    assert first.status_code == 200 and first.headers.get("x-reco-simulated") == "1"
    rid = first.json()["rails"][0]["request_id"]

    guesser = visitor({"x-reco-simulated": "not-the-token"})
    assert "x-reco-simulated" not in guesser.get("/v1/home").headers

    person = visitor({})
    assert "x-reco-simulated" not in person.get("/v1/home").headers
    # a visitor that exists is never relabelled, whatever a later request carries
    again = person.get("/v1/home", headers={"x-reco-simulated": "test-internal-token"})
    assert "x-reco-simulated" not in again.headers

    with api.factory() as session:
        flags = [u.is_simulated for u in session.execute(select(User).order_by(User.created_at)).scalars()]
        assert sorted(flags) == [False, False, True]
        row = session.execute(select(Impression).where(Impression.request_id == rid)).scalar_one()
        # labelled, and still an ordinary visitor to experiments, canaries and shadows
        assert row.is_simulated is True and row.is_internal is False and row.is_bot is False


def test_a_run_can_choose_which_traffic_the_monitors_read(api):
    from recoapi.services import monitors

    state = api.app_state
    kept = state.extras.pop(monitors.CONFIG, None)
    try:
        assert monitors.config(state).traffic == "real"  # configs/monitors.yaml as shipped
        for value, expected in (("simulated", "simulated"), ("all", "all"), ("nonsense", "real")):
            state.extras.pop(monitors.CONFIG, None)
            state.settings.reco_monitor_traffic = value
            assert monitors.config(state).traffic == expected
    finally:
        state.settings.reco_monitor_traffic = ""
        state.extras.pop(monitors.CONFIG, None)
        if kept is not None:
            state.extras[monitors.CONFIG] = kept
