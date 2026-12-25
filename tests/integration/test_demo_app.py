"""`reco serve demo`: the whole API over the made-up catalog, built from nothing but the repository."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    from recoapi.demo import create_demo_app

    work = tmp_path_factory.mktemp("demo")
    app = create_demo_app(work)
    with TestClient(app, headers={"user-agent": "pytest-browser"}) as client:
        client.work = work  # type: ignore[attr-defined]
        client.app_state = app.state.reco  # type: ignore[attr-defined]
        yield client


def test_it_says_it_is_synthetic_and_keeps_its_files_in_its_own_directory(demo):
    health = demo.get("/healthz").json()
    assert health["status"] == "ok" and health["db"] is True
    assert health["dataset_version"] == "synthetic"  # the storefront shows its notice on this value
    assert (demo.work / "demo.db").is_file()
    assert demo.app_state.lab_dir == demo.work / "lab"
    assert demo.app_state.settings.llm_mode == "off"


def test_the_storefront_pages_have_what_they_need(demo):
    demo.get("/v1/session")
    departments = demo.get("/v1/departments").json()
    assert [d["slug"] for d in departments] == ["electronics", "home", "toys"]
    assert all(d["item_count"] == 80 and d["image"].startswith("data:image/svg+xml") for d in departments)

    page = demo.get("/v1/items", params={"dept": "electronics", "sort": "price_asc", "max_price": 40}).json()
    prices = [i["price"] for i in page["items"]]
    assert page["total"] > 24 and prices == sorted(prices) and max(prices) <= 40

    found = demo.get("/v1/search", params={"q": "wireles speeker"}).json()
    assert found["corrected_query"] == "wireless speaker" and found["total"] >= 1
    assert all("Wireless Speaker" in i["title"] for i in found["items"])

    item = demo.get("/v1/items/20").json()
    assert item["title"] == "Cobalt Ceramic Speaker 120" and item["image"].startswith("data:image/svg+xml")
    reviews = demo.get("/v1/items/20/reviews").json()
    assert len(reviews["reviews"]) == 3 and all("Generated review" in r["text"] for r in reviews["reviews"])


def test_recommendations_recover_the_planted_structure(demo):
    demo.get("/v1/session")
    home = demo.get("/v1/home").json()
    surfaces = [rail["surface"] for rail in home["rails"]]
    assert surfaces[:2] == ["home_for_you", "home_trending"] and "home_bundles" in surfaces
    assert all(len(rail["items"]) >= 4 for rail in home["rails"])

    # The companion of speaker 120 is charger 121. Exploration may leave it out of one draw of a
    # six-item rail, not out of every one of five.
    seen = set()
    for _ in range(5):
        rail = demo.get("/v1/recommendations", params={"surface": "atc_goes_with", "item_id": 20}).json()
        seen.update(r["item"]["id"] for r in rail["items"])
    assert 21 in seen

    similar = demo.get("/v1/recommendations", params={"surface": "pdp_similar", "item_id": 20}).json()
    assert similar["items"] and not similar.get("simulated_training_data")
    groups = {r["item"]["id"] // 40 for r in similar["items"]}
    assert groups == {0}  # the same taste group as the product itself


def test_most_products_come_with_a_bundle_that_is_cheaper_than_its_parts(demo):
    demo.get("/v1/session")
    with_bundle = 0
    for item in range(0, 120, 2):
        rail = demo.get("/v1/recommendations", params={"surface": "pdp_bundle", "item_id": item})
        assert rail.status_code == 200
        for bundle in rail.json().get("bundles", []):
            assert bundle["anchor"]["id"] == item and bundle["items"]
            assert bundle["bundle_total"] < bundle["list_total"]
        with_bundle += bool(rail.json().get("bundles"))
    assert with_bundle >= 50  # of 60; measured 58 to 59


def test_a_demo_shopper_can_be_chosen_and_can_buy(demo):
    demo.get("/v1/session")
    personas = demo.get("/v1/personas").json()
    assert len(personas) == 6 and all(p["label"].startswith("Demo shopper") for p in personas)
    chosen = demo.post("/v1/session/persona", json={"persona_id": personas[0]["id"]})
    assert chosen.status_code == 200 and chosen.json()["persona"]["id"] == personas[0]["id"]

    cart = demo.post("/v1/cart/lines", json={"item_id": 20, "quantity": 1})
    assert cart.status_code == 200 and cart.json()["lines"][0]["item"]["id"] == 20


def test_the_lab_lists_policies_and_marks_the_ones_without_a_model(demo):
    demo.get("/v1/session")
    policies = {p["id"]: p for p in demo.get("/v1/lab/policies").json()["policies"]}
    assert policies["complements"]["available"] and policies["rp3beta"]["available"]
    assert not policies["als"]["available"]  # needs the training extras: listed, and marked as not loaded
    assert demo.get("/v1/lab/docs/ope").status_code == 404  # no measured documents ship with a clean clone
