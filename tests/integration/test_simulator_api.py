"""The simulator playground endpoints. Everything they return is simulated and says so."""

from __future__ import annotations

from reco.sim.world import World


def test_the_playground_says_when_no_world_has_been_built(api):
    opts = api.get("/v1/lab/simulator/options").json()
    assert opts["simulated"] is True and opts["ready"] is False and opts["policies"] == []
    assert {v["id"] for v in opts["variants"]} >= {"base", "cascade", "single_choice"}
    resp = api.post("/v1/lab/simulator/run", json={"policies": ["popular"]})
    assert resp.status_code == 409


def test_a_run_returns_a_simulated_lab_document_with_the_served_models_as_policies(api):
    state = api.app_state
    state.extras["sim_world"] = World.synthetic(n_items=state.catalog.n_items, seed=1)
    opts = api.get("/v1/lab/simulator/options").json()
    ids = [p["id"] for p in opts["policies"]]
    assert opts["ready"] is True and ids[:3] == ["uniform", "popular", "category"]
    fitted = [i for i in ids[3:] if state.engine.models.has(i)]
    assert fitted and len(fitted) == len(ids) - 3

    body = {
        "policies": ["uniform", fitted[0]],
        "variant": "cascade",
        "requests": 400,
        "slate": 4,
        "pool": 10,
        "seed": 3,
    }
    resp = api.post("/v1/lab/simulator/run", json=body)
    assert resp.status_code == 200, resp.text
    doc = resp.json()
    assert doc["kind"] == "simulator_run" and doc["data"]["badges"][0]["label"] == "Simulated data"
    rows = doc["data"]["sections"][1]["blocks"][0]["rows"]
    assert {r["policy"] for r in rows} == {"uniform", fitted[0]}
    assert api.post("/v1/lab/simulator/run", json=body).json()["data"]["sections"] == doc["data"]["sections"]

    assert api.post("/v1/lab/simulator/run", json={"policies": ["nobody"]}).status_code == 404
    assert (
        api.post("/v1/lab/simulator/run", json={"policies": ["popular"], "variant": "nope"}).status_code
        == 404
    )
    assert (
        api.post("/v1/lab/simulator/run", json={"policies": ["popular"], "slate": 9, "pool": 5}).status_code
        == 422
    )
    assert api.post("/v1/lab/simulator/run", json={"policies": []}).status_code == 422
    assert (
        api.post("/v1/lab/simulator/run", json={"policies": ["popular"], "requests": 10**7}).status_code
        == 422
    )
    too_many = {"policies": ["uniform", "popular", "category", fitted[0], "x"]}
    assert api.post("/v1/lab/simulator/run", json=too_many).status_code == 422
