"""The simulator playground: paired runs, regret against the privileged reference, the Lab document."""

from __future__ import annotations

import numpy as np
import pytest

from reco.models.base import Recommender
from reco.sim import playground as pg
from reco.sim.world import World


@pytest.fixture(scope="module")
def world():
    return World.synthetic(seed=0)


class Favourites(Recommender):
    """A stand-in for a fitted model: scores every item by a fixed vector, whatever the history."""

    name = "favourites"
    family = "item-item"

    def __init__(self, n_items: int) -> None:
        super().__init__()
        self.n_items = n_items
        self.weights = np.random.default_rng(3).random(n_items).astype(np.float32)

    def fit(self, ds, upto=0):
        return self

    def score(self, batch):
        return np.tile(self.weights, (len(batch), 1))

    def _save(self, path): ...

    def _load(self, path): ...


def test_every_policy_faces_the_same_shoppers_whatever_else_is_in_the_run(world):
    alone = pg.simulate(world, ["category"], requests=1200, seed=4)
    together = pg.simulate(world, ["uniform", "category", "popular"], requests=1200, seed=4)
    np.testing.assert_array_equal(alone["reference"], together["reference"])
    for key in ("expected", "click", "cart", "purchase", "revenue"):
        np.testing.assert_array_equal(
            alone["policies"]["category"][key], together["policies"]["category"][key]
        )
    other_seed = pg.simulate(world, ["category"], requests=1200, seed=5)
    assert not np.array_equal(alone["reference"], other_seed["reference"])


def test_the_reference_is_never_beaten_on_average_and_a_sensible_policy_beats_random(world):
    sim = pg.simulate(world, ["uniform", "popular", "category"], requests=4000, seed=1)
    ref = sim["reference"].mean()
    means = {name: per["expected"].mean() for name, per in sim["policies"].items()}
    assert all(ref > m for m in means.values())
    assert means["category"] > means["uniform"] * 1.5
    for per in sim["policies"].values():
        assert len(per["expected"]) == 4000 and (per["expected"] >= 0).all()
        # realised clicks are draws around the exact expectation
        se = per["click"].std(ddof=1) / np.sqrt(4000)
        assert abs(per["click"].mean() - per["expected"].mean()) < 5 * se
        assert (per["cart"] <= per["click"]).all() and (per["purchase"] <= per["cart"]).all()


def test_the_document_is_labelled_simulated_and_its_curves_add_up(world):
    doc = pg.run(world, ["uniform", "category"], requests=1500, slate=4, pool=12, seed=2)
    data = doc["data"]
    assert doc["kind"] == "simulator_run" and data["summary"].startswith("SIMULATED")
    assert data["badges"][0]["label"] == "Simulated data"
    reward, regret = data["sections"][0]["blocks"]
    table = data["sections"][1]["blocks"][0]
    keys = {c["key"] for c in table["columns"]}
    assert all(keys <= set(row) for row in table["rows"])
    by_name = {row["policy"]: row for row in table["rows"]}
    assert [s["name"] for s in reward["series"]] == ["uniform", "category", "reference (true attraction)"]
    for series in reward["series"]:
        ys = [y for _, y in series["points"]]
        assert ys == sorted(ys) and series["points"][-1][0] == 1500
    for series in regret["series"]:
        assert series["points"][-1][1] == pytest.approx(1500 * by_name[series["name"]]["regret"], rel=1e-6)
    assert table["rows"][0]["policy"] == "category"
    assert 0 < by_name["category"]["share"] < 1
    low, high = by_name["category"]["expected"]["ci_low"], by_name["category"]["expected"]["ci_high"]
    assert low < by_name["category"]["expected"]["value"] < high


def test_a_fitted_model_of_the_same_catalog_can_play_and_others_are_left_out(world):
    models = {
        "favourites": Favourites(world.n_items),
        "other_catalog": Favourites(world.n_items + 1),
        "favourites_i2i": Favourites(world.n_items),
    }
    offered = [p["id"] for p in pg.options(world, models)["policies"]]
    assert offered == ["uniform", "popular", "category", "favourites"]
    assert pg.options(None, models)["ready"] is False and pg.options(None, models)["policies"] == []
    doc = pg.run(world, ["favourites", "uniform"], models, requests=600)
    assert {row["policy"] for row in doc["data"]["sections"][1]["blocks"][0]["rows"]} == {
        "favourites",
        "uniform",
    }
    with pytest.raises(KeyError):
        pg.run(world, ["other_catalog"], models, requests=200)


def test_limits_and_bad_input(world):
    with pytest.raises(ValueError):
        pg.simulate(world, [])
    with pytest.raises(ValueError):
        pg.simulate(world, ["uniform", "popular", "category", "a", "b"])
    with pytest.raises(ValueError):
        pg.simulate(world, ["uniform"], slate=9, pool=5)
    with pytest.raises(KeyError):
        pg.simulate(world, ["uniform"], variant="no_such_variant")
    assert pg.simulate(world, ["uniform", "uniform"], requests=10**9, batch=5000)["n"] == pg.MAX_REQUESTS
    assert pg.simulate(world, ["uniform"], requests=7)["n"] == 7
    for variant in ("cascade", "single_choice"):
        assert pg.run(world, ["category"], variant=variant, requests=300)["data"]["sections"]
