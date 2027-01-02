"""A model card states a ranking or a score only from the saved rows, never in its fixed notes."""

from __future__ import annotations

import json
import re

import pytest

from reco.eval import cards, runner


def _metric(value: float, half: float = 0.0005) -> dict[str, float]:
    return {"value": value, "ci_low": value - half, "ci_high": value + half}


def _row(ndcg: float, n_users: int = 100) -> dict:
    return {
        "family": "sequential",
        "split": "test",
        "n_users": n_users,
        "metrics": {"ndcg@10": _metric(ndcg), "recall@10": _metric(ndcg * 1.5)},
        "slices": {},
        "params": {},
    }


@pytest.fixture
def eval_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(runner, "MODEL_DIR", tmp_path / "models")
    (tmp_path / "eval" / "test").mkdir(parents=True)
    return tmp_path / "eval"


def _save(eval_dir, name: str, row: dict) -> dict:
    (eval_dir / "test" / f"{name}.json").write_text(json.dumps(row))
    return row


def test_the_fixed_notes_state_no_score_and_no_ranking():
    ranking = re.compile(
        r"\d\.\d|\b(strongest|weakest|highest|lowest|best|worst|weaker|stronger|trails|beats|"
        r"ahead|behind|second to|outperforms?)\b",
        re.IGNORECASE,
    )
    found = {
        name: match.group(0)
        for name, texts in cards.NOTES.items()
        for text in texts
        if (match := ranking.search(text))
    }
    assert found == {}


def test_every_named_peer_and_new_item_model_has_notes():
    named = set(cards.PEERS) | {p for peers in cards.PEERS.values() for p in peers}
    assert named | set(cards.NEW_ITEM_MODELS) <= set(cards.NOTES)
    assert all(name not in peers for name, peers in cards.PEERS.items())


def test_the_standing_against_peers_is_read_from_the_saved_rows(eval_dir):
    mine = _save(eval_dir, "bpr", _row(0.0080))
    _save(eval_dir, "itemknn", _row(0.0060))  # below, intervals apart
    _save(eval_dir, "rp3beta", _row(0.0085))  # intervals touch
    _save(eval_dir, "copurchase", _row(0.0100))  # above, intervals apart
    text = cards.against_peers("bpr", mine)
    assert text == (
        "Measured: test NDCG@10 0.0080 against 0.0060 for `itemknn` (ahead, the intervals do not "
        "overlap); 0.0085 for `rp3beta` (the intervals overlap); 0.0100 for `copurchase` (behind, the "
        "intervals do not overlap)."
    )


def test_a_peer_scored_on_other_users_or_not_at_all_is_left_out(eval_dir):
    mine = _save(eval_dir, "lightgcn", _row(0.0070))
    _save(eval_dir, "bpr", _row(0.0080, n_users=50))
    assert cards.against_peers("lightgcn", mine) == ""
    _save(eval_dir, "als", _row(0.0069))
    assert cards.against_peers("lightgcn", mine) == (
        "Measured: test NDCG@10 0.0070 against 0.0069 for `als` (the intervals overlap)."
    )
    assert cards.against_peers("popular", mine) == ""


def _study(recalls: dict[str, float | None]) -> dict:
    return {
        "models": {
            name: {
                "new_items": {
                    "n_users": 2000,
                    "n_new_items": 300,
                    "recall@10": recall,
                    "random_recall@10": 0.0031,
                    "share_of_top@50": 0.00009,
                    "share_of_catalog": 0.069,
                }
            }
            for name, recall in recalls.items()
        }
    }


def test_the_new_items_line_is_read_from_the_cold_start_study(eval_dir):
    assert cards.on_new_items("semantic_ids") == ""  # no study saved
    study = _study({"twotower": 0.08, "semantic_ids": 0.07, "sasrec": 0.002, "popular": None})
    (eval_dir / "coldstart.json").write_text(json.dumps(study))
    assert cards.on_new_items("semantic_ids") == (
        "New items (cold-start study, 2,000 users, 300 items with no sale before the test period): "
        "recall@10 0.0700 when only the new items are ranked, place 2 of 3 models (`twotower` leads "
        "with 0.0800; a random order gives 0.0031). Of its own top 50 over the whole catalog, 0.009% "
        "are new items; they are 6.9% of the catalog."
    )
    assert "the highest of 3 models (a random order gives 0.0031)" in cards.on_new_items("twotower")
    assert cards.on_new_items("sasrec") == ""  # its notes make no claim about new items
    assert cards.on_new_items("text_emb") == ""  # no row in the study


def test_both_lines_are_on_the_card(eval_dir):
    _save(eval_dir, "semantic_ids", _row(0.0070))
    _save(eval_dir, "sasrec", _row(0.0120))
    (eval_dir / "coldstart.json").write_text(json.dumps(_study({"semantic_ids": 0.07, "twotower": 0.08})))
    notes = [b["text"] for b in cards.card("semantic_ids")["blocks"] if b["type"] == "note"]
    assert notes[0].startswith("Measured: test NDCG@10 0.0070 against 0.0120 for `sasrec` (behind")
    assert notes[1].startswith("New items (cold-start study")
    assert notes[2].startswith("Use it for:")
    assert notes[3].startswith("Watch out for:")
    plain = [b["text"] for b in cards.card("sasrec")["blocks"] if b["type"] == "note"]
    assert [t.split(":")[0] for t in plain] == ["Use it for", "Watch out for"]
