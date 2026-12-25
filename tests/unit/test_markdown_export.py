"""Lab documents rendered as Markdown: same numbers and formats as the Lab shows."""

from __future__ import annotations

from reco.eval import markdown as md


def test_cells_are_formatted_like_the_lab():
    assert md.cell(0.01234) == "0.0123" and md.cell(0.4567) == "0.457"  # four decimals below 0.1
    assert md.cell(12345.6) == "12,346" and md.cell(42) == "42" and md.cell(5) == "5.000"
    assert md.cell(0.1234, "percent") == "12.3%"
    assert md.cell(1234.5, "currency") == "$1,234.50"
    assert md.cell(1234.4, "integer") == "1,234"
    assert md.cell(2024, "text") == "2024"
    assert md.cell(None) == "" and md.cell(True) == "Yes" and md.cell("EASE") == "EASE"
    assert md.cell(float("nan")) == "n/a"
    ci = {"value": 0.0127, "ci_low": 0.0119, "ci_high": 0.0135}
    assert md.cell(ci, "ci") == "0.0127 [0.0119, 0.0135]"
    assert (
        md.cell({"value": 0.5, "ci_low": None, "ci_high": 0.6}) == "0.500"
    )  # no interval without both bounds


def test_a_document_becomes_readable_markdown():
    doc = {
        "kind": "demo",
        "generated_at": "2026-12-25T10:00:00Z",
        "data": {
            "title": "Demo",
            "summary": "One finding.",
            "badges": [{"label": "Simulated data", "tone": "warning"}],
            "sections": [
                {
                    "id": "a",
                    "title": "Table and friends",
                    "text": "Prose.",
                    "blocks": [
                        {"type": "cards", "items": [{"label": "Users", "value": 1200, "hint": "sampled"}]},
                        {
                            "type": "table",
                            "title": "Results",
                            "columns": [
                                {"key": "model", "label": "Model"},
                                {"key": "ndcg", "label": "NDCG@10", "format": "ci"},
                                {"key": "share", "label": "Share", "format": "percent"},
                            ],
                            "rows": [
                                {
                                    "model": "a|b",
                                    "ndcg": {"value": 0.012, "ci_low": 0.011, "ci_high": 0.013},
                                    "share": 0.5,
                                }
                            ],
                            "caption": "Higher is better.",
                        },
                        {"type": "note", "tone": "warning", "text": "Trained on simulated logs."},
                        {"type": "kv", "rows": [["Seed", 7], ["Split", "test"]]},
                        {"type": "code", "language": "bash", "text": "reco eval run\n"},
                        {"type": "items", "groups": [{"label": "x", "item_ids": [1, 2]}]},
                        {"type": "from_the_future", "anything": 1},
                    ],
                },
                {"id": "b", "title": "Left out", "blocks": []},
            ],
        },
    }
    text = md.to_markdown(doc, source="reco eval export-markdown demo", sections=["a"])
    assert text.startswith("# Demo\n")
    assert "Written on 2026-12-25 by `reco eval export-markdown demo`" in text
    assert "*Simulated data*" in text and "## Table and friends" in text and "Left out" not in text
    assert "- **Users:** 1,200 (sampled)" in text
    assert "| Model | NDCG@10 | Share |\n|---|---:|---:|\n| a\\|b | 0.0120 [0.0110, 0.0130] | 50.0% |" in text
    assert "*Higher is better.*" in text
    assert "> **Caution.** Trained on simulated logs." in text
    assert "| Seed | 7.000 |" in text and "| Split | test |" in text
    assert "```bash\nreco eval run\n```" in text
    assert "item_ids" not in text and "from_the_future" not in text
    assert text.endswith("\n") and not text.endswith("\n\n")


def test_charts_become_tables_and_long_series_are_thinned():
    line = {
        "type": "line",
        "title": "Regret",
        "x_label": "Round",
        "y_label": "cumulative regret",
        "series": [
            {"name": "Thompson", "points": [[1, 0.5], [2, 0.75]], "band": [[1, 0.4, 0.6]]},
            {"name": "Uniform", "points": [[1, 1.0]]},
        ],
        "reference": {"y": 0.25, "label": "oracle"},
    }
    out = "\n".join(md.RENDERERS["line"](line))
    assert "| Round | Thompson | Uniform |" in out
    assert "| 1.000 | 0.500 [0.400, 0.600] | 1.000 |" in out and "| 2.000 | 0.750 |  |" in out
    assert "Values: cumulative regret." in out and "Reference line: oracle = 0.250." in out

    long = {
        "type": "line",
        "x_label": "t",
        "series": [{"name": "s", "points": [[t, t / 1000] for t in range(500)]}],
    }
    rows = [r for r in md.RENDERERS["line"](long) if r.startswith("| ")]
    assert (
        len(rows) == 1 + md.MAX_CHART_ROWS
        and rows[1].startswith("| 0.000 ")
        and rows[-1].startswith("| 499 ")
    )
    assert any("24 of 500 points shown" in r for r in md.RENDERERS["line"](long))

    bar = {
        "type": "bar",
        "y_label": "clicks per slate",
        "categories": ["popular", "ease"],
        "series": [{"name": "Truth", "values": [0.2, 0.3], "errors": [[0.1, 0.3], None]}],
    }
    out = "\n".join(md.RENDERERS["bar"](bar))
    assert "| popular | 0.200 [0.100, 0.300] |" in out and "| ease | 0.300 |" in out

    scatter = {
        "type": "scatter",
        "x_label": "coverage",
        "y_label": "ndcg",
        "points": [{"x": 0.2, "y": 0.01, "label": "EASE"}],
    }
    assert "| EASE | 0.200 | 0.0100 |" in "\n".join(md.RENDERERS["scatter"](scatter))
    assert md.RENDERERS["line"]({"type": "line", "series": []}) == []
