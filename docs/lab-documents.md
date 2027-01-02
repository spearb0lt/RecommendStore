# Lab documents

Every analytical page in the Lab (off-policy evaluation, bandits, reward presets, reinforcement learning, the multi-task ranker, experiments,
simulator, model cards, data card, ablation, cold start, similar rails, complements, tuning, health, monitors, promotion
gate, drift, load test, model registry, event pipeline) is rendered from one generic document format,
so a new analysis needs no new frontend code. The Python side writes these documents to
`artifacts/lab/<kind>.json`; the API serves them at `GET /v1/lab/docs/{kind}`. Three kinds are not files: `health`,
`monitors` and `registry` are built by the API from its own state and the event log each time they are requested.

```jsonc
{
  "kind": "ope",
  "generated_at": "2026-12-25T10:00:00Z",
  "data": {
    "title": "Off-policy evaluation",
    "summary": "One or two sentences stating the finding.",
    "badges": [{"label": "Simulated data", "tone": "warning"}],     // tone: neutral | info | warning | success | danger
    "sections": [
      {
        "id": "validation",
        "title": "Do the estimators recover the truth?",
        "text": "Markdown-free prose. Paragraphs separated by blank lines.",
        "blocks": [ /* any of the blocks below, rendered in order */ ]
      }
    ]
  }
}
```

## Blocks

| `type` | Fields | Rendered as |
|---|---|---|
| `cards` | `items: [{label, value, hint?, tone?}]` | A row of stat tiles |
| `table` | `title?, columns: [{key, label, align?, format?}], rows: [{...}], caption?` | A table. `format`: `number`, `percent`, `currency`, `integer`, `text`, `ci` |
| `line` | `title?, x_label, y_label, series: [{name, points: [[x, y], ...], band?: [[x, lo, hi], ...]}], log_x?, reference?: {y, label}` | A line chart; `band` draws a confidence band |
| `bar` | `title?, x_label?, y_label, categories: [str], series: [{name, values: [number], errors?: [[lo, hi]]}], horizontal?` | A grouped bar chart with optional error bars |
| `scatter` | `title?, x_label, y_label, points: [{x, y, label?, group?}]` | A scatter plot |
| `items` | `title?, groups: [{label, hint?, item_ids: [int]}]` | Rows of product tiles (fetched by id), for side-by-side lists |
| `note` | `tone, text` | A callout |
| `kv` | `title?, rows: [[label, value], ...]` | A definition list |
| `code` | `language?, text` | A code block |

For the `ci` format a cell value is `{"value": 0.123, "ci_low": 0.118, "ci_high": 0.129}` and is
shown as `0.123 [0.118, 0.129]`.

Unknown block types are skipped silently, so the format can grow without breaking older builds.

## The same documents as Markdown

`reco eval export-markdown <kind> [--out FILE] [--sections id1,id2]` renders a stored document as
Markdown with the formatting rules of the web app, so a table in the repository (the model cards,
the result tables of the README) is the table the Lab shows. Charts become data tables, thinned to
24 rows when longer; product-tile rows are left out. The code is `reco/eval/markdown.py`.
