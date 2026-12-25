"""The LLM layer: three switchable modes on top of the recommenders.

    off    no model call anywhere
    light  "why this" explanations and bundle names, cached, with template fallback
    full   light, plus the shopping assistant and an LLM re-ranker

Entry points: `reco.llm.layer.LlmLayer` (everything assembled), `reco.llm.check` (live smoke check),
`reco.llm.eval_rerank` (offline evaluation of the re-ranker). Providers and their defaults are in
configs/llm.yaml; the design is described in docs/llm.md.
"""
