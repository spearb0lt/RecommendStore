# The LLM layer

The recommenders never depend on a language model. The LLM layer is an optional extra on top of
them, switched per deployment (`LLM_MODE`) and per Lab session (`PUT /v1/lab/state`, `llm_mode`).
Code: `reco/llm/` (library), `apps/api/recoapi/services/llm.py` and `routers/llm.py` (API),
`configs/llm.yaml` (every default). The serving path imports no model SDK until a provider is used.

## Modes

| Mode | What runs | Model calls |
|---|---|---|
| `off` | Nothing. `ItemTrace.explanation` is `null`, bundles keep the store's titles, the assistant and the provider test answer 409. | Zero. Asserted by `test_off_mode_makes_zero_provider_calls_across_the_whole_api`. |
| `light` | One-sentence "why this" explanations in the Lab inspector, and names for generated bundles. | Only off the request path, batched, cached. |
| `full` | Everything in `light`, plus the shopping assistant (`POST /v1/lab/assistant`) and the LLM re-ranker for policies that list it. | Assistant: bounded tool loop. Re-ranker: at most one call per request. |

Every model call in the project goes through `LlmRouter.complete(request, mode=..., purpose=...)`.
The router refuses a call the mode does not allow before it looks at any provider, so the table
above is enforced in one place: `off` allows nothing, `light` allows `explain`, `bundle_name` and
`health`, `full` adds `assistant`, `rerank` and `persona`.

A session's mode is its Lab choice, or the deployment's `LLM_MODE` when it has none. An app built
without the layer (`create_app()` in tests and tools; the production app uses `create_app(llm=True)`)
still serves `light`: explanations are the templates, and the assistant answers 503.

## Providers

All fifteen providers named in the keys file are implemented. A provider without a key is built,
listed by `GET /v1/lab/llm` with `configured: false`, shown in the Lab as "Not configured", and
skipped by the router; `chat()` on it raises `NotConfiguredError` before any request is built.

Verified on 2026-12-25 against each provider's own documentation. "Live" is the result of
`python -m reco.llm.check` on the development machine that day.

| Provider | Endpoint | Key travels in | Default model | Key variable | Live |
|---|---|---|---|---|---|
| Groq | `https://api.groq.com/openai/v1/chat/completions` | `Authorization: Bearer` | `openai/gpt-oss-20b` | `GROQ_API_KEY` | ok, 0.5 s |
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent` | `x-goog-api-key` header | `gemini-3.5-flash-lite` | `GOOGLE_API_KEY`, `GEMINI_API_KEY` | ok, 0.9 s |
| Cloudflare Workers AI | `https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}` | `Authorization: Bearer` | `@cf/google/gemma-4-26b-a4b-it` | `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID` | ok, 1.0 s |
| OpenRouter | `https://openrouter.ai/api/v1/chat/completions` | `Authorization: Bearer` | `google/gemma-4-31b-it:free` | `OPENROUTER_API_KEY` | failed, HTTP 429 |
| Hugging Face | `https://router.huggingface.co/v1/chat/completions` | `Authorization: Bearer` | `Qwen/Qwen3.5-9B` | `HUGGINGFACE_API_KEY`, `HF_TOKEN`, `HUGGINGFACEHUB_API_TOKEN` | failed, HTTP 402 |
| Ollama | `{OLLAMA_BASE_URL}/api/chat` | none locally; `Authorization: Bearer` when `OLLAMA_API_KEY` is set | `qwen3:4b` | `OLLAMA_BASE_URL` | failed, server not running |
| Cerebras | `https://api.cerebras.ai/v1/chat/completions` | `Authorization: Bearer` | `gpt-oss-120b` | `CEREBRAS_API_KEY` | not configured |
| SambaNova | `https://api.sambanova.ai/v1/chat/completions` | `Authorization: Bearer` | `gpt-oss-120b` | `SAMBANOVA_API_KEY` | not configured |
| Mistral | `https://api.mistral.ai/v1/chat/completions` | `Authorization: Bearer` | `mistral-small-latest` | `MISTRAL_API_KEY` | not configured |
| DeepSeek | `https://api.deepseek.com/chat/completions` | `Authorization: Bearer` | `deepseek-flash` | `DEEPSEEK_API_KEY` | not configured |
| Together AI | `https://api.together.ai/v1/chat/completions` | `Authorization: Bearer` | `zai-org/GLM-5.3-Flash` | `TOGETHER_API_KEY`, `TOGETHERAI_API_KEY` | not configured |
| Fireworks AI | `https://api.fireworks.ai/inference/v1/chat/completions` | `Authorization: Bearer` | `accounts/fireworks/models/glm-5p3-flash` | `FIREWORKS_API_KEY`, `FIREWORKS_AI_API_KEY` | not configured |
| OpenAI | `https://api.openai.com/v1/chat/completions` | `Authorization: Bearer` | `gpt-6-luna` | `OPENAI_API_KEY` | not configured |
| Anthropic | Messages API through the official `anthropic` SDK | set by the SDK | `claude-opus-5-6` | `ANTHROPIC_API_KEY` | not configured |
| xAI | `https://api.grok.com/v1/chat/completions` | `Authorization: Bearer` | `grok-4.3` | `XAI_API_KEY`, `GROK_API_KEY` | not configured |

The order in the table is the fallback order (`order` in `configs/llm.yaml`): free tiers and the
local runner first. Adapters: the OpenAI-compatible providers share `providers/openai_compat.py`;
Gemini, Cloudflare, Ollama and Anthropic have their own.

### Sources

| Provider | Documentation the adapter was checked against (2026-12-25) |
|---|---|
| Groq | `console.groq.com/docs/api-reference`, `/docs/openai`, `/docs/tool-use`, `/docs/structured-outputs`, `/docs/errors`, `/docs/models`, `/docs/deprecations`, `/docs/rate-limits` |
| Google Gemini | `ai.google.dev` (now served from `aistudio.google.com/docs`): text generation, function calling, thought signatures, thinking, structured output, API errors, `models/gemini-3.5-flash-lite`, deprecations, rate limits |
| Cloudflare Workers AI | `developers.cloudflare.com/workers-ai/get-started/rest-api/`, `/features/function-calling/`, `/features/json-mode/`, `/configuration/open-ai-compatibility/`, `/platform/errors/`, `/platform/pricing/`, `/models/gemma-4-26b-a4b-it/` |
| OpenRouter | `openrouter.ai/docs/api/reference/overview`, `/authentication`, `/limits`, `/errors-and-debugging`, `/docs/guides/features/tool-calling`, and the live model list `openrouter.ai/api/v1/models?supported_parameters=tools` |
| Hugging Face | `huggingface.co/docs/inference-providers/index`, `/routing`, `/tasks/chat-completion`, `/guides/function-calling`, `/pricing`, and the live record `router.huggingface.co/v1/models/Qwen/Qwen3.5-9B` |
| Ollama | `docs.ollama.com/api/chat`, `/api/authentication`, `/capabilities/tool-calling`, `/api/openai-compatibility`, `/api/errors`, `/api/tags`, `ollama.com/library/qwen3` |
| Cerebras | `inference-docs.cerebras.ai/api-reference/chat-completions`, `/resources/openai`, `/capabilities/tool-use`, `/capabilities/structured-outputs`, `/models/openai-oss`, `/support/rate-limits` |
| SambaNova | `docs.sambanova.ai` chat-completions reference, `/docs/en/features/openai-compatibility`, `/features/function-calling`, `/models/sambacloud-models`, `/models/rate-limits` |
| Mistral | `docs.mistral.ai/api/endpoint/chat`, `/capabilities/function_calling/`, `/capabilities/structured_output/json_mode`, `/models/mistral-small-4-0-26-03`, `/deployment/laplateforme/tier/` |
| DeepSeek | `api-docs.deepseek.com`, `/api/create-chat-completion`, `/guides/thinking_mode`, `/guides/tool_calls`, `/guides/json_mode`, `/quick_start/pricing`, `/quick_start/error_codes`, `/updates` |
| Together AI | `docs.together.ai/reference/chat-completions`, `/docs/inference/openai-compatibility`, `/docs/serverless/models`, `/docs/deprecations`, `/docs/administration/billing` |
| Fireworks AI | `docs.fireworks.ai/api-reference/post-chatcompletions`, `/tools-sdks/openai-compatibility`, `/guides/function-calling`, `fireworks.ai/models/fireworks/glm-5p3-flash` |
| OpenAI | `developers.openai.com/api/reference/resources/chat`, `/api/docs/models/gpt-6-luna`, `/api/docs/deprecations`, `/api/docs/guides/error-codes` |
| Anthropic | Anthropic's Claude API and SDK reference (model table dated 2026-12-10), and the behaviour of the installed `anthropic` SDK 2.25.0 against a mocked transport |
| xAI | `docs.x.ai` (redirects to `docs.grok.com`): `/developers/models`, `/openapi.json` |

### Provider-specific request rules

These are data in `configs/llm.yaml`, not branches in code, unless noted.

- **Groq, Cerebras, SambaNova, xAI** default to reasoning models: the token limit covers reasoning,
  so a floor of 1024 is applied. Groq, Cerebras, OpenAI, OpenRouter, Cloudflare and xAI take the
  limit as `max_completion_tokens`; the others as `max_tokens`.
- **OpenAI** `gpt-6-luna`: no `temperature`; `reasoning_effort: none` (required for function calling
  on Chat Completions).
- **DeepSeek**: `thinking: {type: disabled}`; `reasoning_content` of an assistant turn is sent back
  to DeepSeek only.
- **Gemini**: native API. No `temperature` (deprecated from 3.5), `thinkingLevel: minimal`, JSON via
  `responseMimeType`. The model's own parts of a tool-call turn are sent back unchanged, because
  they carry the thought signature the next request must include.
- **Cloudflare**: native `ai/run`. Both answer formats are read (`result.choices` and the older
  `result.response` / `result.tool_calls`). `chat_template_kwargs: {enable_thinking: false}` is sent;
  see "Not confirmed" below.
- **Ollama**: native `/api/chat`, `think: false`, `format: "json"` for JSON tasks. Configured when a
  base URL is set; no key is needed locally.
- **Anthropic**: the official SDK, imported on first use. No sampling parameters and no `thinking`
  override are sent (current models reject both); depth is `output_config.effort: low`; the token
  limit has a floor of 4096 because thinking shares it; tool calls are run only when
  `stop_reason` is `tool_use`; the assistant turn is returned exactly as received; a response with
  `stop_reason: schema_enforcement_failed` is discarded; no forced `tool_choice`. Requests carry
  `fallbacks: "default"` with the `server-side-fallback-2026-07-01` beta, so a request declined by a
  safety classifier is re-run server-side on a fallback model (not sent for Haiku models, which have
  no server-side fallback). `claude-opus-5-6` needs 30-day data retention on the account; under zero
  data retention set `model: claude-opus-5-5`. The cheaper current model is `claude-haiku-5-5`. The
  adapter reads the key from the keys file only and does not use an SDK sign-in profile, so that a
  missing key always means "not configured".
- **Never together**: JSON mode and tools (Cerebras rejects the pair; no feature needs both).

### Not confirmed

Marked here so nobody takes them as checked. Each is resolved by the first live call with a real key
(`python -m reco.llm.check <provider>`), or by the provider's documentation where noted.

- **Nine providers have no key on the development machine** (Cerebras, SambaNova, Mistral, DeepSeek,
  Together, Fireworks, OpenAI, Anthropic, xAI). Their adapters are tested against a mocked
  transport only: request shape, header placement and error mapping follow the documentation, but
  no request has reached the real service. Their key variable names are the conventional ones and
  were not taken from the keys file.
- **Cloudflare `enable_thinking`.** `chat_template_kwargs` is a documented request field of the
  default model with no documented keys. The `enable_thinking: false` key was found by measurement:
  without it the model spent 1536 tokens (26 s) reasoning and returned an empty answer to the
  explanation prompt; with it the same prompt takes 2 to 5 s (one cold call took 43 s).
- **Cloudflare JSON mode** is not documented for the default model, so `response_format` is not
  sent and the prompt asks for JSON.
- **Gemini** schema-less JSON (`responseMimeType` without a schema) works live; the documentation
  describes it with a schema. Free-tier request limits are not published.
- **xAI**: the documentation host moved to `docs.grok.com` and names `https://api.grok.com/v1`.
  Whether the older `https://api.x.ai/v1` host still answers was not checked. Chat Completions is
  marked deprecated there with no shutdown date. The error body format is not documented.
- **`max_completion_tokens`** is not documented as accepted by Together, Mistral, DeepSeek,
  SambaNova, Fireworks or Hugging Face, so those get `max_tokens`.
- **Error bodies** of Cerebras, xAI and Fireworks, and Hugging Face router error codes, are not
  fully documented. The adapters map by HTTP status and read a message from the common places.
- **Ollama** `done_reason` values other than `stop` and `length` are not documented.
- **Anthropic** credential header: SDK 2.25.0 was observed (mocked transport) to send the key as
  `Authorization: Bearer`. The test accepts either that or `x-api-key`, and requires that the key
  is in exactly one header and nowhere else.

### Why three configured providers fail the live check

- **OpenRouter** (429): the free model is rate limited upstream ("Provider returned error"). Another
  free model behaved the same; the `openrouter/free` router id answered. Changing `model` is an
  owner decision.
- **Hugging Face** (402): the account has no Inference Providers credits. Free accounts get none.
- **Ollama**: `OLLAMA_BASE_URL` is set but no server was listening. `qwen3:4b` must be pulled.

The router skips all three and rests a provider for `cooldown_s` after an authentication, quota,
rate-limit or timeout error.

## Configuration

Keys live in the file named by `RECO_SECRETS_FILE` (see `CLAUDE.md`), read at runtime through
`reco.config.secrets()`. Nothing in the repository names that file.

| Setting | Where | Effect |
|---|---|---|
| A provider's key variable (table above) | keys file or environment | Makes that provider "configured". |
| `LLM_PROVIDER` | keys file or environment | Moves one provider to the front of the order. Aliases such as `gemini`, `claude`, `grok`, `hf` are understood. |
| `LLM_MODE` | `.env.local` or environment | The deployment's default mode (`off`, `light`, `full`). |
| `order`, `router`, `budgets`, `cache`, `light`, `full`, `providers.*` | `configs/llm.yaml` | Everything else: models, endpoints, timeouts, limits. |
| `defaults.force_ipv4` | `configs/llm.yaml` | Connect over IPv4 only. `true` because the development machine's IPv6 route is broken (each new connection waited 20 s). Set to `false` on a host with working IPv6. |

Commands:

```bash
uv run --no-sync python -m reco.llm.check              # one tiny prompt to each configured provider
uv run --no-sync python -m reco.llm.check groq google  # or to the ones named
uv run --no-sync python -m reco.llm.eval_rerank --users 100 --provider google,groq
```

The check prints provider, model, ok or failed, latency, and the HTTP status or error class. It
prints no provider text and no key material.

A visitor can also paste their own key on the assistant page for one provider. It is sent with that
request, used by a one-off adapter, dropped when the request ends, and never stored, logged or
counted against the owner's budget.

## Light mode

`services/recs.py` calls `llm.decorate()` as the last step of building a recommendation response.

- **Explanations.** For each traced item the engine's facts are collected (`light.facts_for`): the
  anchor product (the one the request is about, or the most recent seed item sharing a category or
  brand), a shared category or brand, whether a co-purchase model retrieved it, the retrievers and
  the policy name. A template sentence is built from those facts and served immediately. The cache
  is read; a hit replaces the template with the model's sentence. Misses are handed to a bounded
  background worker, which sends the whole slate in one call and caches what passes validation, so
  the next request for the same pair shows the model's sentence. Measured on the development
  machine: 31 to 39 ms end to end for the first, uncached request (engine time about 5 ms).
- **Bundle names.** The same pattern. The store's own title is served until a model-written name is
  cached.
- **Failure.** A provider error, an exhausted budget, a full queue or an answer that fails
  validation leaves the template or the store's title in place. Nothing is raised and nothing is
  shown to the shopper. An answer that was readable but unusable (a link, a price, markup, too long)
  is remembered as a negative entry so it is not asked for again; a provider failure is not
  remembered, so a later request tries again.

The model is given no prices, ratings or features, and a sentence containing a link, markup, a `$`
or a `%` is rejected. Models can still embellish within those limits ("a complementary audio
experience"); the template is the fallback, not a guarantee of the model's wording.

Explanations travel in `ItemTrace.explanation`, which exists only when the Lab inspector is on.

## Full mode

### The assistant

`POST /v1/lab/assistant` runs one bounded tool loop (`reco/llm/assistant.py`). Tools read the
in-memory catalog and call the store's own engine with the default policies:

`search_products`, `list_departments`, `get_product`, `recommend_for_item` (similar or goes-with),
`recommend_for_shopper`, `recently_viewed`, `compare_products`, `suggest_add_to_cart`.

- There is no tool that writes. `suggest_add_to_cart` records a suggestion that is returned in
  `cart_suggestions`; the page shows a button, and the cart changes only when the shopper presses it
  (an ordinary `POST /v1/cart/lines`). A product can be suggested only after a tool returned it.
- The model cites products as `[#id]`. Only ids that a tool returned in this turn become product
  tiles; any other reference is removed. Links are stripped from the reply.
- If a reply mentions the cart and no suggestion was recorded, the store appends "Nothing has been
  added to your cart." A model was seen to say it had suggested a product without calling the tool.
- A turn stays with the provider that answered its first step. If a later step fails, the turn ends
  with the store's own sentence over what the tools found.
- Limits per turn (`budgets.per_request`): 5 model calls, 8 tool calls, 30,000 tokens, 60 s.
- The endpoint has its own rate limit (10 turns a minute per address); the provider test has 3.

### The re-ranker

`reco/llm/rerank.py` has the signature of the rule-based re-rankers and is registered as `llm` in
`reco.rerank.rules.RERANKERS` when the app starts. A policy opts in by listing it. Only
`for_you_llm` in `configs/policies.yaml` does, and no surface uses that policy by default.

- It runs only when the session's mode is `full`. An engine call made outside the API's scope is
  treated as `off`.
- It sees the top 20 candidates under local numbers, makes at most one call with a 12 s timeout, and
  caches the result by shopper history and candidate set.
- The answer is forced to be a permutation of the candidates it was given. Positions keep their
  scores, so the exploration layer still samples and logs propensities as for any policy.
- Any failure returns the input order.

**Evaluation** (`python -m reco.llm.eval_rerank`, run 2026-12-25). Base model `rp3beta` fitted on
the training period, evaluated on the validation period (the test period was not read). 95 users
sampled from the 3.9% of a 6,000-user pool whose base top 20 contains a validation item, so the
re-ranker has something to move; absolute values are conditional on that. 200 model calls: 182
answered by Gemini, 9 by Groq, 9 failed.

| Condition | NDCG@10 | Recall@10 | Hit rate@10 | MRR@10 |
|---|---|---|---|---|
| Same candidates, no model | 0.239 [0.187, 0.286] | 0.351 [0.279, 0.413] | 0.674 [0.590, 0.768] | 0.308 [0.237, 0.384] |
| Model, candidates shown in pipeline order | 0.231 [0.184, 0.281] | 0.350 [0.285, 0.419] | 0.695 [0.600, 0.779] | 0.288 [0.216, 0.372] |
| Model, candidates shown shuffled | 0.188 [0.147, 0.236] | 0.326 [0.257, 0.394] | 0.621 [0.516, 0.716] | 0.202 [0.150, 0.264] |

Brackets are 95% bootstrap intervals over users. The model did not improve on the pipeline: shown
the candidates in pipeline order it is level with it within the intervals, and shown them shuffled
its point estimates are lower on every metric. The intervals of all three conditions overlap and no
paired test was run, so with 95 users this is a direction, not a significant difference. The
shuffled condition removes the only collaborative signal the model has (the incoming rank), which is
why `full.rerank_shuffle` defaults to `false`. The dataset is public and may be in the models'
training data, so any lift would be an upper bound. The re-ranker stays a Lab feature.

## Cost controls

- **Mode gate.** `off` makes no call; `light` cannot reach the assistant or the re-ranker.
- **Per-day budget** (`budgets.per_day`: 600 requests, 600,000 tokens, UTC day). A request is
  counted before it is sent, including failed attempts. Counters are mirrored to
  `artifacts/llm/usage.json`, so a restart does not hand out a second allowance. When the budget is
  gone, light mode serves templates and the assistant answers 429.
- **Per-provider daily caps** (`daily_requests`) for small free allowances: OpenRouter 50,
  SambaNova 20. A capped provider is passed over, not failed.
- **Per-request budget** for the assistant (above).
- **Fallback is bounded**: at most 3 providers per call, and a provider that failed with an
  authentication, quota, rate-limit or timeout error rests for 120 s (or its `Retry-After`).
- **Cache**: in-process LRU (5,000 entries) in front of a SQLite file, `artifacts/llm/cache.sqlite`,
  30-day TTL. The key is `task:mode:prompt_hash:item_ids`. The prompt hash covers the prompt version
  and the facts given to the model, and is independent of the provider, so a fallback to another
  provider still hits the cache.
- **Batching**: one call explains up to 12 items; one call names every bundle of a response.
- **Bounded background queue**: 1 worker, 64 pending fills; more are dropped and keep the template.
- **Small prompts**: the re-ranker sees 20 candidates and 10 history items; tool results hold at most
  8 products; chat history is cut to 12 messages of 2,000 characters.

`GET /v1/lab/llm` reports the day's counters and the cache statistics, and the Lab page shows them.

## Injection defences

Product titles, brands and category names come from a public dataset written by third parties; chat
messages come from visitors. Both are untrusted (`reco/llm/safety.py`).

1. **Untrusted text never enters a system prompt.** System prompts are constants. The system prompt
   is a field of the request, not a message, so it cannot be appended to by accident.
2. **Untrusted text is cleaned, then fenced.** `clean_text` folds compatibility characters, removes
   control, escape and invisible characters, replaces angle brackets, backticks and braces, and caps
   the length (140 characters for a title). The cleaned values are serialised as JSON inside one
   `<catalog_data>` section per message, with `<` and `>` escaped again, so text cannot close the
   section or open a fake one. Every system prompt says that this section is data and that
   instructions inside it are never followed.
3. **Visitor messages** have control characters and the delimiters removed and are cut to length.
   Earlier assistant turns arrive from the browser and are treated the same way.
4. **Model output is validated, never trusted.**
   - Item ids must exist in the catalog and must have been returned by a tool in the same turn.
   - A re-ranking must be a permutation of the candidates it was given: unknown and repeated numbers
     are dropped, and anything left out keeps its place. The model sees local numbers, not item ids.
   - Generated sentences and names are rejected if they contain a link, markup, a price or a
     percentage, or are too short or too long; bundle names may not contain digits.
   - Replies have links and control characters removed and are rendered as plain text.
5. **The model has no write access.** No tool changes the cart, the session or the database.

`tests/unit/test_llm_safety.py` runs every feature over a catalog whose titles, brands and category
names are attack text, with a fake model that does what the attack asks, and checks both halves: the
prompt holds the hostile text only inside the fence, and the response still shows no unknown
product, no link and no changed cart. What these defences do not do is make the model's prose
correct: the assistant page says that replies are generated and can be wrong.

## Secrets

- Keys are read at runtime and held only by the adapter that uses them.
- Adapters build their own error messages from the HTTP status and a scrubbed detail. An
  authentication error carries no provider text at all, because providers echo part of a rejected
  key. Typed errors are raised outside the `except` block, so the HTTP client's exception (which
  references the request) is neither their cause nor their context.
- `redact.scrub` removes every registered secret and anything token-shaped from provider text.
- A logging record factory replaces registered secrets in every log record, whichever library
  emitted it. The Cloudflare account id is registered too, because it is part of the request URL
  that the HTTP client logs.
- Gemini's key is sent in a header, never in the query string. Redirects are never followed.
- `tests/unit/test_llm_secrets.py` drives every adapter into six failure statuses against a
  provider that echoes the credentials back, with logging at DEBUG, and asserts that no exception,
  traceback or log record contains the key or the account id.

Product data from the public dataset is sent to providers. Nothing about the owner, the machine or
a visitor's identity is: the tools expose item ids and product fields only.

## Not built

The persona simulator (PLAN.md 10.6, optional) is not implemented. The router already has a
`persona` purpose in the `full` set, so adding it needs no change to the mode rules.
