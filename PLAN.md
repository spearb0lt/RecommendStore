# RecommendStore: project plan and audit

Store name: **RecommendStore** (decided 2026-12-25). The project folder stays `RecoApp`.
Plan date: 2026-12-25. Status: plan only, no code written yet.

**How to read the labels in this document**

| Label | Meaning |
|---|---|
| **[V]** | Checked against an official source on 2026-12-25 (dataset page, PyPI/npm/GitHub API, pricing page, paper). Sources are in section 21. |
| **[M]** | Measured directly on 2026-12-25 (your machine, the dataset files, the reference websites). |
| **[D]** | A design decision or estimate of mine. Reasoned, but not a sourced fact. Open to change. |
| **[U]** | Unverified. Must be checked at the stage named next to it before anything depends on it. |

Nothing in this plan is filled in from memory where a source was available. Section 20 lists every unverified item in one place.

---

## 0. One-page summary

**What it is.** A multi-department online store (catalog built from a public Amazon dataset) whose every recommendation surface is powered by a switchable set of recommender policies that you train, evaluate, deploy and monitor yourself. A shopper sees a clean storefront. A reviewer can open a **Lab** view, switch the policy or the reward objective, and watch the recommendations, the metrics and the reasoning change.

**What makes it more than a tutorial project.**

1. A real multi-stage pipeline: candidate retrieval, ranking, re-ranking, exploration, logging.
2. About 30 policies across classical, neural, sequential, bandit, RL and generative families, all behind one interface.
3. Rigorous evaluation: global temporal split, full-catalog ranking metrics, tuned baselines, off-policy estimators validated against known ground truth, and an honest write-up of where RL does not win.
4. A closed loop: events from the store feed retraining, and a simulator supplies the traffic a portfolio site will never get.
5. Production patterns: model registry, orchestrated retraining, shadow and canary serving, drift and propensity monitoring, an A/B and interleaving framework.
6. A free public demo plus a full local stack in Docker Compose.

**Decisions you made (2026-12-25).**

| Question | Your answer |
|---|---|
| Catalog | Multi-category department store |
| Hosting | Free-tier public demo, $0/month; full MLOps stack runs locally |
| Timeline | 3+ months, no deadline; include research-grade stages |
| LLM features | All three modes, switchable: `off`, `light`, `full` |
| Store name | RecommendStore |
| Product photos | Required. Every product shown must have a photo (section 6.2). |
| Colab | Included through your paid Google AI Pro plan (section 2.1) |

**The three facts that shape the plan most.**

- No public dataset has both a displayable catalog (title, image, price) and view/cart/purchase logs **[V]**. So the plan uses one dataset for the store, separate anonymised logs for benchmarking multi-event models, and a simulator to connect them (section 6).
- A free Hugging Face account can no longer create Docker Spaces; that now needs the $9/month PRO plan **[V]**. The API is hosted elsewhere (section 10.4).
- Published "RL beats supervised" results on session datasets do not survive replication **[V]**. The RL track is framed as reward-shaped policies with measurably different behaviour, always next to a tuned baseline (section 8).

---

## 1. What the project must prove

Your portfolio already shows NLP, RAG, LLM agents, time series, federated learning, differential privacy, computer vision, causal analysis and experiment design (the Olist project), and FastAPI services deployed with Docker. It does not yet show the following, and this project is designed to fill exactly these gaps **[D]**:

| Gap today | How RecommendStore demonstrates it |
|---|---|
| Recommender systems | A full model zoo with a defensible evaluation protocol |
| Bandits and reinforcement learning | Contextual bandits, off-policy evaluation, offline RL, reward design |
| MLOps tooling (none is listed on your CV) | Tracking, registry, orchestration, feature store, streaming, monitoring, CI/CD, canary and shadow serving |
| Modern frontend | A polished Next.js storefront, not a single HTML page |
| A system with a feedback loop | Events to features to training to serving to events |

**Non-goals.** Real payments, real inventory, real order fulfilment, seller accounts, mobile apps, multi-language support, and beating published state-of-the-art numbers.

**Success criteria** **[D]**

1. A stranger can open the live URL, shop, switch policies in the Lab, and understand what changed and why, in under five minutes.
2. Every number in the README is reproducible from a clean clone with one documented command sequence.
3. Every model has a model card with data, split, metrics with confidence intervals, and known limitations.
4. The off-policy estimators are shown to recover a known true value in simulation before they are trusted on real logs.
5. The full local stack starts with one `docker compose` command per profile.

---

## 2. Constraints and open decisions

### 2.1 Your machine **[M]**

| Item | Measured | Consequence |
|---|---|---|
| GPU | NVIDIA RTX 3050 Laptop, 4 GB VRAM | Small models train locally. SASRec with full softmax over 50k items needs about 2.6 GB for logits alone at batch 256, length 50 **[D]**, so use sampled softmax or smaller batches locally, or Colab. HSTU's repo asks for 24 GB **[V]**: Colab only. |
| RAM | 15.2 GB | The full Compose stack cannot all run at once. Use Compose profiles. WSL2 defaults to 50% of host RAM **[V]**; set limits in `.wslconfig`. |
| CPU | Ryzen 7 6800H, 16 threads | Fine for classical models, LightGBM, FAISS. |
| Disk | C: is the only drive, 21 GB free of 476 GB | **Blocking for later stages.** Raw Amazon files and Docker images will not fit. Stage 1 streams and filters data on Colab. Free at least 60 GB before Stage 8 **[D]**. |
| Python | System default is 3.14.4; 3.12.13 is installed through uv | Pin **Python 3.12** with uv. RecTools needs < 3.14 **[V]**. |
| Tools | uv 0.11.8, Node 24.15, npm 11.12, Docker 29.2.1, git 2.53 | Docker Desktop was not running when checked. Only the `docker-desktop` WSL distro exists. |
| Path | Your profile path contains a space | Some CLI tools quote this badly. Always quote paths in scripts. |
| Colab | You have a paid Google AI Pro plan | Press coverage from September 2026 reports that Google AI plans now include Colab compute, with 200 compute units a month on AI Pro, expiring 90 days after they are granted. This comes from secondary sources, not Google's own benefits page **[U]**; confirm the balance shown in your Colab account. No GPU model or GPU-hour figure is published for it, so treat it as a metered budget: use it for SASRec, two-tower and the Stage 11 models, and keep everything else local. |

### 2.2 Decisions I made by default (change any of them)

| Topic | Default | Why |
|---|---|---|
| Backend language | Python, FastAPI | Your strongest stack |
| Frontend | Next.js + TypeScript + Tailwind + shadcn/ui | Standard, well documented, deploys free on Vercel |
| Auth | Sessions owned by FastAPI; anonymous visitor ID by default, optional account, and "shop as" demo personas | One auth system instead of two; reviewers need no sign-up |
| Payments | Mock checkout with a "demo wallet"; no card fields at all | No real payment data should ever be collected |
| Currency | USD, exactly as in the dataset | Converting would invent prices |
| Serving runtime | ONNX Runtime + FAISS + NumPy; PyTorch is never imported in the serving image | Fits 512 MB hosts |
| Development setup | App code runs natively on Windows (uv, npm); Docker runs only the stateful services | Avoids slow bind mounts from the Windows filesystem **[V]** |
| Typeface | Geist | It is what bermudescitadel.com uses **[M]**; SF Pro is not available for web use |

### 2.3 Decisions I need from you later (not blocking the start)

1. **Dataset licence posture** (confirm before Stage 1 ends). You require product photos (2026-12-25). Amazon Reviews 2023 already has them, so the dataset choice stands; section 6.2 has the comparison. What remains open is only the licence: Amazon Reviews 2023 states none on its site or dataset card **[V]**. I am proceeding on this default unless you say otherwise: a clearly labelled non-commercial research demo, dataset attribution, no Amazon branding, images hotlinked instead of copied, and a published takedown contact. The alternative with a clean licence is Amazon Berkeley Objects (CC BY 4.0, image files included, but no prices and no interactions **[V]**), which would mean synthetic prices and fully simulated behaviour.
2. **API host** (decide at the end of Stage 3 by measurement; section 10.4). This needs your own accounts, and some options need a card.
3. **Accent colour** (before Stage 3). The store name is decided: RecommendStore. The accent stays cobalt `#2b5cff` unless you choose another.
4. **The empty `Semantic Models` folder** in the project directory: tell me what it is for, or whether to remove it. I have not touched it.

---

## 3. Recommender systems in fifteen minutes, mapped to what you already know

You are new to recsys but not to its ingredients. Each concept below has a direct analogue in work you have already shipped.

| Recsys concept | What it means | Your existing analogue |
|---|---|---|
| **Implicit feedback** | We rarely have ratings; we have views, carts, purchases. A missing interaction is not a dislike. | Positive-unlabelled data |
| **Candidate retrieval** | Cheaply narrow 50,000 items to a few hundred | BM25 and dense retrieval in Legal-RAG |
| **Merging retrievers** | Combine several candidate lists | Reciprocal rank fusion, which you already use |
| **Ranking** | Score the few hundred with a richer, feature-based model | Cross-encoder reranking |
| **Re-ranking** | Adjust the final list for diversity, business rules, fairness | Post-retrieval filtering and deduplication |
| **Policy** | The full decision rule: context in, ordered list out, possibly randomised | An agent's action selection |
| **Propensity** | The probability that the policy showed this item at this position | Treatment-assignment probability in your Olist causal study |
| **Off-policy evaluation (OPE)** | Estimate how a new policy would have done using logs from an old one | Inverse-probability weighting and doubly robust estimation |
| **Contextual bandit** | Learn which action is best per context while still exploring | One-step RL; adaptive experimentation |
| **RL for recommendation** | Treat a session as a sequence; optimise long-run reward, not just the next click | Sequence modelling plus a reward signal |
| **Reward function** | What you tell the policy to maximise: clicks, purchases, revenue, discovery | The objective you would pick for an A/B test's primary metric |
| **Cold start** | New users and new items have no interactions | Zero-shot: fall back to content embeddings |
| **Position bias** | Items at the top get clicked more regardless of quality | A confounder you must model or randomise away |

**Two rules the field learned the hard way** **[V]**

1. **Simple, tuned baselines are hard to beat.** Of 18 neural top-n algorithms examined by Dacrema et al., only 7 could be reproduced with reasonable effort; tuned iALS and linear models such as EASE remain competitive. Always tune the baselines with the same budget as the new model.
2. **Evaluation details change the winner.** Random splits leak the future; sampled-negative metrics can reorder models; metric definitions differ between libraries. Use a global temporal split and rank against the full catalog.

---

## 4. The product: storefront specification

### 4.1 Pages

| Page | Contents |
|---|---|
| **Home** | Hero, department tiles, recommendation rails (section 4.2), recently viewed, deals |
| **Department / category listing** | Product grid, sticky filter-chip bar (price, brand, rating, sub-category, availability), sort (including a personalised "Recommended" order), result count, pagination or infinite scroll |
| **Search results** | Same grid, plus autocomplete, typo tolerance, and a zero-results state that shows recommendations |
| **Product page** | Image gallery, title, brand, price, rating and rating histogram, key features, description, specifications, reviews, add to cart, save to wishlist, similar items, bought-together bundle |
| **Cart** (drawer and full page) | Line items, quantity, subtotal, free-shipping progress, cross-sell, bundle offers, coupon field |
| **Wishlist** | Saved items, "more like your saved items", cheaper alternatives |
| **Checkout** | Address (prefilled demo data allowed), delivery option, "pay with demo wallet", last-minute add-ons, order review |
| **Order confirmation and order history** | Order summary, "next you might need" |
| **Account** | Profile, the event history we hold about you, a "reset my history" button |
| **Compare** | Side-by-side table for up to four products |
| **Lab** (section 4.3) | Everything a reviewer needs to inspect the ML |
| **About / Privacy / Data attribution** | What the project is, what is logged, dataset credits, takedown contact |

Also required: responsive layout from 360 px up, keyboard navigation, visible focus states, reduced-motion support, skeleton loaders, empty and error states, 404 page, light and dark themes.

### 4.2 Recommendation surfaces

Each surface is a named slot. The API takes the slot name and context and returns a ranked list plus the metadata needed to log it. Which policy fills a slot is configuration, not code.

| # | Surface | Trigger and context | Intent | Default policy family |
|---|---|---|---|---|
| 1 | Home: "Picked for you" | User history | Personalised discovery | Merged retrieval, LightGBM ranker, calibration + diversity |
| 2 | Home: "Because you viewed X" | Last viewed item | Continue a thread | Item-to-item (EASE / RP3beta / content) |
| 3 | Home: "Trending now" | Time, department | Social proof; cold-start fallback | Time-decayed popularity |
| 4 | Home: "New and noteworthy" | Item age | Give new items exposure | Content two-tower plus exploration boost |
| 5 | Listing: "Recommended" sort | Category, filters, user | Personalised ordering inside a filter | Ranker restricted to the filtered set |
| 6 | Product: "Similar items" | Anchor item | Substitutes | Text + image embedding neighbours blended with co-view weights; same category |
| 7 | Product: "Frequently bought together" | Anchor item | Complements, shown as a priced bundle | Co-purchase lift/PMI; force a different product type from the anchor |
| 8 | Add-to-cart confirmation: "Goes well with" | Item just added | Immediate attach | Complement model, top 3 |
| 9 | Cart: "Complete your cart" | Whole cart | Basket completion | Sum of co-purchase scores over cart items; sequence model on the cart |
| 10 | Cart: free-shipping filler | Cart total, threshold gap | Reach the threshold | Complement model filtered to the price gap |
| 11 | Cart / checkout: bundle offers | Cart | Clubbed offer with a discount | Bundle generator (section 7.5) |
| 12 | Checkout: last-minute add-ons | Cart | Low-price, high-attach items | Multi-task ranker on purchase probability with a price ceiling |
| 13 | Wishlist: "More like your saved items" | Wishlist | Substitutes and cheaper alternatives | Sequential model with the wishlist event appended |
| 14 | Order confirmation: "Next you might need" | Order just placed | Post-purchase follow-on | Sequential model; exclude what was bought |
| 15 | Search re-ranking | Query, user | Personalised relevance | Lexical + semantic retrieval, LightGBM ranker |
| 16 | Empty states (empty cart, zero results, 404) | Whatever is known | Recover the session | Trending plus personalised |

Every rail needs a title that honestly describes it, because the title is part of how users judge relevance.

### 4.3 The Lab

| Lab view | What it shows |
|---|---|
| **Policy switcher** | A global control: pick the policy (or reward preset) per surface. Persists for the session. |
| **Inspector overlay** | Toggle on any rail. Per item: which retrievers proposed it, ranker score, top feature contributions (LightGBM's built-in contribution output), re-rank adjustments, final position, logged propensity. |
| **Side-by-side** | The same user and context under two policies, with overlap and per-list metrics. |
| **Persona picker** | "Shop as" a curated set of real dataset users, a blank new user, or yourself. |
| **Leaderboard** | Offline metrics for every model, with confidence intervals and cold-start slices. |
| **Off-policy evaluation** | Estimated policy values with intervals, effective sample size, estimator agreement. |
| **Reward presets** | The same model family trained under different rewards; lists and metrics side by side. |
| **Experiments** | Live A/B and interleaving status; simulated A/A, power and peeking demonstrations. |
| **Simulator playground** | Run a policy against simulated shoppers and watch cumulative reward and regret. |
| **Model cards** | One per model. |
| **System health** | Latency, error rate, model versions, drift and propensity monitors. |
| **LLM mode** | Switch `off` / `light` / `full` for the session. |

---

## 5. Design system

### 5.1 What the three reference sites actually do **[M]**

Read from the live pages' computed styles on 2026-12-25.

| Token | bermudescitadel.com | apple.com/iphone | samsung.com/in |
|---|---|---|---|
| Typeface | Geist Variable | SF Pro Display / Text | SamsungOne / SamsungSharpSans |
| Ink colour | `#111117` | `#1d1d1f` | `#000000` |
| Page background | `#ffffff` | `#ffffff` | `#ffffff` |
| Tile / surface | `#f4f4f7`, tint `#e1e5f5` | `#f5f5f7`, `#e8e8ed` | `#f7f7f7` |
| Secondary text | `#3f4049`, `#6b6c76` | `#6e6e73` | `#717171` |
| Accent | `#2b5cff` | `#0071e3` | black buttons; `#2189ff` |
| Buttons | Pills (999 px radius) | Pills (980 px), 8 × 15 px padding | Black pill "Buy", outlined pill "Learn more" |
| Card radius | 16 to 22 px | 28 px | about 13 to 20 px |
| Shadows | 1 px hairline rings, no drop shadows | None | None |
| H1 | 46 px, weight 600, tracking −1.86 px | 64 px, weight 600 | 26 px, weight 700 |
| Body | 16 to 18 px, slight negative tracking | 17 px | 16 px |
| Content width | 1200 px | 1024 / 1260 px | Full width, 4-column grid |
| Grid gap | 8 to 24 px | 20 px | Clear gutters between tiles |

Samsung's listing is the closest reference for a catalog page: a results count, a sort control, a row of filter dropdown chips, then a four-column grid of grey tiles. Each tile holds the product image, name, colour swatches, storage chips, monthly and full price, struck-through MRP, a black "Buy" pill, an outlined "Learn more" pill, and a compare checkbox.

### 5.2 RecommendStore tokens **[D]**

| Token | Light | Dark |
|---|---|---|
| `--bg` | `#ffffff` | `#0b0b0f` |
| `--surface` (product tiles) | `#f5f5f7` | `#16161b` |
| `--surface-2` (hover, chips) | `#ececf1` | `#1f1f26` |
| `--ink` | `#111117` | `#f5f5f7` |
| `--ink-2` | `#3f4049` | `#b4b5be` |
| `--ink-3` | `#6b6c76` | `#8e8f99` |
| `--hairline` | `#e8e8ec` | `#2a2a32` |
| `--accent` | `#2b5cff` (changeable) | `#5b82ff` |
| `--sale` | `#c8321e` | `#ff6b57` |
| `--success` | `#0f7b4f` | `#3ecf8e` |

- **Type.** Geist for UI and headings, Geist Mono for prices in the Lab and for code. Weights 400, 500, 600 only. Headings use tight negative tracking (about −0.02 em at 32 px and up). Scale: 12, 14, 16, 18, 22, 28, 36, 48, 64.
- **Spacing.** 4 px base. Section padding 96 px desktop, 56 px mobile. Content width 1240 px.
- **Radius.** Tiles 24 px, inputs and chips 10 px, buttons fully round.
- **Elevation.** No drop shadows on cards. Use a 1 px hairline ring; reserve one soft shadow for popovers and the cart drawer.
- **Motion.** 150 to 250 ms, ease-out. Fade and 8 px rise on rail entry. Respect `prefers-reduced-motion`.

### 5.3 Product tile (the most repeated element) **[D]**

- Grid: 4 columns at 1280 px and up, 3 at 1024, 2 at 640, 2 narrow at 360. Gutter 24 px desktop, 12 px mobile. This is the "well separated" requirement: tiles never touch and each sits on its own surface.
- Tile: `--surface` background, 24 px radius, 20 px padding, no border.
- Image: square, `object-fit: contain`, with `mix-blend-mode: multiply` so white-background product photos blend into the grey tile.
- Text block: brand (12 px, `--ink-3`), title (clamped to 2 lines), rating with count, price (18 px, weight 600), struck-through list price when present.
- Actions: wishlist heart top right; "Add" pill appears on hover (always visible on touch).
- Badges, top left, at most one: Deal, New, Bundle.
- In Lab mode a small "why?" chip appears bottom left.

### 5.4 Design quality gates

Lighthouse performance and accessibility of 90 or more on home, listing and product pages; no layout shift from images (reserve aspect ratio); WCAG AA contrast on every text token pair; visual regression screenshots for six key pages in CI.

---

## 6. Data strategy

### 6.1 The constraint **[V]**

| Need | Datasets that provide it | What they lack |
|---|---|---|
| Displayable catalog (title, image, price, category) | Amazon Reviews 2023 / 2018, H&M, Flipkart Products (20k), Amazon Berkeley Objects | View and cart events, sessions |
| Multi-event behaviour (view, cart, purchase) | REES46, OTTO, RetailRocket, Taobao, MerRec | Titles and images (IDs are anonymised) |
| Logged propensities for OPE | Open Bandit Dataset | A usable catalog (80 items, hashed features) |

No dataset gives all three. The plan therefore runs **three tracks** and is explicit about which claims come from which.

### 6.2 Track A: the store (Amazon Reviews 2023)

**Source facts** **[V]**: 571.5M reviews, 54.5M users, 48.2M items, 33 categories, May 1996 to September 2023. Metadata has title, images (thumb, large, hi-res URLs), price, categories, description, features, store, a details dictionary, average rating and rating count. Interactions are reviews only: rating, text, millisecond timestamp, verified-purchase flag. Official 5-core subsets exist per category.

**Measured facts** **[M]**

- `bought_together` is null in every one of 1,505,616 rows checked across 16 categories. It cannot power "frequently bought together".
- Price is present for only about a third to a half of items, depending on category. Requiring a price roughly halves the catalog.
- Hi-res images are present for 82% to 91% of items; 106 of 106 sampled image URLs returned HTTP 200.
- All_Beauty, Amazon_Fashion and Health_and_Personal_Care have no category taxonomy and very few prices. Avoid them.

**Photo requirement (your decision, 2026-12-25).** Every product in the store must have a photo. Amazon Reviews 2023 meets this without any change of dataset: build rule 1 below drops any item lacking a hi-res image, which removes roughly 9% to 18% of items depending on department. For reference, these are the photo options that were checked **[V]**:

| Dataset | Photos | Price | Behaviour data | Licence | Verdict |
|---|---|---|---|---|---|
| **Amazon Reviews 2023** (chosen) | Image URLs at three sizes | Partial | Reviews with timestamps | None stated | Only option with photos, prices and real user histories at scale |
| Amazon Berkeley Objects | 398,212 image files | None | None | CC BY 4.0 | Clean licence, but prices and all behaviour would be synthetic |
| H&M (Kaggle) | Image files (not for every article) | In transactions | Purchases only | Non-commercial and academic use only | Fashion only; contradicts the multi-category choice |
| Flipkart Products | Image URLs (11 of 12 sampled loaded) | Yes | None | CC BY-SA 4.0 | Only 20,000 products from a 2017 crawl; no behaviour |
| ESCI with the SQID add-on | Image URLs for about 156,500 US products | Via the ESCI-S add-on | Search relevance labels only | Apache-2.0 / MIT | Useful later for search ranking, not as the catalog |
| Amazon-M2 | None; items are ASINs, so photos might be joined from another Amazon set (not verified) | Yes | Anonymous sessions | Apache 2.0 per the paper | Would need an unverified join |
| REES46, OTTO, RetailRocket | None, and none can be added: item IDs are anonymised | Varies | Rich multi-event logs | Varies | Benchmark only (section 6.3) |

**Departments** **[D]**, using official category names. Counts are official; the last two columns are measured on the first 100,000 metadata rows (full file for Video_Games).

| Store department | Amazon category | 5-core items | Price present | Hi-res image |
|---|---|---|---|---|
| Electronics | Electronics | 368.2K | 41.8% | 83.9% |
| Phones and accessories | Cell_Phones_and_Accessories | 111.5K | 33.2% | 88.9% |
| Home and kitchen | Home_and_Kitchen | 763.6K | 50.1% | 90.7% |
| Beauty | Beauty_and_Personal_Care | 207.6K | 49.0% | 86.2% |
| Sports and outdoors | Sports_and_Outdoors | 156.2K | 45.6% | 87.4% |
| Toys and games | Toys_and_Games | 162.0K | 56.3% | 86.2% |
| Video games | Video_Games | 25.6K | 45.1% | 82.3% |
| Office | Office_Products | 77.6K | 49.8% | 85.9% |

**Catalog build rules** **[D]**

1. Keep an item only if it has a title, a price, a hi-res image, and a non-empty category path.
2. Target about 6,000 items per department, about 48,000 in total.
3. Within a department, take about 70% from the most-interacted items and sample 30% from the rest, so there is a genuine long tail and a cold-start slice. Record the sampling rule in the data card: it is a selection bias and must be stated.
4. Keep interactions only for kept items; keep users with at least 5 interactions inside the slice; iterate to a stable core.
5. Build a clean three-level category tree from the dataset's category paths.
6. De-duplicate near-identical listings by `parent_asin`, the key the metadata uses **[V]**.

**Things to verify in Stage 1 before relying on them** **[U]**

- That `user_id` is shared across category files. If it is not, there is no cross-department personalisation and the department list must be rethought.
- The interaction count of the final slice (my estimate is 1 to 3 million).
- How sequential the data is. Several popular datasets have weak sequential structure **[V]**; run the shuffle test from Klenitskiy et al. before investing in sequence models.
- Whether Amazon Reviews 2018 `also_buy` / `also_view` fields (20% to 53% populated in three measured categories **[M]**) overlap with the 2023 item IDs enough to use as a second complement signal.

**How reviews stand in for behaviour** **[D]**. A review is treated as a purchase event at the review timestamp. This is an approximation: the review date is not the purchase date, and non-reviewers are invisible. Reviews by the same user within a short window (start with the same day; tune) are treated as one basket for co-purchase mining. Both approximations go in the data card.

**Images.** Use the `large` URL on tiles and `hi_res` on product pages, hotlinked from the dataset's URLs with plain image tags (no Vercel image optimisation, whose free tier stops at 5,000 transformations a month **[V]**), lazy-loaded, with a placeholder on error and a nightly link checker. See decision 1 in section 2.3.

**Fitting the data on your disk** **[D]**. Raw files for the large categories are too big for 21 GB free. A Colab notebook streams each official file, filters to the kept items, and writes compact Parquet to Google Drive; only the filtered slice (my estimate: 1 to 2 GB) comes down to your machine.

### 6.3 Track B: benchmark logs for multi-event and sequential models

| Dataset | Used for | Key facts [V] | Licence [V] |
|---|---|---|---|
| **RetailRocket** | The standard benchmark for SQN-style RL; small enough for your GPU | 2,756,101 events: 2,664,312 views, 69,332 add-to-carts, 22,457 transactions; 1,407,580 visitors | CC BY-NC-SA 4.0 |
| **REES46 multi-category store** | Multi-task ranker (view to cart to purchase); calibrating the simulator's funnel | view / cart / remove_from_cart / purchase, with user, session, brand, category and price; Oct 2019 to Apr 2020; 14.7 GB on Kaggle | Free to use with attribution, per the dataset card |
| **OTTO** (optional, Colab) | Scale test for session models | 12.9M sessions, 1.86M items, 216.7M events (clicks, carts, orders) | CC BY 4.0 |
| **Open Bandit Dataset** | Off-policy evaluation on real logs with true propensities | About 26M rows, 7 days, two logging policies (uniform random and Bernoulli Thompson sampling), campaigns of 80 / 34 / 46 items, 3 positions | CC BY 4.0; described by the paper as for non-commercial research |

Use one month of REES46 (or its much smaller electronics-store sibling) rather than all seven, for disk reasons. Results from Track B appear in the Lab's leaderboard as benchmark results; these models are not served in the store, because their item IDs are anonymous.

### 6.4 Track C: the simulator (the bridge)

The store needs view, cart and purchase events with exact propensities, in volume, on the Track A catalog. Demo visitors will never supply that. The simulator does (section 8.4). Everything trained on simulated logs is labelled as such in the UI and the write-up.

### 6.5 Splits and leakage rules (apply to every track)

1. **Global temporal split.** Train before T1, validate between T1 and T2, test after T2. One cut for all users.
2. Item statistics, popularity counts, co-occurrence tables and embeddings trained on interactions are computed **only from the training period** when evaluating.
3. Hyperparameters are tuned on validation only. The test period is read once per model per release.
4. The catalog shown in the store may use all data; the numbers in the leaderboard may not.
5. Each processed dataset has a manifest: source URL, file hashes, filter rules, row counts before and after each step, split timestamps.

---

## 7. Model zoo

### 7.1 One interface

Every recommender, however it is built, is exposed as a **policy**:

```
policy(context) -> slate of items, with per-position propensities and a trace
```

A policy is assembled from configuration:

```
retrievers  ->  merge  ->  ranker  ->  re-rankers  ->  exploration layer  ->  slate
```

- **Retrievers** each return a few hundred candidates with scores.
- **Merge** unions and de-duplicates them (reciprocal rank fusion as the default).
- **Ranker** scores candidates with features. Optional; simple policies skip it.
- **Re-rankers** apply diversity, calibration and business rules.
- **Exploration layer** makes the final selection stochastic in a known way and returns exact propensities. Default: Plackett-Luce sampling over ranker scores with a temperature, mixed with a small uniform floor so every candidate has non-zero probability **[D]**.

A policy is a YAML entry in a registry, so adding or switching one never touches application code.

### 7.2 Why most models are cheap to serve **[D]**

Almost every model reduces to one of three artifacts, which is what lets the live demo fit a small host:

| Artifact | Models that produce it | Serving cost |
|---|---|---|
| **Item-to-item top-K table** (for each item, its K best neighbours and weights) | Co-purchase, ItemKNN, RP3beta, EASE, SLIM, content neighbours | A sparse lookup; about 30 MB per model at 50k items and K = 100 |
| **Item embedding matrix** | iALS, BPR, Mult-VAE decoder, LightGCN, two-tower, SASRec, GRU4Rec | A dot product or FAISS search; 13 MB at 64 dims, 77 MB at 384 dims |
| **Small encoder exported to ONNX** | SASRec / GRU4Rec history encoder, two-tower user tower, neural ranker | One CPU forward pass per request |

A user who has just clicked something gets updated recommendations immediately, because the user representation is computed at request time from their recent events, not looked up from a stale table.

### 7.3 The models

"Scratch" means implemented by you in PyTorch or NumPy, which is where the portfolio credibility comes from. "Library" means a maintained package is used and cross-checked. Difficulty is my estimate at about 50k items and 1 to 3M interactions.

**Stage: retrieval**

| # | Model | Idea | Build | Difficulty | Paper |
|---|---|---|---|---|---|
| 1 | Random | Uniform over the catalog. The exploration baseline and the OPE reference. | Scratch | Trivial | n/a |
| 2 | Most popular | Count interactions | Scratch | Trivial | Ji et al., SIGIR 2020 |
| 3 | Trending | Exponential time decay on counts | Scratch | Trivial | Ji et al., SIGIR 2020 |
| 4 | Popular in category | Popularity conditioned on department | Scratch | Trivial | n/a |
| 5 | Co-purchase lift / PMI | Items bought together more than chance; minimum support | Scratch | Trivial | Linden et al., 2003 |
| 6 | ItemKNN (BM25-weighted) | Similarity between item interaction vectors | Library (`implicit`) | Easy | Sarwar et al., WWW 2001 |
| 7 | RP3beta | Three-step random walk with a popularity penalty | Scratch | Easy | Christoffel et al., RecSys 2015 |
| 8 | EASE | Closed-form linear item-item model | Scratch | Easy, memory-bound | Steck, WWW 2019 |
| 9 | iALS (tuned) | Confidence-weighted matrix factorisation | Library (`implicit`) | Easy | Hu et al., ICDM 2008; Rendle et al., 2021 |
| 10 | BPR-MF | Pairwise ranking loss | Library (`implicit`) | Easy | Rendle et al., UAI 2009 |
| 11 | Mult-VAE | Variational autoencoder over the user's item vector | Scratch | Moderate | Liang et al., WWW 2018 |
| 12 | LightGCN | Embedding propagation on the user-item graph | Scratch (or PyG) | Moderate | He et al., SIGIR 2020 |
| 13 | GRU4Rec | GRU over the session | Scratch, checked against the official implementation | Moderate | Hidasi et al., ICLR 2016 |
| 14 | SASRec | Causal Transformer over history; full cross-entropy, sampled softmax, or gBCE | Scratch | Moderate | Kang & McAuley, ICDM 2018; Petrov & Macdonald, RecSys 2023 |
| 15 | Text-embedding neighbours | Sentence embeddings of title and description | Library (`sentence-transformers`) | Easy | Reimers & Gurevych, EMNLP 2019 |
| 16 | Image-embedding neighbours | CLIP embeddings of product images | Library (`open_clip`) | Easy | Radford et al., 2021 |
| 17 | Two-tower | User and item towers, in-batch softmax with logQ correction; content features in the item tower for cold start | Scratch | Moderate | Yi et al., RecSys 2019 |

**EASE memory note** **[D]**: a dense 50,000 × 50,000 float32 matrix is 10 GB. Fit EASE per department or on the top 20,000 items (1.6 GB), then keep only the top-K neighbours.

**Stage: ranking**

| # | Model | Idea | Build | Difficulty | Paper |
|---|---|---|---|---|---|
| 18 | LightGBM LambdaMART | Boosted trees with a ranking objective over merged candidates | Library (`lightgbm`) | Easy to train; hard part is leak-free features | Burges, 2010 |
| 19 | Multi-task neural ranker | Click, cart and purchase heads; ESMM-style probability chain on an MMoE shared bottom, DCN-V2 cross layers | Scratch | Moderate to hard | Ma et al., SIGIR 2018; Ma et al., KDD 2018; Wang et al., WWW 2021 |

Ranker features **[D]**: retriever scores and ranks; user-item affinity (category, brand, price band); item statistics (popularity, rating, age); context (surface, position in session, cart value); cross features. Model 19 needs multi-event labels, so it is trained on REES46 for the benchmark and on simulated logs for the store.

**Stage: re-ranking**

| # | Method | Purpose | Paper |
|---|---|---|---|
| 20 | MMR | Trade relevance against similarity to already-chosen items | Carbonell & Goldstein, SIGIR 1998 |
| 21 | DPP | Choose a diverse, high-quality set | Chen et al., NeurIPS 2018 |
| 22 | Calibration | Match the list's category mix to the user's history | Steck, RecSys 2018 |
| 23 | Business rules | In stock, not already in cart or bought, price ceiling, margin weighting, at most N per brand | n/a |
| 24 | Exposure constraint | Cap how much exposure the head of the catalog gets | Singh & Joachims, KDD 2018 |

All are scratch implementations and all are small.

**Exhibits (included to show judgement, not because they win)** **[V]**

| Model | Why it is an exhibit |
|---|---|
| NeuMF | A tuned dot product beats its learned similarity (Rendle et al., 2020) |
| BERT4Rec | Matches its claims only with far longer training; SASRec with the same loss is better and faster (Petrov & Macdonald, 2022; Klenitskiy & Vasilev, 2023) |
| SR-GNN | Session-GNN gains are in doubt under identical evaluation (Shehzad & Jannach, ECIR 2024; abstract only read) |

Build one of these, at most, and present it with the replication literature.

### 7.4 Libraries to depend on, and to avoid **[V]**

| Use | Package | Latest | Note |
|---|---|---|---|
| ALS, BPR, ItemKNN | `implicit` | 0.7.3 (2026-05-08) | Windows wheels available |
| Reference implementations and metric cross-check | `rectools` | 0.19.0 (2026-06-13) | Needs Python < 3.14 |
| Ranker | `lightgbm` | 4.7.0 (2026-07-18) | |
| Vector search | `faiss-cpu` | 1.16.1 (2026-12-04) | `faiss-gpu` is Linux only |
| Text embeddings | `sentence-transformers` | 6.3.0 (2026-11-11) | |
| Image embeddings | `open_clip` | 4.3.0 (2026-12-09) | |
| Graph layers (optional) | `torch-geometric` | 2.8.1 (2026-10-12) | |
| Sanity oracle, separate environment | RecBole | 1.2.1 (2025-02-24) | No release in 22 months; compatibility with current PyTorch unverified **[U]** |

**Do not build on** (abandoned, dormant, or wrong fit): LightFM (last commit 2023), Spotlight (2020), NVIDIA Merlin / Transformers4Rec (no release since January 2024), Elliot, RecPack (also AGPL), TensorFlow Recommenders, TorchRec (Linux only, built for sharded embedding tables), Surprise (explicit ratings only).

### 7.5 Cart, complements and bundles

This is the feature you described first, so it gets its own design **[D]**.

1. **Substitutes versus complements.** "Similar items" should be things you would buy *instead* (same product type). "Bought together" should be things you buy *as well* (different product type). Enforce this with the category tree: complements must differ from the anchor at the product-type level. This is the idea behind McAuley et al. (KDD 2015) and P-Companion (CIKM 2020).
2. **Complement score.** Lift or PMI from baskets, with a minimum-support threshold so rare coincidences do not surface, blended with an embedding trained on same-basket item pairs.
3. **Cart context.** Score a candidate against the whole cart, not one item: sum complement scores over cart lines, remove anything already in the cart, penalise duplicates of a product type already covered.
4. **Bundle generation.** For an anchor item, pick the two or three highest-scoring complements of distinct product types, subject to a combined-price ceiling relative to the anchor. Show it as one card with a combined price.
5. **Bundle discount.** The discount is a business rule you define (for example, a fixed percentage off the add-ons). It is synthetic and is labelled as demo pricing. A bandit later learns which discount level maximises expected revenue per impression in the simulator (section 8.2).
6. **Evaluation.** Hold out the last basket per user and measure whether the removed item is recovered. The intent-annotated Amazon bundle sets of Sun et al. (SIGIR 2022; about 1,750 to 1,900 bundles per domain **[V]**) are an external check; they are small and for evaluation only.

Next-basket work is mostly repeat purchase **[V]**; for consumable departments (beauty, office), include a simple personal-frequency baseline.

---

## 8. Bandits, reinforcement learning, reward presets, simulator

### 8.1 Honest framing

- **Bandits and off-policy evaluation are fully feasible** on your hardware and worth doing thoroughly. The maths is small and the data is public.
- **RL is feasible to build but hard to defend as "better".** Silva et al. (ICML 2024) show the RL term in SQN-style models acts as an auxiliary loss rather than learning a better policy. Rajapakse and Jannach (SIGIR 2025) reproduce the SQN numbers and then show a properly tuned GRU4Rec beats them (for example hit rate at 20 of 0.713 against 0.643 on YooChoose clicks) **[V]**.
- So the claim this project makes is: *different reward functions produce measurably different policies, and here is how to evaluate them without fooling yourself.* That is a stronger portfolio statement than an unreplicable win.

### 8.2 The track, easiest to hardest

| # | Policy | Data | How it is evaluated |
|---|---|---|---|
| B1 | **Stochastic logging policies**: epsilon-greedy and softmax over a popularity or ItemKNN ranker; Bernoulli Thompson sampling | Simulator; Open Bandit Dataset | Replay on the uniform-random logs of the Open Bandit Dataset; compare against the logged Thompson policy |
| B2 | **LinUCB and linear Thompson sampling** over the top-K candidates from the two-tower retriever | Simulator; Open Bandit Dataset | Cumulative regret in the simulator; IPS, SNIPS and doubly robust estimates with bootstrap intervals |
| B3 | **Neural-linear bandit**: frozen two-tower embeddings with a Bayesian linear head | Simulator | Regret against B2 |
| B4 | **Policy-selection bandit**: Thompson sampling or Exp3 choosing *which recommender* serves each request | Simulator and live traffic | Regret against the best single policy. With only a handful of arms, this is the one bandit that can visibly learn from a trickle of real visitors. |
| B5 | **Bundle-discount bandit**: choose a discount level per bundle impression | Simulator | Revenue per impression against fixed discounts |
| R1 | **Off-policy policy gradient**: IPS and doubly robust gradient for a softmax policy, then the Top-K correction of Chen et al. (WSDM 2019) | Simulator logs with exact propensities; Open Bandit Dataset | Estimators validated against simulator truth first, then OPE on real logs; report effective sample size |
| R2 | **SQN-style sequential model with reward presets**: a GRU or SASRec backbone with a Q-head | RetailRocket for the benchmark; simulated logs for the store | Next-item hit rate and NDCG split by click and purchase, against a tuned GRU4Rec, plus coverage, diversity, popularity and mean price per preset |
| R3 | **Offline RL**: discrete CQL or BCQ | Simulator logs with a quit mechanism | True simulator return against fitted-Q and OPE estimates and against behaviour cloning; show the failure cases |
| R4 | **Return-conditioned Decision Transformer** (stretch) | Same as R3 | Same |

Implementation notes **[V]**: write the estimators and environments yourself. The two reference OPE libraries (Open Bandit Pipeline, SCOPE-RL) have been unmaintained since 2023; RecSim and RecSim NG are archived; RL4RS pins Python 3.6. Maintained options for cross-checking are Vowpal Wabbit 9.11.9, `contextualbandits` 0.3.33 (needs a C compiler), `river` 0.27.0 and TorchRL 0.15.0. d3rlpy 2.8.1 has discrete CQL, BCQ and Decision Transformer but has not released since March 2025, pins `gymnasium==1.0.0`, and has an open report of code execution when loading model files, so use it in an isolated environment and never load untrusted files.

### 8.3 Reward presets

The same backbone is trained under different rewards and exposed in the Lab as named presets **[D]**.

| Preset | Reward per step | Expected visible effect |
|---|---|---|
| **Engagement** | Click = 1 | Popular, eye-catching items; low diversity |
| **Conversion** | Click = 1, cart = 3, purchase = 5 (ratios swept) | Shifts toward items that close |
| **Revenue** | Purchase × price (optionally × a synthetic margin, labelled as synthetic) | Shifts toward higher-priced items |
| **Discovery** | Conversion reward plus a bonus for novelty and long-tail items | Wider catalog coverage, lower popularity |
| **Balanced** | Weighted sum of the above | In between; weights adjustable with a slider |
| **Constrained** | Maximise revenue subject to a diversity floor (Lagrangian) | Revenue-leaning but not collapsed |

Precedents **[V]**: the SQN paper sweeps the purchase-to-click reward ratio; SMORL (Stamenkovic et al., WSDM 2022) adds diversity and novelty heads to the same backbone and is the closest published template.

Presets only differ visibly if the reward signals disagree in the data. Each preset is therefore shown with its measured metrics beside the lists (purchase hit rate, coverage, intra-list diversity, mean popularity rank, mean price), so the difference is a number, not an impression. The Lab also carries a short note on unintended consequences (click-only rewards drifting toward clickbait and homogenisation), with guardrail metrics for every preset.

### 8.4 The simulator

A Gymnasium environment you write (Gymnasium 1.4.0 **[V]**), because no maintained simulator fits.

| Component | Design |
|---|---|
| **Ground-truth preference model** | Fitted on all Track A data, with a *different* architecture from any served policy (for example a hybrid of matrix factorisation and content features). Policies never see it. |
| **Debiasing** | Fit with inverse-propensity or popularity correction so the simulator does not simply replay exposure bias (Huang et al., RecSys 2020). |
| **Response model** | Click = examination(position) × relevance. Then cart given click, purchase given cart, with a price-sensitivity term. Funnel rates calibrated to REES46 statistics. |
| **Session dynamics** | A patience budget and a boredom term (repeated near-duplicates reduce patience) so long-horizon reward differs from next-click reward. |
| **User population** | Sampled from real user histories plus synthetic cold-start users. |
| **Logging** | Every simulated impression is written in exactly the production event schema, with exact propensities. |

**Rules that keep it honest** **[V]** (the circularity risk is documented by Deffayet et al., 2022)

1. Never evaluate a policy with the same model that trained it.
2. Report every result over several seeds and several deliberately misspecified simulators (wrong position-bias curve, added noise, shifted price sensitivity). A ranking of policies that flips under small perturbations is a finding to publish, not to hide.
3. Use the simulator first as a test bench for the estimators: generate logs with a known stochastic policy and confirm IPS, SNIPS and doubly robust estimates recover the true value.
4. Label everything trained or measured on simulated data, in the UI and in the write-up.

---

## 9. Evaluation and experimentation

### 9.1 Offline protocol **[V]**

1. Global temporal split (section 6.5).
2. Rank against the full catalog. No sampled negatives. Exclude already-seen items where the surface would.
3. Metrics: Recall@K, NDCG@K, MRR, HitRate@K for K in {10, 20, 50}, with bootstrap confidence intervals.
4. Beyond accuracy: catalog coverage, novelty, intra-list diversity, serendipity, average popularity of recommended items.
5. Slices: cold users, cold items (first seen after T1), head / torso / tail items, per department.
6. Same tuning budget for every model, on validation only.
7. Cross-check your metric code against RecTools on one model, because metric definitions differ between libraries.
8. Surface-specific evaluation: basket-completion hold-out for cart surfaces; same-category precision for "similar items".

The evaluation harness is built **before** the models (Stage 2). A model that cannot be scored by the harness does not enter the zoo.

### 9.2 Off-policy evaluation

| Estimator | When to use | Paper |
|---|---|---|
| Replay | Logs from a uniform random policy | Li et al., WSDM 2011 |
| IPS | Any stochastic logging policy with known propensities | Strehl et al., 2010 |
| SNIPS | Default; lower variance than IPS | Swaminathan & Joachims, 2015 |
| Direct method | When a reward model is trustworthy | Dudík et al., ICML 2011 |
| Doubly robust | Default alongside SNIPS | Dudík et al., ICML 2011 |
| Switch-DR | Large importance weights | Wang et al., ICML 2017 |
| MIPS | Large action spaces, using item embeddings | Saito & Joachims, ICML 2022 |
| Position-based / cascade estimators for slates | Ranked lists | Li et al., 2018; Kiyohara et al., WSDM 2022 |

Always report effective sample size and intervals. If the estimators disagree, say so; disagreement is information.

### 9.3 Online experimentation

Your Olist project already covers experiment design (design effect, CUPED, sample-ratio runbook). RecommendStore turns that into running code.

- **Assignment.** Deterministic hash of visitor ID and experiment ID into buckets. Exposure events logged.
- **A/B analysis.** Sample-ratio mismatch check, CUPED variance reduction, sequential testing with always-valid inference (Johari et al.).
- **Interleaving.** Team-draft interleaving (Radlinski et al., CIKM 2008) for comparing two rankers within one list; far more sensitive than A/B at low traffic.
- **Honesty about traffic** **[D]**. Detecting a click-through change from 3.0% to 3.6% needs about 13,000 users per arm by the usual rule of thumb. A portfolio site will not get that. So the framework is demonstrated on simulated traffic where the true effect is known: an A/A test that holds its false-positive rate, power curves for A/B against interleaving, a peeking demonstration where naive p-values inflate and the sequential test does not, and a sample-ratio alarm. Results from real visitors are shown as illustrative only.
- **Position bias.** Occasionally swap adjacent items in the top-K, flag the impression, estimate an examination curve, and weight clicks by its inverse in training and evaluation (Joachims et al., WSDM 2017).

---

## 10. System architecture

### 10.1 Components

```mermaid
flowchart LR
  subgraph Client
    WEB[Next.js storefront and Lab]
  end
  subgraph Online
    API[FastAPI gateway]
    ENG[Recommender engine in process]
    PG[(Postgres)]
    KV[(Valkey cache)]
  end
  subgraph Stream
    BUS[Event bus]
    WRK[Stream worker]
  end
  subgraph Offline
    LAKE[(Parquet event lake)]
    FEAT[Feature pipelines]
    TRAIN[Training jobs]
    EVAL[Evaluation and OPE gate]
    REG[Model registry]
  end
  subgraph Observe
    MON[Metrics, logs, drift]
  end
  WEB -->|REST| API
  API --> ENG
  API --> PG
  ENG --> KV
  API -->|events| BUS
  BUS --> WRK
  WRK --> LAKE
  WRK --> KV
  LAKE --> FEAT --> TRAIN --> EVAL --> REG
  REG -->|artifacts| ENG
  API --> MON
  TRAIN --> MON
```

### 10.2 One recommendation request

```mermaid
sequenceDiagram
  participant W as Web
  participant A as API
  participant E as Engine
  participant D as Postgres
  W->>A: GET recommendations for a surface
  A->>A: resolve visitor, experiment bucket, policy
  A->>D: read recent events and cart
  A->>E: context
  E->>E: retrieve candidates from each retriever
  E->>E: merge, rank, re-rank
  E->>E: sample slate, compute propensities
  E-->>A: slate with trace
  A->>D: write impression event
  A-->>W: items, request id, trace if Lab mode
  W->>A: later, click or cart or purchase with request id
  A->>D: write outcome event
```

### 10.3 Two deployment profiles, one codebase

| Concern | **Live profile** ($0) | **Local profile** (Docker Compose) |
|---|---|---|
| Frontend | Vercel Hobby | Next.js dev server |
| API + engine | One small container (section 10.4) | Same image |
| Database | Neon Free Postgres | PostgreSQL 18 container |
| Cache | In-process, state persisted to Postgres | Valkey 9 |
| Events | Written straight to Postgres by a background task | Kafka 4.4 (single KRaft node), a stream worker, Parquet lake |
| Features | Computed in-process from recent events | Feast with an online store |
| Model artifacts | Baked into the image or pulled from a public Hugging Face Hub repo at start | MLflow registry with aliases |
| Retraining | Scheduled GitHub Actions job for cheap models; heavy models trained offline and published | Dagster |
| Monitoring | Grafana Cloud Free, Sentry | Prometheus, Grafana, OpenTelemetry, Evidently |
| Experiments | Hash bucketing in the gateway | Same, plus simulated traffic |

The difference is hidden behind three small interfaces (`EventSink`, `FeatureProvider`, `ArtifactSource`), each with a live and a local implementation. The recommender engine and the API are identical in both.

### 10.4 Where the API runs for $0 **[V]**

| Option | Free allowance | Sleep behaviour | Card | Assessment [D] |
|---|---|---|---|---|
| **Google Cloud Run** | 180,000 vCPU-seconds, 360,000 GiB-seconds, 2M requests per month; memory configurable (default 512 MiB) | Scales to zero; billed per request | Unverified **[U]** | Best fit if a card is acceptable: memory is not capped at 512 MB and demo traffic stays far inside the allowance. Cold-start time to be measured. |
| **Render free web service** | 512 MB RAM, 0.1 CPU, 750 instance-hours per month | Spins down after 15 minutes idle; about 1 minute to wake | Not required | No card, and you already deploy here. Tight memory and a slow first load. |
| **Oracle Always Free** | ARM VM equivalent to 2 OCPU / 12 GB | Always on; idle instances can be reclaimed | Unverified **[U]** | Most capable; could host API, Postgres and Valkey together. Sign-up friction and reclamation risk. |
| Koyeb free | 512 MB, 0.1 vCPU | Scales to zero after 1 hour | Required | Pricing page and docs disagree on whether free compute still exists |
| Railway free | $5 usage credit per month, 0.5 GB | Sleeps after 5 to 10 minutes | Not required | Workable fallback |
| Hugging Face Spaces | 2 vCPU / 16 GB CPU Basic | Sleeps after 48 hours | **PRO ($9/month) now required to create Docker Spaces** | Not $0. Whether your older free Spaces are grandfathered is unverified **[U]**. |
| Fly.io | No classic free tier | n/a | Needed | Not $0 without the card allowance |

**Plan** **[D]**: build the serving image to fit 512 MB so any option works. Deploy the walking skeleton at the end of Stage 3, measure cold start and memory on the top two candidates, then choose.

Other live services **[V]**: Vercel Hobby allows 100 GB transfer and 1M function invocations a month, for personal non-commercial use. Neon Free gives 1 GB per project and suspends after 5 minutes idle, so the first query after a pause is slow. GitHub Actions is free on public repositories. Grafana Cloud Free gives 10k metric series and 50 GB of logs with 14-day retention. Sentry's free plan gives 5k errors a month.

### 10.5 Budgets **[D]**

| Budget | Target |
|---|---|
| Serving process memory | Under 450 MB resident with the default policy set loaded |
| Recommendation latency (warm) | p95 under 150 ms server-side for a 20-item slate |
| Search latency (warm) | p95 under 200 ms |
| Database size on Neon | Under 800 MB; events older than 30 days exported to Parquet and pruned |
| Product page load | Largest contentful paint under 2.5 s on a mid-range phone |

Memory arithmetic: a flat float32 index of 50k items is 13 MB at 64 dimensions and 77 MB at 384. The Python, FastAPI, NumPy, FAISS and ONNX Runtime baseline is probably 150 to 300 MB (estimate; measure in Stage 3). Importing PyTorch would add several hundred MB, which is why the serving image never does.

### 10.6 Security and privacy

- Anonymous visitor ID in an http-only cookie; optional account with a password hashed with Argon2. No other personal data is required.
- The demo checkout has no card fields. Address fields accept and prefill fake data.
- A privacy page states exactly what is logged. A "reset my history" control deletes a visitor's events.
- Rate limiting per visitor and per IP; request validation with Pydantic; database access only through the ORM; CORS limited to the frontend origin; secrets only in environment variables; dependency scanning in CI.
- Bot and internal-traffic flag on every event so crawlers do not pollute training data.
- In `full` LLM mode, product text is untrusted input to the model (prompt-injection surface), and visitor-supplied API keys are never stored server-side.

---

## 11. Data model, event log, API

### 11.1 Relational tables (Postgres)

| Table | Key columns |
|---|---|
| `items` | id, parent_asin, title, brand, department, category_path, price, list_price, rating_avg, rating_count, image_large, image_hires, features, description, details (JSON), first_seen_at, is_active |
| `categories` | id, parent_id, name, level, path |
| `reviews` | id, item_id, dataset_user_id, rating, title, text, created_at, verified |
| `users` | id, kind (anonymous / account / persona), email (nullable), password_hash (nullable), dataset_user_id (nullable), created_at |
| `carts`, `cart_lines` | cart per user; item, quantity, added_at, source_request_id |
| `wishlist_items` | user, item, added_at, source_request_id |
| `orders`, `order_lines` | order per user; item, quantity, unit_price, bundle_id (nullable), discount |
| `bundles`, `bundle_items` | generated bundles with a combined price and discount rule |
| `policies` | id, name, config (JSON), version, status |
| `experiments`, `assignments` | experiment definition, variants, traffic split; visitor to variant |
| `bandit_state` | policy, arm, posterior parameters, updated_at |
| `events_impression`, `events_outcome` | section 11.2 |

`source_request_id` on carts, wishlists and orders is what lets a purchase be attributed to the recommendation that caused it.

### 11.2 Event log (designed on day one; cannot be retrofitted)

**Impression event, one per recommendation request**

| Field | Purpose |
|---|---|
| `request_id`, `timestamp`, `visitor_id`, `session_id` | Identity and join key |
| `surface`, `page_type`, `anchor_item_id`, `cart_snapshot` | Context |
| `experiment_id`, `variant`, `interleave_teams` | Experiment analysis |
| `policy_id`, `policy_version`, `reward_preset`, `exploration_params`, `rng_seed` | Reproducing the decision |
| `context_snapshot` | The exact features used (or a versioned feature key) and recent-history item IDs |
| `candidates` | Item IDs with retriever scores and retriever versions |
| `slate` | Ordered item IDs with position, ranker score and **propensity** per position |
| `price_shown`, `in_stock` per item | What the shopper actually saw |
| `position_randomized` | Flag for position-bias interventions |
| `is_bot`, `is_internal`, `is_simulated` | Filtering |

**Outcome event, joined by `request_id` and position**

`event_type` (seen-in-viewport, click, add-to-cart, wishlist, purchase, remove, dwell-end), `item_id`, `timestamp`, `dwell_ms`, `quantity`, `revenue`.

**Rules** **[V]**

1. Never serve a fully deterministic policy. There is always a logged exploration floor, otherwise off-policy evaluation has no support.
2. Log the propensity at decision time. Never reconstruct it afterwards.
3. Log seen-in-viewport. Without it, "not examined" and "examined and skipped" are indistinguishable.
4. Logs are append-only, and every policy artifact is kept so probabilities can be recomputed.

On the live profile the full `candidates` list is stored for a sample of requests only, to stay inside the 1 GB database; the retriever versions and seed are always stored so the list can be regenerated **[D]**.

### 11.3 API surface (REST, versioned under `/v1`)

| Group | Endpoints |
|---|---|
| Catalog | list and filter items, item detail, category tree, reviews for an item |
| Search | search with filters and sort, autocomplete |
| Session | current visitor, sign up, sign in, sign out, switch persona, reset history |
| Cart | read, add line, update quantity, remove line, apply coupon |
| Wishlist | read, add, remove |
| Checkout | create order from cart, order detail, order history |
| Recommendations | `GET /v1/recommendations?surface=…` with context; returns items, `request_id`, and a trace in Lab mode |
| Events | batch ingest of outcome events from the browser |
| Lab | list policies, set session policy overrides, compare two policies, leaderboard data, OPE results, experiment status, simulator runs, model cards |
| Ops | health, readiness, metrics, loaded model versions |

The OpenAPI schema generated by FastAPI is the contract; TypeScript types for the frontend are generated from it, so the two cannot drift.

---

## 12. MLOps

| Capability | Tool | Version [V] | Role and caveat |
|---|---|---|---|
| Environments | uv | 0.14.0 | One lockfile per Python project |
| Lint and format | Ruff, pre-commit | 0.17.8, 4.7.0 | |
| Data validation | Pandera | 0.37.1 | Schema checks at every pipeline boundary |
| Data transforms | DuckDB, Polars, dbt-core | 2.0.1, 2.2.0, 1.12.8 | You already use DuckDB and dbt |
| Data versioning | DVC | 3.67.1 | Active commits but no release in about 9 months; keep its use shallow. Remote: DagsHub (20 GB free) or Google Drive. |
| Experiment tracking and registry | MLflow | 3.19.0 | Local server with a Postgres backend; public tracking on DagsHub. Registry aliases `champion` and `challenger`. Registry behaviour in 3.x to be re-read at Stage 2 **[U]**. |
| Orchestration | Dagster | 1.13.35 | Asset lineage view is good portfolio material. Airflow has no native Windows support. |
| Feature store | Feast | 0.69.0 | Local profile only. Whether its Redis online store works against Valkey is unverified **[U]**; fall back to its Postgres online store. |
| Event streaming | Apache Kafka | 4.4.0 | Single node, no ZooKeeper. Redpanda is no longer open source (repo archived, binary-only licence). |
| Cache | Valkey | 9.2.2 | BSD-licensed; Redis 8 moved to RSAL/SSPL/AGPL |
| Serving | FastAPI, ONNX Runtime, FAISS | 0.168.4, 1.32.0, 1.16.1 | In-process. TorchServe is archived; do not use. |
| Monitoring | Prometheus, Grafana, OpenTelemetry | 3.17.0, 13.4.1, collector 0.167.0 | |
| Drift reports | Evidently | 0.7.23 | No commits since September 2026; keep it behind a thin interface so it can be swapped |
| Load testing | Locust | 2.48.0 | |
| CI/CD | GitHub Actions, GHCR | n/a | Free for public repositories |
| Containers | Docker Compose | 5.8.1 | Profiles: `core`, `streaming`, `mlops`, `observability` |

Avoid: MinIO (repo archived), whylogs (dormant), Terraform (now BUSL; use OpenTofu if infrastructure-as-code is wanted at all).

### 12.1 Pipelines

1. **Ingest**: raw source to validated Parquet with a manifest.
2. **Features**: user, item and cross features, point-in-time correct.
3. **Train**: one job per model family, logging parameters, metrics and artifacts to MLflow.
4. **Evaluate**: the Stage 2 harness plus OPE, producing a metrics file and a model card.
5. **Gate**: promotion to `challenger` requires beating the popularity baseline on NDCG@10 by a set margin, no regression on coverage beyond a threshold, and meeting the latency and memory budgets.
6. **Export**: to ONNX, top-K tables and FAISS indexes; verify exported outputs match the training framework within tolerance.
7. **Publish**: artifacts to the registry and, for the live profile, to the Hugging Face Hub with a version tag.
8. **Deploy**: shadow first, then canary, then champion.

### 12.2 Serving patterns

- **Shadow**: the challenger receives a copy of each request asynchronously; its output is logged, never shown.
- **Canary**: a configurable share of traffic goes to the challenger; automatic rollback on error-rate or latency alerts.
- **Champion / challenger**: aliases in the registry; the gateway resolves aliases at start and on a reload signal.

### 12.3 Monitoring specific to recommenders

| Monitor | Alarm when |
|---|---|
| Latency, error rate, memory per policy | Over budget |
| Click-through and add-to-cart rate per policy and surface | Sudden drop |
| Catalog coverage and mean popularity of served items | Collapse toward the head |
| Share of cold items exposed | Falls to zero |
| Minimum logged propensity and effective sample size | Propensities too small for OPE to be usable |
| Sample-ratio mismatch per experiment | Observed split deviates from the design |
| Feature and embedding drift | Distribution shift beyond threshold |
| Dead image links | Above a small share of the catalog |

---

## 13. LLM layer: three switchable modes

One setting, `LLM_MODE`, with a server default and a per-session override in the Lab.

| Mode | What is on | Cost | When the LLM is unavailable |
|---|---|---|---|
| **`off`** | No LLM calls anywhere. Embedding models are still used offline to build content features. | None | n/a |
| **`light`** | "Why was this recommended?" explanations, grounded in the trace (retrievers, top features, shared attributes); names and one-line descriptions for generated bundles. Responses cached per item pair. | Free tier or local | The UI shows the structured trace instead; nothing breaks |
| **`full`** | Everything in `light`, plus a conversational shopping assistant that calls the store's own search and recommendation endpoints as tools, an LLM re-ranker over the top 20 of a slate, and an optional LLM persona simulator for qualitative testing | Visitor's own key, or an owner key with a strict rate limit | Falls back to `light`, then to `off` |

Design points **[D]**

- A provider-agnostic interface with bring-your-own-key, the pattern you already built in LitigatAI. Local development uses a local model runner.
- The LLM never invents products: it only chooses among, or describes, items returned by the store's own endpoints, and every item it mentions is validated against the catalog before display.
- The LLM re-ranker is evaluated like any other policy, on the same harness. Hou et al. (ECIR 2024) report that LLM rankers are biased by popularity and by the order of items in the prompt **[V]**, so shuffle candidate order and report the effect.
- LLM user simulators are a qualitative demo only, never an evaluation oracle; leakage and inflated results are documented for them **[V]**.
- Which provider's free tier to use by default is **unverified [U]** and is checked at Stage 10, because free tiers change.

---

## 14. Technology stack

Versions are the latest stable releases as of 2026-12-25 **[V]**. Pin them in lockfiles at scaffold time.

| Layer | Choice | Version |
|---|---|---|
| Frontend framework | Next.js (App Router), React, TypeScript | 16.5.3, 19.3.1 |
| Styling | Tailwind CSS, shadcn/ui | 4.3.5, CLI 4.24.1 |
| Animation | Motion (removed 2027-01-01: the one entry animation is CSS, see `PROGRESS.md` Stage 12) | 15.0.3 |
| Client data and state | TanStack Query, Zustand | 5.108.9, 5.1.1 |
| Backend | FastAPI, Pydantic, SQLAlchemy, Alembic | 0.168.4, 2.14.4, 2.1.10, 1.20.1 |
| Database | PostgreSQL | 18.x (19.0 is five weeks old; stay on 18) |
| ML training | PyTorch | 2.16.0. On Windows, CUDA wheels are only on the `cu132` index; pin it explicitly. |
| ML serving | ONNX Runtime, FAISS (CPU), NumPy, LightGBM | 1.32.0, 1.16.1, n/a, 4.7.0 |
| Python | 3.12 | Satisfies every package above |

Auth note **[V]**: Auth.js is now maintained by the Better Auth team, who recommend Better Auth 1.7 for new projects; next-auth v5 is still in beta. The default here is sessions owned by FastAPI. If social sign-in is wanted later, add Better Auth in the Next.js app.

Search **[D]**: Postgres full-text search with trigram matching for typos, fused with in-process semantic search over the item text embeddings by reciprocal rank fusion. Semantic search needs a small text encoder at request time (exported to ONNX); it is behind a flag so it can be turned off if memory is tight on the live host. Hosted search services are not free (Meilisearch Cloud has no free plan; Typesense Cloud's free hours are one-time) **[V]**.

---

## 15. Repository layout

```
RecoApp/
  apps/
    web/                 Next.js storefront and Lab
    api/                 FastAPI gateway: routers, schemas, auth, event ingest
  reco/                  The Python library (installable)
    data/                ingest, validation, splits, manifests
    features/            feature definitions, point-in-time joins
    models/              one module per model, a common base class
    rerank/              MMR, DPP, calibration, rules
    bandits/             policies, posteriors
    rl/                  off-policy gradient, SQN-style, offline RL
    sim/                 Gymnasium environment, ground-truth and response models
    eval/                metrics, slices, bootstrap
    ope/                 estimators and their tests
    experiments/         bucketing, A/B analysis, interleaving
    serving/             policy registry, pipeline, exporters, artifact loaders
    llm/                 provider interface, explanations, assistant tools
  pipelines/             Dagster assets and jobs
  configs/               policies, models, experiments (YAML)
  notebooks/             Colab notebooks: data filtering, GPU training
  infra/
    compose/             docker-compose files and profiles
    grafana/ prometheus/ dashboards and alert rules
  tests/                 unit, integration, end-to-end, load
  docs/                  model cards, data cards, architecture, decisions
  .github/workflows/     CI, image build, scheduled retraining, link checker
  PLAN.md                this file
```

---

## 16. Staged roadmap

**Progress tracking:** each task below is a checkbox, ticked when it is implemented and verified. Build notes, deviations and measured results are in `PROGRESS.md`.

Durations are my estimates for part-time work and will move **[D]**. Stages overlap where noted. The rule for every stage: it ends with something that runs, is tested, and is written up.

### Stage 0: Foundations (about 1 week)

- [ ] Initialise the git repository, licence, README skeleton, branch protection.
- [x] Monorepo scaffold; Python 3.12 pinned with uv; Ruff, pre-commit, pytest; Node toolchain; ESLint and TypeScript strict mode.
- [ ] Docker Desktop running; `.wslconfig` memory limits set; `core` Compose profile with Postgres and Valkey.
- [x] CI workflow that lints and tests both sides.
- [ ] Confirm the accent colour (store name is RecommendStore).

**Exit:** a clean clone runs lint and an empty test suite green in CI; `docker compose --profile core up` starts.

### Stage 1: Data (about 2 weeks)

- [x] Colab notebook that streams and filters Amazon Reviews 2023 to the eight departments under the rules in section 6.2. (Run in Colab on 2027-01-01: 6 minutes, same counts as the local build.)
- [x] Resolve every **[U]** in section 6.2: shared user IDs, slice size, sequential-structure test, 2018 overlap.
- [x] Data-quality audit in the style of your Olist audit: nulls, duplicates, price outliers, timestamp anomalies, category depth, image availability.
- [x] Category tree; item, review and interaction tables as validated Parquet with manifests. (Review text for all eight departments since 2027-01-01: 921,359 reviews, every item has one.)
- [x] Global temporal split with fixed, documented cut-offs.
- [x] Basket construction for co-purchase mining.
- [ ] Download RetailRocket, one month of REES46, and the Open Bandit Dataset; write a loader and a short data card for each.
- [ ] Decide the licence posture (section 2.3, item 1).

**Exit:** `docs/data-card.md` with every count; the load-into-Postgres script populates a browsable catalog; the split is frozen.

### Stage 2: Evaluation harness and baselines (about 1.5 weeks)

- [x] Metrics, slices, bootstrap intervals, the leaderboard file format.
- [x] Popularity, trending, category popularity, random, ItemKNN.
- [x] Cross-check metrics against RecTools on ItemKNN. (2027-01-01: recall, precision, NDCG, MRR and hit rate at 10, 20 and 50 on 10,000 test users agree with RecTools 0.19.0 to 2e-18; RecTools' default NDCG has a different denominator and needs `divide_by_achievable=True`. `reco eval export-crosscheck`, `scripts/rectools_crosscheck.py`.)
- [x] MLflow tracking wired in; every run logged.
- [x] Unit tests for metrics on hand-computed examples.

**Exit:** a leaderboard with five baselines, intervals and slices, reproducible with one command.

### Stage 3: Storefront, API, event logging, first deployment (about 4 weeks)

- [x] Database schema and migrations (section 11.1).
- [x] API: catalog, search, session, cart, wishlist, checkout, recommendations (served by the Stage 2 baselines), event ingest.
- [x] Design system as tokens and components; product tile; all pages in section 4.1 except the Lab.
- [x] Impression and outcome logging exactly as in section 11.2, including the exploration layer and propensities, from the first recommendation ever served.
- [x] Persona switcher.
- [x] End-to-end test: browse, search, add to cart, wishlist, check out.
- [ ] **Deploy the walking skeleton**: frontend to Vercel, database to Neon, API to the two candidate hosts. Measure cold start and memory. Choose the host.
  - [x] The serving image, without data, and the serving pack a host mounts (`infra/docker/api.Dockerfile`, `reco serve pack`, `docs/deploy.md`).
  - [x] Memory against a 512 MiB container limit, locally: killed at first; after the fixes a peak of 371 MiB under load with no error. The image as built: 364 MiB.
  - [x] Cold start of the image as built, locally: healthy 17 to 21 s after `docker run` with the catalog and 12 models loaded.
  - [ ] The deployment itself; cold start and memory on the two candidate hosts (needs the owner's accounts).

**Exit:** a public URL where a stranger can shop end to end; events arrive with propensities; Lighthouse scores meet section 5.4.

### Stage 4: Classical zoo and the policy pipeline (about 3 weeks; overlaps Stage 3)

- [x] Co-purchase, RP3beta, EASE, iALS, BPR, Mult-VAE, LightGCN; text and image embedding neighbours. (Image neighbours added 2027-01-01: CLIP ViT-B-32 over 47,996 of 48,000 photos, test NDCG@10 0.0036, Lab policy `image_similar`; note under Stage 4 in `PROGRESS.md`.)
- [x] The policy registry and pipeline (section 7.1); exporters to top-K tables and FAISS indexes. (Exporters run on the final models 2026-12-26; HNSW recall@10 is 0.58 to 0.61 for the softmax-trained sequence models, which serving does not use: it scores exactly.)
- [x] All surfaces in section 4.2 wired to real policies. (2026-12-26, real models, local profile: each of the 18 surfaces served by its own default policy in 40 of 40 requests, no fallback; `reco ops measure-profile --profile local`, 1.2 GB resident with 18 models.)
- [x] Lab: policy switcher, inspector, side-by-side, leaderboard, model cards.
- [ ] Same-budget tuning for every model; results on the leaderboard.

**Exit:** switching the policy in the Lab visibly changes every rail; each model has a card; serving stays inside the memory and latency budgets.

### Stage 5: Sequential models, two-tower, rankers, re-rankers, bundles (about 3 weeks)

- [x] GRU4Rec (checked against the official implementation), SASRec with three loss variants, two-tower with logQ correction. *(The check ran on 2027-01-01: official code with its published settings 0.0102 [0.0097, 0.0109] NDCG@10 on test, this project's 0.0112 [0.0106, 0.0118], not separated; the official tuning script was not run. PROGRESS.md, Stage 5.)*
- [x] ONNX export with output-parity tests. (Every training run asserts it, relative to the largest score: 1e-4. The saved models differ from PyTorch by 5e-7 to 1.1e-5, GRU4Rec by 1.0e-3 on scores above 10; the tests run in CI's training job.)
- [x] LightGBM ranker with leak-free features; feature contributions in the inspector. *(Seen in the browser on the real models, 2026-12-26: PROGRESS.md, Stage 5.)*
- [x] MMR, DPP, calibration, business rules, exposure constraint.
- [x] Complement model, cart-context scoring, bundle generator, bundle offers in cart and checkout (section 7.5).
- [x] Cold-start evaluation for new users and new items. (Final models, 2026-12-26: 7,540 new users, 3,298 new items; table in PROGRESS.md, Lab page `cold_start`.)

**Exit:** the default home policy is the full pipeline; the cart shows sensible complements and a priced bundle; an ablation table shows what each stage adds.

### Stage 6: Simulator, bandits, off-policy evaluation (about 3 weeks)

- [x] Simulator (section 8.4), with tests and misspecified variants.
- [x] OPE estimators (section 9.2), each unit-tested against known truth in the simulator.
- [x] B1 to B5 (section 8.2); Open Bandit Dataset experiments.
- [x] Multi-task ranker trained on REES46 (benchmark) and on simulated logs (store). REES46: the electronics file; the multi-category month is not on this machine (notebook 07 runs it).
- [x] Lab: OPE view, simulator playground.

**Exit:** a figure showing each estimator recovering the true policy value with intervals; regret curves for the bandits; the policy-selection bandit running live.

### Stage 7: Reinforcement learning and reward presets (about 2.5 weeks)

- [ ] R1 to R3 (section 8.2); R4 if time allows.
  - [x] R1 off-policy policy gradient (IPS, self-normalised, doubly robust, Top-K correction), tested against finite differences and simulator truth; measured at 3,000 items.
  - [x] R2 sequence model with a Q-head (supervised, SQN and SAC losses), tested and exported to ONNX with a parity check; measured at 3,000 items in the base simulator.
  - [x] R3 offline RL (behaviour cloning, double DQN, discrete CQL, discrete BCQ, fitted Q evaluation, sequential OPE) with the failure case shown; measured at 3,000 items.
  - [ ] The same at the full 48,000-item catalog (GPU, or notebook 06), and preset models exported for serving.
  - [x] R4 Decision Transformer (stretch): built and tested 2027-01-01, measured on the logs of R3 at 3,000 items (2027-01-02). A negative result: the return asked for changes nothing; CQL and BCQ stay ahead (`docs/rl.md`).
- [ ] Reward presets (section 8.3) with the per-preset metrics panel.
  - [x] Six presets trained on one simulated log and measured side by side; Lab view with the per-preset and guardrail tables (3,000 items, base simulator).
  - [x] Purchase-to-click ratio sweep and the SQN-against-SAC comparison at study scale (3,000 items, base variant, three seeds; run 2026-12-26).
  - [x] The preset, ratio and SQN-against-SAC studies again with the corrected trainer (fault found 2027-01-01: SQN and SAC fits ran without dropout; note in `PROGRESS.md` Stage 7). Run the same day: the numbers moved in the second decimal, no conclusion changed.
- [x] Reproduce the tuned-GRU4Rec comparison on RetailRocket and report it plainly.
  - [x] Reduced run on real data (15,000 of 195,478 sequences, one seed, CPU): GRU4Rec 0.422 purchase HR@10 against 0.267 for GRU-SQN; reported as a pipeline check, not a reproduction.
  - [x] The full run (all sequences, several seeds; GPU or notebook 06). Run on the laptop's GPU, three seeds, ended 2027-01-02 09:34: purchase HR@10 GRU4Rec 0.756, GRU-SQN 0.588, GRU 0.578, GRU-SAC 0.536; inside each seed GRU4Rec is ahead of GRU-SQN by 0.167 [0.142, 0.192] (`docs/rl.md`, "RetailRocket benchmark").
- [x] Robustness: results across simulator seeds and misspecifications.
  - [x] R1: nine simulator variants, three seeds.
  - [x] R2 presets in all nine variants; R3 in the three variants that differ for it, both logs; three seeds each (2026-12-26). The ratio sweep and SQN against SAC are in the base variant only.

**Exit:** the reward-preset view in the Lab, and a written section titled along the lines of "What RL did and did not buy us".

### Stage 8: Full MLOps stack, local (about 3 weeks; parts start earlier)

- [ ] Free disk space first (section 2.1). Not done; the stack was fitted in by running one Compose profile at a time.
- [x] Kafka event path and stream worker; Parquet lake; dbt models over events.
- [x] Feast feature definitions; point-in-time correctness test (passes on the locked versions, in CI; needs pandas below 3).
- [x] Dagster assets for the pipelines in section 12.1, with the promotion gate.
  - [x] The promotion gate itself: a pure function and commands with exit codes (`reco ops gate`, `gate-report`, `promote`).
  - [x] Dagster assets that call it, as a blocking check (tested on the synthetic dataset; the event job also on real events).
  - [x] The model refresh job run on the real dataset (2026-12-26: 10 minutes, gate passed, the six models reproduced byte for byte).
- [x] MLflow registry with aliases; shadow and canary in the gateway.
  - [x] Shadow and canary in the gateway, with automatic rollback of a canary (`configs/rollout.yaml`).
  - [x] MLflow registry with aliases, applied by the gateway at start and on a reload signal.
- [x] Prometheus, Grafana, OpenTelemetry; the monitors in section 12.3; drift reports.
  - [x] Monitors computed from the event log, on `/metrics` and in the Lab (section 12.3 except the two below).
  - [x] Monitors for dead image links (`reco ops check-images`, run by hand) and for memory per policy.
  - [x] Drift report (`reco ops drift`).
  - [x] Prometheus and Grafana: started on 2026-12-26; 32 rules loaded, dashboard checked panel by panel.
  - [x] OpenTelemetry: spans for every stage of a recommendation, read back from Jaeger.
- [x] Locust load test with a results page.
  - [x] Load test with a results page in the Lab, from the project's own runner (`reco ops loadtest`).
  - [x] The Locust file run (Locust 2.48.0), its result on the same page (`reco ops locust-report`).
- [ ] Scheduled GitHub Actions job that refreshes the cheap models on the live site.

**Exit:** a recorded run of the whole loop: simulated traffic, events, features, retraining, gate, shadow, canary, promotion, dashboards. Recorded on 2026-12-26 (`docs/mlops.md`, section 12) with every step except retraining; the model refresh job then ran on the real dataset on its own the same day (`docs/mlops.md`, section 10).

### Stage 9: Experimentation platform (about 1.5 weeks; can run alongside Stage 6)

- [x] Bucketing, exposure logging, A/B analysis with sample-ratio check, CUPED and sequential testing.
- [x] Team-draft interleaving.
- [x] Simulated A/A, power curves, peeking demonstration.
- [x] Position-bias randomisation and the examination curve.
- [x] Lab: experiments view.

**Exit:** the four demonstrations in section 9.3 as reproducible figures.

### Stage 10: LLM layer (about 2 weeks)

- [x] Provider interface; verify a free-tier default.
- [x] `light`: explanations and bundle naming, with caching and graceful fallback.
- [x] `full`: assistant with tool calls, LLM re-ranker (evaluated on the harness), optional persona simulator.
- [x] Mode switch in the Lab; prompt-injection tests on product text.

**Exit:** all three modes selectable; `off` makes zero LLM calls (asserted by a test).

### Stage 11: Research extras (open-ended)

- [x] **Semantic IDs and generative retrieval (TIGER)**: quantise content embeddings into code tuples and train a sequence model to generate the next item's codes. Snap's GRID implements it on Amazon categories **[V]**; its licence is unverified **[U]**. Compare honestly against SASRec: a 2026 reproducibility study finds no semantic-ID design is universally best **[V]**. Done 2026-12-26 (`docs/semantic-ids.md`): written from the papers, because GRID's licence was read that day and is non-commercial research only, so nothing of it is used. Against SASRec on the same users it loses (test NDCG@10 0.0072 against 0.0127, one trial each). On items first seen in the test period it is second among the store's models when searched among them (recall@10 0.0706) and offers almost none unasked (0.009% of its own top 50).
- [x] **HSTU** (Meta, ICML 2024) on Colab; the repository asks for a 24 GB GPU **[V]**. Done at a smaller scope than this line: the HSTU layer, written from the paper's equations, in the SASRec harness (same inputs, loss and export), trained at SASRec's size on the laptop GPU and compared on the same users (test NDCG@10 0.0124 against 0.0127, intervals overlapping; `docs/hstu.md`). Not done: the paper's scale on Colab, its time-aware bias and action tokens. The larger configuration fits notebook 05 and has not been run.
- [x] A learned position-bias model; MIPS at catalog scale; constrained RL.
  - [x] A learned position-bias model: the standard EM and the regression-based EM of Wang et al. (WSDM 2018), checked on simulated logs against the known curve and the swap intervention (`reco/experiments/position_model.py`, `docs/experiments.md` 5.1, Lab page Experiments). Not fitted to the live log (too few impressions).
  - [x] MIPS (marginalised IPS, Saito & Joachims 2022, section 9.2) with the whole catalog as the action space: IPS, SNIPS, clipped IPS and MIPS under four embeddings from 20 to 48,000 actions, a control world where the paper's assumption holds, and the store's own pool rule (`reco/ope/catalog_scale.py`, `docs/ope-catalog-scale.md`, Lab page Off-policy evaluation). Simulated; marginal weights are computed from known policies, not estimated.
  - [x] Constrained RL: policy learning under constraints from a log (Le, Voloshin & Yue 2019), checked against the optimum of a linear programme on tabular problems, then run for two exposure floors in the simulator over three seeds (`reco/rl/constrained.py`, `docs/rl.md` "Constrained policy learning", Lab page Reinforcement learning). Simulated. The policy learned from the log alone misses its floors by up to 6 points while the log calls it feasible; one measured correction of the floors closes that. Not served.
- [x] A technical report or blog series. (`docs/report.md`: one report of 18 sections; no blog series.)

**Exit:** each extra is a self-contained notebook or module with a results table against the existing zoo.

### Stage 12: Polish and launch (about 2 weeks)

- [x] README in your established style: headline result, quick start, a "typical project versus this one" table. (All three are in `README.md`, with a "Where to start" table; the status line says the store is not deployed.)
- [x] Architecture document, component map, decision log, model and data cards. (`docs/architecture.md` with the component map in section 3 and the decisions in section 5, the dated decision log in `PROGRESS.md`, `docs/model-cards.md` generated for 23 models, `docs/data-card.md` and `docs/data-cards/` for the three benchmark datasets.)
- [ ] Demo video with captions and a preview GIF, as in your other repositories.
  - [x] A recorder for both (`npm run tour` in `apps/web`, `docs/demo.md`): a 98 s video with 13 captions drawn in and a WebVTT track, and a 24 s preview. Run on the demo catalog and on the real one, 2027-01-01.
  - [x] The preview GIF of the demo catalog at the top of the README (`docs/media/preview.gif`, 1.9 MB).
  - [ ] The video published where a visitor can play it (the owner's upload; "Needs the user" item 26), and which catalog it shows.
- [ ] Accessibility and performance pass; visual regression baseline.
  - [x] Contrast: every design-token pair the components combine meets WCAG AA in both themes (`tests/unit/test_design_contrast.py`, in CI).
  - [x] Automated accessibility rules: axe-core WCAG A and AA on 13 pages, both themes, desktop and phone, with no violation; keyboard and reduced-motion tests. In CI on the demo store.
  - [x] Visual regression: baselines for six pages on the demo catalog, Windows and Linux; compared in CI.
  - [x] Lighthouse gate of 90 (2027-01-01, quiet machine, production build, real catalog): accessibility and best practices 100 on home, listing and product, both profiles; desktop performance 99 to 100; mobile performance 98 to 99 on home, 93 to 94 on the product page, and on the listing 93 to 94 in seven runs of eight and 89 in one (median 94; in that run the simulated first paint is 2.1 s against 0.49 s observed). Ticked on the median; the numbers, the changes and the caveats are in `PROGRESS.md` Stage 12.
  - [x] What a screen reader is given, on the accessibility tree (`e2e/reading.spec.ts`, 2027-01-01, both catalogs; in CI on the demo store): titles, heading outline, landmarks, read-out of ratings and bundle prices, focus into and out of the cart's dialogs. Two focus faults and an unlabelled star chart found and fixed.
  - [ ] A session with a real screen reader (NVDA or Narrator): nobody has listened to the store. "Needs the user" item 27.
- [ ] Final reproducibility run from a clean clone on a second machine or Colab.
  - [x] The store starts from a clean clone on a made-up catalog (`reco serve demo`, `docs/demo.md`); CI does exactly that for the browser tests.
  - [x] The pipeline (data, validation, nine classical and seven neural models, evaluation) from a clean clone on a second machine: `scripts/clean_clone_run.sh` in a Colab VM, 2027-01-01, 4 h 29 min. Same dataset version and counts; the `random` row identical to six digits; eight classical rows agree to four digits, the ninth exposed undefined tie-breaking in the evaluator (fixed the same day); six of seven neural rows inside the laptop's 95% interval, `sasrec_sampled` below it. Note at the end of Stage 12 in `PROGRESS.md`.
  - [ ] The rest in the same way: Mult-VAE, LightGCN, the learned rankers, the embedding models, the semantic-ID retriever.
- [ ] Portfolio entry and a write-up.

**Exit:** the success criteria in section 1 are all met and checked off.

**Estimated total: about 28 weeks of stage time (excluding the open-ended Stage 11), less with the overlaps shown; plan on 5 to 6 months part-time** **[D]**. A demonstrable product exists from the end of Stage 3, and each later stage adds a self-contained capability, so the project is presentable at any point after that.

---

## 17. Audit: what could sink this, and the mitigation

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| 1 | Scope: about 30 policies plus a full stack is a lot for one person | High | High | The interface in 7.1 makes each model a small addition; stages are independently shippable; exhibits and Stage 11 are optional |
| 2 | Dataset licence is unstated | Medium | High | Decide the posture in Stage 1; non-commercial labelling, attribution, hotlinking, takedown contact; fallback dataset identified |
| 3 | User IDs not shared across Amazon categories | Unknown | High | First check in Stage 1; if false, switch to fewer, larger departments |
| 4 | Disk space (21 GB free) | Certain | Medium | Colab streaming for data; free space before Stage 8 |
| 5 | 4 GB VRAM | Certain | Medium | Sampled softmax, small batches, Colab for the heavy models |
| 6 | Free host memory or cold start is unacceptable | Medium | Medium | Image fits 512 MB by design; three host options measured at Stage 3 |
| 7 | Free tiers change (as Hugging Face Spaces just did) | Medium | Medium | Host-agnostic container; everything also runs locally |
| 8 | Evaluation leakage inflates numbers | Medium | High | Harness before models; temporal split; full ranking; one-time test reads; library cross-check |
| 9 | Missing or wrong propensities make OPE meaningless | Medium | High | Exploration layer and logging from the first served request; estimator tests against known truth |
| 10 | Simulator circularity | High if ignored | High | Separate ground-truth model; misspecified variants; everything labelled |
| 11 | Overclaiming RL | Medium | High (credibility) | Tuned baseline always shown; cite the replication papers; frame as reward shaping |
| 12 | Underpowered online claims | Certain | Medium | Demonstrate the framework on simulated traffic; label real-visitor numbers as illustrative |
| 13 | Dependency rot in research libraries | High | Medium | Own implementations for estimators, environments and core models; libraries only as cross-checks |
| 14 | Image link rot | Medium | Medium | Placeholder on error; nightly link checker; deactivate items with dead images |
| 15 | Reviews are a weak proxy for purchases | Certain | Medium | State it in the data card; use Track B for real multi-event behaviour |
| 16 | Popularity bias in the catalog slice | Certain | Low | Stratified sampling with a tail; report the rule |
| 17 | Bots polluting live events | High | Low | Bot flag; exclude from training |
| 18 | The project reads as "another LLM app" | Low | Medium | LLM is a switchable layer, off by default in the headline demo |
| 19 | Frontend takes longer than expected | Medium | Medium | Component library; design tokens fixed early; the Lab reuses store components |
| 20 | Free database fills up | Medium | Low | Sampled candidate logging; 30-day pruning with Parquet export |

**Coverage check against your brief**

| You asked for | Where it is |
|---|---|
| All products shown from a dataset with ratings, cost, category | 4.1, 6.2, 11.1 |
| Add to cart leads to more recommendations, at checkout too | 4.2 surfaces 8 to 12; 7.5 |
| Clubbed offers | 7.5; surface 11; bandit B5 |
| Viewing a product shows related things | Surfaces 2, 6, 7 |
| Bookmarks lead to more relevant things | Surface 13 |
| A wide variety of recommender models under different policies | 7, 8 |
| Models can be fine-tuned or built from scratch, locally or on Colab | 7.3 build column; 2.1 |
| The user or the project can choose which model is used | 4.3; 7.1 |
| Different reward functions | 8.3 |
| Minimal, classy, well-spaced product tiles, like the references | 5 |
| Usual e-commerce features | 4.1 |
| Shows ML, applied ML, RL, recsys | 7, 8, 9 |
| Shows deployment and MLOps | 10, 12 |
| Stage by stage, nothing left out | 16, and this table |

---

## 18. Testing and quality gates

| Level | What is tested |
|---|---|
| Unit | Metrics on hand-computed cases; each OPE estimator against known truth; re-rankers on toy lists; propensities sum correctly; bucketing is deterministic and balanced |
| Model | Each model beats random and reproduces a reference number within tolerance; exported ONNX output matches the training framework; seeded runs are deterministic |
| Data | Pandera schemas; no interaction after the split cut in training data; no test-period statistic in any training feature |
| Integration | API against a test database; a recommendation request writes a valid impression event; outcome events join to impressions |
| End to end | Browser test of the full shopping flow and of the Lab's policy switch |
| Performance | Load test against the latency budget; memory of the serving process on start |
| Frontend | Type check, component tests, accessibility checks, visual regression |
| Gate | The promotion gate in 12.1 runs in CI for any change to a model |

---

## 19. Portfolio packaging

- **Headline sentence** for the README, written last, from a real result (for example, what the full pipeline adds over popularity, with its interval, and what RL did not add).
- **Three audiences, three entry points**: the live store for a recruiter; the Lab for an ML interviewer; the architecture document and Compose stack for a platform or MLOps interviewer.
- **Artifacts**: live URL, demo video, README, architecture document, model and data cards, the leaderboard, an OPE validation figure, a reward-preset comparison, a recorded end-to-end MLOps run, and a technical write-up.
- **CV lines** become available in order: recommender systems (after Stage 5), bandits and OPE (Stage 6), RL (Stage 7), MLOps (Stage 8), experimentation (Stage 9).

---

## 20. Everything that is still unverified

| # | Item | Resolve at |
|---|---|---|
| 1 | Amazon Reviews 2023 `user_id` is shared across category files | Stage 1, first task |
| 2 | Interaction count and density of the final catalog slice | Stage 1 |
| 3 | How sequential the Amazon review data is | Stage 1 |
| 4 | Overlap between Amazon 2018 `also_buy` / `also_view` IDs and the 2023 slice | Stage 1 |
| 5 | Whether a card is required for Google Cloud Run and for Oracle Always Free | Stage 3 |
| 6 | Cold-start time and memory of the serving image on each candidate host | Stage 3 |
| 7 | Neon wake-up time after suspension | Stage 3 |
| 8 | Whether your existing free Hugging Face Spaces are grandfathered | Only if you want that route |
| 9 | MLflow 3.x registry behaviour | Stage 2 |
| 10 | Feast online store against Valkey | Stage 8 |
| 11 | RecBole 1.2.1 on current PyTorch | Stage 2, only if used |
| 12 | Licence of Snap's GRID repository | Stage 11 |
| 13 | A free-tier LLM provider for the `light` default | Stage 10 |
| 14 | The Colab compute-unit allowance on your Google AI Pro plan (reported as 200 a month by secondary sources) and which GPUs it offers | Before Stage 5; read it from your Colab account |
| 15 | Raw file sizes of the large Amazon categories | Stage 1 |
| 16 | Minimum Node version required by Next.js 16 against your Node 24 | Stage 0 scaffold |

Paper venues marked from memory by the research (not affecting any decision): linear Thompson sampling at ICML 2013; the slate pseudo-inverse estimator at NeurIPS 2017; CL4SRec at ICDE 2022.

---

## 21. Sources

Checked on 2026-12-25. Library versions and dates came from the PyPI, npm and GitHub APIs for each named package.

**Datasets**
- Amazon Reviews 2023: https://amazon-reviews-2023.github.io/ ; 5-core table: https://amazon-reviews-2023.github.io/data_processing/5core.html ; dataset card: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
- Amazon Reviews 2018: https://nijianmo.github.io/amazon/index.html
- Amazon Berkeley Objects: https://amazon-berkeley-objects.s3.amazonaws.com/index.html
- REES46 multi-category: https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store
- RetailRocket: https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset
- OTTO: https://github.com/otto-de/recsys-dataset
- Open Bandit Dataset: https://research.zozo.com/data.html ; paper: https://arxiv.org/abs/2008.07146
- Bundle sets (Sun et al., SIGIR 2022): https://github.com/BundleRec/bundle_recommendation

**Evaluation and reproducibility**
- Dacrema et al., "Are We Really Making Much Progress?": https://arxiv.org/abs/1907.06902
- Rendle et al., "Revisiting the Performance of iALS": https://arxiv.org/abs/2110.14037
- Rendle et al., "Neural Collaborative Filtering vs. Matrix Factorization Revisited": https://arxiv.org/abs/2005.09683
- Krichene & Rendle, "On Sampled Metrics for Item Recommendation": https://doi.org/10.1145/3394486.3403226
- Ji et al., data leakage in offline evaluation: https://arxiv.org/abs/2010.11060
- Hidasi & Czapp, "Widespread Flaws in Offline Evaluation": https://arxiv.org/abs/2307.14951
- Klenitskiy et al., sequential structure in datasets: https://arxiv.org/abs/2408.12008

**Models**
- EASE: https://arxiv.org/abs/1905.03375 ; Mult-VAE: https://arxiv.org/abs/1802.05814 ; LightGCN: https://arxiv.org/abs/2002.02126
- GRU4Rec: https://arxiv.org/abs/1511.06939 ; SASRec: https://arxiv.org/abs/1808.09781 ; gSASRec: https://arxiv.org/abs/2308.07192
- BERT4Rec replicability: https://arxiv.org/abs/2207.07483 ; SASRec against BERT4Rec with the same loss: https://arxiv.org/abs/2309.07602
- Two-tower with logQ correction: https://doi.org/10.1145/3298689.3346996
- ESMM: https://arxiv.org/abs/1804.07931 ; DCN-V2: https://arxiv.org/abs/2008.13535
- Calibration: https://doi.org/10.1145/3240323.3240372 ; DPP: https://arxiv.org/abs/1709.05135
- Substitutes and complements: https://arxiv.org/abs/1506.08839 ; P-Companion: https://doi.org/10.1145/3340531.3412732
- TIGER: https://arxiv.org/abs/2305.05065 ; GRID: https://github.com/snap-research/GRID ; HSTU: https://arxiv.org/abs/2402.17152 and https://github.com/meta-recsys/generative-recommenders
- Semantic-ID reproducibility study: https://arxiv.org/abs/2609.24430
- LLMs as rankers: https://arxiv.org/abs/2305.08845

**Bandits, OPE, RL**
- LinUCB: https://arxiv.org/abs/1003.0146 ; replay evaluation: https://arxiv.org/abs/1003.5956
- Doubly robust: https://arxiv.org/abs/1103.4601 ; Switch-DR: https://arxiv.org/abs/1612.01205 ; MIPS: https://arxiv.org/abs/2202.06317
- Top-K off-policy correction: https://arxiv.org/abs/1812.02353
- SQN: https://arxiv.org/abs/2006.05779 ; SMORL: https://arxiv.org/abs/2110.15097
- Silva et al., ICML 2024: https://proceedings.mlr.press/v235/silva24b.html
- Rajapakse & Jannach, SIGIR 2025: https://doi.org/10.1145/3726302.3730322
- Deffayet et al., evaluation of RL recommenders: https://arxiv.org/abs/2301.00993
- Simulator bias (Huang et al.): https://doi.org/10.1145/3383313.3412252
- Unbiased learning to rank: https://arxiv.org/abs/1608.04468
- Team-draft interleaving: https://doi.org/10.1145/1458082.1458092 ; always-valid inference: https://arxiv.org/abs/1512.04922

**Hosting and tooling**
- Hugging Face Spaces and pricing: https://huggingface.co/docs/hub/spaces-overview , https://huggingface.co/pricing
- Vercel Hobby and image optimisation limits: https://vercel.com/docs/plans/hobby , https://vercel.com/docs/image-optimization/limits-and-pricing
- Cloud Run pricing: https://cloud.google.com/run/pricing
- Render free tier: https://render.com/docs/free
- Oracle Always Free: https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm
- Neon pricing: https://neon.com/pricing
- Grafana Cloud pricing: https://grafana.com/pricing/ ; Sentry pricing: https://sentry.io/pricing/
- Redpanda licence change: https://github.com/redpanda-data/redpanda ; TorchServe archived: https://github.com/pytorch/serve ; MinIO archived: https://github.com/minio/minio
- Redis licences: https://redis.io/legal/licenses/
- Auth.js and Better Auth: https://www.better-auth.com/blog/authjs-joins-better-auth
- Docker Desktop on WSL best practices: https://docs.docker.com/desktop/features/wsl/best-practices/ ; WSL configuration: https://learn.microsoft.com/en-us/windows/wsl/wsl-config
- Colab compute in Google AI plans (secondary sources): https://androidauthority.com/google-ai-plans-premium-colab-benefits-3715703 , https://magica.com/news/google-ai-pro-colab-gpu-access
- PyTorch Windows CUDA wheels: https://download.pytorch.org/whl/cu132/torch/
- FAISS install notes: https://github.com/facebookresearch/faiss/blob/main/INSTALL.md
