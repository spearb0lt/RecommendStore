"""API contract. These models are the single source of truth for request and response shapes.

The frontend's TypeScript types mirror this file (apps/web/src/lib/api/types.ts).
All money is USD, as in the source dataset. All timestamps are ISO 8601 UTC strings.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field

# --------------------------------------------------------------------------------------
# enums
# --------------------------------------------------------------------------------------

Surface = Literal[
    "home_for_you",  # 1  personalised feed
    "home_because_viewed",  # 2  item-to-item from the last viewed item
    "home_trending",  # 3  time-decayed popularity
    "home_new",  # 4  new and noteworthy (cold-start items)
    "home_bundles",  # 4b the home page's deals: bundle offers on what the shopper looked at last
    "listing_recommended",  # 5  personalised ordering inside a filter
    "pdp_similar",  # 6  substitutes
    "pdp_bundle",  # 7  frequently bought together, as a priced bundle
    "atc_goes_with",  # 8  add-to-cart confirmation
    "cart_complete",  # 9  complete your cart
    "cart_shipping_filler",  # 10 reach the free-shipping threshold
    "cart_bundles",  # 11 bundle offers for the cart
    "checkout_addons",  # 12 last-minute add-ons
    "wishlist_more",  # 13 more like your saved items
    "wishlist_cheaper",  # 13b the same kind of product for less
    "order_next",  # 14 next you might need
    "search_rerank",  # 15 personalised search ordering
    "empty_state",  # 16 empty cart / zero results / 404
]

EventType = Literal["seen", "click", "add_to_cart", "wishlist", "purchase", "remove", "dwell"]
SortKey = Literal["recommended", "popular", "rating", "price_asc", "price_desc", "newest"]
LlmMode = Literal["off", "light", "full"]
RewardPreset = Literal["engagement", "conversion", "revenue", "discovery", "balanced", "constrained"]
UserKind = Literal["anonymous", "account", "persona"]


class Model(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="forbid")


# --------------------------------------------------------------------------------------
# catalog
# --------------------------------------------------------------------------------------


class ItemCard(Model):
    """Everything a product tile needs."""

    id: int
    title: str
    brand: str
    dept: str
    dept_name: str
    category_id: int
    category_path: list[str]
    price: float
    rating_avg: float | None
    rating_count: int
    image: str  # tile-sized photo
    is_new: bool = False  # few training interactions: a cold-start item


class ItemImage(Model):
    large: str
    hires: str


class ItemSummary(Model):
    """What a page shell needs before anyone is identified: a title and the main photo."""

    id: int
    title: str
    brand: str
    dept_name: str
    image: str | None  # the photo the product page shows first (high resolution when there is one)


class ItemDetail(ItemCard):
    images: list[ItemImage]
    features: list[str]
    description: str
    details: dict[str, str]
    rating_histogram: dict[str, int]  # keys "1".."5"
    in_wishlist: bool = False
    cart_quantity: int = 0


class Review(Model):
    id: int
    rating: float
    title: str
    text: str
    author: str
    created_at: datetime
    verified: bool


class ReviewPage(Model):
    reviews: list[Review]
    total: int
    page: int
    page_size: int
    note: str | None = None  # set when review text has not been loaded for this catalog


class DepartmentOut(Model):
    slug: str
    name: str
    item_count: int
    image: str | None


class CategoryNode(Model):
    id: int
    name: str
    level: int
    item_count: int
    children: list[CategoryNode] = []


class FacetValue(Model):
    value: str
    label: str
    count: int


class Facets(Model):
    departments: list[FacetValue]
    categories: list[FacetValue]
    brands: list[FacetValue]
    price_min: float
    price_max: float
    ratings: list[FacetValue]  # "4" means 4 stars and up


class ItemPage(Model):
    items: list[ItemCard]
    total: int
    page: int
    page_size: int
    facets: Facets | None = None
    # present when the ordering came from a recommender (sort=recommended, or search re-ranking):
    request_id: str | None = None
    policy: PolicyRef | None = None
    query: str | None = None
    corrected_query: str | None = None


class Suggestion(Model):
    kind: Literal["query", "category", "brand", "item"]
    text: str
    href: str
    item: ItemCard | None = None


class SuggestResponse(Model):
    suggestions: list[Suggestion]


# --------------------------------------------------------------------------------------
# session
# --------------------------------------------------------------------------------------


class Persona(Model):
    id: int
    label: str
    description: str
    top_departments: list[str]
    n_interactions: int
    sample_items: list[ItemCard] = []


class LabState(Model):
    enabled: bool = False
    inspector: bool = False
    overrides: dict[str, str] = {}  # surface -> policy id
    reward_preset: RewardPreset | None = None
    llm_mode: LlmMode | None = None  # None means the server default


class Session(Model):
    visitor_id: str
    kind: UserKind
    display_name: str
    email: str | None = None
    persona: Persona | None = None
    lab: LabState
    cart_count: int
    wishlist_count: int
    llm_mode: LlmMode  # the mode in effect for this session


class HistoryEvent(Model):
    ts: datetime
    type: EventType
    item: ItemCard | None  # None when the product has left the catalog
    from_rail: str | None = None  # the rail it came from, when it came from a recommendation


class HistoryShown(Model):
    ts: datetime
    surface: str
    title: str
    policy_id: str
    policy_name: str
    items: int


class History(Model):
    """What the store holds about this visitor's activity: the log that "reset my history" deletes."""

    since: datetime | None
    recommendations_shown: int  # recommendation lists served to this visitor
    events: dict[str, int]  # logged actions, counted by type
    recent_events: list[HistoryEvent]  # newest first; "seen" and "dwell" rows are counted, not listed
    recent_shown: list[HistoryShown]  # newest first


class SignUp(Model):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    name: str = Field(min_length=1, max_length=80)


class SignIn(Model):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class PersonaSelect(Model):
    persona_id: int | None  # None returns to the visitor's own identity


# --------------------------------------------------------------------------------------
# recommendations
# --------------------------------------------------------------------------------------


class PolicyRef(Model):
    id: str
    name: str
    version: str


class TraceStage(Model):
    """One step of the pipeline for one item, shown by the Lab inspector."""

    stage: Literal["retrieval", "ranking", "rerank", "explore"]
    name: str
    score: float | None = None
    rank: int | None = None
    note: str | None = None


class FeatureContribution(Model):
    feature: str
    value: float | None
    contribution: float


class ItemTrace(Model):
    stages: list[TraceStage]
    contributions: list[FeatureContribution] = []
    propensity: float
    final_score: float | None = None
    explanation: str | None = None  # LLM text in light/full mode; None otherwise


class RecItem(Model):
    item: ItemCard
    position: int
    trace: ItemTrace | None = None  # only when the Lab inspector is on


class Bundle(Model):
    bundle_id: str
    title: str
    anchor: ItemCard
    items: list[ItemCard]  # the add-ons (anchor excluded)
    list_total: float
    bundle_total: float
    savings: float
    discount_pct: float
    demo_pricing_note: str = "Bundle discount is demo pricing, not a real offer."


class RecResponse(Model):
    request_id: str
    surface: Surface
    title: str
    subtitle: str | None = None
    policy: PolicyRef
    reward_preset: RewardPreset | None = None
    items: list[RecItem]
    bundles: list[Bundle] = []
    simulated_training_data: bool = False  # the serving policy was trained on simulated logs
    latency_ms: float | None = None


class HomeResponse(Model):
    rails: list[RecResponse]


class EventIn(Model):
    type: EventType
    item_id: int
    request_id: str | None = None
    position: int | None = None
    dwell_ms: int | None = Field(default=None, ge=0, le=3_600_000)
    quantity: int | None = Field(default=None, ge=1, le=99)


class EventBatch(Model):
    events: list[EventIn] = Field(max_length=100)


class Accepted(Model):
    accepted: int


# --------------------------------------------------------------------------------------
# cart, wishlist, orders
# --------------------------------------------------------------------------------------


class CartLine(Model):
    item: ItemCard
    quantity: int
    line_total: float
    bundle_id: str | None = None
    discount: float = 0.0


class Cart(Model):
    lines: list[CartLine]
    item_count: int
    subtotal: float
    discount: float
    shipping: float
    total: float
    free_shipping_threshold: float
    free_shipping_remaining: float
    coupon: str | None = None
    coupon_note: str | None = None


class CartAdd(Model):
    item_id: int
    quantity: int = Field(default=1, ge=1, le=99)
    request_id: str | None = None
    position: int | None = None


class CartUpdate(Model):
    quantity: int = Field(ge=0, le=99)  # 0 removes the line


class CartBundleAdd(Model):
    bundle_id: str
    request_id: str | None = None


class CouponApply(Model):
    code: str = Field(min_length=1, max_length=32)


class WishlistAdd(Model):
    item_id: int
    request_id: str | None = None
    position: int | None = None


class Wishlist(Model):
    items: list[ItemCard]


class Address(Model):
    name: str = Field(min_length=1, max_length=80)
    line1: str = Field(min_length=1, max_length=120)
    city: str = Field(min_length=1, max_length=80)
    region: str = Field(default="", max_length=80)
    postal_code: str = Field(min_length=1, max_length=20)
    country: str = Field(default="US", max_length=56)


class OrderCreate(Model):
    address: Address
    delivery: Literal["standard", "express"] = "standard"
    payment: Literal["demo_wallet"] = "demo_wallet"  # the only method: no card data is ever collected


class OrderLine(Model):
    item: ItemCard
    quantity: int
    unit_price: float
    discount: float
    bundle_id: str | None = None


class Order(Model):
    id: int
    number: str
    created_at: datetime
    status: Literal["placed"]
    lines: list[OrderLine]
    subtotal: float
    discount: float
    shipping: float
    total: float
    address: Address
    delivery: str


class OrderList(Model):
    orders: list[Order]


# --------------------------------------------------------------------------------------
# lab
# --------------------------------------------------------------------------------------


class PolicyInfo(Model):
    id: str
    name: str
    family: str  # baseline | item-item | latent | sequential | content | pipeline | bandit | rl | generative | llm
    description: str
    retrievers: list[str]
    ranker: str | None
    rerankers: list[str]
    exploration: str
    surfaces: list[Surface]
    available: bool  # False when its artifacts are not loaded on this deployment
    trained_on: Literal["amazon_reviews", "simulated", "benchmark", "none"]
    version: str
    offline: dict[str, float] = {}  # headline offline metrics, if evaluated


class PolicyList(Model):
    policies: list[PolicyInfo]
    defaults: dict[str, str]  # surface -> default policy id


class LabStateUpdate(Model):
    enabled: bool | None = None
    inspector: bool | None = None
    overrides: dict[str, str] | None = None
    reward_preset: RewardPreset | None = None
    llm_mode: LlmMode | None = None


class CompareResponse(Model):
    a: RecResponse
    b: RecResponse
    overlap_at_k: float
    jaccard: float
    metrics_a: dict[str, float]
    metrics_b: dict[str, float]


class MetricValue(Model):
    value: float
    ci_low: float | None = None
    ci_high: float | None = None


class LeaderboardRow(Model):
    model: str
    family: str
    split: Literal["val", "test"]
    metrics: dict[str, MetricValue]
    slices: dict[str, dict[str, MetricValue]] = {}
    trained_on: str
    n_users: int
    fit_seconds: float | None = None
    notes: str | None = None


class Leaderboard(Model):
    dataset_version: str
    split_note: str
    generated_at: datetime | None
    rows: list[LeaderboardRow]


class JsonDoc(Model):
    """Free-form Lab payload (OPE results, experiments, simulator runs, model cards, health)."""

    model_config = ConfigDict(extra="allow")
    kind: str
    generated_at: datetime | None = None
    data: dict[str, Any] = {}


# ------------------------------------------------------------------ experiments (read-only, Lab)


class ExperimentVariant(Model):
    name: str
    policy: str
    weight: float


class ExperimentArm(Model):
    """A logged variant name (a variant, `interleaved` or `holdout`) and who was exposed to it."""

    variant: str
    policy: str | None = None  # None: the surface default (holdout) or two policies (interleaved)
    expected_share: float
    exposures: int
    observed_share: float | None = None


class SrmCheck(Model):
    """Sample-ratio mismatch: chi-square goodness of fit of the exposure counts."""

    checked: bool  # False while an expected count is below 5
    observed: list[int]
    expected: list[float]
    chi2: float | None = None
    dof: int
    p_value: float | None = None
    mismatch: bool
    threshold: float
    note: str = ""


class ExperimentInfo(Model):
    id: str
    name: str
    description: str = ""
    kind: Literal["ab", "interleave"]
    status: Literal["draft", "running", "stopped"]
    surfaces: list[Surface]
    holdout: float
    primary_metric: str
    guardrails: list[str] = []
    planned_units: int
    variants: list[ExperimentVariant]
    exposures: int  # visitors exposed so far (real visitors only)
    arms: list[ExperimentArm]
    srm: SrmCheck
    started_at: datetime | None = None
    stopped_at: datetime | None = None


class PositionBiasInfo(Model):
    enabled: bool
    rate: float
    top_k: int
    swap_prob: float
    surfaces: list[Surface]
    designated_impressions: dict[str, int] = {}  # per surface, logged so far


class ExperimentList(Model):
    experiments: list[ExperimentInfo]
    position_bias: PositionBiasInfo
    problems: list[str] = []  # definitions that were dropped at load, with the reason
    caveat: str  # "Illustrative only: far too little traffic"


class ExperimentMetric(Model):
    """Treatment against control for one metric. `ci_*` and `p_value` are fixed-horizon (valid for one
    planned look); `av_*` are always-valid (mixture SPRT) and are the ones to act on. Values are null
    while there is too little data."""

    metric: str
    label: str
    role: Literal["primary", "secondary", "guardrail"]
    lower_is_better: bool
    method: str
    n_control: int
    n_treatment: int
    control: float | None = None
    treatment: float | None = None
    diff: float | None = None
    se: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    p_value: float | None = None
    rel: float | None = None
    rel_ci_low: float | None = None
    rel_ci_high: float | None = None
    av_p_value: float | None = None
    av_ci_low: float | None = None
    av_ci_high: float | None = None
    needed_per_arm: int | None = None  # visitors per arm to detect a 10% relative change at 80% power


class ExperimentComparison(Model):
    control: str
    treatment: str
    n_control: int
    n_treatment: int
    metrics: list[ExperimentMetric]
    cuped: dict[str, Any] | None = None  # clicks per visitor adjusted by pre-exposure clicks


class ExperimentResult(ExperimentInfo):
    units: int
    alpha: float
    comparisons: list[ExperimentComparison]
    interleaving: dict[str, Any] | None = None  # wins per ranker, sign test, preference statistic
    warnings: list[str] = []
    illustrative: bool
    caveat: str


class ChatMessage(Model):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class AssistantRequest(Model):
    messages: list[ChatMessage] = Field(min_length=1, max_length=30)
    provider: str | None = None
    api_key: str | None = Field(default=None, max_length=400)  # bring-your-own-key; never stored


class CartSuggestion(Model):
    """Something the assistant proposes to add to the cart. Nothing is added until the shopper
    confirms it in the page, which then calls POST /v1/cart/lines like any other add."""

    item: ItemCard
    quantity: int = Field(ge=1, le=5)


class AssistantResponse(Model):
    reply: str
    items: list[ItemCard] = []
    provider: str
    model: str
    tool_calls: list[str] = []  # names of the tools the model called, in order
    cart_suggestions: list[CartSuggestion] = []


class LlmHealth(Model):
    """The outcome of the last call to a provider: a status and an error class, never provider text."""

    ok: bool
    checked_at: datetime
    latency_ms: float | None = None
    status: int | None = None
    error: str | None = None
    model: str | None = None


class LlmProviderInfo(Model):
    id: str
    name: str
    configured: bool  # False when the provider has no key on the server; it is then never called
    default_model: str | None
    supports_tools: bool
    local: bool
    health: LlmHealth | None = None  # None until the provider has been called or tested


class LlmBudgets(Model):
    day: str  # the UTC day the counters belong to
    requests_used: int
    requests_limit: int
    tokens_used: int
    tokens_limit: int
    by_provider: dict[str, int] = {}
    per_request: dict[str, float] = {}


class LlmCacheStats(Model):
    entries: int
    max_entries: int
    hits: int
    misses: int
    writes: int
    persistent: bool
    pending_fills: int = 0


class LlmStatus(Model):
    mode: LlmMode
    server_default: LlmMode
    providers: list[LlmProviderInfo]
    active_provider: str | None
    budgets: LlmBudgets | None = None  # None when the LLM layer is not loaded on this deployment
    cache: LlmCacheStats | None = None


class LlmTestRequest(Model):
    provider: str | None = None  # None tests every configured provider


class LlmTestResult(Model):
    provider: str
    model: str | None
    configured: bool
    ok: bool
    latency_ms: float | None = None
    status: int | None = None
    error: str | None = None


class LlmTestResponse(Model):
    results: list[LlmTestResult]


class Health(Model):
    status: Literal["ok", "degraded"]
    profile: str
    dataset_version: str | None
    artifacts_version: str | None
    policies_loaded: int
    db: bool
    uptime_s: float


ItemPage.model_rebuild()
CategoryNode.model_rebuild()
