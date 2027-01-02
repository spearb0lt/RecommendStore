/**
 * API contract, mirrored by hand from `apps/api/recoapi/schemas.py`.
 * Keep the two files in the same order so a diff is easy to read.
 * All money is USD. All timestamps are ISO 8601 UTC strings.
 */

// ----------------------------------------------------------------------------------------------
// enums
// ----------------------------------------------------------------------------------------------

export const SURFACES = [
  "home_for_you",
  "home_because_viewed",
  "home_trending",
  "home_new",
  "home_bundles",
  "listing_recommended",
  "pdp_similar",
  "pdp_bundle",
  "atc_goes_with",
  "cart_complete",
  "cart_shipping_filler",
  "cart_bundles",
  "checkout_addons",
  "wishlist_more",
  "wishlist_cheaper",
  "order_next",
  "search_rerank",
  "empty_state",
] as const;
export type Surface = (typeof SURFACES)[number];

export type EventType = "seen" | "click" | "add_to_cart" | "wishlist" | "purchase" | "remove" | "dwell";

export const SORT_KEYS = ["recommended", "popular", "rating", "price_asc", "price_desc", "newest"] as const;
export type SortKey = (typeof SORT_KEYS)[number];

export const LLM_MODES = ["off", "light", "full"] as const;
export type LlmMode = (typeof LLM_MODES)[number];

export const REWARD_PRESETS = ["engagement", "conversion", "revenue", "discovery", "balanced", "constrained"] as const;
export type RewardPreset = (typeof REWARD_PRESETS)[number];

export type UserKind = "anonymous" | "account" | "persona";

// ----------------------------------------------------------------------------------------------
// catalog
// ----------------------------------------------------------------------------------------------

/** Everything a product tile needs. */
export interface ItemCard {
  id: number;
  title: string;
  brand: string;
  dept: string;
  dept_name: string;
  category_id: number;
  category_path: string[];
  price: number;
  rating_avg: number | null;
  rating_count: number;
  /** Tile-sized photo. */
  image: string;
  /** Few training interactions: a cold-start item. */
  is_new: boolean;
}

export interface ItemImage {
  large: string;
  hires: string;
}

export interface ItemDetail extends ItemCard {
  images: ItemImage[];
  features: string[];
  description: string;
  details: Record<string, string>;
  /** Keys "1".."5". */
  rating_histogram: Record<string, number>;
  in_wishlist: boolean;
  cart_quantity: number;
}

export interface Review {
  id: number;
  rating: number;
  title: string;
  text: string;
  author: string;
  created_at: string;
  verified: boolean;
}

export interface ReviewPage {
  reviews: Review[];
  total: number;
  page: number;
  page_size: number;
  /** Set when review text has not been loaded for this catalog. */
  note: string | null;
}

export interface DepartmentOut {
  slug: string;
  name: string;
  item_count: number;
  image: string | null;
}

export interface CategoryNode {
  id: number;
  name: string;
  level: number;
  item_count: number;
  children: CategoryNode[];
}

export interface FacetValue {
  value: string;
  label: string;
  count: number;
}

export interface Facets {
  departments: FacetValue[];
  categories: FacetValue[];
  brands: FacetValue[];
  price_min: number;
  price_max: number;
  /** "4" means 4 stars and up. */
  ratings: FacetValue[];
}

export interface ItemPage {
  items: ItemCard[];
  total: number;
  page: number;
  page_size: number;
  facets: Facets | null;
  /** Present when the ordering came from a recommender (sort=recommended, or search re-ranking). */
  request_id: string | null;
  policy: PolicyRef | null;
  query: string | null;
  corrected_query: string | null;
}

export interface Suggestion {
  kind: "query" | "category" | "brand" | "item";
  text: string;
  href: string;
  item: ItemCard | null;
}

export interface SuggestResponse {
  suggestions: Suggestion[];
}

// ----------------------------------------------------------------------------------------------
// session
// ----------------------------------------------------------------------------------------------

export interface Persona {
  id: number;
  label: string;
  description: string;
  top_departments: string[];
  n_interactions: number;
  sample_items: ItemCard[];
}

export interface LabState {
  enabled: boolean;
  inspector: boolean;
  /** surface -> policy id */
  overrides: Record<string, string>;
  reward_preset: RewardPreset | null;
  /** null means the server default. */
  llm_mode: LlmMode | null;
}

/** One logged action, as `GET /v1/session/history` lists it. */
export interface HistoryEvent {
  ts: string;
  type: EventType;
  /** Null when the product has left the catalog. */
  item: ItemCard | null;
  /** The rail it came from, when it came from a recommendation. */
  from_rail: string | null;
}

/** One recommendation list that was served to this visitor. */
export interface HistoryShown {
  ts: string;
  surface: string;
  title: string;
  policy_id: string;
  policy_name: string;
  items: number;
}

/** What the store holds about this visitor's activity: the log that "reset my history" deletes. */
export interface History {
  since: string | null;
  recommendations_shown: number;
  /** Logged actions, counted by type. */
  events: Partial<Record<EventType, number>>;
  /** Newest first. "seen" and "dwell" rows are counted, not listed. */
  recent_events: HistoryEvent[];
  /** Newest first. */
  recent_shown: HistoryShown[];
}

export interface Session {
  visitor_id: string;
  kind: UserKind;
  display_name: string;
  email: string | null;
  persona: Persona | null;
  lab: LabState;
  cart_count: number;
  wishlist_count: number;
  /** The mode in effect for this session. */
  llm_mode: LlmMode;
}

export interface SignUp {
  email: string;
  /** 8 to 128 characters. */
  password: string;
  /** 1 to 80 characters. */
  name: string;
}

export interface SignIn {
  email: string;
  password: string;
}

export interface PersonaSelect {
  /** null returns to the visitor's own identity. */
  persona_id: number | null;
}

// ----------------------------------------------------------------------------------------------
// recommendations
// ----------------------------------------------------------------------------------------------

export interface PolicyRef {
  id: string;
  name: string;
  version: string;
}

export type TraceStageKind = "retrieval" | "ranking" | "rerank" | "explore";

/** One step of the pipeline for one item, shown by the Lab inspector. */
export interface TraceStage {
  stage: TraceStageKind;
  name: string;
  score: number | null;
  rank: number | null;
  note: string | null;
}

export interface FeatureContribution {
  feature: string;
  value: number | null;
  contribution: number;
}

export interface ItemTrace {
  stages: TraceStage[];
  contributions: FeatureContribution[];
  propensity: number;
  final_score: number | null;
  /** LLM text in light/full mode; null otherwise. */
  explanation: string | null;
}

export interface RecItem {
  item: ItemCard;
  position: number;
  /** Only when the Lab inspector is on. */
  trace: ItemTrace | null;
}

export interface Bundle {
  bundle_id: string;
  title: string;
  anchor: ItemCard;
  /** The add-ons (anchor excluded). */
  items: ItemCard[];
  list_total: number;
  bundle_total: number;
  savings: number;
  discount_pct: number;
  demo_pricing_note: string;
}

export interface RecResponse {
  request_id: string;
  surface: Surface;
  title: string;
  subtitle: string | null;
  policy: PolicyRef;
  reward_preset: RewardPreset | null;
  items: RecItem[];
  bundles: Bundle[];
  /** The serving policy was trained on simulated logs. */
  simulated_training_data: boolean;
  latency_ms: number | null;
}

export interface HomeResponse {
  rails: RecResponse[];
}

export interface EventIn {
  type: EventType;
  item_id: number;
  request_id?: string | null;
  position?: number | null;
  /** 0 to 3,600,000. */
  dwell_ms?: number | null;
  /** 1 to 99. */
  quantity?: number | null;
}

export interface EventBatch {
  /** At most 100. */
  events: EventIn[];
}

export interface Accepted {
  accepted: number;
}

// ----------------------------------------------------------------------------------------------
// cart, wishlist, orders
// ----------------------------------------------------------------------------------------------

export interface CartLine {
  item: ItemCard;
  quantity: number;
  line_total: number;
  bundle_id: string | null;
  discount: number;
}

export interface Cart {
  lines: CartLine[];
  item_count: number;
  subtotal: number;
  discount: number;
  shipping: number;
  total: number;
  free_shipping_threshold: number;
  free_shipping_remaining: number;
  coupon: string | null;
  coupon_note: string | null;
}

export interface CartAdd {
  item_id: number;
  /** 1 to 99; defaults to 1. */
  quantity?: number;
  request_id?: string | null;
  position?: number | null;
}

export interface CartUpdate {
  /** 0 to 99; 0 removes the line. */
  quantity: number;
}

export interface CartBundleAdd {
  bundle_id: string;
  request_id?: string | null;
}

export interface CouponApply {
  code: string;
}

export interface WishlistAdd {
  item_id: number;
  request_id?: string | null;
  position?: number | null;
}

export interface Wishlist {
  items: ItemCard[];
}

export interface Address {
  name: string;
  line1: string;
  city: string;
  region: string;
  postal_code: string;
  country: string;
}

export type DeliveryOption = "standard" | "express";

export interface OrderCreate {
  address: Address;
  delivery: DeliveryOption;
  /** The only method: no card data is ever collected. */
  payment: "demo_wallet";
}

export interface OrderLine {
  item: ItemCard;
  quantity: number;
  unit_price: number;
  discount: number;
  bundle_id: string | null;
}

export interface Order {
  id: number;
  number: string;
  created_at: string;
  status: "placed";
  lines: OrderLine[];
  subtotal: number;
  discount: number;
  shipping: number;
  total: number;
  address: Address;
  delivery: string;
}

export interface OrderList {
  orders: Order[];
}

// ----------------------------------------------------------------------------------------------
// lab
// ----------------------------------------------------------------------------------------------

export type TrainedOn = "amazon_reviews" | "simulated" | "benchmark" | "none";

export interface PolicyInfo {
  id: string;
  name: string;
  /** baseline | item-item | latent | sequential | content | pipeline | bandit | rl | generative | llm */
  family: string;
  description: string;
  retrievers: string[];
  ranker: string | null;
  rerankers: string[];
  exploration: string;
  surfaces: Surface[];
  /** False when its artifacts are not loaded on this deployment. */
  available: boolean;
  trained_on: TrainedOn;
  version: string;
  /** Headline offline metrics, if evaluated. */
  offline: Record<string, number>;
}

export interface PolicyList {
  policies: PolicyInfo[];
  /** surface -> default policy id */
  defaults: Record<string, string>;
}

/**
 * Every field is optional. A field that is left out is not changed.
 * See the README ("Assumptions") for how `null` is used to clear a value.
 */
export interface LabStateUpdate {
  enabled?: boolean | null;
  inspector?: boolean | null;
  overrides?: Record<string, string> | null;
  reward_preset?: RewardPreset | null;
  llm_mode?: LlmMode | null;
}

export interface CompareResponse {
  a: RecResponse;
  b: RecResponse;
  overlap_at_k: number;
  jaccard: number;
  metrics_a: Record<string, number>;
  metrics_b: Record<string, number>;
}

export interface MetricValue {
  value: number;
  ci_low: number | null;
  ci_high: number | null;
}

export type Split = "val" | "test";

export interface LeaderboardRow {
  model: string;
  family: string;
  split: Split;
  metrics: Record<string, MetricValue>;
  slices: Record<string, Record<string, MetricValue>>;
  trained_on: string;
  n_users: number;
  fit_seconds: number | null;
  notes: string | null;
}

export interface Leaderboard {
  dataset_version: string;
  split_note: string;
  generated_at: string | null;
  rows: LeaderboardRow[];
}

/** Free-form Lab payload; `data` follows `docs/lab-documents.md`. */
export interface JsonDoc {
  kind: string;
  generated_at: string | null;
  data: Record<string, unknown>;
  [extra: string]: unknown;
}

export interface ChatMessage {
  role: "user" | "assistant";
  /** At most 4000 characters. */
  content: string;
}

export interface AssistantRequest {
  /** 1 to 30 messages. */
  messages: ChatMessage[];
  provider?: string | null;
  /** Bring-your-own-key; never stored. */
  api_key?: string | null;
}

/** Something the assistant proposes to add. Nothing is added until the shopper confirms it. */
export interface CartSuggestion {
  item: ItemCard;
  /** 1 to 5. */
  quantity: number;
}

export interface AssistantResponse {
  reply: string;
  items: ItemCard[];
  provider: string;
  model: string;
  tool_calls: string[];
  cart_suggestions: CartSuggestion[];
}

/** The outcome of the last call to a provider: a status and an error class, never provider text. */
export interface LlmHealth {
  ok: boolean;
  checked_at: string;
  latency_ms: number | null;
  status: number | null;
  error: string | null;
  model: string | null;
}

export interface LlmProviderInfo {
  id: string;
  name: string;
  configured: boolean;
  default_model: string | null;
  supports_tools: boolean;
  local: boolean;
  /** Null until the provider has been called or tested. */
  health: LlmHealth | null;
}

export interface LlmBudgets {
  /** The UTC day the counters belong to. */
  day: string;
  requests_used: number;
  requests_limit: number;
  tokens_used: number;
  tokens_limit: number;
  by_provider: Record<string, number>;
  per_request: Record<string, number>;
}

export interface LlmCacheStats {
  entries: number;
  max_entries: number;
  hits: number;
  misses: number;
  writes: number;
  persistent: boolean;
  pending_fills: number;
}

export interface LlmStatus {
  mode: LlmMode;
  server_default: LlmMode;
  providers: LlmProviderInfo[];
  active_provider: string | null;
  /** Null when the LLM layer is not loaded on this deployment. */
  budgets: LlmBudgets | null;
  cache: LlmCacheStats | null;
}

export interface LlmTestRequest {
  /** Null tests every configured provider. */
  provider?: string | null;
}

export interface LlmTestResult {
  provider: string;
  model: string | null;
  configured: boolean;
  ok: boolean;
  latency_ms: number | null;
  status: number | null;
  error: string | null;
}

export interface LlmTestResponse {
  results: LlmTestResult[];
}

export interface Health {
  status: "ok" | "degraded";
  profile: string;
  dataset_version: string | null;
  artifacts_version: string | null;
  policies_loaded: number;
  db: boolean;
  uptime_s: number;
}

// ----------------------------------------------------------------------------------------------
// query parameters (not Pydantic models; they mirror docs/api-contract.md)
// ----------------------------------------------------------------------------------------------

export interface ItemFilters {
  dept?: string;
  category_id?: number;
  brand?: string[];
  min_price?: number;
  max_price?: number;
  min_rating?: number;
  sort?: SortKey;
  page?: number;
  page_size?: number;
  facets?: boolean;
}

export interface SearchParams extends ItemFilters {
  q: string;
}

export interface RecParams {
  surface: Surface;
  item_id?: number;
  category_id?: number;
  k?: number;
  exclude?: number[];
}

export interface CompareParams {
  surface: Surface;
  policy_a: string;
  policy_b: string;
  item_id?: number;
  k?: number;
}

export const LAB_DOC_KINDS = [
  "ope",
  "bandits",
  "presets",
  "rl",
  "multitask",
  "experiments",
  "simulator",
  "model_cards",
  "data_card",
  "ablation",
  "cold_start",
  "rails",
  "complements",
  "tuning",
  "health",
  "monitors",
  "gate",
  "drift",
  "loadtest",
  "registry",
  "pipeline",
] as const;
export type LabDocKind = (typeof LAB_DOC_KINDS)[number];

// ----------------------------------------------------------------------------------------------
// simulator playground (everything it returns is simulated)
// ----------------------------------------------------------------------------------------------

export interface SimulatorPolicyOption {
  id: string;
  label: string;
  family: string;
  note: string | null;
}

export interface SimulatorVariantOption {
  id: string;
  label: string;
  what: string;
}

export interface SimulatorOptions {
  simulated: boolean;
  /** False when the simulated world has not been built for this catalog. */
  ready: boolean;
  policies: SimulatorPolicyOption[];
  variants: SimulatorVariantOption[];
  limits: { max_requests: number; max_policies: number; max_slate: number; max_pool: number };
  defaults: { policies: string[]; variant: string; requests: number; slate: number; pool: number };
}

export interface SimulatorRunRequest {
  policies: string[];
  variant: string;
  requests: number;
  slate: number;
  pool: number;
  seed: number;
}
