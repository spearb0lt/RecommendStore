/**
 * The one typed API client. Every call goes to the same origin (`/api/v1/...`), which
 * `next.config.ts` forwards to the Python API, and always sends the session cookie.
 */
import type {
  Accepted,
  AssistantRequest,
  AssistantResponse,
  Cart,
  CartAdd,
  CartBundleAdd,
  CartUpdate,
  CategoryNode,
  CompareParams,
  CompareResponse,
  CouponApply,
  DepartmentOut,
  EventBatch,
  Health,
  History,
  HomeResponse,
  ItemDetail,
  ItemFilters,
  ItemPage,
  JsonDoc,
  LabState,
  LabStateUpdate,
  Leaderboard,
  LlmStatus,
  LlmTestRequest,
  LlmTestResponse,
  Order,
  OrderCreate,
  OrderList,
  Persona,
  PersonaSelect,
  PolicyList,
  RecParams,
  RecResponse,
  ReviewPage,
  SearchParams,
  Session,
  SignIn,
  SignUp,
  SimulatorOptions,
  SimulatorRunRequest,
  Split,
  SuggestResponse,
  Wishlist,
  WishlistAdd,
} from "./types";
import { takeEarlyListing } from "../listing-start";
import { SESSION_PATH, takeEarlySession } from "../session-start";

export const API_BASE = "/api/v1";

/** A failed API call. `status` is 0 when the API could not be reached at all. */
export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }

  get isNetwork(): boolean {
    return this.status === 0;
  }

  get isNotFound(): boolean {
    return this.status === 404;
  }
}

type QueryValue = string | number | boolean | null | undefined | ReadonlyArray<string | number>;
type Query = Record<string, QueryValue>;

interface RequestOptions {
  method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  query?: Query;
  body?: unknown;
  signal?: AbortSignal;
  keepalive?: boolean;
  /** Path prefix; the ops endpoints live outside `/v1`. */
  base?: string;
}

export function buildQuery(query?: Query): string {
  if (!query) return "";
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value === undefined || value === null || value === "") continue;
    if (Array.isArray(value)) {
      // Repeatable parameters (`brand`, `exclude`) are sent once per value.
      for (const entry of value) params.append(key, String(entry));
    } else {
      params.set(key, String(value));
    }
  }
  const text = params.toString();
  return text ? `?${text}` : "";
}

/** FastAPI sends `{"detail": "..."}`; validation errors send a list of `{loc, msg}` objects. */
function readDetail(payload: unknown, fallback: string): string {
  if (payload && typeof payload === "object" && "detail" in payload) {
    const detail = (payload as { detail: unknown }).detail;
    if (typeof detail === "string" && detail.trim()) return detail;
    if (Array.isArray(detail)) {
      const messages = detail
        .map((entry) => {
          if (entry && typeof entry === "object" && "msg" in entry) {
            const { msg, loc } = entry as { msg: unknown; loc?: unknown };
            const field = Array.isArray(loc) ? loc.filter((part) => part !== "body").join(".") : "";
            return field ? `${field}: ${String(msg)}` : String(msg);
          }
          return typeof entry === "string" ? entry : "";
        })
        .filter(Boolean);
      if (messages.length) return messages.join("; ");
    }
  }
  return fallback;
}

export async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = "GET", query, body, signal, keepalive, base = API_BASE } = options;
  const headers: Record<string, string> = { Accept: "application/json" };
  if (body !== undefined) headers["Content-Type"] = "application/json";

  let response: Response;
  try {
    response = await fetch(`${base}${path}${buildQuery(query)}`, {
      method,
      headers,
      credentials: "include",
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
      keepalive,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError(0, "The store API could not be reached.");
  }

  let payload: unknown = null;
  if (response.status !== 204) {
    const text = await response.text();
    if (text) {
      try {
        payload = JSON.parse(text);
      } catch {
        payload = null;
      }
    }
  }

  if (!response.ok) {
    // A proxy error (API not running) arrives as a 5xx without a JSON body.
    const fallback =
      response.status >= 500 ? "The store API is not responding." : `Request failed (${response.status}).`;
    throw new ApiError(response.status, readDetail(payload, fallback));
  }
  return payload as T;
}

type Signal = { signal?: AbortSignal };

// ----------------------------------------------------------------------------------------------
// session
// ----------------------------------------------------------------------------------------------

/** The first call takes the answer the document's inline script already asked for, if it has one. */
export const getSession = async (o?: Signal) =>
  (await takeEarlySession<Session>()) ?? request<Session>(SESSION_PATH, { ...o, base: "" });
export const signUp = (body: SignUp) => request<Session>("/session/signup", { method: "POST", body });
export const signIn = (body: SignIn) => request<Session>("/session/signin", { method: "POST", body });
export const signOut = () => request<Session>("/session/signout", { method: "POST" });
export const getPersonas = (o?: Signal) => request<Persona[]>("/personas", o);
export const selectPersona = (body: PersonaSelect) =>
  request<Session>("/session/persona", { method: "POST", body });
export const resetHistory = () => request<Session>("/session/reset-history", { method: "POST" });
export const getHistory = (o?: Signal) => request<History>("/session/history", o);

// ----------------------------------------------------------------------------------------------
// catalog and search
// ----------------------------------------------------------------------------------------------

function filterQuery(filters: ItemFilters): Query {
  return {
    dept: filters.dept,
    category_id: filters.category_id,
    brand: filters.brand,
    min_price: filters.min_price,
    max_price: filters.max_price,
    min_rating: filters.min_rating,
    sort: filters.sort,
    page: filters.page,
    page_size: filters.page_size,
    facets: filters.facets,
  };
}

export const getDepartments = (o?: Signal) => request<DepartmentOut[]>("/departments", o);
export const getCategories = (dept?: string, o?: Signal) =>
  request<CategoryNode[]>("/categories", { query: { dept }, ...o });
/** Path of the items endpoint as the browser calls it. */
export const ITEMS_PATH = `${API_BASE}/items`;

/** The query string of an items request, without the `?`. */
export const itemsQuery = (filters: ItemFilters): string => buildQuery(filterQuery(filters)).slice(1);

/**
 * A page of products. The first call of a page load takes the answer the document's inline script
 * already asked for, when that script asked for exactly this request (`lib/listing-start`).
 */
export const getItems = async (filters: ItemFilters, o?: Signal) =>
  (await takeEarlyListing<ItemPage>(`${ITEMS_PATH}?${itemsQuery(filters)}`)) ??
  request<ItemPage>("/items", { query: filterQuery(filters), ...o });
export const getItem = (id: number, o?: Signal) => request<ItemDetail>(`/items/${id}`, o);
export const getItemReviews = (id: number, page: number, pageSize: number, o?: Signal) =>
  request<ReviewPage>(`/items/${id}/reviews`, { query: { page, page_size: pageSize }, ...o });
export const searchItems = (params: SearchParams, o?: Signal) =>
  request<ItemPage>("/search", { query: { q: params.q, ...filterQuery(params) }, ...o });
export const getSuggestions = (q: string, o?: Signal) =>
  request<SuggestResponse>("/search/suggest", { query: { q }, ...o });

// ----------------------------------------------------------------------------------------------
// recommendations and events
// ----------------------------------------------------------------------------------------------

export const getHome = (o?: Signal) => request<HomeResponse>("/home", o);
export const getRecommendations = (params: RecParams, o?: Signal) =>
  request<RecResponse>("/recommendations", {
    query: {
      surface: params.surface,
      item_id: params.item_id,
      category_id: params.category_id,
      k: params.k,
      exclude: params.exclude,
    },
    ...o,
  });
export const postEvents = (body: EventBatch, keepalive = false) =>
  request<Accepted>("/events", { method: "POST", body, keepalive });

// ----------------------------------------------------------------------------------------------
// cart, wishlist, orders
// ----------------------------------------------------------------------------------------------

export const getCart = (o?: Signal) => request<Cart>("/cart", o);
export const addCartLine = (body: CartAdd) => request<Cart>("/cart/lines", { method: "POST", body });
export const updateCartLine = (itemId: number, body: CartUpdate) =>
  request<Cart>(`/cart/lines/${itemId}`, { method: "PATCH", body });
export const removeCartLine = (itemId: number) => request<Cart>(`/cart/lines/${itemId}`, { method: "DELETE" });
export const addCartBundle = (body: CartBundleAdd) => request<Cart>("/cart/bundle", { method: "POST", body });
export const applyCoupon = (body: CouponApply) => request<Cart>("/cart/coupon", { method: "POST", body });
export const removeCoupon = () => request<Cart>("/cart/coupon", { method: "DELETE" });

export const getWishlist = (o?: Signal) => request<Wishlist>("/wishlist", o);
export const addWishlistItem = (body: WishlistAdd) => request<Wishlist>("/wishlist", { method: "POST", body });
export const removeWishlistItem = (itemId: number) =>
  request<Wishlist>(`/wishlist/${itemId}`, { method: "DELETE" });

export const createOrder = (body: OrderCreate) => request<Order>("/orders", { method: "POST", body });
export const getOrders = (o?: Signal) => request<OrderList>("/orders", o);
export const getOrder = (id: number, o?: Signal) => request<Order>(`/orders/${id}`, o);

// ----------------------------------------------------------------------------------------------
// lab
// ----------------------------------------------------------------------------------------------

export const getPolicies = (o?: Signal) => request<PolicyList>("/lab/policies", o);
export const getLabState = (o?: Signal) => request<LabState>("/lab/state", o);
export const updateLabState = (body: LabStateUpdate) => request<LabState>("/lab/state", { method: "PUT", body });
export const getCompare = (params: CompareParams, o?: Signal) =>
  request<CompareResponse>("/lab/compare", {
    query: {
      surface: params.surface,
      policy_a: params.policy_a,
      policy_b: params.policy_b,
      item_id: params.item_id,
      k: params.k,
    },
    ...o,
  });
export const getLeaderboard = (split: Split, o?: Signal) =>
  request<Leaderboard>("/lab/leaderboard", { query: { split }, ...o });
export const getLabDoc = (kind: string, o?: Signal) =>
  request<JsonDoc>(`/lab/docs/${encodeURIComponent(kind)}`, o);
export const getLlmStatus = (o?: Signal) => request<LlmStatus>("/lab/llm", o);
export const getSimulatorOptions = (o?: Signal) => request<SimulatorOptions>("/lab/simulator/options", o);
export const postSimulatorRun = (body: SimulatorRunRequest, o?: Signal) =>
  request<JsonDoc>("/lab/simulator/run", { method: "POST", body, ...o });
export const postLlmTest = (body: LlmTestRequest, o?: Signal) =>
  request<LlmTestResponse>("/lab/llm/test", { method: "POST", body, ...o });
export const postAssistant = (body: AssistantRequest, o?: Signal) =>
  request<AssistantResponse>("/lab/assistant", { method: "POST", body, ...o });

// ----------------------------------------------------------------------------------------------
// ops (outside /v1)
// ----------------------------------------------------------------------------------------------

export const getHealth = (o?: Signal) => request<Health>("/healthz", { base: "/api", ...o });
