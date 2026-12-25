"use client";

/**
 * TanStack Query hooks, one per endpoint.
 *
 * Two rules hold everywhere:
 *  1. Nothing is fetched until `GET /v1/session` has settled, so the anonymous visitor cookie
 *     exists before any request that logs an impression against it.
 *  2. Anything that changes who the visitor is, or what the Lab asks for, refreshes every
 *     personalised query (`rec`, `items`, `search`).
 */
import {
  keepPreviousData,
  useMutation,
  useQueries,
  useQuery as useBaseQuery,
  useQueryClient,
  type QueryClient,
  type QueryKey,
  type UseQueryOptions,
  type UseQueryResult,
} from "@tanstack/react-query";
import { useHydrated } from "@/lib/use-hydrated";
import * as api from "./client";
import { ApiError } from "./client";
import { qk } from "./keys";
import type {
  AssistantRequest,
  Cart,
  CartAdd,
  CartBundleAdd,
  CompareParams,
  ItemCard,
  ItemDetail,
  ItemFilters,
  LabState,
  LabStateUpdate,
  LlmTestRequest,
  OrderCreate,
  RecParams,
  SearchParams,
  Session,
  SignIn,
  SignUp,
  SimulatorRunRequest,
  Split,
  Wishlist,
  WishlistAdd,
} from "./types";

const MINUTE = 60_000;

// ----------------------------------------------------------------------------------------------
// hydration
// ----------------------------------------------------------------------------------------------

const HYDRATING = "__hydrating__";

/**
 * `useQuery`, except that the render which hydrates server HTML always sees a pending query.
 *
 * The server renders every query as pending. The page shell hydrates first and starts the shared
 * queries (session, cart, Lab state); a page segment that hydrates a moment later would find them
 * already answered, render something other than the server's skeleton, and React would throw the
 * server HTML away with a hydration error. During hydration the query is therefore read under a
 * key nothing ever fills; the next render, an instant later, uses the real key.
 */
function useQuery<TFn = unknown, TError = Error, TData = TFn, TKey extends QueryKey = QueryKey>(
  options: UseQueryOptions<TFn, TError, TData, TKey>,
): UseQueryResult<TData, TError> {
  const hydrated = useHydrated();
  return useBaseQuery(
    hydrated
      ? options
      : { ...options, queryKey: [...options.queryKey, HYDRATING] as unknown as TKey, enabled: false },
  );
}

// ----------------------------------------------------------------------------------------------
// session
// ----------------------------------------------------------------------------------------------

export function useSession() {
  return useQuery({
    queryKey: qk.session,
    queryFn: ({ signal }) => api.getSession({ signal }),
    staleTime: MINUTE,
  });
}

/** The dataset version the API reports for a made-up catalog (`reco serve demo`). */
export const SYNTHETIC_CATALOG = "synthetic";

/** Whether the API is serving the made-up demo catalog. Unknown (false) until the API has answered. */
export function useIsDemoCatalog(): boolean {
  const health = useQuery({
    queryKey: qk.health,
    queryFn: ({ signal }) => api.getHealth({ signal }),
    staleTime: Infinity, // the catalog does not change while a server runs
    retry: false,
  });
  return health.data?.dataset_version === SYNTHETIC_CATALOG;
}

/** True once the session request has settled either way; other queries wait for this. */
export function useApiReady(): boolean {
  const session = useSession();
  return session.isSuccess || session.isError;
}

export const DEFAULT_LAB_STATE: LabState = {
  enabled: false,
  inspector: false,
  overrides: {},
  reward_preset: null,
  llm_mode: null,
};

/** The Lab state travels inside the session, so there is a single source of truth. */
export function useLabState(): LabState {
  const { data } = useSession();
  return data?.lab ?? DEFAULT_LAB_STATE;
}

function refreshPersonalised(queryClient: QueryClient) {
  void queryClient.invalidateQueries({ queryKey: qk.recAll });
  void queryClient.invalidateQueries({ queryKey: ["items"] });
  void queryClient.invalidateQueries({ queryKey: ["search"] });
}

/** A new identity: replace the session and refetch everything else. */
function adoptSession(queryClient: QueryClient, session: Session) {
  queryClient.setQueryData(qk.session, session);
  void queryClient.invalidateQueries({ predicate: (query) => query.queryKey[0] !== "session" });
}

export function useSignUp() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: SignUp) => api.signUp(body),
    onSuccess: (session) => adoptSession(queryClient, session),
  });
}

export function useSignIn() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: SignIn) => api.signIn(body),
    onSuccess: (session) => adoptSession(queryClient, session),
  });
}

export function useSignOut() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => api.signOut(),
    onSuccess: (session) => adoptSession(queryClient, session),
  });
}

export function usePersonas() {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.personas,
    queryFn: ({ signal }) => api.getPersonas({ signal }),
    staleTime: 10 * MINUTE,
    enabled: ready,
  });
}

export function useSelectPersona() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (personaId: number | null) => api.selectPersona({ persona_id: personaId }),
    onSuccess: (session) => adoptSession(queryClient, session),
  });
}

/** The visitor's own event log, for the account page. Always refetched: every click changes it. */
export function useHistory() {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.history,
    queryFn: ({ signal }) => api.getHistory({ signal }),
    enabled: ready,
    staleTime: 0,
  });
}

export function useResetHistory() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => api.resetHistory(),
    onSuccess: (session) => adoptSession(queryClient, session),
  });
}

// ----------------------------------------------------------------------------------------------
// catalog and search
// ----------------------------------------------------------------------------------------------

export function useDepartments() {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.departments,
    queryFn: ({ signal }) => api.getDepartments({ signal }),
    staleTime: 30 * MINUTE,
    enabled: ready,
  });
}

export function useCategories(dept?: string, enabled = true) {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.categories(dept),
    queryFn: ({ signal }) => api.getCategories(dept, { signal }),
    staleTime: 30 * MINUTE,
    enabled: ready && enabled,
  });
}

export function useItems(filters: ItemFilters, enabled = true) {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.items(filters),
    queryFn: ({ signal }) => api.getItems(filters, { signal }),
    placeholderData: keepPreviousData,
    enabled: ready && enabled,
  });
}

export function useSearch(params: SearchParams, enabled = true) {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.search(params),
    queryFn: ({ signal }) => api.searchItems(params, { signal }),
    placeholderData: keepPreviousData,
    enabled: ready && enabled && params.q.trim().length > 0,
  });
}

export function useSuggestions(q: string) {
  const ready = useApiReady();
  const query = q.trim();
  return useQuery({
    queryKey: qk.suggest(query),
    queryFn: ({ signal }) => api.getSuggestions(query, { signal }),
    staleTime: 5 * MINUTE,
    placeholderData: keepPreviousData,
    enabled: ready && query.length >= 2,
    retry: false,
  });
}

export function useItem(id: number | null) {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.item(id ?? -1),
    queryFn: ({ signal }) => api.getItem(id as number, { signal }),
    enabled: ready && id !== null,
  });
}

/** Several product details at once (compare page, Lab documents). Unknown ids resolve to errors. */
export function useItemsById(ids: number[]) {
  const ready = useApiReady();
  return useQueries({
    queries: ids.map((id) => ({
      queryKey: qk.item(id),
      queryFn: ({ signal }: { signal: AbortSignal }) => api.getItem(id, { signal }),
      staleTime: 5 * MINUTE,
      enabled: ready,
    })),
  });
}

export function useItemReviews(id: number | null, page: number, pageSize = 5) {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.reviews(id ?? -1, page, pageSize),
    queryFn: ({ signal }) => api.getItemReviews(id as number, page, pageSize, { signal }),
    placeholderData: keepPreviousData,
    staleTime: 5 * MINUTE,
    enabled: ready && id !== null,
  });
}

// ----------------------------------------------------------------------------------------------
// recommendations
// ----------------------------------------------------------------------------------------------

export function useHome() {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.home,
    queryFn: ({ signal }) => api.getHome({ signal }),
    enabled: ready,
  });
}

/**
 * One surface. `context` is any string that should trigger a fresh request when it changes
 * (for example a signature of the cart for the cart surfaces).
 */
export function useRecommendations(params: RecParams, options: { enabled?: boolean; context?: string } = {}) {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.rec(params, options.context),
    queryFn: ({ signal }) => api.getRecommendations(params, { signal }),
    placeholderData: keepPreviousData,
    enabled: ready && (options.enabled ?? true),
  });
}

// ----------------------------------------------------------------------------------------------
// cart
// ----------------------------------------------------------------------------------------------

const CART_SCOPE = { id: "cart" };
const CART_MUTATION_KEY = ["cart-mutation"] as const;

export function useCart(enabled = true) {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.cart,
    queryFn: ({ signal }) => api.getCart({ signal }),
    enabled: ready && enabled,
  });
}

/** A short signature of the cart contents, used to key the cart recommendation surfaces. */
export function cartSignature(cart: Cart | undefined): string {
  if (!cart) return "";
  return cart.lines
    .map((line) => `${line.item.id}x${line.quantity}`)
    .sort()
    .join(",");
}

/** Adopt the server's cart and keep the header badge and product pages in step. */
function adoptCart(queryClient: QueryClient, cart: Cart) {
  // Cart mutations run one at a time; while more are queued, their optimistic state stays.
  if (queryClient.isMutating({ mutationKey: CART_MUTATION_KEY }) <= 1) {
    queryClient.setQueryData(qk.cart, cart);
  }
  queryClient.setQueryData<Session>(qk.session, (session) =>
    session ? { ...session, cart_count: cart.item_count } : session,
  );
}

function settleCart(queryClient: QueryClient) {
  if (queryClient.isMutating({ mutationKey: CART_MUTATION_KEY }) > 1) return;
  void queryClient.invalidateQueries({ queryKey: qk.cart });
  void queryClient.invalidateQueries({ queryKey: qk.session });
  void queryClient.invalidateQueries({ queryKey: qk.itemAll });
}

function withQuantity(cart: Cart, itemId: number, quantity: number): Cart {
  let delta = 0;
  const lines = cart.lines
    .map((line) => {
      if (line.item.id !== itemId) return line;
      const unit = line.quantity > 0 ? line.line_total / line.quantity : line.item.price;
      const lineTotal = Math.round(unit * quantity * 100) / 100;
      delta += lineTotal - line.line_total;
      return { ...line, quantity, line_total: lineTotal };
    })
    .filter((line) => line.quantity > 0);
  const subtotal = Math.max(0, cart.subtotal + delta);
  return {
    ...cart,
    lines,
    item_count: lines.reduce((sum, line) => sum + line.quantity, 0),
    subtotal,
    total: Math.max(0, cart.total + delta),
    free_shipping_remaining: Math.max(0, cart.free_shipping_threshold - subtotal),
  };
}

export function useAddCartLine() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationKey: CART_MUTATION_KEY,
    scope: CART_SCOPE,
    mutationFn: (body: CartAdd) => api.addCartLine(body),
    onSuccess: (cart) => adoptCart(queryClient, cart),
    onSettled: () => settleCart(queryClient),
  });
}

/** Optimistic: the stepper responds at once and rolls back if the API refuses. */
export function useUpdateCartLine() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationKey: CART_MUTATION_KEY,
    scope: CART_SCOPE,
    mutationFn: ({ itemId, quantity }: { itemId: number; quantity: number }) =>
      quantity <= 0 ? api.removeCartLine(itemId) : api.updateCartLine(itemId, { quantity }),
    onMutate: async ({ itemId, quantity }) => {
      await queryClient.cancelQueries({ queryKey: qk.cart });
      const previous = queryClient.getQueryData<Cart>(qk.cart);
      if (previous) queryClient.setQueryData(qk.cart, withQuantity(previous, itemId, Math.max(0, quantity)));
      return { previous };
    },
    onError: (_error, _variables, context) => {
      if (context?.previous) queryClient.setQueryData(qk.cart, context.previous);
    },
    onSuccess: (cart) => adoptCart(queryClient, cart),
    onSettled: () => settleCart(queryClient),
  });
}

export function useAddCartBundle() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationKey: CART_MUTATION_KEY,
    scope: CART_SCOPE,
    mutationFn: (body: CartBundleAdd) => api.addCartBundle(body),
    onSuccess: (cart) => adoptCart(queryClient, cart),
    onSettled: () => settleCart(queryClient),
  });
}

export function useApplyCoupon() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationKey: CART_MUTATION_KEY,
    scope: CART_SCOPE,
    mutationFn: (code: string) => api.applyCoupon({ code }),
    onSuccess: (cart) => adoptCart(queryClient, cart),
  });
}

export function useRemoveCoupon() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationKey: CART_MUTATION_KEY,
    scope: CART_SCOPE,
    mutationFn: () => api.removeCoupon(),
    onSuccess: (cart) => adoptCart(queryClient, cart),
  });
}

// ----------------------------------------------------------------------------------------------
// wishlist
// ----------------------------------------------------------------------------------------------

export function useWishlist() {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.wishlist,
    queryFn: ({ signal }) => api.getWishlist({ signal }),
    staleTime: MINUTE,
    enabled: ready,
  });
}

const selectIds = (wishlist: Wishlist) => new Set(wishlist.items.map((item) => item.id));

/** Ids of saved items; every tile's heart reads this one shared query. */
export function useWishlistIds(): Set<number> | undefined {
  const ready = useApiReady();
  const { data } = useQuery({
    queryKey: qk.wishlist,
    queryFn: ({ signal }) => api.getWishlist({ signal }),
    staleTime: MINUTE,
    enabled: ready,
    select: selectIds,
  });
  return data;
}

export function wishlistSignature(wishlist: Wishlist | undefined): string {
  if (!wishlist) return "";
  return wishlist.items
    .map((item) => item.id)
    .sort((a, b) => a - b)
    .join(",");
}

interface WishlistToggle {
  item: ItemCard;
  saved: boolean; // the state to move to
  requestId?: string | null;
  position?: number | null;
}

/** Optimistic save / unsave. */
export function useToggleWishlist() {
  const queryClient = useQueryClient();
  return useMutation({
    scope: { id: "wishlist" },
    mutationFn: ({ item, saved, requestId, position }: WishlistToggle) => {
      if (!saved) return api.removeWishlistItem(item.id);
      const body: WishlistAdd = { item_id: item.id, request_id: requestId ?? null, position: position ?? null };
      return api.addWishlistItem(body);
    },
    onMutate: async ({ item, saved }) => {
      await queryClient.cancelQueries({ queryKey: qk.wishlist });
      const previous = queryClient.getQueryData<Wishlist>(qk.wishlist);
      queryClient.setQueryData<Wishlist>(qk.wishlist, (current) => {
        const items = (current?.items ?? []).filter((entry) => entry.id !== item.id);
        return { items: saved ? [item, ...items] : items };
      });
      queryClient.setQueryData<ItemDetail>(qk.item(item.id), (detail) =>
        detail ? { ...detail, in_wishlist: saved } : detail,
      );
      return { previous };
    },
    onError: (_error, { item, saved }, context) => {
      if (context?.previous) queryClient.setQueryData(qk.wishlist, context.previous);
      queryClient.setQueryData<ItemDetail>(qk.item(item.id), (detail) =>
        detail ? { ...detail, in_wishlist: !saved } : detail,
      );
    },
    onSuccess: (wishlist) => {
      queryClient.setQueryData(qk.wishlist, wishlist);
      queryClient.setQueryData<Session>(qk.session, (session) =>
        session ? { ...session, wishlist_count: wishlist.items.length } : session,
      );
    },
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: qk.wishlist });
      void queryClient.invalidateQueries({ queryKey: qk.session });
    },
  });
}

// ----------------------------------------------------------------------------------------------
// orders
// ----------------------------------------------------------------------------------------------

export function useCreateOrder() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: OrderCreate) => api.createOrder(body),
    onSuccess: (order) => {
      queryClient.setQueryData(qk.order(order.id), order);
      void queryClient.invalidateQueries({ queryKey: qk.cart });
      void queryClient.invalidateQueries({ queryKey: qk.session });
      void queryClient.invalidateQueries({ queryKey: qk.orders, exact: true });
      void queryClient.invalidateQueries({ queryKey: qk.itemAll });
      refreshPersonalised(queryClient);
    },
  });
}

export function useOrders() {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.orders,
    queryFn: ({ signal }) => api.getOrders({ signal }),
    enabled: ready,
  });
}

export function useOrder(id: number | null) {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.order(id ?? -1),
    queryFn: ({ signal }) => api.getOrder(id as number, { signal }),
    staleTime: 5 * MINUTE,
    enabled: ready && id !== null,
  });
}

// ----------------------------------------------------------------------------------------------
// lab
// ----------------------------------------------------------------------------------------------

export function usePolicies(enabled = true) {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.lab.policies,
    queryFn: ({ signal }) => api.getPolicies({ signal }),
    staleTime: 5 * MINUTE,
    enabled: ready && enabled,
  });
}

/**
 * `PUT /v1/lab/state`. The change shows immediately and rolls back on failure; afterwards every
 * personalised query is refreshed, because the policy, preset, inspector and LLM mode all change
 * what the recommendation endpoints return.
 */
export function useUpdateLabState() {
  const queryClient = useQueryClient();
  return useMutation({
    scope: { id: "lab-state" },
    mutationFn: (update: LabStateUpdate) => api.updateLabState(update),
    onMutate: async (update) => {
      await queryClient.cancelQueries({ queryKey: qk.session });
      const previous = queryClient.getQueryData<Session>(qk.session);
      if (previous) {
        const lab: LabState = { ...previous.lab };
        if (typeof update.enabled === "boolean") lab.enabled = update.enabled;
        if (typeof update.inspector === "boolean") lab.inspector = update.inspector;
        if (update.overrides) lab.overrides = update.overrides;
        if ("reward_preset" in update) lab.reward_preset = update.reward_preset ?? null;
        if ("llm_mode" in update) lab.llm_mode = update.llm_mode ?? null;
        queryClient.setQueryData<Session>(qk.session, { ...previous, lab });
      }
      return { previous };
    },
    onError: (_error, _update, context) => {
      if (context?.previous) queryClient.setQueryData(qk.session, context.previous);
    },
    onSuccess: (lab) => {
      queryClient.setQueryData<Session>(qk.session, (session) => (session ? { ...session, lab } : session));
    },
    onSettled: () => {
      // The session also carries the effective `llm_mode`, which the server derives.
      void queryClient.invalidateQueries({ queryKey: qk.session });
      void queryClient.invalidateQueries({ queryKey: qk.lab.llm });
      refreshPersonalised(queryClient);
    },
  });
}

export function useCompareLists(params: CompareParams | null) {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.lab.compare(params ?? { surface: "home_for_you", policy_a: "", policy_b: "" }),
    queryFn: ({ signal }) => api.getCompare(params as CompareParams, { signal }),
    enabled: ready && params !== null,
    staleTime: MINUTE,
  });
}

export function useLeaderboard(split: Split) {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.lab.leaderboard(split),
    queryFn: ({ signal }) => api.getLeaderboard(split, { signal }),
    staleTime: 5 * MINUTE,
    placeholderData: keepPreviousData,
    enabled: ready,
  });
}

export function useLabDoc(kind: string) {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.lab.doc(kind),
    queryFn: ({ signal }) => api.getLabDoc(kind, { signal }),
    staleTime: 5 * MINUTE,
    enabled: ready,
  });
}

/** What the simulator playground can run on this deployment. */
export function useSimulatorOptions() {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.lab.simulator,
    queryFn: ({ signal }) => api.getSimulatorOptions({ signal }),
    staleTime: 5 * MINUTE,
    enabled: ready,
  });
}

/** Runs policies against simulated shoppers. The answer is a Lab document, labelled as simulated. */
export function useSimulatorRun() {
  return useMutation({
    mutationFn: (body: SimulatorRunRequest) => api.postSimulatorRun(body),
  });
}

export function useLlmStatus() {
  const ready = useApiReady();
  return useQuery({
    queryKey: qk.lab.llm,
    queryFn: ({ signal }) => api.getLlmStatus({ signal }),
    enabled: ready,
  });
}

/** Sends one tiny prompt to a provider (or to every configured one) and refreshes the status. */
export function useLlmTest() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: LlmTestRequest) => api.postLlmTest(body),
    onSettled: () => queryClient.invalidateQueries({ queryKey: qk.lab.llm }),
  });
}

export function useAssistant() {
  return useMutation({
    mutationFn: (body: AssistantRequest) => api.postAssistant(body),
  });
}

/** A message fit to show to the visitor for any thrown value. */
export function errorMessage(error: unknown, fallback = "Something went wrong. Please try again."): string {
  if (error instanceof ApiError) return error.detail || fallback;
  return fallback;
}
