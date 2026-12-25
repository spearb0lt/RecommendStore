import type { CompareParams, ItemFilters, RecParams, SearchParams, Split } from "./types";

/**
 * Query keys. The first element groups queries for invalidation:
 * `rec`, `items` and `search` hold personalised orderings and are refreshed together
 * whenever the identity or the Lab state changes.
 */
export const qk = {
  session: ["session"] as const,
  health: ["health"] as const,
  history: ["history"] as const,
  personas: ["personas"] as const,
  departments: ["departments"] as const,
  categories: (dept?: string) => ["categories", dept ?? null] as const,
  items: (filters: ItemFilters) => ["items", filters] as const,
  item: (id: number) => ["item", id] as const,
  itemAll: ["item"] as const,
  reviews: (id: number, page: number, pageSize: number) => ["reviews", id, page, pageSize] as const,
  search: (params: SearchParams) => ["search", params] as const,
  suggest: (q: string) => ["suggest", q] as const,
  recAll: ["rec"] as const,
  home: ["rec", "home"] as const,
  rec: (params: RecParams, context?: string) => ["rec", params.surface, params, context ?? null] as const,
  cart: ["cart"] as const,
  wishlist: ["wishlist"] as const,
  orders: ["orders"] as const,
  order: (id: number) => ["orders", id] as const,
  lab: {
    all: ["lab"] as const,
    policies: ["lab", "policies"] as const,
    compare: (params: CompareParams) => ["lab", "compare", params] as const,
    leaderboard: (split: Split) => ["lab", "leaderboard", split] as const,
    doc: (kind: string) => ["lab", "doc", kind] as const,
    llm: ["lab", "llm"] as const,
    simulator: ["lab", "simulator"] as const,
  },
};
