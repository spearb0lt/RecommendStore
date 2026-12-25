import type { Surface } from "./api/types";

/** Where a tile came from: the recommendation request and the tile's slot in it. */
export interface RecContext {
  requestId: string;
  /** Slot in the slate; null when the slate has no positions (bundles). */
  position: number | null;
}

/** Product link. Attribution rides along as `?rid=&pos=` so the product page can pass it on. */
export function productHref(itemId: number, rec?: RecContext | null): string {
  if (!rec) return `/p/${itemId}`;
  const params = new URLSearchParams({ rid: rec.requestId });
  if (rec.position !== null) params.set("pos", String(rec.position));
  return `/p/${itemId}?${params.toString()}`;
}

export function readRecContext(params: { get(name: string): string | null }): RecContext | null {
  const requestId = params.get("rid");
  if (!requestId) return null;
  const rawPosition = params.get("pos");
  const position = rawPosition !== null && /^\d+$/.test(rawPosition) ? Number(rawPosition) : null;
  return { requestId, position };
}

/** Plain-language names for the surfaces, used in the Lab controls. */
export const SURFACE_LABELS: Record<Surface, string> = {
  home_for_you: "Home: picked for you",
  home_because_viewed: "Home: because you viewed",
  home_trending: "Home: trending",
  home_new: "Home: new and noteworthy",
  home_bundles: "Home: bundle deals",
  listing_recommended: "Listing: recommended sort",
  pdp_similar: "Product: similar items",
  pdp_bundle: "Product: bought together",
  atc_goes_with: "Add to cart: goes well with",
  cart_complete: "Cart: complete your cart",
  cart_shipping_filler: "Cart: free-shipping filler",
  cart_bundles: "Cart: bundle offers",
  checkout_addons: "Checkout: add-ons",
  wishlist_more: "Wishlist: more like saved",
  wishlist_cheaper: "Wishlist: cheaper alternatives",
  order_next: "Order: next you might need",
  search_rerank: "Search: re-ranking",
  empty_state: "Empty states",
};

export function surfaceLabel(surface: string): string {
  return (SURFACE_LABELS as Record<string, string>)[surface] ?? surface;
}
