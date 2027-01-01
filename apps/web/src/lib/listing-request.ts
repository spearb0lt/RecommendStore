import type { ItemFilters, SortKey } from "@/lib/api/types";

export const LISTING_PAGE_SIZE = 24; // divides evenly into 2, 3 and 4 columns
export const DEFAULT_SORT: SortKey = "recommended";

export type ListingScope =
  | { kind: "dept"; dept: string }
  | { kind: "category"; categoryId: number }
  | { kind: "search" };

/** What the filter bar holds; every field comes from the address of the page. */
export interface ListingFilters {
  brands: string[];
  minPrice?: number;
  maxPrice?: number;
  minRating?: number;
  /** Sub-category chosen with the chip (query param `category_id`). */
  categoryId?: number;
  /** Department chosen with the chip; only offered on search. */
  dept?: string;
}

const NO_FILTERS: ListingFilters = { brands: [] };

/**
 * The request a listing sends for its products. With only a scope it is the request of a listing
 * opened without filters, sort or page in its address; the document's inline script asks for that
 * one ahead of the page's scripts (`lib/listing-start`), so both must come from here.
 */
export function listingRequest(
  scope: ListingScope,
  filters: ListingFilters = NO_FILTERS,
  sort: SortKey = DEFAULT_SORT,
  page = 1,
): ItemFilters {
  return {
    dept: scope.kind === "dept" ? scope.dept : filters.dept,
    category_id: filters.categoryId ?? (scope.kind === "category" ? scope.categoryId : undefined),
    brand: filters.brands.length > 0 ? filters.brands : undefined,
    min_price: filters.minPrice,
    max_price: filters.maxPrice,
    min_rating: filters.minRating,
    sort,
    page,
    page_size: LISTING_PAGE_SIZE,
    facets: true,
  };
}
