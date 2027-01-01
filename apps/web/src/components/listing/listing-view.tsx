"use client";

import { useDeferredValue, useMemo } from "react";
import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { ChevronRight, SearchX } from "lucide-react";
import { useCategories, useDepartments, useItems, useSearch } from "@/lib/api/hooks";
import { SORT_KEYS, type CategoryNode, type ItemCard, type SortKey } from "@/lib/api/types";
import { formatInt } from "@/lib/format";
import { DEFAULT_SORT, listingRequest, type ListingScope } from "@/lib/listing-request";
import { useDocumentTitle } from "@/lib/use-document-title";
import { cn, parseId, parseNumber, titleCase } from "@/lib/utils";
import { ProductGrid, ProductGridSkeleton } from "@/components/product/product-grid";
import { SurfaceRail } from "@/components/rec/rec-rail";
import { EmptyState, ErrorState, LoadingStatus } from "@/components/states/states";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { FilterBar, type FilterChange, type ListingFilters } from "./filter-bar";
import { Pagination } from "./pagination";

/**
 * What the web server already knows about a listing when it sends the page: its name and, for a
 * category, the names on the way to it. Used until the browser's own copy of the catalog tree has
 * arrived, so the heading is the same before and after.
 */
export interface KnownListing {
  title: string;
  trail?: Array<{ id: number; name: string }>;
}

export type { ListingScope };

const SORT_LABELS: Record<SortKey, string> = {
  recommended: "Recommended",
  popular: "Most popular",
  rating: "Highest rated",
  price_asc: "Price: low to high",
  price_desc: "Price: high to low",
  newest: "Newest",
};

function isSortKey(value: string | null): value is SortKey {
  return value !== null && (SORT_KEYS as readonly string[]).includes(value);
}

/** Depth-first search for a category; returns the path from the root to the node. */
function findCategoryPath(nodes: CategoryNode[], id: number, trail: CategoryNode[] = []): CategoryNode[] | null {
  for (const node of nodes) {
    const path = [...trail, node];
    if (node.id === id) return path;
    const found = findCategoryPath(node.children, id, path);
    if (found) return found;
  }
  return null;
}

function Breadcrumb({ items }: { items: Array<{ label: string; href?: string }> }) {
  return (
    <nav aria-label="Breadcrumb">
      <ol className="flex flex-wrap items-center gap-1 text-sm text-ink-3">
        {items.map((item, index) => (
          <li key={`${item.label}-${index}`} className="flex items-center gap-1">
            {index > 0 ? <ChevronRight className="size-3.5" aria-hidden="true" /> : null}
            {item.href ? (
              <Link href={item.href} className="underline-offset-4 hover:text-ink hover:underline">
                {item.label}
              </Link>
            ) : (
              <span aria-current="page" className="text-ink-2">
                {item.label}
              </span>
            )}
          </li>
        ))}
      </ol>
    </nav>
  );
}

/**
 * Department, category and search listings share this view. Filters, sort and page live in the
 * URL (so a listing can be linked and the back button undoes a filter) and are sent to the API
 * unchanged; the grid shows exactly what the API returns.
 */
export function ListingView({ scope, known }: { scope: ListingScope; known?: KnownListing | null }) {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();

  const q = scope.kind === "search" ? (searchParams.get("q") ?? "").trim() : "";
  const sortParam = searchParams.get("sort");
  const sort: SortKey = isSortKey(sortParam) ? sortParam : DEFAULT_SORT;
  const page = parseId(searchParams.get("page")) ?? 1;
  const filters: ListingFilters = {
    brands: searchParams.getAll("brand").filter(Boolean),
    minPrice: parseNumber(searchParams.get("min_price")),
    maxPrice: parseNumber(searchParams.get("max_price")),
    minRating: parseNumber(searchParams.get("min_rating")),
    categoryId: parseId(searchParams.get("category_id")) ?? undefined,
    dept: scope.kind === "search" ? searchParams.get("dept") || undefined : undefined,
  };

  const request = listingRequest(scope, filters, sort, page);

  const isSearch = scope.kind === "search";
  const itemsQuery = useItems(request, !isSearch);
  const searchQuery = useSearch({ q, ...request }, isSearch);
  const query = isSearch ? searchQuery : itemsQuery;
  const data = query.data;
  // The grid is drawn from a deferred copy: React then builds the tiles in short slices between
  // other work, where an answer drawn at once holds the page for the whole grid.
  const gridData = useDeferredValue(data);
  const recFor = useMemo(() => {
    const requestId = gridData?.request_id;
    if (!gridData || !requestId) return undefined;
    const first = (gridData.page - 1) * gridData.page_size;
    return (_item: ItemCard, index: number) => ({ requestId, position: first + index });
  }, [gridData]);

  const departments = useDepartments();
  const categories = useCategories(undefined, scope.kind === "category");

  // ---- titles and breadcrumbs -------------------------------------------------------------
  let title = "Products";
  let crumbs: Array<{ label: string; href?: string }> = [{ label: "Home", href: "/" }];
  if (scope.kind === "dept") {
    title = departments.data?.find((entry) => entry.slug === scope.dept)?.name ?? known?.title ?? titleCase(scope.dept);
    crumbs = [...crumbs, { label: title }];
  } else if (scope.kind === "category") {
    const path = categories.data ? findCategoryPath(categories.data, scope.categoryId) : (known?.trail ?? null);
    if (path) {
      title = path[path.length - 1].name;
      crumbs = [
        ...crumbs,
        ...path.map((node, index) =>
          index === path.length - 1 ? { label: node.name } : { label: node.name, href: `/c/${node.id}` },
        ),
      ];
    } else {
      title = known?.title ?? data?.items[0]?.category_path.at(-1) ?? "Category";
      crumbs = [...crumbs, { label: title }];
    }
  } else {
    title = q ? `Results for “${q}”` : "Search";
    crumbs = [...crumbs, { label: "Search" }];
  }
  useDocumentTitle(isSearch ? (q ? `Search: ${q}` : "Search") : title);

  // ---- URL updates ------------------------------------------------------------------------
  const push = (mutate: (params: URLSearchParams) => void, scroll = false) => {
    const params = new URLSearchParams(searchParams.toString());
    mutate(params);
    const text = params.toString();
    router.push(text ? `${pathname}?${text}` : pathname, { scroll });
  };

  const setOrDelete = (params: URLSearchParams, key: string, value: string | number | null | undefined) => {
    if (value === null || value === undefined || value === "") params.delete(key);
    else params.set(key, String(value));
  };

  const onFilterChange = (change: FilterChange) =>
    push((params) => {
      if ("brands" in change) {
        params.delete("brand");
        for (const brand of (change.brands as string[] | null) ?? []) params.append("brand", brand);
      }
      if ("minPrice" in change) setOrDelete(params, "min_price", change.minPrice as number | null);
      if ("maxPrice" in change) setOrDelete(params, "max_price", change.maxPrice as number | null);
      if ("minRating" in change) setOrDelete(params, "min_rating", change.minRating as number | null);
      if ("categoryId" in change) setOrDelete(params, "category_id", change.categoryId as number | null);
      if ("dept" in change) setOrDelete(params, "dept", change.dept as string | null);
      params.delete("page"); // a new filter always starts at the first page
    });

  const clearFilters = () =>
    push((params) => {
      for (const key of ["brand", "min_price", "max_price", "min_rating", "category_id", "dept", "page"]) {
        params.delete(key);
      }
    });

  const onSortChange = (next: SortKey) =>
    push((params) => {
      if (next === "recommended") params.delete("sort");
      else params.set("sort", next);
      params.delete("page");
    });

  const onPageChange = (next: number) =>
    push((params) => {
      if (next <= 1) params.delete("page");
      else params.set("page", String(next));
    }, true);

  const anyFilter =
    filters.brands.length > 0 ||
    filters.minPrice !== undefined ||
    filters.maxPrice !== undefined ||
    filters.minRating !== undefined ||
    filters.categoryId !== undefined ||
    filters.dept !== undefined;

  const sortOptions = SORT_KEYS.map((key) => ({
    value: key,
    label: key === "recommended" && isSearch ? "Best match" : SORT_LABELS[key],
  }));

  const needsQuery = isSearch && q.length === 0;
  const totalPages = data ? Math.max(1, Math.ceil(data.total / Math.max(1, data.page_size))) : 1;

  return (
    <div>
      <div className="container-page pt-8 pb-6 md:pt-12 md:pb-8">
        <Breadcrumb items={crumbs} />
        <h1 className="mt-4 text-3xl md:text-4xl">{title}</h1>
        <div className="mt-3 flex min-h-6 flex-wrap items-center gap-x-3 gap-y-1 text-sm text-ink-2" aria-live="polite">
          {needsQuery ? (
            <span>Type in the search box above to find products.</span>
          ) : query.isPending ? (
            <Skeleton className="h-4 w-28" />
          ) : data ? (
            <>
              <span className="tabular-nums">
                {formatInt(data.total)} {data.total === 1 ? "result" : "results"}
              </span>
              {data.policy ? (
                <span className="text-xs text-ink-3">
                  Ordered by <span className="text-ink-2">{data.policy.name}</span>
                </span>
              ) : null}
            </>
          ) : null}
        </div>
        {data?.corrected_query && data.corrected_query !== q ? (
          <p className="mt-3 text-sm text-ink-2">
            Showing results for <span className="font-medium text-ink">“{data.corrected_query}”</span> instead of “{q}”.
          </p>
        ) : null}
      </div>

      {needsQuery ? null : (
        <FilterBar
          facets={data?.facets ?? null}
          filters={filters}
          onChange={onFilterChange}
          onClear={clearFilters}
          sort={sort}
          sortOptions={sortOptions}
          onSortChange={onSortChange}
          showDepartment={isSearch}
          disabled={query.isPending}
        />
      )}

      <div className="container-page pt-6 md:pt-8">
        {needsQuery ? (
          <>
            <EmptyState
              icon={<SearchX />}
              title="What are you looking for?"
              description="Search by product name, brand or category."
            />
            <SurfaceRail params={{ surface: "empty_state", k: 12 }} wrapperClassName="mt-10" />
          </>
        ) : query.isPending ? (
          <>
            <LoadingStatus label="Loading products" />
            <ProductGridSkeleton count={12} />
          </>
        ) : query.isError ? (
          <ErrorState error={query.error} onRetry={() => void query.refetch()} />
        ) : data && data.items.length === 0 ? (
          <>
            <EmptyState
              icon={<SearchX />}
              title={
                isSearch
                  ? `No results for “${q}”`
                  : anyFilter
                    ? "No products match these filters"
                    : "There are no products here yet"
              }
              description={
                anyFilter
                  ? "Try removing a filter or widening the price range."
                  : isSearch
                    ? "Check the spelling, or try a broader term."
                    : undefined
              }
              action={
                anyFilter ? (
                  <Button variant="secondary" onClick={clearFilters}>
                    Clear all filters
                  </Button>
                ) : undefined
              }
            />
            {/* Zero results: recover the session with the empty-state surface. */}
            <SurfaceRail params={{ surface: "empty_state", k: 12 }} wrapperClassName="mt-10" />
          </>
        ) : data ? (
          <>
            <div
              aria-busy={query.isPlaceholderData}
              className={cn("transition-opacity duration-150 ease-out", query.isPlaceholderData && "opacity-60")}
            >
              {/* The tiles are level-3 headings; this gives them a level-2 parent under the page title. */}
              <h2 className="sr-only">Products</h2>
              {gridData ? (
                <ProductGrid items={gridData.items} label={title} showCompare recFor={recFor} />
              ) : (
                <ProductGridSkeleton count={12} />
              )}
            </div>
            <Pagination page={data.page} totalPages={totalPages} onPageChange={onPageChange} className="mt-12" />
          </>
        ) : null}
      </div>
    </div>
  );
}

export function ListingFallback() {
  return (
    <div>
      <div className="container-page pt-8 pb-6 md:pt-12 md:pb-8">
        <LoadingStatus label="Loading products" />
        <Skeleton className="h-4 w-40" />
        <Skeleton className="mt-4 h-10 w-72 max-w-full" />
        <Skeleton className="mt-3 h-4 w-28" />
      </div>
      <div className="container-page pt-6 md:pt-8">
        <ProductGridSkeleton count={12} />
      </div>
    </div>
  );
}

export function DepartmentListing({ dept, name }: { dept: string; name?: string | null }) {
  return <ListingView scope={{ kind: "dept", dept }} known={name ? { title: name } : null} />;
}

export function CategoryListing({
  categoryId,
  trail,
}: {
  categoryId: string;
  trail?: Array<{ id: number; name: string }> | null;
}) {
  const id = parseId(categoryId);
  if (id === null) {
    return (
      <div className="container-page section-pad">
        <EmptyState
          icon={<SearchX />}
          title="This category does not exist"
          description="The address does not point to a category in the catalog."
          action={
            <Button asChild>
              <Link href="/">Go to home</Link>
            </Button>
          }
        />
        <SurfaceRail params={{ surface: "empty_state", k: 12 }} wrapperClassName="mt-10" />
      </div>
    );
  }
  const last = trail?.at(-1);
  return <ListingView scope={{ kind: "category", categoryId: id }} known={last ? { title: last.name, trail: trail ?? undefined } : null} />;
}

export function SearchListing() {
  return <ListingView scope={{ kind: "search" }} />;
}
