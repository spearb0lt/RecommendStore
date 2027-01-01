import "server-only";
import { cache } from "react";
import { photoOrigin } from "@/lib/photo";

/**
 * The few API calls the web server makes itself while it builds a page. Everything else is fetched
 * by the browser, which owns the session cookie; these calls carry no cookie, and the API routes
 * behind them take no visitor and create none.
 */
const API_URL = (process.env.API_URL ?? "http://localhost:8000").replace(/\/+$/, "");

export interface ItemSummary {
  id: number;
  title: string;
  brand: string;
  dept_name: string;
  /** The photo the product page shows first. */
  image: string | null;
}

/**
 * Title and main photo of a product, or null when the API cannot say in time. The page works
 * without it (the browser fetches the product anyway), so a slow or absent API must not hold it up.
 */
export async function getItemSummary(id: number): Promise<ItemSummary | null> {
  if (!Number.isSafeInteger(id) || id < 0) return null;
  try {
    const response = await fetch(`${API_URL}/v1/items/${id}/summary`, {
      signal: AbortSignal.timeout(1500),
      cache: "no-store",
    });
    if (!response.ok) return null;
    return (await response.json()) as ItemSummary;
  } catch {
    return null;
  }
}

/** A visitor-free GET of the catalog that must never hold a page up; null when it cannot answer. */
async function catalog<T>(path: string): Promise<T | null> {
  try {
    const response = await fetch(`${API_URL}${path}`, { signal: AbortSignal.timeout(1500), cache: "no-store" });
    if (!response.ok) return null;
    return (await response.json()) as T;
  } catch {
    return null;
  }
}

interface CategoryBranch {
  id: number;
  name: string;
  children: CategoryBranch[];
}

function trailTo(nodes: CategoryBranch[], id: number, trail: ListingName[] = []): ListingName[] | null {
  for (const node of nodes) {
    const here = [...trail, { id: node.id, name: node.name }];
    if (node.id === id) return here;
    const found = trailTo(node.children, id, here);
    if (found) return found;
  }
  return null;
}

/** One step of a category's path from its department down. */
export interface ListingName {
  id: number;
  name: string;
}

/**
 * The names on the way to a category, department first, or null. A listing's title and breadcrumb
 * come from here so that they are on the page before the browser has asked for anything; without
 * them the title changes after the products have appeared and pushes the grid down.
 */
export const getCategoryTrail = cache(async (id: number): Promise<ListingName[] | null> => {
  if (!Number.isSafeInteger(id) || id < 0) return null;
  const tree = await catalog<CategoryBranch[]>("/v1/categories");
  return tree ? trailTo(tree, id) : null;
});

interface DepartmentEntry {
  slug: string;
  name: string;
  image: string | null;
}

const getDepartments = cache(() => catalog<DepartmentEntry[]>("/v1/departments"));

/** A department's display name, or null. */
export async function getDepartmentName(slug: string): Promise<string | null> {
  return (await getDepartments())?.find((entry) => entry.slug === slug)?.name ?? null;
}

/**
 * The host the catalog's photos come from, or null (the demo catalog's pictures are inline). Taken
 * from a department's cover photo: every photo of a catalog sits on the same host.
 */
export async function getPhotoOrigin(): Promise<string | null> {
  const cover = (await getDepartments())?.find((entry) => entry.image)?.image;
  return photoOrigin(cover);
}
