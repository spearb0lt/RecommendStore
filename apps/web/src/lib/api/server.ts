import "server-only";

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
