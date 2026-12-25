import { useEffect } from "react";

/**
 * Set the tab title from data that only exists in the browser (a product or category name).
 * Routes export a static title for the first paint; this refines it once the data has loaded.
 */
export function useDocumentTitle(title: string | null | undefined): void {
  useEffect(() => {
    if (title) document.title = `${title} · RecommendStore`;
  }, [title]);
}
