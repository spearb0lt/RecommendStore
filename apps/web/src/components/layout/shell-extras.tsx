"use client";

import { useEffect } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Scale, X } from "lucide-react";
import { useIsDemoCatalog, useSession } from "@/lib/api/hooks";
import { useCompare } from "@/lib/store/compare";
import { useUi } from "@/lib/store/ui";
import { Button } from "@/components/ui/button";

/** Close the cart drawer and the add-to-cart sheet whenever the route changes. */
export function CloseOverlaysOnNavigate() {
  const pathname = usePathname();
  useEffect(() => {
    const { cartOpen, added, setCartOpen, closeAdded } = useUi.getState();
    if (cartOpen) setCartOpen(false);
    if (added) closeAdded();
  }, [pathname]);
  return null;
}

/** A slim notice when the API cannot be reached at all, so empty pages are explained. */
export function ApiStatusBanner() {
  const session = useSession();
  if (!session.isError) return null;
  return (
    <div role="alert" className="border-b border-hairline bg-surface">
      <div className="container-page flex flex-wrap items-center gap-x-4 gap-y-2 py-2.5 text-sm text-ink-2">
        <p className="min-w-0 flex-1">
          <span className="font-medium text-ink">The store API is not responding.</span> Pages will load, but without
          products, recommendations or your cart.
        </p>
        <Button variant="secondary" size="sm" disabled={session.isFetching} onClick={() => void session.refetch()}>
          {session.isFetching ? "Retrying…" : "Retry"}
        </Button>
      </div>
    </div>
  );
}

/**
 * Shown on every page when the API serves the made-up demo catalog (`reco serve demo`): the hero and
 * the footer describe the real catalog, and nothing on this server comes from it.
 */
export function DemoCatalogNotice() {
  const demo = useIsDemoCatalog();
  if (!demo) return null;
  return (
    <div role="note" aria-label="Demo catalog" className="border-b border-hairline bg-accent-wash">
      <p className="container-page py-2.5 text-sm text-ink-2">
        <span className="font-medium text-ink">Demo catalog.</span> Every product, price, rating, review and shopper
        here is made up, and the recommenders were fitted on generated purchases a moment ago. Nothing on this server
        comes from the Amazon Reviews dataset, and nothing measured here is a result.
      </p>
    </div>
  );
}

/** Floating shortcut to the compare page while the compare list has something in it. */
export function CompareTray() {
  const pathname = usePathname();
  const count = useCompare((state) => state.items.length);
  const clear = useCompare((state) => state.clear);
  if (count === 0 || pathname === "/compare") return null;
  return (
    <div className="pointer-events-none fixed inset-x-0 bottom-4 z-30 flex justify-center px-4">
      <div className="pointer-events-auto flex items-center gap-1 rounded-full bg-ink py-1 pr-1 pl-2 text-bg shadow-pop">
        <Link
          href="/compare"
          className="inline-flex h-10 items-center gap-2 rounded-full px-3 text-sm font-medium"
        >
          <Scale className="size-4" aria-hidden="true" />
          Compare {count} {count === 1 ? "product" : "products"}
        </Link>
        <button
          type="button"
          aria-label="Clear the compare list"
          onClick={clear}
          className="inline-flex size-10 items-center justify-center rounded-full text-bg/70 hover:bg-bg/15 hover:text-bg"
        >
          <X className="size-4" aria-hidden="true" />
        </button>
      </div>
    </div>
  );
}
