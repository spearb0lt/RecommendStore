"use client";

import { errorMessage, useAddCartLine } from "@/lib/api/hooks";
import type { ItemCard } from "@/lib/api/types";
import type { RecContext } from "@/lib/rec";
import { toast, useUi } from "@/lib/store/ui";

interface AddOptions {
  quantity?: number;
  /** The recommendation this tile came from; sent to the cart endpoint for attribution. */
  rec?: RecContext | null;
  /** Open the "Added to cart" confirmation (with its "Goes well with" rail). Default true. */
  confirm?: boolean;
}

/**
 * Add to cart. The server records the add_to_cart event itself; the browser only passes
 * `request_id` and `position` along.
 */
export function useAddToCart() {
  const mutation = useAddCartLine();
  const showAdded = useUi((state) => state.showAdded);

  const add = (item: ItemCard, { quantity = 1, rec, confirm = true }: AddOptions = {}) => {
    // The button is disabled while the request runs, which drops the keyboard focus. Remember it
    // now, so the confirmation sheet can hand the focus back when it closes.
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    mutation.mutate(
      {
        item_id: item.id,
        quantity,
        request_id: rec?.requestId ?? null,
        position: rec?.position ?? null,
      },
      {
        onSuccess: () => {
          if (confirm) showAdded({ item, quantity, opener });
          else toast({ title: "Added to cart", description: item.title, tone: "success" });
        },
        onError: (error) =>
          toast({ title: "This could not be added to your cart", description: errorMessage(error), tone: "danger" }),
      },
    );
  };

  return {
    add,
    isPending: mutation.isPending,
    pendingItemId: mutation.isPending ? (mutation.variables?.item_id ?? null) : null,
  };
}
