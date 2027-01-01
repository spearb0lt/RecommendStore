"use client";

import { useEffect, useRef } from "react";
import Link from "next/link";
import { Dialog as DialogPrimitive } from "radix-ui";
import { CircleCheck, X } from "lucide-react";
import { formatMoney } from "@/lib/format";
import { useUi } from "@/lib/store/ui";
import { cn } from "@/lib/utils";
import { ProductImage } from "@/components/product/product-image";
import { SurfaceRail } from "@/components/rec/rec-rail";
import { Button, buttonClass } from "@/components/ui/button";

/**
 * Add-to-cart confirmation: what was added, where to go next, and the `atc_goes_with` rail
 * for the item just added. A bottom sheet on phones, a panel under the header on larger screens.
 */
export function AddedToCartSheet() {
  const added = useUi((state) => state.added);
  const closeAdded = useUi((state) => state.closeAdded);
  const setCartOpen = useUi((state) => state.setCartOpen);
  // `added` is already null when the sheet has closed, so the opener is kept here.
  const opener = useRef<HTMLElement | null>(null);
  useEffect(() => {
    if (added) opener.current = added.opener ?? null;
  }, [added]);

  return (
    <DialogPrimitive.Root
      open={added !== null}
      onOpenChange={(open) => {
        if (!open) closeAdded();
      }}
    >
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="fixed inset-0 z-50 bg-scrim data-[state=closed]:animate-fade-out data-[state=open]:animate-fade-in" />
        <DialogPrimitive.Content
          onCloseAutoFocus={(event) => {
            // Back to the button that added the item, unless the cart drawer has taken over or
            // that button has left the page.
            const target = opener.current;
            opener.current = null;
            if (!target || !target.isConnected || useUi.getState().cartOpen) return;
            event.preventDefault();
            target.focus();
          }}
          className={cn(
            "fixed z-50 flex max-h-[85dvh] flex-col overflow-y-auto bg-bg p-5 shadow-pop ring-1 ring-hairline",
            "inset-x-0 bottom-0 rounded-t-tile sm:inset-x-auto sm:top-20 sm:right-6 sm:bottom-auto sm:w-[30rem] sm:rounded-tile sm:p-6",
            "data-[state=closed]:animate-sheet-out data-[state=open]:animate-sheet-in",
          )}
        >
          <div className="flex items-center justify-between gap-4">
            <DialogPrimitive.Title className="flex items-center gap-2 text-lg font-semibold tracking-tight">
              <CircleCheck className="size-5 text-success" aria-hidden="true" />
              Added to cart
            </DialogPrimitive.Title>
            <DialogPrimitive.Close aria-label="Close" className={buttonClass("ghost", "icon", "-my-2 -mr-2")}>
              <X />
            </DialogPrimitive.Close>
          </div>

          {added ? (
            <>
              <div className="mt-4 flex items-center gap-4">
                <div className="w-20 shrink-0">
                  <ProductImage src={added.item.image} alt="" className="bg-surface dark:bg-well" />
                </div>
                <DialogPrimitive.Description asChild>
                  <div className="min-w-0">
                    <p className="line-clamp-2 text-sm font-medium text-ink">{added.item.title}</p>
                    <p className="mt-1 text-sm text-ink-2 tabular-nums">
                      Quantity {added.quantity} · {formatMoney(added.item.price)} each
                    </p>
                  </div>
                </DialogPrimitive.Description>
              </div>

              <div className="mt-5 grid grid-cols-2 gap-2">
                {/* This button is gone once the drawer is open: the drawer later gives focus back
                    to the control that added the item. */}
                <Button variant="secondary" onClick={() => setCartOpen(true, opener.current)}>
                  View cart
                </Button>
                <Button asChild variant="accent">
                  <Link href="/checkout" onClick={closeAdded}>
                    Checkout
                  </Link>
                </Button>
              </div>

              <SurfaceRail
                key={added.item.id}
                params={{ surface: "atc_goes_with", item_id: added.item.id, k: 3 }}
                size="compact"
                headingLevel="h3"
                onNavigate={closeAdded}
                wrapperClassName="mt-6 border-t border-hairline pt-5"
              />
            </>
          ) : (
            <DialogPrimitive.Description className="sr-only">The item was added to your cart.</DialogPrimitive.Description>
          )}
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  );
}
