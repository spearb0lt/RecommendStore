"use client";

import Link from "next/link";
import { ShoppingBag } from "lucide-react";
import { cartSignature, useCart } from "@/lib/api/hooks";
import { pluralize } from "@/lib/format";
import { useUi } from "@/lib/store/ui";
import { SurfaceRail } from "@/components/rec/rec-rail";
import { EmptyState, ErrorState, LoadingStatus } from "@/components/states/states";
import { Button } from "@/components/ui/button";
import { Dialog, DrawerContent } from "@/components/ui/dialog";
import { Skeleton } from "@/components/ui/skeleton";
import { CartLineRow, CartTotals, FreeShippingBar } from "./cart-parts";

/** The cart as a right-hand drawer, reachable from every page. */
export function CartDrawer() {
  const open = useUi((state) => state.cartOpen);
  const setOpen = useUi((state) => state.setCartOpen);
  const cart = useCart(open);
  const close = () => setOpen(false);
  const data = cart.data;
  const hasLines = !!data && data.lines.length > 0;

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DrawerContent
        onCloseAutoFocus={(event) => {
          // Focus goes back to the control the drawer was opened from; failing that (it has left
          // the page, or nothing had focus) to the header's cart button, not to the top of the page.
          const remembered = useUi.getState().cartReturn;
          const target = remembered?.isConnected
            ? remembered
            : document.querySelector<HTMLElement>("[data-cart-button]");
          if (!target) return;
          event.preventDefault();
          target.focus();
        }}
        title="Your cart"
        description={data ? pluralize(data.item_count, "item") : undefined}
        footer={
          hasLines && data ? (
            <div className="flex flex-col gap-4">
              <CartTotals cart={data} />
              <div className="grid grid-cols-2 gap-2">
                <Button asChild variant="secondary">
                  <Link href="/cart" onClick={close}>
                    View cart
                  </Link>
                </Button>
                <Button asChild variant="accent">
                  <Link href="/checkout" onClick={close}>
                    Checkout
                  </Link>
                </Button>
              </div>
            </div>
          ) : undefined
        }
      >
        {cart.isPending ? (
          <div className="flex flex-col gap-4 p-5">
            <LoadingStatus label="Loading your cart" />
            {[0, 1].map((row) => (
              <div key={row} className="flex gap-4">
                <Skeleton className="size-20 rounded-2xl" />
                <div className="flex flex-1 flex-col gap-2">
                  <Skeleton className="h-3 w-1/4" />
                  <Skeleton className="h-4 w-full" />
                  <Skeleton className="h-4 w-1/3" />
                </div>
              </div>
            ))}
          </div>
        ) : cart.isError ? (
          <ErrorState error={cart.error} onRetry={() => void cart.refetch()} />
        ) : hasLines && data ? (
          <div className="flex flex-col gap-2 px-5 pb-6">
            <FreeShippingBar cart={data} className="mt-5" />
            <ul className="divide-y divide-hairline">
              {data.lines.map((line) => (
                <CartLineRow key={line.item.id} line={line} compact onNavigate={close} />
              ))}
            </ul>
            <SurfaceRail
              params={{ surface: data.free_shipping_remaining > 0 ? "cart_shipping_filler" : "cart_complete", k: 6 }}
              context={cartSignature(data)}
              size="compact"
              headingLevel="h3"
              confirmAdd={false}
              skeleton={false}
              onNavigate={close}
              wrapperClassName="border-t border-hairline pt-5"
            />
          </div>
        ) : (
          <div className="px-5 pb-6">
            <EmptyState
              icon={<ShoppingBag />}
              title="Your cart is empty"
              description="Items you add will appear here."
              action={
                <Button asChild>
                  <Link href="/" onClick={close}>
                    Start shopping
                  </Link>
                </Button>
              }
            />
            <SurfaceRail
              params={{ surface: "empty_state", k: 6 }}
              size="compact"
              headingLevel="h3"
              confirmAdd={false}
              skeleton={false}
              onNavigate={close}
            />
          </div>
        )}
      </DrawerContent>
    </Dialog>
  );
}
