"use client";

import Link from "next/link";
import { ShoppingBag } from "lucide-react";
import { cartSignature, useCart } from "@/lib/api/hooks";
import { pluralize } from "@/lib/format";
import { CartLineRow, CartTotals, CouponForm, FreeShippingBar } from "@/components/cart/cart-parts";
import { PageHeader } from "@/components/layout/page-header";
import { SurfaceRail } from "@/components/rec/rec-rail";
import { EmptyState, ErrorState, LoadingStatus } from "@/components/states/states";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";

export function CartView() {
  const cart = useCart();
  const data = cart.data;

  if (cart.isPending) {
    return (
      <div className="container-page pt-8 md:pt-12">
        <LoadingStatus label="Loading your cart" />
        <Skeleton className="h-10 w-40" />
        <div className="mt-8 grid gap-10 lg:grid-cols-[minmax(0,1fr)_24rem] lg:gap-16">
          <div className="flex flex-col gap-6">
            {[0, 1, 2].map((row) => (
              <div key={row} className="flex gap-6">
                <Skeleton className="size-24 rounded-2xl sm:size-32" />
                <div className="flex flex-1 flex-col gap-2">
                  <Skeleton className="h-3 w-1/5" />
                  <Skeleton className="h-5 w-3/4" />
                  <Skeleton className="h-4 w-1/4" />
                </div>
              </div>
            ))}
          </div>
          <Skeleton className="h-72 rounded-tile" />
        </div>
      </div>
    );
  }

  if (cart.isError) {
    return (
      <div className="container-page section-pad">
        <ErrorState error={cart.error} onRetry={() => void cart.refetch()} />
      </div>
    );
  }

  if (!data || data.lines.length === 0) {
    return (
      <div className="container-page pt-8 md:pt-12">
        <PageHeader title="Cart" />
        <EmptyState
          icon={<ShoppingBag />}
          title="Your cart is empty"
          description="Add something from the catalog and it will appear here."
          action={
            <Button asChild>
              <Link href="/">Start shopping</Link>
            </Button>
          }
        />
        <SurfaceRail params={{ surface: "empty_state", k: 12 }} wrapperClassName="mt-10" />
      </div>
    );
  }

  const signature = cartSignature(data);

  return (
    <div className="container-page pt-8 md:pt-12">
      <PageHeader title="Cart" description={pluralize(data.item_count, "item")} />

      <div className="mt-8 grid gap-10 lg:grid-cols-[minmax(0,1fr)_24rem] lg:gap-16">
        <section aria-label="Items in your cart" className="min-w-0">
          <FreeShippingBar cart={data} />
          <ul className="mt-2 divide-y divide-hairline">
            {data.lines.map((line) => (
              <CartLineRow key={line.item.id} line={line} />
            ))}
          </ul>
        </section>

        <aside aria-label="Order summary" className="lg:sticky lg:top-[calc(var(--header-h,4rem)+1.5rem)] lg:self-start">
          <div className="flex flex-col gap-6 rounded-tile bg-surface p-6">
            <h2 className="text-lg font-semibold tracking-tight">Summary</h2>
            <CouponForm cart={data} />
            <CartTotals cart={data} />
            <Button asChild variant="accent" size="lg">
              <Link href="/checkout">Checkout</Link>
            </Button>
            <p className="text-xs text-ink-3">
              Checkout is simulated. No payment details are requested and nothing is shipped.
            </p>
          </div>
        </aside>
      </div>

      <div className="mt-16 flex flex-col gap-16 md:mt-24 md:gap-24">
        {/* Surface 10: only useful while the cart is short of the free-shipping threshold. */}
        <SurfaceRail
          params={{ surface: "cart_shipping_filler", k: 12 }}
          context={signature}
          enabled={data.free_shipping_remaining > 0}
          confirmAdd={false}
          skeleton={false}
        />
        {/* Surface 11: bundle offers for what is in the cart. */}
        <SurfaceRail params={{ surface: "cart_bundles" }} context={signature} skeleton={false} />
        {/* Surface 9: basket completion. */}
        <SurfaceRail params={{ surface: "cart_complete", k: 12 }} context={signature} confirmAdd={false} />
      </div>
    </div>
  );
}
