"use client";

import Link from "next/link";
import { Heart } from "lucide-react";
import { useWishlist, wishlistSignature } from "@/lib/api/hooks";
import { pluralize } from "@/lib/format";
import { PageHeader } from "@/components/layout/page-header";
import { ProductGrid, ProductGridSkeleton } from "@/components/product/product-grid";
import { SurfaceRail } from "@/components/rec/rec-rail";
import { EmptyState, ErrorState, LoadingStatus } from "@/components/states/states";
import { Button } from "@/components/ui/button";

export function WishlistView() {
  const wishlist = useWishlist();
  const items = wishlist.data?.items ?? [];

  return (
    <div className="container-page pt-8 md:pt-12">
      <PageHeader
        title="Wishlist"
        description={wishlist.data && items.length > 0 ? `${pluralize(items.length, "saved item")}` : undefined}
      />
      <div className="mt-8">
        {wishlist.isPending ? (
          <>
            <LoadingStatus label="Loading your wishlist" />
            <ProductGridSkeleton count={4} />
          </>
        ) : wishlist.isError ? (
          <ErrorState error={wishlist.error} onRetry={() => void wishlist.refetch()} />
        ) : items.length === 0 ? (
          <>
            <EmptyState
              icon={<Heart />}
              title="Nothing saved yet"
              description="Tap the heart on any product to keep it here."
              action={
                <Button asChild>
                  <Link href="/">Browse the store</Link>
                </Button>
              }
            />
            <SurfaceRail params={{ surface: "empty_state", k: 12 }} wrapperClassName="mt-10" />
          </>
        ) : (
          <>
            <h2 className="sr-only">Saved products</h2>
            <ProductGrid items={items} label="Saved items" showCompare />
            {/* Surface 13: more like the saved items. */}
            <SurfaceRail
              params={{ surface: "wishlist_more", k: 12 }}
              context={wishlistSignature(wishlist.data)}
              wrapperClassName="mt-16 md:mt-24"
            />
            {/* The other half of surface 13: the same kind of product for less. Hidden when there is none. */}
            <SurfaceRail
              params={{ surface: "wishlist_cheaper", k: 12 }}
              context={wishlistSignature(wishlist.data)}
              wrapperClassName="mt-16 md:mt-24"
            />
          </>
        )}
      </div>
    </div>
  );
}
