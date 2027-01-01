"use client";

import { useRef } from "react";
import Link from "next/link";
import { Plus } from "lucide-react";
import type { ItemCard, ItemTrace } from "@/lib/api/types";
import { formatMoney } from "@/lib/format";
import { productHref, type RecContext } from "@/lib/rec";
import { trackClick, useSeenTracking } from "@/lib/tracking";
import { TILE_SIZES } from "@/lib/photo";
import { cn } from "@/lib/utils";
import { useAddToCart } from "@/components/cart/use-add-to-cart";
import { WhyChip } from "@/components/rec/inspector";
import { Badge } from "@/components/ui/badge";
import { Skeleton } from "@/components/ui/skeleton";
import { CompareIconButton } from "./compare-button";
import { ProductImage } from "./product-image";
import { Rating } from "./rating";
import { WishlistIconButton } from "./wishlist-button";

export interface ProductTileProps {
  item: ItemCard;
  /** Set when the tile is part of a recommendation; drives seen / click / attribution. */
  rec?: RecContext | null;
  /** Lab inspector trace; shows the "why?" chip when present. */
  trace?: ItemTrace | null;
  size?: "default" | "compact";
  showCompare?: boolean;
  /** Open the add-to-cart confirmation after "Add" (default) or just show a toast. */
  confirmAdd?: boolean;
  /** Called when the tile link is followed (for example to close a drawer). */
  onNavigate?: () => void;
  /** Load the photo at once: for the tiles that are on screen when a listing opens. */
  eager?: boolean;
  /** Fetch the photo ahead of the page's other requests: the first tiles of a listing. */
  priority?: boolean;
  className?: string;
}

/**
 * The product tile (PLAN.md 5.3): its own surface, 24px radius, square photo, brand, two-line
 * title, rating, price; heart top right; one badge at most; "Add" appears on hover and is always
 * visible on touch devices.
 */
export function ProductTile({
  item,
  rec,
  trace,
  size = "default",
  showCompare,
  confirmAdd = true,
  onNavigate,
  eager,
  priority,
  className,
}: ProductTileProps) {
  const ref = useRef<HTMLElement>(null);
  useSeenTracking(ref, item.id, rec);
  const { add, pendingItemId } = useAddToCart();
  const compact = size === "compact";

  return (
    <article
      ref={ref}
      className={cn(
        "group relative flex h-full flex-col rounded-tile bg-surface",
        "has-[[data-tile-link]:focus-visible]:outline-2 has-[[data-tile-link]:focus-visible]:outline-offset-2 has-[[data-tile-link]:focus-visible]:outline-accent",
        compact ? "p-3" : "p-3 sm:p-5",
        className,
      )}
    >
      <div className="relative">
        <ProductImage
          src={item.image}
          alt=""
          eager={eager}
          priority={priority}
          sizes={TILE_SIZES}
          imgClassName="transition-transform duration-200 ease-out group-hover:scale-[1.03]"
        />
        {item.is_new ? (
          <Badge className="absolute top-0 left-0 bg-bg text-ink ring-1 ring-hairline">New</Badge>
        ) : null}
        {trace ? <WhyChip trace={trace} title={item.title} className="absolute bottom-1.5 left-1.5 z-10" /> : null}
      </div>

      <div className="absolute top-2 right-2 z-10 flex flex-col gap-1 sm:top-3 sm:right-3">
        <WishlistIconButton item={item} rec={rec} />
        {showCompare ? (
          <CompareIconButton
            item={item}
            className="opacity-0 transition-opacity duration-150 group-focus-within:opacity-100 group-hover:opacity-100 aria-pressed:opacity-100 pointer-coarse:opacity-100"
          />
        ) : null}
      </div>

      <div className={cn("flex flex-1 flex-col", compact ? "mt-2.5 gap-1" : "mt-3 gap-1 sm:mt-4")}>
        <p className="truncate text-xs text-ink-3">{item.brand}</p>
        <h3 className={cn("font-medium tracking-normal text-ink", compact ? "min-h-10 text-sm leading-5" : "min-h-10 text-sm leading-5 sm:min-h-11 sm:text-[15px] sm:leading-[22px]")}>
          <Link
            href={productHref(item.id, rec)}
            data-tile-link=""
            onClick={() => {
              trackClick(item.id, rec);
              onNavigate?.();
            }}
            // The clamp is on the link, not the heading: the link's own box is then the two visible
            // lines. Clamped on the heading, the link's box ran on below the tile over whatever
            // followed. Its ::after still covers the whole tile, which is its containing block.
            className="line-clamp-2 outline-none after:absolute after:inset-0 after:rounded-tile after:content-['']"
          >
            {item.title}
          </Link>
        </h3>
        <Rating average={item.rating_avg} count={item.rating_count} />
        <div className="mt-auto flex items-end justify-between gap-2 pt-2">
          <p className={cn("font-semibold tracking-tight text-ink tabular-nums", compact ? "text-base" : "text-base sm:text-lg")}>
            {formatMoney(item.price)}
          </p>
          <button
            type="button"
            aria-label={`Add ${item.title} to cart`}
            disabled={pendingItemId === item.id}
            onClick={() => add(item, { rec, confirm: confirmAdd })}
            className={cn(
              "relative z-10 inline-flex h-9 shrink-0 items-center justify-center gap-1 rounded-full bg-ink text-sm font-medium text-bg",
              "transition-[opacity,background-color] duration-150 ease-out hover:bg-ink/85 disabled:opacity-50",
              "opacity-0 group-focus-within:opacity-100 group-hover:opacity-100 pointer-coarse:size-11 pointer-coarse:opacity-100",
              compact ? "w-9" : "w-9 sm:w-auto sm:px-3.5 pointer-coarse:sm:w-auto",
            )}
          >
            <Plus className="size-4" aria-hidden="true" />
            {compact ? null : <span className="hidden sm:inline">Add</span>}
          </button>
        </div>
      </div>
    </article>
  );
}

export function ProductTileSkeleton({ size = "default" }: { size?: "default" | "compact" }) {
  const compact = size === "compact";
  return (
    <div className={cn("flex h-full flex-col rounded-tile bg-surface", compact ? "p-3" : "p-3 sm:p-5")}>
      <Skeleton className="aspect-square w-full rounded-2xl" />
      <div className={cn("flex flex-col gap-2", compact ? "mt-2.5" : "mt-3 sm:mt-4")}>
        <Skeleton className="h-3 w-1/3" />
        <Skeleton className="h-4 w-full" />
        <Skeleton className="h-4 w-2/3" />
        <Skeleton className="mt-2 h-5 w-1/4" />
      </div>
    </div>
  );
}
