import { memo } from "react";
import type { ItemCard } from "@/lib/api/types";
import { PRIORITY_TILES } from "@/lib/photo";
import type { RecContext } from "@/lib/rec";
import { cn } from "@/lib/utils";
import { ProductTile, ProductTileSkeleton } from "./product-tile";

/**
 * The catalog grid: 4 columns from 1280px, 3 from 1024px, 2 below; 24px gutters on desktop and
 * 12px on mobile. Tiles never touch and each sits on its own surface.
 *
 * Memoised: a page that draws again for another reason does not draw its tiles again, provided
 * it passes the same `items` and `recFor`.
 */
export const ProductGrid = memo(function ProductGrid({
  items,
  recFor,
  showCompare,
  className,
  label,
  eagerCount = 4,
  priorityCount = PRIORITY_TILES,
}: {
  items: ItemCard[];
  /** Attribution per tile, when the ordering came from a recommender. */
  recFor?: (item: ItemCard, index: number) => RecContext | null;
  showCompare?: boolean;
  className?: string;
  label?: string;
  /**
   * How many leading tiles load their photo at once. A lazy photo waits for layout before it is
   * requested, which delays the largest picture of a listing; the first row is always on screen.
   */
  eagerCount?: number;
  /** How many leading tiles ask for their photo at high priority. */
  priorityCount?: number;
}) {
  return (
    <ul className={cn("product-grid", className)} aria-label={label}>
      {items.map((item, index) => (
        <li key={item.id} className="min-w-0">
          <ProductTile item={item} rec={recFor?.(item, index) ?? null} showCompare={showCompare}
            eager={index < eagerCount}
            priority={index < priorityCount}
          />
        </li>
      ))}
    </ul>
  );
});

export function ProductGridSkeleton({ count = 8, className }: { count?: number; className?: string }) {
  return (
    <div className={cn("product-grid", className)} aria-hidden="true">
      {Array.from({ length: count }, (_, index) => (
        <ProductTileSkeleton key={index} />
      ))}
    </div>
  );
}
