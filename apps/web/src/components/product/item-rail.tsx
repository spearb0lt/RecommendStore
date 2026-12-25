"use client";

import { useId, type ReactNode } from "react";
import type { ItemCard } from "@/lib/api/types";
import { cn } from "@/lib/utils";
import { ScrollerArrows, ScrollerList, useScroller } from "@/components/rec/scroller";
import { ProductTile } from "./product-tile";

/**
 * A horizontal row of products that is NOT a recommendation (recently viewed, a persona's
 * sample items). No request id, so nothing here is logged as an impression.
 */
export function ItemRail({
  title,
  subtitle,
  items,
  action,
  size = "default",
  headingLevel = "h2",
  className,
}: {
  title: string;
  subtitle?: string;
  items: ItemCard[];
  action?: ReactNode;
  size?: "default" | "compact";
  headingLevel?: "h2" | "h3";
  className?: string;
}) {
  const headingId = useId();
  const { ref, edges, scrollByPage } = useScroller(items.map((item) => item.id).join(","));
  if (items.length === 0) return null;
  const Heading = headingLevel;
  const compact = size === "compact";
  return (
    <section aria-labelledby={headingId} className={cn("min-w-0", className)}>
      <div className={cn("flex items-end justify-between gap-4", compact ? "mb-3" : "mb-5 md:mb-7")}>
        <div className="min-w-0">
          <Heading
            id={headingId}
            className={cn("font-semibold tracking-tight text-ink", compact ? "text-base" : "text-2xl md:text-3xl")}
          >
            {title}
          </Heading>
          {subtitle ? <p className={cn("text-ink-3", compact ? "text-xs" : "mt-1.5 text-sm")}>{subtitle}</p> : null}
        </div>
        <div className="flex shrink-0 items-center gap-3">
          {action}
          <ScrollerArrows edges={edges} onScroll={scrollByPage} label={title} />
        </div>
      </div>
      <ScrollerList listRef={ref} label={title} size={size}>
        {items.map((item) => (
          <ProductTile key={item.id} item={item} size={size} />
        ))}
      </ScrollerList>
    </section>
  );
}
