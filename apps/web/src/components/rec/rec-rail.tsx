"use client";

import { useId } from "react";
import { useLabState, useRecommendations } from "@/lib/api/hooks";
import type { RecParams, RecResponse } from "@/lib/api/types";
import { useRevealed } from "@/lib/use-revealed";
import { titleCase, cn } from "@/lib/utils";
import { BundleCard } from "@/components/product/bundle-card";
import { ProductTile, ProductTileSkeleton } from "@/components/product/product-tile";
import { LoadingStatus } from "@/components/states/states";
import { Badge } from "@/components/ui/badge";
import { Skeleton } from "@/components/ui/skeleton";
import { ScrollerArrows, ScrollerList, useScroller, type ScrollerSize } from "./scroller";

export interface RecRailProps {
  rec: RecResponse | null | undefined;
  size?: "default" | "compact";
  /** Heading level for the rail title; rails are page sections, so h2 unless nested. */
  headingLevel?: "h2" | "h3";
  /** Passed to each tile: open the add-to-cart confirmation, or only show a toast. */
  confirmAdd?: boolean;
  onNavigate?: () => void;
  className?: string;
}

/**
 * The one recommendation rail, used by every surface.
 *
 * - The title and subtitle come from the API verbatim; the UI never invents its own.
 * - The serving policy is named in a quiet caption, and a tag says so when that policy was
 *   trained on simulated data.
 * - Bundle surfaces (`pdp_bundle`, `cart_bundles`, `home_bundles`) render their `bundles` as bundle cards.
 * - A response with nothing in it renders nothing at all.
 */
export function RecRail({ rec, size = "default", headingLevel = "h2", confirmAdd, onNavigate, className }: RecRailProps) {
  const headingId = useId();
  const lab = useLabState();
  const { ref, edges, scrollByPage } = useScroller(rec?.request_id);
  const [sectionRef, revealed] = useRevealed<HTMLElement>();

  if (!rec) return null;
  const showBundles = rec.bundles.length > 0;
  if (!showBundles && rec.items.length === 0) return null;

  const Heading = headingLevel;
  const compact = size === "compact";
  const scrollerSize: ScrollerSize = showBundles ? "wide" : compact ? "compact" : "default";

  return (
    <section
      ref={sectionRef}
      aria-labelledby={headingId}
      // What is in a rail is sampled on every request; the screenshot tests mask rails by this.
      data-rec-surface={rec.surface}
      // Fades and rises 8px the first time it comes into view (`globals.css`).
      data-reveal={revealed ? "shown" : "waiting"}
      className={cn("min-w-0", className)}
    >
      <div className={cn("flex items-end justify-between gap-4", compact ? "mb-3" : "mb-5 md:mb-7")}>
        <div className="min-w-0">
          <Heading
            id={headingId}
            className={cn("font-semibold tracking-tight text-ink", compact ? "text-base" : "text-2xl md:text-3xl")}
          >
            {rec.title}
          </Heading>
          {rec.subtitle ? (
            <p className={cn("text-ink-2", compact ? "text-sm" : "mt-1.5 text-base md:text-lg")}>{rec.subtitle}</p>
          ) : null}
          <p className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-ink-3">
            <span>
              Ranked by <span className="text-ink-2">{rec.policy.name}</span>
              {lab.enabled ? <span className="font-mono"> · v{rec.policy.version}</span> : null}
            </span>
            {lab.enabled && rec.reward_preset ? <span>· reward: {titleCase(rec.reward_preset)}</span> : null}
            {lab.enabled && rec.latency_ms !== null ? (
              <span className="font-mono">· {Math.round(rec.latency_ms)} ms</span>
            ) : null}
            {rec.simulated_training_data ? <Badge tone="warning">trained on simulated data</Badge> : null}
          </p>
        </div>
        <ScrollerArrows edges={edges} onScroll={scrollByPage} label={rec.title} />
      </div>

      <ScrollerList listRef={ref} label={rec.title} size={scrollerSize}>
        {showBundles
          ? rec.bundles.map((bundle) => (
              <BundleCard key={bundle.bundle_id} bundle={bundle} requestId={rec.request_id} />
            ))
          : rec.items.map((entry) => (
              <ProductTile
                key={entry.item.id}
                item={entry.item}
                rec={{ requestId: rec.request_id, position: entry.position }}
                trace={entry.trace}
                size={size}
                confirmAdd={confirmAdd}
                onNavigate={onNavigate}
              />
            ))}
      </ScrollerList>
    </section>
  );
}

export function RecRailSkeleton({
  size = "default",
  className,
}: {
  size?: "default" | "compact";
  className?: string;
}) {
  const compact = size === "compact";
  return (
    <div className={cn("min-w-0", className)}>
      <LoadingStatus label="Loading recommendations" />
      <Skeleton className={cn(compact ? "mb-3 h-5 w-40" : "mb-5 h-8 w-64 md:mb-7")} />
      <div className={cn("flex overflow-hidden", compact ? "gap-3" : "gap-3 md:gap-6")} aria-hidden="true">
        {Array.from({ length: compact ? 3 : 4 }, (_, index) => (
          <div
            key={index}
            className={cn(
              "shrink-0",
              compact
                ? "w-40"
                : "w-[calc((100%-0.75rem)/2.15)] sm:w-[calc((100%-1.5rem)/2.6)] md:w-[calc((100%-3rem)/3.2)] lg:w-[calc((100%-3rem)/3)] xl:w-[calc((100%-4.5rem)/4)]",
            )}
          >
            <ProductTileSkeleton size={size} />
          </div>
        ))}
      </div>
    </div>
  );
}

/**
 * Fetches one surface and renders it. Rails are supporting content: while loading a skeleton can
 * hold the space, and if the request fails or comes back empty the rail is simply absent.
 */
export function SurfaceRail({
  params,
  context,
  enabled = true,
  skeleton = true,
  wrapperClassName,
  ...railProps
}: Omit<RecRailProps, "rec"> & {
  params: RecParams;
  /** Changes here trigger a fresh request (for example a signature of the cart). */
  context?: string;
  enabled?: boolean;
  skeleton?: boolean;
  /** Wrapper (for page spacing) rendered only when there is something to show. */
  wrapperClassName?: string;
}) {
  const query = useRecommendations(params, { enabled, context });
  if (!enabled) return null;

  if (query.isPending) {
    if (!skeleton) return null;
    return (
      <div className={wrapperClassName}>
        <RecRailSkeleton size={railProps.size} className={railProps.className} />
      </div>
    );
  }
  const rec = query.data;
  if (!rec || (rec.items.length === 0 && rec.bundles.length === 0)) return null;
  return (
    <div className={cn(wrapperClassName, query.isPlaceholderData && "opacity-60 transition-opacity duration-150")}>
      <RecRail rec={rec} {...railProps} />
    </div>
  );
}
