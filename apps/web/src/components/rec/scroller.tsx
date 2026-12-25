"use client";

import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { cn } from "@/lib/utils";

interface Edges {
  start: boolean;
  end: boolean;
}

/**
 * Horizontal, snap-aligned list. Touch and trackpads scroll it natively; from the `md` breakpoint
 * a pair of arrow buttons is offered as well. The list itself is focusable so the keyboard arrow
 * keys scroll it.
 */
export function useScroller(contentKey?: string) {
  const ref = useRef<HTMLUListElement>(null);
  const [edges, setEdges] = useState<Edges>({ start: true, end: true });

  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const update = () => {
      const max = element.scrollWidth - element.clientWidth;
      const start = element.scrollLeft <= 2;
      const end = element.scrollLeft >= max - 2;
      setEdges((previous) => (previous.start === start && previous.end === end ? previous : { start, end }));
    };
    // ResizeObserver reports once on observe, which also takes the initial measurement.
    const observer = new ResizeObserver(update);
    observer.observe(element);
    for (const child of Array.from(element.children)) observer.observe(child);
    element.addEventListener("scroll", update, { passive: true });
    return () => {
      observer.disconnect();
      element.removeEventListener("scroll", update);
    };
    // Re-attach when the content changes so new tiles are measured too.
  }, [contentKey]);

  const scrollByPage = (direction: -1 | 1) => {
    const element = ref.current;
    if (!element) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    element.scrollBy({ left: direction * element.clientWidth * 0.9, behavior: reduce ? "auto" : "smooth" });
  };

  return { ref, edges, scrollByPage };
}

export function ScrollerArrows({
  edges,
  onScroll,
  label,
}: {
  edges: Edges;
  onScroll: (direction: -1 | 1) => void;
  label: string;
}) {
  if (edges.start && edges.end) return null;
  const button =
    "inline-flex size-10 items-center justify-center rounded-full bg-surface-2 text-ink transition-[background-color,opacity] " +
    "duration-150 ease-out hover:bg-hairline disabled:pointer-events-none disabled:opacity-35";
  return (
    <div className="hidden shrink-0 items-center gap-2 md:flex">
      <button type="button" className={button} disabled={edges.start} aria-label={`Scroll ${label} back`} onClick={() => onScroll(-1)}>
        <ChevronLeft className="size-5" aria-hidden="true" />
      </button>
      <button type="button" className={button} disabled={edges.end} aria-label={`Scroll ${label} forward`} onClick={() => onScroll(1)}>
        <ChevronRight className="size-5" aria-hidden="true" />
      </button>
    </div>
  );
}

export type ScrollerSize = "default" | "compact" | "wide";

const itemWidth: Record<ScrollerSize, string> = {
  // Same column widths as the product grid from 1024px up; a peeking tile hints at more below that.
  default: "w-[calc((100%-0.75rem)/2.15)] sm:w-[calc((100%-1.5rem)/2.6)] md:w-[calc((100%-3rem)/3.2)] lg:w-[calc((100%-3rem)/3)] xl:w-[calc((100%-4.5rem)/4)]",
  compact: "w-40",
  wide: "w-[min(100%,34rem)]",
};

export function ScrollerList({
  listRef,
  label,
  size = "default",
  children,
  className,
}: {
  listRef: RefObject<HTMLUListElement | null>;
  label: string;
  size?: ScrollerSize;
  children: ReactNode[];
  className?: string;
}) {
  return (
    <ul
      ref={listRef}
      aria-label={label}
      tabIndex={0}
      // `relative`: a visually hidden label inside a tile is absolutely positioned; without a positioned
      // scroll box it would sit outside the clip and make the whole page scroll sideways.
      className={cn(
        "no-scrollbar relative flex snap-x snap-mandatory overflow-x-auto overscroll-x-contain rounded-tile",
        size === "compact" ? "gap-3" : "gap-3 md:gap-6",
        className,
      )}
    >
      {children.map((child, index) => (
        <li key={index} className={cn("shrink-0 snap-start", itemWidth[size])}>
          {child}
        </li>
      ))}
    </ul>
  );
}
