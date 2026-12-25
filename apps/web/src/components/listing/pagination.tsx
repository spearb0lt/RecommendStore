"use client";

import { ChevronLeft, ChevronRight } from "lucide-react";
import { cn } from "@/lib/utils";

function pageWindow(current: number, total: number): Array<number | "gap"> {
  const pages = new Set<number>([1, total, current - 1, current, current + 1]);
  const sorted = [...pages].filter((page) => page >= 1 && page <= total).sort((a, b) => a - b);
  const result: Array<number | "gap"> = [];
  let previous = 0;
  for (const page of sorted) {
    if (page - previous > 1) result.push("gap");
    result.push(page);
    previous = page;
  }
  return result;
}

export function Pagination({
  page,
  totalPages,
  onPageChange,
  label = "Pagination",
  className,
}: {
  page: number;
  totalPages: number;
  onPageChange: (page: number) => void;
  label?: string;
  className?: string;
}) {
  if (totalPages <= 1) return null;
  const button =
    "inline-flex h-11 min-w-11 items-center justify-center rounded-full px-3 text-sm font-medium text-ink tabular-nums " +
    "transition-colors duration-150 ease-out hover:bg-surface-2 disabled:pointer-events-none disabled:opacity-35";
  return (
    <nav aria-label={label} className={cn("flex items-center justify-center gap-1", className)}>
      <button type="button" className={button} disabled={page <= 1} onClick={() => onPageChange(page - 1)} aria-label="Previous page">
        <ChevronLeft className="size-5" aria-hidden="true" />
      </button>
      <ul className="flex items-center gap-1">
        {pageWindow(page, totalPages).map((entry, index) =>
          entry === "gap" ? (
            <li key={`gap-${index}`} aria-hidden="true" className="px-1 text-ink-3">
              …
            </li>
          ) : (
            <li key={entry} className={cn(Math.abs(entry - page) === 1 && "hidden sm:block")}>
              <button
                type="button"
                className={cn(button, entry === page && "bg-ink text-bg hover:bg-ink")}
                aria-current={entry === page ? "page" : undefined}
                aria-label={`Page ${entry}`}
                onClick={() => onPageChange(entry)}
              >
                {entry}
              </button>
            </li>
          ),
        )}
      </ul>
      <button type="button" className={button} disabled={page >= totalPages} onClick={() => onPageChange(page + 1)} aria-label="Next page">
        <ChevronRight className="size-5" aria-hidden="true" />
      </button>
    </nav>
  );
}
