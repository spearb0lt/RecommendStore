import { Star } from "lucide-react";
import { formatInt, formatRating } from "@/lib/format";
import { cn } from "@/lib/utils";

/** Average rating with the number of ratings. Says so plainly when there are none. */
export function Rating({
  average,
  count,
  size = "sm",
  className,
}: {
  average: number | null;
  count: number;
  size?: "sm" | "md";
  className?: string;
}) {
  const text = size === "md" ? "text-sm" : "text-xs";
  if (average === null || count === 0) {
    return <p className={cn(text, "text-ink-3", className)}>No ratings yet</p>;
  }
  return (
    <p className={cn("flex items-center gap-1 text-ink-2", text, className)}>
      <Star className={cn("fill-current text-ink", size === "md" ? "size-4" : "size-3.5")} aria-hidden="true" />
      <span className="sr-only">
        Rated {formatRating(average)} out of 5 from {formatInt(count)} {count === 1 ? "rating" : "ratings"}
      </span>
      <span aria-hidden="true" className="font-medium text-ink tabular-nums">
        {formatRating(average)}
      </span>
      <span aria-hidden="true" className="text-ink-3 tabular-nums">
        ({formatInt(count)})
      </span>
    </p>
  );
}

/** Five stars filled to the nearest half, for the product page and reviews. */
export function Stars({ value, className }: { value: number; className?: string }) {
  const rounded = Math.round(value * 2) / 2;
  return (
    <span className={cn("inline-flex items-center gap-0.5", className)} role="img" aria-label={`${formatRating(value)} out of 5 stars`}>
      {[1, 2, 3, 4, 5].map((star) => {
        const fill = rounded >= star ? 100 : rounded >= star - 0.5 ? 50 : 0;
        return (
          <span key={star} className="relative inline-flex size-4">
            <Star className="absolute inset-0 size-4 text-field/60" aria-hidden="true" />
            {fill > 0 ? (
              <span className="absolute inset-0 overflow-hidden" style={{ width: `${fill}%` }}>
                <Star className="size-4 fill-current text-ink" aria-hidden="true" />
              </span>
            ) : null}
          </span>
        );
      })}
    </span>
  );
}
