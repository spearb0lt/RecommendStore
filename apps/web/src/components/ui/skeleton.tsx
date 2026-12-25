import type { HTMLAttributes } from "react";
import { cn } from "@/lib/utils";

/** A neutral placeholder block. Decorative: screen readers get the surrounding status text. */
export function Skeleton({ className, ...props }: HTMLAttributes<HTMLDivElement>) {
  return <div aria-hidden="true" className={cn("animate-pulse rounded-control bg-surface-2", className)} {...props} />;
}
