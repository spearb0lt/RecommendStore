"use client";

import { useState } from "react";
import { ImageOff } from "lucide-react";
import { cn } from "@/lib/utils";

/**
 * A hotlinked product photo in a reserved square.
 *
 * Plain <img> on purpose: no optimiser, lazy, async decode, no referrer. The square wrapper
 * reserves the space so nothing shifts when the photo arrives. Photos have white backgrounds,
 * so they are multiplied into the well behind them; if the link is dead a neutral placeholder
 * takes its place.
 */
export function ProductImage({
  src,
  alt,
  className,
  imgClassName,
  eager,
}: {
  src: string | null | undefined;
  alt: string;
  className?: string;
  imgClassName?: string;
  /** Load immediately (for the main product photo above the fold). */
  eager?: boolean;
}) {
  const [failedSrc, setFailedSrc] = useState<string | null>(null);
  const failed = !src || failedSrc === src;

  return (
    <div className={cn("relative aspect-square w-full overflow-hidden rounded-2xl bg-well", className)}>
      {failed ? (
        <div
          role="img"
          aria-label={alt ? `${alt} (photo unavailable)` : "Photo unavailable"}
          className="absolute inset-0 flex items-center justify-center text-[#9a9ba6]"
        >
          <ImageOff className="size-7" strokeWidth={1.5} aria-hidden="true" />
        </div>
      ) : (
        <img
          src={src}
          alt={alt}
          loading={eager ? "eager" : "lazy"}
          decoding="async"
          referrerPolicy="no-referrer"
          draggable={false}
          onError={() => setFailedSrc(src)}
          className={cn("absolute inset-0 size-full object-contain mix-blend-multiply", imgClassName)}
        />
      )}
    </div>
  );
}
