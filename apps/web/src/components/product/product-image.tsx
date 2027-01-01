"use client";

import { useState } from "react";
import { ImageOff } from "lucide-react";
import { photoSrcSet } from "@/lib/photo";
import { cn } from "@/lib/utils";

/**
 * A hotlinked product photo in a reserved square.
 *
 * Plain <img> on purpose: no optimiser, lazy, async decode, no referrer. The square wrapper
 * reserves the space so nothing shifts when the photo arrives. Photos have white backgrounds,
 * so they are multiplied into the well behind them; if the link is dead a neutral placeholder
 * takes its place.
 *
 * With `sizes` (how wide the photo is shown, as the HTML attribute of that name) the browser is
 * offered smaller versions of a hosted photo and fetches the one that fits; see `lib/photo`. If a
 * sized version fails to load, the photo is tried once more at its plain address.
 */
export function ProductImage({
  src,
  alt,
  className,
  imgClassName,
  eager,
  priority,
  sizes,
}: {
  src: string | null | undefined;
  alt: string;
  className?: string;
  imgClassName?: string;
  /** Load immediately (for the main product photo above the fold). */
  eager?: boolean;
  /** Ask the browser to fetch this one first: the single largest picture of the page. */
  priority?: boolean;
  /** Displayed width, e.g. `TILE_SIZES`. Without it the photo is fetched at its stored size. */
  sizes?: string;
}) {
  const [failedSrc, setFailedSrc] = useState<string | null>(null);
  const [plainSrc, setPlainSrc] = useState<string | null>(null);
  const failed = !src || failedSrc === src;
  const srcSet = sizes && src && plainSrc !== src ? photoSrcSet(src) : undefined;

  return (
    <div className={cn("relative aspect-square w-full overflow-hidden rounded-2xl bg-well", className)}>
      {failed ? (
        <div
          role="img"
          aria-label={alt ? `${alt} (photo unavailable)` : "Photo unavailable"}
          className="absolute inset-0 flex items-center justify-center text-well-ink"
        >
          <ImageOff className="size-7" strokeWidth={1.5} aria-hidden="true" />
        </div>
      ) : (
        <img
          src={src}
          srcSet={srcSet}
          sizes={srcSet ? sizes : undefined}
          alt={alt}
          loading={eager || priority ? "eager" : "lazy"}
          fetchPriority={priority ? "high" : undefined}
          decoding="async"
          referrerPolicy="no-referrer"
          draggable={false}
          onError={() => (srcSet ? setPlainSrc(src) : setFailedSrc(src))}
          className={cn("absolute inset-0 size-full object-contain mix-blend-multiply", imgClassName)}
        />
      )}
    </div>
  );
}
