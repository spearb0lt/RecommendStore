/**
 * Sizes of a catalog photo.
 *
 * The real catalog's photos sit on one image host whose addresses carry the size:
 * `.../images/I/<id>._AC_SL320_.jpg` is the photo at most 320 pixels on its longer side, and the
 * host never enlarges one. The catalog stores one or two addresses per photo (about 500 and 1,500
 * pixels); a tile that is 160 pixels wide on a phone needs neither. `photoSrcSet` writes the
 * `srcset` that lets the browser pick. The rule was read off the host's answers, not off any
 * documentation (2027-01-01: 87.6 kB at 1,500 pixels, 37.5 kB at 800, 10.1 kB at 320 for one
 * photo), so the plain address stays in `src` and the photo component falls back to it if a sized
 * address ever fails. Any other address (the demo catalog's inline pictures) gets no `srcset`.
 */
export const HOSTED_PHOTO =
  /^(https:\/\/m\.media-amazon\.com\/images\/I\/[^./]+)\.(?:_(AC_)?(?:[A-Z]{2}(\d+)_)?\.)?(jpe?g|png)$/;

/** Widths offered to the browser; it takes the smallest that covers the slot on its screen. */
export const PHOTO_WIDTHS = [96, 160, 240, 320, 480, 640, 800, 1000, 1500] as const;

/** A product tile in a grid or a rail: two columns on a phone, up to four on a desktop. */
export const TILE_SIZES = "(min-width: 1280px) 260px, (min-width: 1024px) 28vw, 42vw";
/**
 * How many leading tiles of a grid ask for their photo ahead of the page's other requests. One of
 * the first two is the largest picture on a phone, where the grid has two columns.
 */
export const PRIORITY_TILES = 2;
/** The main photo of a product page. */
export const MAIN_PHOTO_SIZES = "(min-width: 1024px) 560px, 85vw";
/** A small picture next to a line of text (gallery thumbnails, cart and order lines). */
export const THUMB_SIZES = "80px";

/** The same photo limited to `width` pixels, or null when the address is not one the rule covers. */
export function photoAt(url: string | null | undefined, width: number): string | null {
  const match = url ? HOSTED_PHOTO.exec(url) : null;
  if (!match || !Number.isInteger(width) || width <= 0) return null;
  const [, base, crop, , extension] = match;
  return `${base}._${crop ?? ""}SL${width}_.${extension}`;
}

/**
 * `srcset` for a photo, or undefined when there is nothing to choose from. Widths above the size
 * the address itself names are left out: the host would answer with the same picture again.
 */
export function photoSrcSet(url: string | null | undefined, widths: readonly number[] = PHOTO_WIDTHS): string | undefined {
  const match = url ? HOSTED_PHOTO.exec(url) : null;
  if (!match) return undefined;
  const named = match[3] ? Number(match[3]) : null;
  const offered = widths.filter((width) => named === null || width <= named);
  if (offered.length === 0) return undefined;
  return offered.map((width) => `${photoAt(url, width)} ${width}w`).join(", ");
}

/** `https://host` of a photo address, for a preconnect; null for inline pictures. */
export function photoOrigin(url: string | null | undefined): string | null {
  if (!url?.startsWith("https://")) return null;
  try {
    return new URL(url).origin;
  } catch {
    return null;
  }
}
