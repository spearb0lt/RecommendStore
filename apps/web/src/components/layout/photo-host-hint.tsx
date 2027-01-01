import { getPhotoOrigin } from "@/lib/api/server";

/**
 * Opens the connection to the photo host while the page's scripts are still loading. The photos of
 * a listing are only known once the browser has its session and its products, so without this the
 * handshakes with that host come last, in front of the largest picture of the page. Renders
 * nothing for a catalog whose pictures are inline. Put it inside a `Suspense` with no fallback:
 * the page does not wait for it.
 */
export async function PhotoHostHint() {
  const origin = await getPhotoOrigin();
  return origin ? <link rel="preconnect" href={origin} /> : null;
}
