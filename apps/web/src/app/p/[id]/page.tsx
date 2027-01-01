import { Suspense } from "react";
import type { Metadata } from "next";
import { getItemSummary } from "@/lib/api/server";
import { MAIN_PHOTO_SIZES, photoSrcSet } from "@/lib/photo";
import { parseId } from "@/lib/utils";
import { ProductFallback, ProductView } from "./product-view";

/** The product's name in the tab and in a shared link, as soon as the server knows it. */
export async function generateMetadata({ params }: PageProps<"/p/[id]">): Promise<Metadata> {
  const id = parseId((await params).id);
  const summary = id === null ? null : await getItemSummary(id);
  return { title: summary?.title ?? "Product" };
}

/**
 * Tells the browser to start fetching the main photo while the page's scripts are still loading.
 * The product itself is fetched by the browser (it needs the visitor's session), so without this
 * the photo, the largest thing on the page, is only requested after scripts, session and product
 * have all arrived. Renders nothing; the page does not wait for it.
 */
async function PreloadMainPhoto({ params }: { params: PageProps<"/p/[id]">["params"] }) {
  const id = parseId((await params).id);
  const summary = id === null ? null : await getItemSummary(id);
  // A `data:` picture (the demo catalog) is already in the response; there is nothing to fetch.
  if (!summary?.image?.startsWith("https://")) return null;
  // A real element, not `preload()` from react-dom: called from a server component that resolves
  // after the page shell, that function reaches the browser as a hint inside the React stream and
  // acts only once the scripts run. A <link> in the HTML is seen by the browser's preload scanner.
  // The same choice of sizes as the <img> makes, or the browser would fetch the photo twice.
  const srcSet = photoSrcSet(summary.image);
  return (
    <link
      rel="preload"
      as="image"
      href={summary.image}
      imageSrcSet={srcSet}
      imageSizes={srcSet ? MAIN_PHOTO_SIZES : undefined}
      fetchPriority="high"
      referrerPolicy="no-referrer"
    />
  );
}

export default function ProductPage({ params }: PageProps<"/p/[id]">) {
  return (
    <>
      <Suspense fallback={null}>
        <PreloadMainPhoto params={params} />
      </Suspense>
      <Suspense fallback={<ProductFallback />}>
        <ProductView params={params} />
      </Suspense>
    </>
  );
}
