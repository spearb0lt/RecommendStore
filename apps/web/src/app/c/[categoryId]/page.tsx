import { Suspense } from "react";
import type { Metadata } from "next";
import { getCategoryTrail } from "@/lib/api/server";
import { parseId } from "@/lib/utils";
import { PhotoHostHint } from "@/components/layout/photo-host-hint";
import { CategoryListing, ListingFallback } from "@/components/listing/listing-view";

type Params = PageProps<"/c/[categoryId]">["params"];

/** The category's name in the tab, as soon as the server knows it. */
export async function generateMetadata({ params }: { params: Params }): Promise<Metadata> {
  const id = parseId((await params).categoryId);
  const trail = id === null ? null : await getCategoryTrail(id);
  return { title: trail?.at(-1)?.name ?? "Category" };
}

/**
 * Hands the listing its name and breadcrumb. The products are fetched by the browser (their order
 * depends on the visitor), but the heading above them must not change once they are there.
 */
async function NamedListing({ params }: { params: Params }) {
  const { categoryId } = await params;
  const id = parseId(categoryId);
  const trail = id === null ? null : await getCategoryTrail(id);
  return <CategoryListing categoryId={categoryId} trail={trail} />;
}

export default function CategoryPage({ params }: PageProps<"/c/[categoryId]">) {
  return (
    <>
      <Suspense fallback={null}>
        <PhotoHostHint />
      </Suspense>
      <Suspense fallback={<ListingFallback />}>
        <NamedListing params={params} />
      </Suspense>
    </>
  );
}
