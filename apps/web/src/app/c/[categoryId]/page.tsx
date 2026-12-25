import { Suspense } from "react";
import type { Metadata } from "next";
import { CategoryListing, ListingFallback } from "@/components/listing/listing-view";

export const metadata: Metadata = { title: "Category" };

export default function CategoryPage({ params }: PageProps<"/c/[categoryId]">) {
  return (
    <Suspense fallback={<ListingFallback />}>
      <CategoryListing params={params} />
    </Suspense>
  );
}
