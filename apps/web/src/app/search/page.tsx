import { Suspense } from "react";
import type { Metadata } from "next";
import { ListingFallback, SearchListing } from "@/components/listing/listing-view";

export const metadata: Metadata = { title: "Search" };

export default function SearchPage() {
  return (
    <Suspense fallback={<ListingFallback />}>
      <SearchListing />
    </Suspense>
  );
}
