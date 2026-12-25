import { Suspense } from "react";
import type { Metadata } from "next";
import { DepartmentListing, ListingFallback } from "@/components/listing/listing-view";

export const metadata: Metadata = { title: "Department" };

export default function DepartmentPage({ params }: PageProps<"/d/[dept]">) {
  return (
    <Suspense fallback={<ListingFallback />}>
      <DepartmentListing params={params} />
    </Suspense>
  );
}
