import { Suspense } from "react";
import type { Metadata } from "next";
import { getDepartmentName } from "@/lib/api/server";
import { PhotoHostHint } from "@/components/layout/photo-host-hint";
import { DepartmentListing, ListingFallback } from "@/components/listing/listing-view";

type Params = PageProps<"/d/[dept]">["params"];

/** The department's name in the tab, as soon as the server knows it. */
export async function generateMetadata({ params }: { params: Params }): Promise<Metadata> {
  return { title: (await getDepartmentName((await params).dept)) ?? "Department" };
}

/** Hands the listing its name, so the heading does not change after the products have appeared. */
async function NamedListing({ params }: { params: Params }) {
  const { dept } = await params;
  return <DepartmentListing dept={dept} name={await getDepartmentName(dept)} />;
}

export default function DepartmentPage({ params }: PageProps<"/d/[dept]">) {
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
