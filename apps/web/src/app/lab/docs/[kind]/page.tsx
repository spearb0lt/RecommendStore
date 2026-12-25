import { Suspense } from "react";
import type { Metadata } from "next";
import { LAB_DOC_KINDS } from "@/lib/api/types";
import { LAB_DOC_TITLES, isLabDocKind } from "@/lib/lab";
import { LabDocFallback, LabDocView } from "./doc-view";

/** The nine known documents are prerendered as shells; their data is fetched in the browser. */
export function generateStaticParams() {
  return LAB_DOC_KINDS.map((kind) => ({ kind }));
}

export async function generateMetadata({ params }: PageProps<"/lab/docs/[kind]">): Promise<Metadata> {
  const { kind } = await params;
  return { title: isLabDocKind(kind) ? LAB_DOC_TITLES[kind] : "Lab document" };
}

export default function LabDocPage({ params }: PageProps<"/lab/docs/[kind]">) {
  return (
    <Suspense fallback={<LabDocFallback />}>
      <LabDocView params={params} />
    </Suspense>
  );
}
