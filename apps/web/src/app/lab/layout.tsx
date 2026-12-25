import { Suspense } from "react";
import type { Metadata } from "next";
import { LabNav, LabNavFallback } from "@/components/lab/lab-nav";

export const metadata: Metadata = {
  title: {
    default: "The Lab",
    template: "%s · The Lab · RecommendStore",
  },
};

export default function LabLayout({ children }: LayoutProps<"/lab">) {
  return (
    <div className="container-page pt-6 md:pt-10">
      {/* One explicit minmax(0, 1fr) column below lg: an implicit column would grow to the width of
          the nav strip or of a wide table, and the page would scroll sideways on a phone. */}
      <div className="grid grid-cols-[minmax(0,1fr)] gap-8 lg:grid-cols-[13.5rem_minmax(0,1fr)] lg:gap-14">
        <aside className="no-scrollbar -mx-5 min-w-0 overflow-x-auto px-5 pb-1 md:-mx-8 md:px-8 lg:sticky lg:top-[calc(var(--header-h,4rem)+1.5rem)] lg:mx-0 lg:max-h-[calc(100dvh-var(--header-h,4rem)-3rem)] lg:self-start lg:overflow-y-auto lg:px-0">
          {/* The pathname is request data on the dynamic document route, so the marked nav streams in. */}
          <Suspense fallback={<LabNavFallback />}>
            <LabNav />
          </Suspense>
        </aside>
        <div className="min-w-0">{children}</div>
      </div>
    </div>
  );
}
