import type { Metadata } from "next";
import Link from "next/link";
import { SurfaceRail } from "@/components/rec/rec-rail";
import { Button } from "@/components/ui/button";

export const metadata: Metadata = { title: "Page not found" };

export default function NotFound() {
  return (
    <div className="container-page section-pad">
      <div className="flex flex-col items-center text-center">
        <p className="font-mono text-sm text-ink-3">404</p>
        <h1 className="mt-3 text-4xl md:text-5xl">This page does not exist</h1>
        <p className="mt-4 max-w-md text-lg text-ink-2">
          The link may be out of date, or the address may have been typed incorrectly.
        </p>
        <div className="mt-8 flex flex-wrap justify-center gap-3">
          <Button asChild>
            <Link href="/">Go to home</Link>
          </Button>
          <Button asChild variant="secondary">
            <Link href="/search">Search the store</Link>
          </Button>
        </div>
      </div>
      <SurfaceRail params={{ surface: "empty_state", k: 12 }} wrapperClassName="mt-20" />
    </div>
  );
}
