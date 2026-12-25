"use client";

import { useEffect } from "react";
import Link from "next/link";
import { Button } from "@/components/ui/button";

/** Route-level error boundary: a rendering error in a page lands here instead of a blank screen. */
export default function RouteError({ error, reset }: { error: Error & { digest?: string }; reset: () => void }) {
  useEffect(() => {
    console.error(error);
  }, [error]);

  return (
    <div className="container-page section-pad flex flex-col items-center text-center">
      <p className="text-sm font-medium text-ink-3">Something went wrong</p>
      <h1 className="mt-3 text-3xl md:text-4xl">This page could not be shown</h1>
      <p className="mt-4 max-w-md text-ink-2">
        An unexpected error occurred while rendering this page. You can try again, or go back to the home page.
      </p>
      <div className="mt-8 flex flex-wrap justify-center gap-3">
        <Button onClick={reset}>Try again</Button>
        <Button asChild variant="secondary">
          <Link href="/">Go to home</Link>
        </Button>
      </div>
    </div>
  );
}
