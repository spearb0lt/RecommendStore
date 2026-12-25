"use client";

import { useEffect, useLayoutEffect, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MotionConfig } from "motion/react";
import { ApiError } from "@/lib/api/client";
import { useCompare } from "@/lib/store/compare";
import { useRecent } from "@/lib/store/recent";
import { applyTheme } from "@/lib/theme";

function makeQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 30_000,
        gcTime: 5 * 60_000,
        // Every recommendation request logs an impression; do not refetch just because the tab regained focus.
        refetchOnWindowFocus: false,
        retry: (failureCount, error) => {
          // 4xx answers are final (404, 409, validation). Retry once for network and 5xx errors.
          if (error instanceof ApiError && error.status >= 400 && error.status < 500) return false;
          return failureCount < 1;
        },
      },
      mutations: { retry: false },
    },
  });
}

let browserQueryClient: QueryClient | undefined;

function getQueryClient(): QueryClient {
  // A fresh client per server render keeps requests isolated; the browser keeps one.
  if (typeof window === "undefined") return makeQueryClient();
  browserQueryClient ??= makeQueryClient();
  return browserQueryClient;
}

export function Providers({ children }: { children: ReactNode }) {
  // In development React's Strict Mode remount clears attributes the inline script set on <html>.
  useLayoutEffect(() => {
    applyTheme();
  }, []);

  // Browser-only stores (compare list, recently viewed) load after hydration so the first client
  // render matches the server's.
  useEffect(() => {
    void useCompare.persist.rehydrate();
    void useRecent.persist.rehydrate();
  }, []);

  return (
    <QueryClientProvider client={getQueryClient()}>
      <MotionConfig reducedMotion="user">{children}</MotionConfig>
    </QueryClientProvider>
  );
}
