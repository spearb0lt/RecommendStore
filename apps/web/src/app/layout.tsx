import { Suspense } from "react";
import type { Metadata, Viewport } from "next";
import { GeistMono } from "geist/font/mono";
import { GeistSans } from "geist/font/sans";
import { AddedToCartSheet } from "@/components/cart/added-sheet";
import { CartDrawer } from "@/components/cart/cart-drawer";
import { Providers } from "@/components/layout/providers";
import { ApiStatusBanner, CloseOverlaysOnNavigate, CompareTray, DemoCatalogNotice } from "@/components/layout/shell-extras";
import { SiteFooter } from "@/components/layout/site-footer";
import { SiteHeader } from "@/components/layout/site-header";
import { Toaster } from "@/components/ui/toaster";
import { THEME_INIT_SCRIPT } from "@/lib/theme-script";
import "./globals.css";

export const metadata: Metadata = {
  title: {
    default: "RecommendStore",
    template: "%s · RecommendStore",
  },
  description:
    "A non-commercial research demo: a storefront whose recommendations come from a switchable set of recommender policies. Catalog derived from the Amazon Reviews 2023 dataset. Checkout is simulated.",
  applicationName: "RecommendStore",
  robots: { index: false, follow: false },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#ffffff" },
    { media: "(prefers-color-scheme: dark)", color: "#0b0b0f" },
  ],
};

/** Origin of the catalog's product photos, for a preconnect hint. Unset for the demo catalog. */
const IMAGE_ORIGIN = /^https:\/\/[a-z0-9.-]+$/i.test(process.env.NEXT_PUBLIC_IMAGE_ORIGIN ?? "")
  ? process.env.NEXT_PUBLIC_IMAGE_ORIGIN
  : null;

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      data-theme="light"
      suppressHydrationWarning
      className={`${GeistSans.variable} ${GeistMono.variable} antialiased`}
    >
      <head>
        {/* Stamps the stored theme on <html> before first paint: no flash of the wrong theme. */}
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
        {/* Product photos come from another host; opening the connection early saves a round of
            handshakes before the first photo. Set only where the catalog has such a host. */}
        {IMAGE_ORIGIN ? <link rel="preconnect" href={IMAGE_ORIGIN} /> : null}
      </head>
      <body className="flex min-h-dvh flex-col">
        <Providers>
          <a
            href="#main"
            className="sr-only z-[70] rounded-full bg-ink px-5 py-3 text-sm font-medium text-bg focus:not-sr-only focus:fixed focus:top-3 focus:left-3"
          >
            Skip to content
          </a>
          <SiteHeader />
          <ApiStatusBanner />
          <DemoCatalogNotice />
          <main id="main" tabIndex={-1} className="flex-1 outline-none">
            {children}
          </main>
          <SiteFooter />
          <CartDrawer />
          <AddedToCartSheet />
          {/* These read the pathname, which is request data on dynamic routes: keep them out of the static shell. */}
          <Suspense fallback={null}>
            <CloseOverlaysOnNavigate />
            <CompareTray />
          </Suspense>
          <Toaster />
        </Providers>
      </body>
    </html>
  );
}
