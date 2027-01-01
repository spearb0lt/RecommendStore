import { Suspense } from "react";
import type { Metadata, Viewport } from "next";
import localFont from "next/font/local";
import { GeistSans } from "geist/font/sans";
import { AddedToCartSheet } from "@/components/cart/added-sheet";
import { CartDrawer } from "@/components/cart/cart-drawer";
import { Providers } from "@/components/layout/providers";
import { ApiStatusBanner, CloseOverlaysOnNavigate, CompareTray, DemoCatalogNotice } from "@/components/layout/shell-extras";
import { SiteFooter } from "@/components/layout/site-footer";
import { SiteHeader } from "@/components/layout/site-header";
import { Toaster } from "@/components/ui/toaster";
import { ITEMS_PATH, itemsQuery } from "@/lib/api/client";
import { listingRequest } from "@/lib/listing-request";
import { listingStartScript, type QueryEntry } from "@/lib/listing-start";
import { HOSTED_PHOTO, PHOTO_WIDTHS, PRIORITY_TILES, TILE_SIZES } from "@/lib/photo";
import { SESSION_START_SCRIPT } from "@/lib/session-start";
import { THEME_INIT_SCRIPT } from "@/lib/theme-script";
import "./globals.css";

/**
 * Geist Mono, as the `geist` package defines it except that it is not preloaded: the shop pages
 * have no monospaced text before the Lab is switched on, and a preloaded font is fetched ahead
 * of the page's own content. It is fetched when something on the page uses it.
 */
const GeistMono = localFont({
  src: "../../node_modules/geist/dist/fonts/geist-mono/GeistMono-Variable.woff2",
  variable: "--font-geist-mono",
  weight: "100 900",
  preload: false,
  adjustFontFallback: false,
  fallback: [
    "ui-monospace",
    "SFMono-Regular",
    "Roboto Mono",
    "Menlo",
    "Monaco",
    "Liberation Mono",
    "DejaVu Sans Mono",
    "Courier New",
    "monospace",
  ],
});

/** The query of a listing opened without filters, as the API client writes it. */
const queryOf = (scope: Parameters<typeof listingRequest>[0]): QueryEntry[] => [
  ...new URLSearchParams(itemsQuery(listingRequest(scope))).entries(),
];

/** Asks for a plain listing's products and first photos before the page's scripts arrive. */
const LISTING_START_SCRIPT = listingStartScript({
  itemsPath: ITEMS_PATH,
  categoryQuery: queryOf({ kind: "category", categoryId: 0 }),
  deptQuery: queryOf({ kind: "dept", dept: "-" }),
  photo: { pattern: HOSTED_PHOTO, widths: PHOTO_WIDTHS, sizes: TILE_SIZES },
  photoCount: PRIORITY_TILES,
});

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
        {/* Starts the session request before the page's scripts arrive; see `lib/session-start`. */}
        <script dangerouslySetInnerHTML={{ __html: SESSION_START_SCRIPT }} />
        {/* On a listing, asks for its products as soon as the session has answered; see `lib/listing-start`. */}
        <script dangerouslySetInnerHTML={{ __html: LISTING_START_SCRIPT }} />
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
