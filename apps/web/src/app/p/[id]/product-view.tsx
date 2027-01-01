"use client";

import { use, useEffect, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ChevronRight, PackageSearch } from "lucide-react";
import { ApiError } from "@/lib/api/client";
import { useIsDemoCatalog, useItem } from "@/lib/api/hooks";
import type { ItemDetail, ItemImage } from "@/lib/api/types";
import { formatMoney } from "@/lib/format";
import { readRecContext, type RecContext } from "@/lib/rec";
import { useRecent } from "@/lib/store/recent";
import { useDwellTracking } from "@/lib/tracking";
import { useDocumentTitle } from "@/lib/use-document-title";
import { MAIN_PHOTO_SIZES, THUMB_SIZES } from "@/lib/photo";
import { cn, parseId } from "@/lib/utils";
import { useAddToCart } from "@/components/cart/use-add-to-cart";
import { CompareButton, toCard } from "@/components/product/compare-button";
import { ProductImage } from "@/components/product/product-image";
import { Rating } from "@/components/product/rating";
import { WishlistButton } from "@/components/product/wishlist-button";
import { SurfaceRail } from "@/components/rec/rec-rail";
import { EmptyState, ErrorState, LoadingStatus } from "@/components/states/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { QuantityStepper } from "@/components/ui/controls";
import { Skeleton } from "@/components/ui/skeleton";
import { ReviewsSection } from "./reviews";

function Gallery({ item }: { item: ItemDetail }) {
  const images: ItemImage[] = item.images.length > 0 ? item.images : [{ large: item.image, hires: item.image }];
  const [selected, setSelected] = useState(0);
  const current = images[Math.min(selected, images.length - 1)];

  return (
    <div className="flex flex-col gap-3 md:gap-4">
      <div className="rounded-tile bg-surface p-5 sm:p-10">
        <ProductImage src={current.hires || current.large} alt={item.title} priority sizes={MAIN_PHOTO_SIZES} />
      </div>
      {images.length > 1 ? (
        <ul aria-label="Product photos" className="no-scrollbar relative flex gap-2 overflow-x-auto p-0.5 md:gap-3">
          {images.map((image, index) => (
            <li key={`${image.large}-${index}`} className="shrink-0">
              <button
                type="button"
                aria-label={`Show photo ${index + 1} of ${images.length}`}
                aria-current={index === selected ? "true" : undefined}
                onClick={() => setSelected(index)}
                className={cn(
                  "block w-16 rounded-2xl bg-surface p-1.5 transition-shadow duration-150 ease-out sm:w-20",
                  index === selected ? "ring-2 ring-ink" : "ring-1 ring-transparent hover:ring-field/60",
                )}
              >
                <ProductImage src={image.large || image.hires} alt="" className="rounded-xl" sizes={THUMB_SIZES} />
              </button>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

function BuyBox({ item, rec }: { item: ItemDetail; rec: RecContext | null }) {
  const [quantity, setQuantity] = useState(1);
  const { add, isPending } = useAddToCart();
  const card = toCard(item);

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-3">
        <QuantityStepper value={quantity} onChange={setQuantity} label="Quantity" />
        <Button
          variant="accent"
          size="lg"
          className="min-w-44 flex-1 sm:flex-none"
          disabled={isPending}
          onClick={() => add(card, { quantity, rec })}
        >
          {isPending ? "Adding…" : "Add to cart"}
        </Button>
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <WishlistButton item={card} rec={rec} savedHint={item.in_wishlist} />
        <CompareButton item={card} />
      </div>
      {item.cart_quantity > 0 ? (
        <p className="text-sm text-ink-2" role="status">
          {item.cart_quantity} already in your cart.
        </p>
      ) : null}
    </div>
  );
}

function Specifications({ details }: { details: Record<string, string> }) {
  const rows = Object.entries(details).filter(([, value]) => value !== null && String(value).trim() !== "");
  if (rows.length === 0) return null;
  return (
    <section aria-labelledby="specs-heading" className="scroll-mt-40">
      <h2 id="specs-heading" className="text-2xl md:text-3xl">
        Specifications
      </h2>
      <div className="mt-6 overflow-hidden rounded-tile bg-surface px-5 sm:px-8">
        <table className="w-full text-left text-sm">
          <caption className="sr-only">Product specifications from the dataset</caption>
          <tbody className="divide-y divide-hairline">
            {rows.map(([key, value]) => (
              <tr key={key} className="align-top">
                <th scope="row" className="w-2/5 py-3.5 pr-4 font-medium text-ink-2 sm:w-1/3">
                  {key}
                </th>
                <td className="py-3.5 break-words text-ink">{String(value)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Description({ text }: { text: string }) {
  const [expanded, setExpanded] = useState(false);
  const long = text.length > 700;
  return (
    <div>
      <h2 className="text-base font-semibold tracking-tight">Description</h2>
      <p
        className={cn(
          "mt-2 max-w-prose whitespace-pre-line text-ink-2",
          long && !expanded && "line-clamp-6",
        )}
      >
        {text}
      </p>
      {long ? (
        <Button variant="link" className="mt-2" aria-expanded={expanded} onClick={() => setExpanded((value) => !value)}>
          {expanded ? "Show less" : "Read more"}
        </Button>
      ) : null}
    </div>
  );
}

function ProductDetail({ item, rec }: { item: ItemDetail; rec: RecContext | null }) {
  // The path starts with the department, which the breadcrumb already links by name.
  const below = item.category_path.slice(1);
  const leaf = below.at(-1);
  const middle = below.slice(0, -1);
  const demo = useIsDemoCatalog();

  // Remember the visit in this browser for the "Recently viewed" row on the home page.
  useEffect(() => {
    useRecent.getState().push(toCard(item));
  }, [item]);

  return (
    <div className="container-page pt-6 md:pt-10">
      <nav aria-label="Breadcrumb">
        <ol className="flex flex-wrap items-center gap-1 text-sm text-ink-3">
          <li>
            <Link href="/" className="underline-offset-4 hover:text-ink hover:underline">
              Home
            </Link>
          </li>
          <li className="flex items-center gap-1">
            <ChevronRight className="size-3.5" aria-hidden="true" />
            <Link href={`/d/${encodeURIComponent(item.dept)}`} className="underline-offset-4 hover:text-ink hover:underline">
              {item.dept_name}
            </Link>
          </li>
          {middle.map((name, index) => (
            <li key={`${name}-${index}`} className="hidden items-center gap-1 sm:flex">
              <ChevronRight className="size-3.5" aria-hidden="true" />
              <span>{name}</span>
            </li>
          ))}
          {leaf ? (
            <li className="flex items-center gap-1">
              <ChevronRight className="size-3.5" aria-hidden="true" />
              <Link href={`/c/${item.category_id}`} className="underline-offset-4 hover:text-ink hover:underline">
                {leaf}
              </Link>
            </li>
          ) : null}
        </ol>
      </nav>

      {/* grid-cols-1 and min-w-0: without them the single column grows to the width of the thumbnail strip on a phone */}
      <div className="mt-6 grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)] lg:gap-16">
        <div className="min-w-0 lg:sticky lg:top-[calc(var(--header-h,4rem)+1.5rem)] lg:self-start">
          <Gallery key={item.id} item={item} />
        </div>

        <div className="flex min-w-0 flex-col gap-7">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <p className="text-sm text-ink-3">{item.brand}</p>
              {item.is_new ? <Badge>New</Badge> : null}
            </div>
            <h1 className="mt-2 text-2xl leading-tight md:text-3xl">{item.title}</h1>
            <a href="#reviews" className="mt-3 inline-flex rounded-sm underline-offset-4 hover:underline">
              <Rating average={item.rating_avg} count={item.rating_count} size="md" />
            </a>
          </div>

          <div>
            <p className="text-3xl font-semibold tracking-tight tabular-nums">{formatMoney(item.price)}</p>
            <p className="mt-1 text-xs text-ink-3">
              {demo ? "A made-up price for the demo catalog." : "A historical price from the dataset, in USD."} Nothing
              here is for sale.
            </p>
          </div>

          <BuyBox key={`buy-${item.id}`} item={item} rec={rec} />

          {item.features.length > 0 ? (
            <div>
              <h2 className="text-base font-semibold tracking-tight">Key features</h2>
              <ul className="mt-2 flex max-w-prose list-disc flex-col gap-1.5 pl-5 text-ink-2 marker:text-ink-3">
                {item.features.map((feature, index) => (
                  <li key={index}>{feature}</li>
                ))}
              </ul>
            </div>
          ) : null}

          {item.description.trim() ? <Description key={`description-${item.id}`} text={item.description} /> : null}
        </div>
      </div>

      <div className="mt-16 flex flex-col gap-16 md:mt-24 md:gap-24">
        {/* Surface 7: frequently bought together, as a priced bundle. */}
        <SurfaceRail params={{ surface: "pdp_bundle", item_id: item.id }} skeleton={false} />
        <Specifications details={item.details} />
        <ReviewsSection key={item.id} item={item} />
        {/* Surface 6: substitutes. */}
        <SurfaceRail params={{ surface: "pdp_similar", item_id: item.id, k: 12 }} />
      </div>
    </div>
  );
}

export function ProductFallback() {
  // At least a screen tall: the footer then starts below the fold, and the product arriving
  // pushes it further down out of sight instead of visibly moving it (a layout shift).
  return (
    <div className="container-page min-h-dvh pt-6 md:pt-10">
      <LoadingStatus label="Loading product" />
      <Skeleton className="h-4 w-56" />
      <div className="mt-6 grid gap-8 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)] lg:gap-16">
        <Skeleton className="aspect-square w-full rounded-tile" />
        <div className="flex flex-col gap-4">
          <Skeleton className="h-4 w-24" />
          <Skeleton className="h-8 w-full" />
          <Skeleton className="h-8 w-2/3" />
          <Skeleton className="h-4 w-32" />
          <Skeleton className="mt-4 h-10 w-36" />
          <Skeleton className="mt-4 h-12 w-64 rounded-full" />
          <Skeleton className="mt-6 h-4 w-full" />
          <Skeleton className="h-4 w-full" />
          <Skeleton className="h-4 w-3/4" />
        </div>
      </div>
    </div>
  );
}

function ProductNotFound() {
  return (
    <div className="container-page section-pad">
      <EmptyState
        icon={<PackageSearch />}
        title="This product is not in the catalog"
        description="It may have been removed, or the link may be wrong."
        action={
          <Button asChild>
            <Link href="/">Go to home</Link>
          </Button>
        }
      />
      <SurfaceRail params={{ surface: "empty_state", k: 12 }} wrapperClassName="mt-10" />
    </div>
  );
}

export function ProductView({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const itemId = parseId(id);
  const searchParams = useSearchParams();
  // `?rid=&pos=` say which recommendation led here; they are passed on to cart and wishlist calls.
  const rec = readRecContext(searchParams);
  const query = useItem(itemId);
  const item = query.data;

  useDocumentTitle(item?.title);
  useDwellTracking(item ? item.id : null, rec);

  if (itemId === null) return <ProductNotFound />;
  if (query.isPending) return <ProductFallback />;
  if (query.isError) {
    if (query.error instanceof ApiError && query.error.isNotFound) return <ProductNotFound />;
    return (
      <div className="container-page section-pad">
        <ErrorState error={query.error} onRetry={() => void query.refetch()} />
      </div>
    );
  }
  return item ? <ProductDetail item={item} rec={rec} /> : null;
}
