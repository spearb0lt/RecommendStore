"use client";

import { useSyncExternalStore, type ReactNode } from "react";
import Link from "next/link";
import { Scale, X } from "lucide-react";
import { useItemsById } from "@/lib/api/hooks";
import type { ItemCard, ItemDetail } from "@/lib/api/types";
import { formatMoney } from "@/lib/format";
import { COMPARE_LIMIT, useCompare } from "@/lib/store/compare";
import { useAddToCart } from "@/components/cart/use-add-to-cart";
import { PageHeader } from "@/components/layout/page-header";
import { ProductImage } from "@/components/product/product-image";
import { Rating } from "@/components/product/rating";
import { EmptyState, LoadingStatus } from "@/components/states/states";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";

const MAX_SPEC_ROWS = 14;

/** True once the compare list has been read from localStorage. */
function useCompareHydrated(): boolean {
  return useSyncExternalStore(
    (listener) => useCompare.persist.onFinishHydration(listener),
    () => useCompare.persist.hasHydrated(),
    () => false,
  );
}

function Row({ label, children }: { label: string; children: ReactNode[] }) {
  return (
    <tr className="align-top">
      <th
        scope="row"
        className="sticky left-0 z-10 w-28 bg-bg py-4 pr-4 text-left text-sm font-medium text-ink-2 sm:w-40"
      >
        {label}
      </th>
      {children.map((cell, index) => (
        <td key={index} className="px-3 py-4 text-sm text-ink sm:px-4">
          {cell}
        </td>
      ))}
    </tr>
  );
}

const missing = <span className="text-ink-3">Not listed</span>;

export function CompareView() {
  const hydrated = useCompareHydrated();
  const items = useCompare((state) => state.items);
  const remove = useCompare((state) => state.remove);
  const clear = useCompare((state) => state.clear);
  const details = useItemsById(items.map((item) => item.id));
  const { add, pendingItemId } = useAddToCart();

  if (!hydrated) {
    return (
      <div className="container-page pt-8 md:pt-12">
        <LoadingStatus label="Loading the compare list" />
        <Skeleton className="h-10 w-48" />
        <div className="product-grid mt-8">
          {[0, 1, 2].map((column) => (
            <Skeleton key={column} className="aspect-[3/4] rounded-tile" />
          ))}
        </div>
      </div>
    );
  }

  if (items.length === 0) {
    return (
      <div className="container-page pt-8 md:pt-12">
        <PageHeader title="Compare" />
        <EmptyState
          icon={<Scale />}
          title="Nothing to compare yet"
          description={`Use the compare button on a product to add it here. You can compare up to ${COMPARE_LIMIT} products side by side.`}
          action={
            <Button asChild>
              <Link href="/">Browse the store</Link>
            </Button>
          }
        />
      </div>
    );
  }

  // The stored card is shown immediately; details fill in as they load.
  const columns: Array<{ card: ItemCard; detail: ItemDetail | undefined; loading: boolean; failed: boolean }> =
    items.map((card, index) => ({
      card: details[index]?.data ?? card,
      detail: details[index]?.data,
      loading: details[index]?.isPending ?? true,
      failed: details[index]?.isError ?? false,
    }));

  // Specification rows: keys that the most products share come first.
  const keyCounts = new Map<string, number>();
  for (const column of columns) {
    for (const [key, value] of Object.entries(column.detail?.details ?? {})) {
      if (String(value).trim()) keyCounts.set(key, (keyCounts.get(key) ?? 0) + 1);
    }
  }
  const specKeys = [...keyCounts.entries()]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, MAX_SPEC_ROWS)
    .map(([key]) => key);

  const detailCell = (column: (typeof columns)[number], render: (detail: ItemDetail) => ReactNode) =>
    column.detail ? (
      render(column.detail)
    ) : column.failed ? (
      <span className="text-ink-3">Could not be loaded</span>
    ) : (
      <Skeleton className="h-4 w-24" />
    );

  return (
    <div className="container-page pt-8 md:pt-12">
      <PageHeader
        title="Compare"
        description={`${items.length} of ${COMPARE_LIMIT} products. The list is kept in this browser only.`}
        actions={
          <Button variant="secondary" onClick={clear}>
            Clear all
          </Button>
        }
      />

      <div className="no-scrollbar relative -mx-5 mt-8 overflow-x-auto px-5 md:mx-0 md:px-0" tabIndex={0} role="region" aria-label="Comparison table">
        <table className="w-full min-w-[40rem] table-fixed border-collapse">
          <caption className="sr-only">Side-by-side comparison of the selected products</caption>
          <thead>
            <tr className="align-top">
              <td className="sticky left-0 z-10 w-28 bg-bg sm:w-40" />
              {columns.map(({ card }) => (
                <th key={card.id} scope="col" className="px-1.5 pb-4 text-left font-normal sm:px-2">
                  <div className="relative flex h-full flex-col rounded-tile bg-surface p-3 sm:p-5">
                    <button
                      type="button"
                      aria-label={`Remove ${card.title} from compare`}
                      onClick={() => remove(card.id)}
                      className="absolute top-2 right-2 z-10 inline-flex size-9 items-center justify-center rounded-full bg-bg/80 text-ink-2 hover:bg-bg hover:text-ink pointer-coarse:size-11"
                    >
                      <X className="size-4" aria-hidden="true" />
                    </button>
                    <ProductImage src={card.image} alt="" />
                    <p className="mt-3 truncate text-xs text-ink-3">{card.brand}</p>
                    <Link
                      href={`/p/${card.id}`}
                      className="mt-0.5 line-clamp-3 min-h-[3.75rem] text-sm leading-5 font-medium text-ink underline-offset-2 hover:underline"
                    >
                      {card.title}
                    </Link>
                    <Button
                      size="sm"
                      className="mt-3"
                      disabled={pendingItemId === card.id}
                      onClick={() => add(card)}
                    >
                      Add to cart
                    </Button>
                  </div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline border-t border-hairline">
            <Row label="Price">
              {columns.map(({ card }) => (
                <span key={card.id} className="text-base font-semibold tabular-nums">
                  {formatMoney(card.price)}
                </span>
              ))}
            </Row>
            <Row label="Rating">
              {columns.map(({ card }) => (
                <Rating key={card.id} average={card.rating_avg} count={card.rating_count} size="md" />
              ))}
            </Row>
            <Row label="Brand">{columns.map(({ card }) => card.brand || missing)}</Row>
            <Row label="Department">{columns.map(({ card }) => card.dept_name)}</Row>
            <Row label="Category">{columns.map(({ card }) => card.category_path.join(" › ") || missing)}</Row>
            <Row label="Key features">
              {columns.map((column) =>
                detailCell(column, (detail) =>
                  detail.features.length > 0 ? (
                    <ul className="flex list-disc flex-col gap-1 pl-4 text-ink-2 marker:text-ink-3">
                      {detail.features.slice(0, 5).map((feature, index) => (
                        <li key={index} className="line-clamp-3">
                          {feature}
                        </li>
                      ))}
                    </ul>
                  ) : (
                    missing
                  ),
                ),
              )}
            </Row>
            {specKeys.map((key) => (
              <Row key={key} label={key}>
                {columns.map((column) =>
                  detailCell(column, (detail) => {
                    const value = detail.details[key];
                    return value && String(value).trim() ? <span className="break-words">{String(value)}</span> : missing;
                  }),
                )}
              </Row>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
