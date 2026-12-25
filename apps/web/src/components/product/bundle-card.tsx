"use client";

import { Fragment } from "react";
import Link from "next/link";
import { Plus } from "lucide-react";
import { errorMessage, useAddCartBundle } from "@/lib/api/hooks";
import type { Bundle, ItemCard } from "@/lib/api/types";
import { formatMoney } from "@/lib/format";
import { productHref } from "@/lib/rec";
import { toast, useUi } from "@/lib/store/ui";
import { trackClick } from "@/lib/tracking";
import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ProductImage } from "./product-image";

function BundleItem({ item, requestId, role }: { item: ItemCard; requestId: string; role: string }) {
  const rec = { requestId, position: null };
  return (
    <div className="relative flex w-24 shrink-0 flex-col gap-2 sm:w-28">
      <ProductImage src={item.image} alt="" />
      <div>
        <p className="text-xs text-ink-3">{role}</p>
        <Link
          href={productHref(item.id, rec)}
          onClick={() => trackClick(item.id, rec)}
          className="line-clamp-2 text-xs leading-4 font-medium text-ink underline-offset-2 hover:underline after:absolute after:inset-0 after:content-['']"
        >
          {item.title}
        </Link>
        <p className="mt-0.5 text-xs text-ink-2 tabular-nums">{formatMoney(item.price)}</p>
      </div>
    </div>
  );
}

/**
 * A priced bundle: the anchor plus its add-ons, the combined price, and one button that adds
 * the whole set. This is the only place a struck-through price appears, because the API supplies
 * both `list_total` and `bundle_total`; the discount is labelled as demo pricing.
 */
export function BundleCard({
  bundle,
  requestId,
  className,
}: {
  bundle: Bundle;
  requestId: string;
  className?: string;
}) {
  const addBundle = useAddCartBundle();
  const setCartOpen = useUi((state) => state.setCartOpen);
  const hasSaving = bundle.savings > 0 && bundle.list_total > bundle.bundle_total;
  const percent = hasSaving ? Math.round((bundle.savings / bundle.list_total) * 100) : 0;
  const count = bundle.items.length + 1;

  const onAdd = () => {
    addBundle.mutate(
      { bundle_id: bundle.bundle_id, request_id: requestId },
      {
        onSuccess: () => {
          toast({ title: "Bundle added to cart", description: bundle.title, tone: "success" });
          setCartOpen(true);
        },
        onError: (error) =>
          toast({ title: "The bundle could not be added", description: errorMessage(error), tone: "danger" }),
      },
    );
  };

  return (
    <article className={cn("flex h-full flex-col gap-5 rounded-tile bg-surface p-5 sm:p-6", className)}>
      <div className="flex items-start justify-between gap-3">
        <h3 className="text-base font-semibold tracking-tight text-ink">{bundle.title}</h3>
        <Badge className="bg-bg text-ink ring-1 ring-hairline">Bundle</Badge>
      </div>

      <div className="no-scrollbar relative -mx-1 flex items-start gap-2 overflow-x-auto px-1 pb-1">
        <BundleItem item={bundle.anchor} requestId={requestId} role="This item" />
        {bundle.items.map((item) => (
          <Fragment key={item.id}>
            <Plus className="mt-10 size-4 shrink-0 text-ink-3 sm:mt-12" aria-hidden="true" />
            <BundleItem item={item} requestId={requestId} role="Add-on" />
          </Fragment>
        ))}
      </div>

      <div className="mt-auto flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-xs text-ink-3">
            {count} items together
          </p>
          <p className="flex flex-wrap items-baseline gap-x-2">
            <span className="text-xl font-semibold tracking-tight text-ink tabular-nums">
              <span className="sr-only">Bundle price </span>
              {formatMoney(bundle.bundle_total)}
            </span>
            {hasSaving ? (
              <>
                <s className="text-sm text-ink-3 tabular-nums">
                  <span className="sr-only">Separately </span>
                  {formatMoney(bundle.list_total)}
                </s>
                <span className="text-sm font-medium text-sale tabular-nums">
                  Save {formatMoney(bundle.savings)}
                  {percent > 0 ? ` (${percent}%)` : ""}
                </span>
              </>
            ) : null}
          </p>
        </div>
        <Button variant="primary" onClick={onAdd} disabled={addBundle.isPending}>
          {addBundle.isPending ? "Adding…" : "Add bundle"}
        </Button>
      </div>
      {bundle.demo_pricing_note ? <p className="-mt-2 text-xs text-ink-3">{bundle.demo_pricing_note}</p> : null}
    </article>
  );
}
