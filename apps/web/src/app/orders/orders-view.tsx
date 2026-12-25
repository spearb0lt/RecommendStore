"use client";

import { use } from "react";
import Link from "next/link";
import { CircleCheck, Package } from "lucide-react";
import { ApiError } from "@/lib/api/client";
import { useOrder, useOrders } from "@/lib/api/hooks";
import type { Order } from "@/lib/api/types";
import { formatDate, formatDateTime, formatMoney, pluralize } from "@/lib/format";
import { useDocumentTitle } from "@/lib/use-document-title";
import { parseId, titleCase } from "@/lib/utils";
import { PageHeader } from "@/components/layout/page-header";
import { ProductImage } from "@/components/product/product-image";
import { SurfaceRail } from "@/components/rec/rec-rail";
import { EmptyState, ErrorState, LoadingStatus } from "@/components/states/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";

const itemCount = (order: Order) => order.lines.reduce((sum, line) => sum + line.quantity, 0);

export function OrdersView() {
  const orders = useOrders();
  const list = orders.data?.orders ?? [];

  return (
    <div className="container-page pt-8 md:pt-12">
      <PageHeader title="Orders" description="Simulated orders placed in this session or account." />
      <div className="mt-8">
        {orders.isPending ? (
          <div className="flex flex-col gap-3">
            <LoadingStatus label="Loading orders" />
            {[0, 1, 2].map((row) => (
              <Skeleton key={row} className="h-28 rounded-tile" />
            ))}
          </div>
        ) : orders.isError ? (
          <ErrorState error={orders.error} onRetry={() => void orders.refetch()} />
        ) : list.length === 0 ? (
          <EmptyState
            icon={<Package />}
            title="No orders yet"
            description="Orders you place at the demo checkout will be listed here."
            action={
              <Button asChild>
                <Link href="/">Start shopping</Link>
              </Button>
            }
          />
        ) : (
          <ul className="flex flex-col gap-3 md:gap-4">
            {list.map((order) => (
              <li key={order.id}>
                <Link
                  href={`/orders/${order.id}`}
                  className="flex flex-wrap items-center gap-x-6 gap-y-4 rounded-tile bg-surface p-5 transition-colors duration-150 ease-out hover:bg-surface-2 sm:p-6"
                >
                  <div className="min-w-0 flex-1">
                    <p className="font-mono text-sm text-ink-3">{order.number}</p>
                    <p className="mt-1 text-base font-medium text-ink">
                      {formatDate(order.created_at)} · {pluralize(itemCount(order), "item")}
                    </p>
                    <p className="mt-0.5 text-sm text-ink-2 tabular-nums">{formatMoney(order.total)}</p>
                  </div>
                  <ul className="flex shrink-0 items-center gap-2" aria-hidden="true">
                    {order.lines.slice(0, 4).map((line) => (
                      <li key={line.item.id} className="w-14">
                        <ProductImage src={line.item.image} alt="" className="rounded-xl bg-bg dark:bg-well" />
                      </li>
                    ))}
                    {order.lines.length > 4 ? (
                      <li className="text-sm text-ink-3">+{order.lines.length - 4}</li>
                    ) : null}
                  </ul>
                </Link>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

export function OrderDetailFallback() {
  return (
    <div className="container-page pt-8 md:pt-12">
      <LoadingStatus label="Loading order" />
      <Skeleton className="h-4 w-32" />
      <Skeleton className="mt-4 h-10 w-72 max-w-full" />
      <div className="mt-8 grid gap-10 lg:grid-cols-[minmax(0,1fr)_24rem] lg:gap-16">
        <Skeleton className="h-64 rounded-tile" />
        <Skeleton className="h-64 rounded-tile" />
      </div>
    </div>
  );
}

function OrderNotFound() {
  return (
    <div className="container-page section-pad">
      <EmptyState
        icon={<Package />}
        title="This order could not be found"
        description="It may belong to a different session or account."
        action={
          <Button asChild>
            <Link href="/orders">See your orders</Link>
          </Button>
        }
      />
    </div>
  );
}

/** Order confirmation and order detail are the same page. */
export function OrderDetailView({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const orderId = parseId(id);
  const query = useOrder(orderId);
  const order = query.data;
  useDocumentTitle(order ? `Order ${order.number}` : null);

  if (orderId === null) return <OrderNotFound />;
  if (query.isPending) return <OrderDetailFallback />;
  if (query.isError) {
    if (query.error instanceof ApiError && query.error.isNotFound) return <OrderNotFound />;
    return (
      <div className="container-page section-pad">
        <ErrorState error={query.error} onRetry={() => void query.refetch()} />
      </div>
    );
  }
  if (!order) return null;

  return (
    <div className="container-page pt-8 md:pt-12">
      <div className="flex items-center gap-2 text-sm font-medium text-success">
        <CircleCheck className="size-4" aria-hidden="true" />
        Order placed
      </div>
      <PageHeader
        className="mt-3"
        title="Thank you. Your demo order is in."
        description={
          <p>
            Order <span className="font-mono text-base text-ink">{order.number}</span> · {formatDateTime(order.created_at)}.
            This was a simulated purchase: nothing was charged and nothing will be shipped.
          </p>
        }
        actions={
          <>
            <Button asChild variant="secondary">
              <Link href="/orders">All orders</Link>
            </Button>
            <Button asChild>
              <Link href="/">Keep shopping</Link>
            </Button>
          </>
        }
      />

      <div className="mt-10 grid gap-10 lg:grid-cols-[minmax(0,1fr)_24rem] lg:gap-16">
        <section aria-labelledby="order-items" className="min-w-0">
          <h2 id="order-items" className="text-xl font-semibold tracking-tight">
            Items <span className="font-normal text-ink-3">· {pluralize(itemCount(order), "item")}</span>
          </h2>
          <ul className="mt-2 divide-y divide-hairline">
            {order.lines.map((line) => (
              <li key={line.item.id} className="flex gap-4 py-5">
                <div className="w-20 shrink-0 sm:w-24">
                  <ProductImage src={line.item.image} alt="" />
                </div>
                <div className="min-w-0 flex-1">
                  <p className="truncate text-xs text-ink-3">{line.item.brand}</p>
                  <Link href={`/p/${line.item.id}`} className="line-clamp-2 text-sm font-medium text-ink underline-offset-2 hover:underline sm:text-base">
                    {line.item.title}
                  </Link>
                  <p className="mt-1 text-sm text-ink-2 tabular-nums">
                    {line.quantity} × {formatMoney(line.unit_price)}
                  </p>
                  {line.bundle_id ? <Badge className="mt-2">Part of a bundle</Badge> : null}
                </div>
                <div className="shrink-0 text-right">
                  <p className="text-sm font-semibold text-ink tabular-nums sm:text-base">
                    {formatMoney(line.unit_price * line.quantity - line.discount)}
                  </p>
                  {line.discount > 0 ? <p className="text-xs text-sale tabular-nums">−{formatMoney(line.discount)}</p> : null}
                </div>
              </li>
            ))}
          </ul>
        </section>

        <aside aria-label="Order summary" className="flex flex-col gap-4 lg:self-start">
          <div className="rounded-tile bg-surface p-6">
            <h2 className="text-lg font-semibold tracking-tight">Summary</h2>
            <dl className="mt-4 flex flex-col gap-2.5 text-sm">
              <div className="flex justify-between gap-4">
                <dt className="text-ink-2">Subtotal</dt>
                <dd className="tabular-nums">{formatMoney(order.subtotal)}</dd>
              </div>
              {order.discount > 0 ? (
                <div className="flex justify-between gap-4">
                  <dt className="text-ink-2">Discount</dt>
                  <dd className="text-sale tabular-nums">−{formatMoney(order.discount)}</dd>
                </div>
              ) : null}
              <div className="flex justify-between gap-4">
                <dt className="text-ink-2">Shipping ({titleCase(order.delivery)})</dt>
                <dd className="tabular-nums">{order.shipping > 0 ? formatMoney(order.shipping) : "Free"}</dd>
              </div>
              <div className="mt-1 flex justify-between gap-4 border-t border-hairline pt-3.5 text-base font-semibold">
                <dt>Total</dt>
                <dd className="tabular-nums">{formatMoney(order.total)}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-ink-2">Paid with</dt>
                <dd>Demo wallet</dd>
              </div>
            </dl>
          </div>
          <div className="rounded-tile bg-surface p-6">
            <h2 className="text-lg font-semibold tracking-tight">Delivery address</h2>
            <address className="mt-3 text-sm text-ink-2 not-italic">
              {order.address.name}
              <br />
              {order.address.line1}
              <br />
              {[order.address.city, order.address.region, order.address.postal_code].filter(Boolean).join(", ")}
              <br />
              {order.address.country}
            </address>
          </div>
        </aside>
      </div>

      {/* Surface 14: the API works out the follow-on from the order just placed. */}
      <SurfaceRail params={{ surface: "order_next", k: 12 }} context={`order-${order.id}`} wrapperClassName="mt-16 md:mt-24" />
    </div>
  );
}
