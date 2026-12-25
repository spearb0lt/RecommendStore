import { Suspense } from "react";
import type { Metadata } from "next";
import { OrderDetailFallback, OrderDetailView } from "../orders-view";

export const metadata: Metadata = { title: "Order" };

export default function OrderPage({ params }: PageProps<"/orders/[id]">) {
  return (
    <Suspense fallback={<OrderDetailFallback />}>
      <OrderDetailView params={params} />
    </Suspense>
  );
}
