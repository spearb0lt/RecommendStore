import { Suspense } from "react";
import type { Metadata } from "next";
import { ProductFallback, ProductView } from "./product-view";

export const metadata: Metadata = { title: "Product" };

export default function ProductPage({ params }: PageProps<"/p/[id]">) {
  return (
    <Suspense fallback={<ProductFallback />}>
      <ProductView params={params} />
    </Suspense>
  );
}
