"use client";

import { useState, type FormEvent, type ReactNode } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ShoppingBag, Wallet } from "lucide-react";
import { cartSignature, errorMessage, useCart, useCreateOrder } from "@/lib/api/hooks";
import type { Address, DeliveryOption } from "@/lib/api/types";
import { formatMoney, pluralize } from "@/lib/format";
import { CartTotals } from "@/components/cart/cart-parts";
import { PageHeader } from "@/components/layout/page-header";
import { ProductImage } from "@/components/product/product-image";
import { SurfaceRail } from "@/components/rec/rec-rail";
import { EmptyState, ErrorState, LoadingStatus } from "@/components/states/states";
import { Button } from "@/components/ui/button";
import { RadioCard, RadioGroup } from "@/components/ui/controls";
import { Field, Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";

const EMPTY_ADDRESS: Address = { name: "", line1: "", city: "", region: "", postal_code: "", country: "US" };

/** Obviously fake on purpose: nobody should type a real address into a demo. */
const DEMO_ADDRESS: Address = {
  name: "Demo Shopper",
  line1: "123 Example Street",
  city: "Sampleville",
  region: "CA",
  postal_code: "00000",
  country: "US",
};

// Limits mirror `Address` in the API schema.
const LIMITS: Record<keyof Address, { max: number; required: boolean; label: string }> = {
  name: { max: 80, required: true, label: "Full name" },
  line1: { max: 120, required: true, label: "Address" },
  city: { max: 80, required: true, label: "City" },
  region: { max: 80, required: false, label: "State or region" },
  postal_code: { max: 20, required: true, label: "Postal code" },
  country: { max: 56, required: false, label: "Country" },
};

type Errors = Partial<Record<keyof Address, string>>;

function validate(address: Address): Errors {
  const errors: Errors = {};
  for (const key of Object.keys(LIMITS) as Array<keyof Address>) {
    const { max, required, label } = LIMITS[key];
    const value = address[key].trim();
    if (required && value.length === 0) errors[key] = `${label} is required.`;
    else if (value.length > max) errors[key] = `${label} can be at most ${max} characters.`;
  }
  return errors;
}

function Step({ number, title, children }: { number: number; title: string; children: ReactNode }) {
  return (
    <section aria-labelledby={`step-${number}`} className="border-t border-hairline pt-8 first:border-t-0 first:pt-0">
      <h2 id={`step-${number}`} className="flex items-center gap-3 text-xl font-semibold tracking-tight">
        <span className="flex size-7 items-center justify-center rounded-full bg-surface-2 font-mono text-sm text-ink-2" aria-hidden="true">
          {number}
        </span>
        {title}
      </h2>
      <div className="mt-5">{children}</div>
    </section>
  );
}

export function CheckoutView() {
  const router = useRouter();
  const cart = useCart();
  const createOrder = useCreateOrder();
  const [address, setAddress] = useState<Address>(EMPTY_ADDRESS);
  const [delivery, setDelivery] = useState<DeliveryOption>("standard");
  const [errors, setErrors] = useState<Errors>({});
  const [submitError, setSubmitError] = useState<string | null>(null);

  const data = cart.data;

  const setField = (key: keyof Address, value: string) => {
    setAddress((current) => ({ ...current, [key]: value }));
    if (errors[key]) setErrors((current) => ({ ...current, [key]: undefined }));
  };

  const onSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setSubmitError(null);
    const found = validate(address);
    setErrors(found);
    const firstInvalid = (Object.keys(found) as Array<keyof Address>)[0];
    if (firstInvalid) {
      document.getElementById(`address-${firstInvalid}`)?.focus();
      return;
    }
    createOrder.mutate(
      {
        address: {
          name: address.name.trim(),
          line1: address.line1.trim(),
          city: address.city.trim(),
          region: address.region.trim(),
          postal_code: address.postal_code.trim(),
          country: address.country.trim() || "US",
        },
        delivery,
        payment: "demo_wallet",
      },
      {
        onSuccess: (order) => router.push(`/orders/${order.id}`),
        onError: (error) => setSubmitError(errorMessage(error, "The order could not be placed.")),
      },
    );
  };

  if (cart.isPending) {
    return (
      <div className="container-page pt-8 md:pt-12">
        <LoadingStatus label="Loading checkout" />
        <Skeleton className="h-10 w-48" />
        <div className="mt-8 grid gap-10 lg:grid-cols-[minmax(0,1fr)_24rem] lg:gap-16">
          <div className="flex flex-col gap-4">
            <Skeleton className="h-11 w-full" />
            <Skeleton className="h-11 w-full" />
            <Skeleton className="h-11 w-2/3" />
          </div>
          <Skeleton className="h-72 rounded-tile" />
        </div>
      </div>
    );
  }
  if (cart.isError) {
    return (
      <div className="container-page section-pad">
        <ErrorState error={cart.error} onRetry={() => void cart.refetch()} />
      </div>
    );
  }
  // Once the order is placed the cart empties; keep the form on screen until the redirect lands.
  if ((!data || data.lines.length === 0) && !createOrder.isSuccess) {
    return (
      <div className="container-page pt-8 md:pt-12">
        <PageHeader title="Checkout" />
        <EmptyState
          icon={<ShoppingBag />}
          title="There is nothing to check out"
          description="Your cart is empty. Add a product first."
          action={
            <Button asChild>
              <Link href="/">Start shopping</Link>
            </Button>
          }
        />
        <SurfaceRail params={{ surface: "empty_state", k: 12 }} wrapperClassName="mt-10" />
      </div>
    );
  }
  if (!data) return null;

  const field = (key: keyof Address, autoComplete: string, className?: string) => (
    <Field id={`address-${key}`} label={LIMITS[key].label + (LIMITS[key].required ? "" : " (optional)")} error={errors[key]} className={className}>
      <Input
        id={`address-${key}`}
        name={key}
        value={address[key]}
        maxLength={LIMITS[key].max}
        autoComplete={autoComplete}
        required={LIMITS[key].required}
        aria-invalid={errors[key] ? true : undefined}
        aria-describedby={errors[key] ? `address-${key}-error` : undefined}
        onChange={(event) => setField(key, event.target.value)}
      />
    </Field>
  );

  return (
    <div className="container-page pt-8 md:pt-12">
      <PageHeader
        title="Checkout"
        description="A simulated checkout. Nothing is charged and nothing is shipped."
      />

      <form onSubmit={onSubmit} noValidate className="mt-10 grid gap-10 lg:grid-cols-[minmax(0,1fr)_24rem] lg:gap-16">
        <div className="flex min-w-0 flex-col gap-8">
          <Step number={1} title="Delivery address">
            <div className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-2xl bg-surface p-4">
              <p className="min-w-0 flex-1 text-sm text-ink-2">
                Please do not enter a real address. The order is stored only so the demo can show it back to you.
              </p>
              <Button
                variant="secondary"
                size="sm"
                onClick={() => {
                  setAddress(DEMO_ADDRESS);
                  setErrors({});
                }}
              >
                Fill with demo data
              </Button>
            </div>
            <div className="grid gap-4 sm:grid-cols-2">
              {field("name", "name", "sm:col-span-2")}
              {field("line1", "address-line1", "sm:col-span-2")}
              {field("city", "address-level2")}
              {field("region", "address-level1")}
              {field("postal_code", "postal-code")}
              {field("country", "country")}
            </div>
          </Step>

          <Step number={2} title="Delivery option">
            <RadioGroup
              value={delivery}
              onValueChange={(value) => setDelivery(value as DeliveryOption)}
              aria-label="Delivery option"
              className="grid gap-3 sm:grid-cols-2"
            >
              <RadioCard
                id="delivery-standard"
                value="standard"
                title="Standard"
                description="The default option. Free once the cart reaches the free-shipping threshold."
              />
              <RadioCard
                id="delivery-express"
                value="express"
                title="Express"
                description="A faster simulated option. Any extra cost is applied when the order is placed."
              />
            </RadioGroup>
          </Step>

          <Step number={3} title="Payment">
            <div className="flex items-start gap-3 rounded-2xl bg-bg p-4 ring-2 ring-accent ring-inset">
              <Wallet className="mt-0.5 size-5 shrink-0 text-accent" aria-hidden="true" />
              <div>
                <p className="text-sm font-medium text-ink">Demo wallet</p>
                <p className="text-sm text-ink-3">
                  The only payment method. It has unlimited pretend funds. No card or bank details are ever requested,
                  and no payment data is collected.
                </p>
              </div>
            </div>
          </Step>

          <SurfaceRail
            params={{ surface: "checkout_addons", k: 8 }}
            context={cartSignature(data)}
            confirmAdd={false}
            skeleton={false}
            size="compact"
            wrapperClassName="border-t border-hairline pt-8"
          />
        </div>

        <aside aria-label="Order review" className="lg:sticky lg:top-[calc(var(--header-h,4rem)+1.5rem)] lg:self-start">
          <div className="flex flex-col gap-5 rounded-tile bg-surface p-6">
            <h2 className="text-lg font-semibold tracking-tight">
              Order review <span className="font-normal text-ink-3">· {pluralize(data.item_count, "item")}</span>
            </h2>
            <ul className="flex max-h-80 flex-col gap-3 overflow-y-auto">
              {data.lines.map((line) => (
                <li key={line.item.id} className="flex items-center gap-3">
                  <div className="w-14 shrink-0">
                    <ProductImage src={line.item.image} alt="" className="rounded-xl bg-bg dark:bg-well" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <p className="line-clamp-2 text-sm text-ink">{line.item.title}</p>
                    <p className="text-xs text-ink-3">Quantity {line.quantity}</p>
                  </div>
                  <p className="shrink-0 text-sm font-medium text-ink tabular-nums">{formatMoney(line.line_total)}</p>
                </li>
              ))}
            </ul>
            <CartTotals cart={data} className="border-t border-hairline pt-5" />
            {delivery === "express" ? (
              <p className="text-xs text-ink-3">
                The total above is for standard delivery. The confirmation shows the final total for express.
              </p>
            ) : null}
            {submitError ? (
              <p role="alert" className="rounded-control bg-sale-wash px-3 py-2 text-sm text-sale">
                {submitError}
              </p>
            ) : null}
            <Button type="submit" variant="accent" size="lg" disabled={createOrder.isPending || createOrder.isSuccess}>
              <Wallet aria-hidden="true" />
              {createOrder.isPending || createOrder.isSuccess ? "Placing order…" : "Pay with demo wallet"}
            </Button>
            <Link href="/cart" className="text-center text-sm text-ink-2 underline-offset-4 hover:underline">
              Back to cart
            </Link>
          </div>
        </aside>
      </form>
    </div>
  );
}
