"use client";

import { useId, useState, type FormEvent } from "react";
import Link from "next/link";
import { Trash2, Truck } from "lucide-react";
import { errorMessage, useApplyCoupon, useRemoveCoupon, useUpdateCartLine } from "@/lib/api/hooks";
import type { Cart, CartLine } from "@/lib/api/types";
import { formatMoney } from "@/lib/format";
import { toast } from "@/lib/store/ui";
import { cn } from "@/lib/utils";
import { ProductImage } from "@/components/product/product-image";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { QuantityStepper } from "@/components/ui/controls";
import { Input, Label } from "@/components/ui/input";

export function CartLineRow({
  line,
  compact,
  onNavigate,
}: {
  line: CartLine;
  compact?: boolean;
  onNavigate?: () => void;
}) {
  const update = useUpdateCartLine();
  const setQuantity = (quantity: number) =>
    update.mutate(
      { itemId: line.item.id, quantity },
      {
        onError: (error) =>
          toast({ title: "Your cart could not be updated", description: errorMessage(error), tone: "danger" }),
      },
    );

  return (
    <li className={cn("flex gap-4", compact ? "py-4" : "py-5 sm:gap-6 sm:py-6")}>
      <div className={cn("shrink-0", compact ? "w-20" : "w-24 sm:w-32")}>
        <ProductImage src={line.item.image} alt="" className="bg-surface dark:bg-well" />
      </div>
      <div className="flex min-w-0 flex-1 flex-col gap-2">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <p className="truncate text-xs text-ink-3">{line.item.brand}</p>
            <Link
              href={`/p/${line.item.id}`}
              onClick={onNavigate}
              className={cn("line-clamp-2 font-medium text-ink underline-offset-2 hover:underline", compact ? "text-sm" : "text-sm sm:text-base")}
            >
              {line.item.title}
            </Link>
            <p className="mt-0.5 text-xs text-ink-3 tabular-nums">{formatMoney(line.item.price)} each</p>
          </div>
          <div className="shrink-0 text-right">
            <p className="text-sm font-semibold text-ink tabular-nums sm:text-base">{formatMoney(line.line_total)}</p>
            {line.discount > 0 ? (
              <p className="text-xs text-sale tabular-nums">−{formatMoney(line.discount)}</p>
            ) : null}
          </div>
        </div>
        {line.bundle_id ? (
          <div>
            <Badge>Part of a bundle</Badge>
          </div>
        ) : null}
        <div className="mt-auto flex items-center justify-between gap-3">
          <QuantityStepper
            size="sm"
            value={line.quantity}
            min={1}
            onChange={setQuantity}
            label={`Quantity of ${line.item.title}`}
          />
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label={`Remove ${line.item.title} from cart`}
            onClick={() => setQuantity(0)}
            className="text-ink-3 hover:text-ink"
          >
            <Trash2 />
          </Button>
        </div>
      </div>
    </li>
  );
}

/** How close the cart is to free shipping. Uses the threshold and remainder the API reports. */
export function FreeShippingBar({ cart, className }: { cart: Cart; className?: string }) {
  const labelId = useId();
  const threshold = cart.free_shipping_threshold;
  if (!(threshold > 0)) return null;
  const remaining = Math.max(0, cart.free_shipping_remaining);
  const progress = Math.min(1, Math.max(0, (threshold - remaining) / threshold));
  const reached = remaining <= 0;
  return (
    <div className={cn("rounded-2xl bg-surface p-4", className)}>
      <p id={labelId} className="flex items-center gap-2 text-sm text-ink">
        <Truck className={cn("size-4 shrink-0", reached ? "text-success" : "text-ink-3")} aria-hidden="true" />
        {reached ? (
          <span>
            Your order qualifies for <span className="font-medium">free shipping</span>.
          </span>
        ) : (
          <span>
            Add <span className="font-medium tabular-nums">{formatMoney(remaining)}</span> more for free shipping.
          </span>
        )}
      </p>
      <div
        role="progressbar"
        aria-labelledby={labelId}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(progress * 100)}
        className="mt-3 h-1.5 overflow-hidden rounded-full bg-surface-2"
      >
        <div
          className={cn("h-full rounded-full transition-[width] duration-200 ease-out", reached ? "bg-success" : "bg-accent")}
          style={{ width: `${progress * 100}%` }}
        />
      </div>
    </div>
  );
}

export function CartTotals({ cart, className }: { cart: Cart; className?: string }) {
  return (
    <dl className={cn("flex flex-col gap-2.5 text-sm", className)}>
      <div className="flex justify-between gap-4">
        <dt className="text-ink-2">Subtotal</dt>
        <dd className="text-ink tabular-nums">{formatMoney(cart.subtotal)}</dd>
      </div>
      {cart.discount > 0 ? (
        <div className="flex justify-between gap-4">
          <dt className="text-ink-2">Discount{cart.coupon ? ` (${cart.coupon})` : ""}</dt>
          <dd className="text-sale tabular-nums">−{formatMoney(cart.discount)}</dd>
        </div>
      ) : null}
      <div className="flex justify-between gap-4">
        <dt className="text-ink-2">Shipping</dt>
        <dd className="text-ink tabular-nums">{cart.shipping > 0 ? formatMoney(cart.shipping) : "Free"}</dd>
      </div>
      <div className="mt-1 flex justify-between gap-4 border-t border-hairline pt-3.5 text-base">
        <dt className="font-semibold text-ink">Total</dt>
        <dd className="font-semibold text-ink tabular-nums">{formatMoney(cart.total)}</dd>
      </div>
    </dl>
  );
}

export function CouponForm({ cart }: { cart: Cart }) {
  const id = useId();
  const [code, setCode] = useState("");
  const [error, setError] = useState<string | null>(null);
  const apply = useApplyCoupon();
  const remove = useRemoveCoupon();

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    const trimmed = code.trim();
    if (!trimmed) return;
    setError(null);
    apply.mutate(trimmed, {
      onSuccess: () => setCode(""),
      // The API answers 400 with the reason when a code is not valid.
      onError: (failure) => setError(errorMessage(failure, "That code could not be applied.")),
    });
  };

  return (
    <div className="flex flex-col gap-2">
      {cart.coupon ? (
        <div className="flex items-center justify-between gap-3 rounded-control bg-surface px-3.5 py-2.5">
          <p className="min-w-0 text-sm text-ink">
            Code <span className="font-mono font-medium">{cart.coupon}</span> applied
            {cart.coupon_note ? <span className="block text-xs text-ink-3">{cart.coupon_note}</span> : null}
          </p>
          <Button
            variant="link"
            disabled={remove.isPending}
            onClick={() =>
              remove.mutate(undefined, {
                onError: (failure) =>
                  toast({ title: "The code could not be removed", description: errorMessage(failure), tone: "danger" }),
              })
            }
          >
            Remove
          </Button>
        </div>
      ) : (
        <form onSubmit={onSubmit} className="flex flex-col gap-1.5" noValidate>
          <Label htmlFor={id}>Coupon code</Label>
          <div className="flex gap-2">
            <Input
              id={id}
              value={code}
              maxLength={32}
              autoComplete="off"
              autoCapitalize="characters"
              spellCheck={false}
              placeholder="Enter a code"
              aria-invalid={error ? true : undefined}
              aria-describedby={`${id}-help`}
              onChange={(event) => {
                setCode(event.target.value);
                setError(null);
              }}
              className="font-mono uppercase placeholder:font-sans placeholder:normal-case"
            />
            <Button type="submit" variant="secondary" disabled={apply.isPending || !code.trim()}>
              {apply.isPending ? "Applying…" : "Apply"}
            </Button>
          </div>
          <p id={`${id}-help`} className={cn("text-xs", error ? "text-sale" : "text-ink-3")} role={error ? "alert" : undefined}>
            {error ?? "Demo codes: WELCOME10 (10% off) and FREESHIP (free shipping)."}
          </p>
        </form>
      )}
      {!cart.coupon && cart.coupon_note ? <p className="text-xs text-ink-3">{cart.coupon_note}</p> : null}
    </div>
  );
}
