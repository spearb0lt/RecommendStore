"use client";

import { useState } from "react";
import Link from "next/link";
import { useHistory } from "@/lib/api/hooks";
import type { EventType, History, HistoryEvent } from "@/lib/api/types";
import { formatDate, formatDateTime, formatInt, pluralize } from "@/lib/format";
import { ProductImage } from "@/components/product/product-image";
import { ErrorState } from "@/components/states/states";
import { Skeleton } from "@/components/ui/skeleton";

/** What each logged action is called on this page. "seen" and "dwell" are counted, never listed. */
const VERB: Record<EventType, string> = {
  click: "Opened",
  add_to_cart: "Added to cart",
  wishlist: "Saved to wishlist",
  purchase: "Bought (simulated)",
  remove: "Removed from cart",
  seen: "Seen on screen",
  dwell: "Time on page",
};

const COUNTS: { key: EventType; label: string }[] = [
  { key: "seen", label: "Products seen on screen" },
  { key: "click", label: "Products opened" },
  { key: "add_to_cart", label: "Added to cart" },
  { key: "wishlist", label: "Saved to wishlist" },
  { key: "purchase", label: "Bought (simulated)" },
  { key: "remove", label: "Removed from cart" },
  { key: "dwell", label: "Time-on-page records" },
];

const FIRST = 6;

function isEmpty(history: History): boolean {
  return history.recommendations_shown === 0 && Object.values(history.events).every((count) => !count);
}

function EventRow({ event }: { event: HistoryEvent }) {
  const title = event.item?.title ?? "A product that is no longer in the catalog";
  return (
    <li className="flex items-center gap-3 py-3">
      <ProductImage src={event.item?.image} alt="" className="size-12 shrink-0 rounded-xl" />
      <div className="min-w-0 flex-1">
        <p className="truncate text-sm text-ink">
          <span className="font-medium">{VERB[event.type]}:</span>{" "}
          {event.item ? (
            <Link href={`/p/${event.item.id}`} className="underline-offset-4 hover:underline">
              {title}
            </Link>
          ) : (
            title
          )}
        </p>
        <p className="mt-0.5 text-xs text-ink-3">
          {formatDateTime(event.ts)}
          {event.from_rail ? ` · from the rail "${event.from_rail}"` : ""}
        </p>
      </div>
    </li>
  );
}

/**
 * The account page's view of `GET /v1/session/history`: what the store has logged for this
 * visitor. It is the same log that "Reset my history" deletes, so the two sit together.
 */
export function HistoryPanel() {
  const history = useHistory();
  const [allEvents, setAllEvents] = useState(false);
  const [allShown, setAllShown] = useState(false);

  if (history.isPending) {
    return (
      <div className="mt-6" role="status" aria-label="Loading your history">
        <Skeleton className="h-24 rounded-2xl" />
      </div>
    );
  }
  if (history.isError) {
    return <ErrorState error={history.error} onRetry={() => void history.refetch()} compact className="mt-6" />;
  }
  const data = history.data;
  if (isEmpty(data)) {
    return (
      <p className="mt-6 rounded-2xl bg-bg px-4 py-3 text-sm text-ink-2">
        Nothing is logged for you yet. Browse the store and this fills in.
      </p>
    );
  }

  const events = allEvents ? data.recent_events : data.recent_events.slice(0, FIRST);
  const shown = allShown ? data.recent_shown : data.recent_shown.slice(0, FIRST);
  const counted = COUNTS.filter(({ key }) => (data.events[key] ?? 0) > 0);

  return (
    <div className="mt-6 flex flex-col gap-8">
      <div>
        <p className="text-sm text-ink-2">
          {data.since ? `Logged since ${formatDate(data.since)}.` : "Logged for this visitor."}
        </p>
        <dl className="mt-3 grid grid-cols-2 gap-x-6 gap-y-4 sm:grid-cols-3 lg:grid-cols-4">
          <div>
            <dt className="text-xs text-ink-3">Recommendation lists shown</dt>
            <dd className="mt-0.5 text-xl font-semibold tracking-tight tabular-nums">
              {formatInt(data.recommendations_shown)}
            </dd>
          </div>
          {counted.map(({ key, label }) => (
            <div key={key}>
              <dt className="text-xs text-ink-3">{label}</dt>
              <dd className="mt-0.5 text-xl font-semibold tracking-tight tabular-nums">
                {formatInt(data.events[key] ?? 0)}
              </dd>
            </div>
          ))}
        </dl>
      </div>

      {data.recent_events.length > 0 ? (
        <div>
          <h3 className="text-sm font-semibold text-ink">Your latest actions</h3>
          <ul className="mt-1 divide-y divide-hairline">
            {events.map((event, index) => (
              <EventRow key={`${event.ts}-${event.type}-${event.item?.id ?? "gone"}-${index}`} event={event} />
            ))}
          </ul>
          {data.recent_events.length > FIRST ? (
            <button
              type="button"
              aria-expanded={allEvents}
              onClick={() => setAllEvents((value) => !value)}
              className="mt-2 rounded-sm text-sm font-medium text-ink-2 underline underline-offset-4 hover:text-ink"
            >
              {allEvents ? "Show fewer" : `Show the latest ${data.recent_events.length}`}
            </button>
          ) : null}
        </div>
      ) : null}

      {data.recent_shown.length > 0 ? (
        <div>
          <h3 className="text-sm font-semibold text-ink">Latest recommendation lists shown to you</h3>
          <ul className="mt-1 divide-y divide-hairline">
            {shown.map((row, index) => (
              <li key={`${row.ts}-${row.surface}-${index}`} className="py-3">
                <p className="text-sm text-ink">
                  <span className="font-medium">{row.title}</span>
                  <span className="text-ink-2">
                    {" "}
                    · {pluralize(row.items, "product")} · chosen by {row.policy_name}
                  </span>
                </p>
                <p className="mt-0.5 text-xs text-ink-3">{formatDateTime(row.ts)}</p>
              </li>
            ))}
          </ul>
          {data.recent_shown.length > FIRST ? (
            <button
              type="button"
              aria-expanded={allShown}
              onClick={() => setAllShown((value) => !value)}
              className="mt-2 rounded-sm text-sm font-medium text-ink-2 underline underline-offset-4 hover:text-ink"
            >
              {allShown ? "Show fewer" : `Show the latest ${data.recent_shown.length}`}
            </button>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
