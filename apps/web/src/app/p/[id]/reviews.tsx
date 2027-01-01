"use client";

import { useState } from "react";
import { Info } from "lucide-react";
import { useItemReviews } from "@/lib/api/hooks";
import type { ItemDetail, Review } from "@/lib/api/types";
import { formatDate, formatInt, formatRating } from "@/lib/format";
import { cn } from "@/lib/utils";
import { Pagination } from "@/components/listing/pagination";
import { Stars } from "@/components/product/rating";
import { ErrorState, LoadingStatus } from "@/components/states/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";

const PAGE_SIZE = 5;

function Histogram({ item }: { item: ItemDetail }) {
  const counts = [5, 4, 3, 2, 1].map((stars) => ({ stars, count: item.rating_histogram[String(stars)] ?? 0 }));
  const total = counts.reduce((sum, entry) => sum + entry.count, 0);

  return (
    <div className="rounded-tile bg-surface p-6 sm:p-8">
      {item.rating_avg !== null && item.rating_count > 0 ? (
        <>
          <p className="text-4xl font-semibold tracking-tight tabular-nums">{formatRating(item.rating_avg)}</p>
          <Stars value={item.rating_avg} className="mt-2" />
          <p className="mt-1 text-sm text-ink-3">
            {formatInt(item.rating_count)} {item.rating_count === 1 ? "rating" : "ratings"}
          </p>
        </>
      ) : (
        <p className="text-ink-2">No ratings yet.</p>
      )}
      {total > 0 ? (
        <table className="mt-6 w-full text-sm">
          <caption className="sr-only">Number of ratings by star level</caption>
          <tbody>
            {counts.map(({ stars, count }) => {
              const share = count / total;
              return (
                <tr key={stars}>
                  <th scope="row" className="w-14 py-1.5 text-left font-normal whitespace-nowrap text-ink-2">
                    {stars} star{stars === 1 ? "" : "s"}
                  </th>
                  <td className="px-3 py-1.5" aria-hidden="true">
                    <div className="h-2 overflow-hidden rounded-full bg-surface-2">
                      <div className="h-full rounded-full bg-ink" style={{ width: `${share * 100}%` }} />
                    </div>
                  </td>
                  <td className="w-16 py-1.5 text-right text-ink-3 tabular-nums">
                    {formatInt(count)}
                    <span className="sr-only"> {count === 1 ? "rating" : "ratings"}</span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      ) : null}
      {/* The average and its count are the source's figures over every rating of the product; the
          bars count the ratings this store's data holds. Where the two differ, the page says so. */}
      {total > 0 && total !== item.rating_count ? (
        <p className="mt-4 text-xs text-ink-3">
          The bars show the {formatInt(total)} {total === 1 ? "rating" : "ratings"} in this store&rsquo;s data. The
          average above is the source&rsquo;s figure over all {formatInt(item.rating_count)}.
        </p>
      ) : null}
    </div>
  );
}

function ReviewCard({ review }: { review: Review }) {
  const [expanded, setExpanded] = useState(false);
  const long = review.text.length > 600;
  return (
    <li className="py-6 first:pt-0">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <Stars value={review.rating} />
        {review.verified ? <Badge tone="success">Verified purchase</Badge> : null}
      </div>
      {review.title ? <h3 className="mt-2 text-base font-semibold tracking-tight">{review.title}</h3> : null}
      <p className="mt-1 text-xs text-ink-3">
        {review.author}
        {review.created_at ? ` · ${formatDate(review.created_at)}` : ""}
      </p>
      {review.text ? (
        <p className={cn("mt-3 max-w-prose whitespace-pre-line text-ink-2", long && !expanded && "line-clamp-5")}>
          {review.text}
        </p>
      ) : null}
      {long ? (
        <Button variant="link" className="mt-2" aria-expanded={expanded} onClick={() => setExpanded((value) => !value)}>
          {expanded ? "Show less" : "Read more"}
        </Button>
      ) : null}
    </li>
  );
}

/** Rating histogram plus paginated review text. Handles the API's `note` (text not loaded) state. */
export function ReviewsSection({ item }: { item: ItemDetail }) {
  const [page, setPage] = useState(1);
  const reviews = useItemReviews(item.id, page, PAGE_SIZE);
  const data = reviews.data;
  const totalPages = data ? Math.max(1, Math.ceil(data.total / Math.max(1, data.page_size))) : 1;

  return (
    <section id="reviews" aria-labelledby="reviews-heading" className="scroll-mt-40">
      <h2 id="reviews-heading" className="text-2xl md:text-3xl">
        Ratings and reviews
      </h2>
      <div className="mt-6 grid gap-8 lg:grid-cols-[minmax(0,22rem)_minmax(0,1fr)] lg:gap-16">
        <div className="lg:self-start">
          <Histogram item={item} />
        </div>

        <div className="min-w-0">
          {reviews.isPending ? (
            <div className="flex flex-col gap-6">
              <LoadingStatus label="Loading reviews" />
              {[0, 1, 2].map((row) => (
                <div key={row} className="flex flex-col gap-2">
                  <Skeleton className="h-4 w-24" />
                  <Skeleton className="h-5 w-1/2" />
                  <Skeleton className="h-4 w-full" />
                  <Skeleton className="h-4 w-4/5" />
                </div>
              ))}
            </div>
          ) : reviews.isError ? (
            <ErrorState compact error={reviews.error} onRetry={() => void reviews.refetch()} />
          ) : data ? (
            <>
              {data.note ? (
                <div className="mb-6 flex items-start gap-3 rounded-2xl bg-surface p-4 text-sm text-ink-2">
                  <Info className="mt-0.5 size-4 shrink-0 text-ink-3" aria-hidden="true" />
                  <p>{data.note}</p>
                </div>
              ) : null}
              {data.reviews.length === 0 ? (
                data.note ? null : (
                  <p className="text-ink-2">There are no written reviews for this product.</p>
                )
              ) : (
                <>
                  <p className="mb-6 text-sm text-ink-3" aria-live="polite">
                    {formatInt(data.total)} {data.total === 1 ? "review" : "reviews"}
                    {totalPages > 1 ? ` · page ${data.page} of ${totalPages}` : ""}
                  </p>
                  <ul
                    aria-busy={reviews.isPlaceholderData}
                    className={cn("divide-y divide-hairline", reviews.isPlaceholderData && "opacity-60")}
                  >
                    {data.reviews.map((review) => (
                      <ReviewCard key={review.id} review={review} />
                    ))}
                  </ul>
                  <Pagination
                    page={data.page}
                    totalPages={totalPages}
                    onPageChange={setPage}
                    label="Review pages"
                    className="mt-8 justify-start"
                  />
                </>
              )}
            </>
          ) : null}
        </div>
      </div>
    </section>
  );
}
