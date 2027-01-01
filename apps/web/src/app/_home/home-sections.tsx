"use client";

import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { useDepartments, useHome } from "@/lib/api/hooks";
import { pluralize } from "@/lib/format";
import { TILE_SIZES } from "@/lib/photo";
import { useRecent } from "@/lib/store/recent";
import { ItemRail } from "@/components/product/item-rail";
import { ProductImage } from "@/components/product/product-image";
import { RecRail, RecRailSkeleton } from "@/components/rec/rec-rail";
import { ErrorState, LoadingStatus } from "@/components/states/states";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";

export function DepartmentTiles() {
  const departments = useDepartments();

  if (departments.isPending) {
    return (
      <div className="product-grid">
        <LoadingStatus label="Loading departments" />
        {Array.from({ length: 8 }, (_, index) => (
          <Skeleton key={index} className="aspect-[4/5] rounded-tile sm:aspect-square" />
        ))}
      </div>
    );
  }
  if (departments.isError) {
    return <ErrorState compact error={departments.error} onRetry={() => void departments.refetch()} />;
  }
  if (departments.data.length === 0) {
    return <p className="text-ink-3">No departments have been loaded into the catalog yet.</p>;
  }

  return (
    <ul className="product-grid">
      {departments.data.map((department) => (
        <li key={department.slug} className="min-w-0">
          <Link
            href={`/d/${encodeURIComponent(department.slug)}`}
            className="group flex h-full flex-col rounded-tile bg-surface p-4 transition-colors duration-150 ease-out sm:p-6"
          >
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <h3 className="text-base font-semibold tracking-tight text-ink sm:text-xl">{department.name}</h3>
                <p className="mt-0.5 text-xs text-ink-3 sm:text-sm">{pluralize(department.item_count, "product")}</p>
              </div>
              <ArrowRight
                className="mt-1 size-4 shrink-0 text-ink-3 transition-transform duration-150 ease-out group-hover:translate-x-0.5 group-hover:text-ink sm:size-5"
                aria-hidden="true"
              />
            </div>
            <div className="mt-4 sm:mt-6">
              {department.image ? (
                <ProductImage
                  src={department.image}
                  alt=""
                  sizes={TILE_SIZES}
                  imgClassName="transition-transform duration-200 ease-out group-hover:scale-[1.03]"
                />
              ) : (
                <div className="aspect-square w-full rounded-2xl bg-surface-2" aria-hidden="true" />
              )}
            </div>
          </Link>
        </li>
      ))}
    </ul>
  );
}

/** Every home rail comes from one call, `GET /v1/home`, in the order the API returns them. */
export function HomeRails() {
  const home = useHome();

  if (home.isPending) {
    return (
      <div className="flex flex-col gap-16 md:gap-24">
        <RecRailSkeleton />
        <RecRailSkeleton />
      </div>
    );
  }
  if (home.isError) {
    return <ErrorState compact error={home.error} onRetry={() => void home.refetch()} />;
  }
  const rails = home.data.rails.filter((rail) => rail.items.length > 0 || rail.bundles.length > 0);
  if (rails.length === 0) {
    return (
      <p className="rounded-2xl bg-surface px-5 py-4 text-sm text-ink-2">
        No recommendations are available right now. The catalog is still browsable by department.
      </p>
    );
  }
  return (
    <div className="flex flex-col gap-16 md:gap-24">
      {rails.map((rail) => (
        <RecRail key={`${rail.surface}-${rail.request_id}`} rec={rail} />
      ))}
    </div>
  );
}

/** Recently viewed products are remembered in this browser only; the list is not a recommendation. */
export function RecentlyViewed() {
  const items = useRecent((state) => state.items);
  const clear = useRecent((state) => state.clear);
  if (items.length === 0) return null;
  return (
    <div className="container-page section-pad pb-0 lg:pb-0">
      <ItemRail
        title="Recently viewed"
        subtitle="Remembered in this browser only."
        items={items}
        action={
          <Button variant="link" onClick={clear}>
            Clear
          </Button>
        }
      />
    </div>
  );
}
