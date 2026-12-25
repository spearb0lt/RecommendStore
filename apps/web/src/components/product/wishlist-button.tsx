"use client";

import { Heart } from "lucide-react";
import { errorMessage, useToggleWishlist, useWishlistIds } from "@/lib/api/hooks";
import type { ItemCard } from "@/lib/api/types";
import type { RecContext } from "@/lib/rec";
import { toast } from "@/lib/store/ui";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";

/** Save / unsave. The request id and position are passed on so the server can attribute the save. */
export function useWishlistToggle(item: ItemCard, rec?: RecContext | null, savedHint?: boolean) {
  const ids = useWishlistIds();
  const toggle = useToggleWishlist();
  const saved = ids ? ids.has(item.id) : (savedHint ?? false);
  const onToggle = () => {
    toggle.mutate(
      { item, saved: !saved, requestId: rec?.requestId, position: rec?.position },
      {
        onError: (error) =>
          toast({ title: "The wishlist could not be updated", description: errorMessage(error), tone: "danger" }),
      },
    );
  };
  return { saved, onToggle };
}

/** The round heart in the corner of a tile. */
export function WishlistIconButton({
  item,
  rec,
  className,
}: {
  item: ItemCard;
  rec?: RecContext | null;
  className?: string;
}) {
  const { saved, onToggle } = useWishlistToggle(item, rec);
  return (
    <button
      type="button"
      aria-pressed={saved}
      aria-label={saved ? `Remove ${item.title} from wishlist` : `Save ${item.title} to wishlist`}
      onClick={onToggle}
      className={cn(
        "inline-flex size-9 items-center justify-center rounded-full bg-bg/80 text-ink-2 backdrop-blur-sm transition-colors duration-150 ease-out",
        "hover:bg-bg hover:text-ink pointer-coarse:size-11",
        saved && "text-sale hover:text-sale",
        className,
      )}
    >
      <Heart className={cn("size-[18px]", saved && "fill-current")} aria-hidden="true" />
    </button>
  );
}

/** The labelled version used on the product page. */
export function WishlistButton({
  item,
  rec,
  savedHint,
  className,
}: {
  item: ItemCard;
  rec?: RecContext | null;
  savedHint?: boolean;
  className?: string;
}) {
  const { saved, onToggle } = useWishlistToggle(item, rec, savedHint);
  return (
    <Button variant="outline" size="lg" aria-pressed={saved} onClick={onToggle} className={className}>
      <Heart className={cn(saved && "fill-current text-sale")} aria-hidden="true" />
      {saved ? "Saved" : "Save"}
    </Button>
  );
}
