"use client";

import { Scale } from "lucide-react";
import type { ItemCard } from "@/lib/api/types";
import { COMPARE_LIMIT, useCompare } from "@/lib/store/compare";
import { toast } from "@/lib/store/ui";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";

/** ItemDetail carries far more than the compare list needs; keep only the card fields. */
export function toCard(item: ItemCard): ItemCard {
  return {
    id: item.id,
    title: item.title,
    brand: item.brand,
    dept: item.dept,
    dept_name: item.dept_name,
    category_id: item.category_id,
    category_path: item.category_path,
    price: item.price,
    rating_avg: item.rating_avg,
    rating_count: item.rating_count,
    image: item.image,
    is_new: item.is_new,
  };
}

function useCompareToggle(item: ItemCard) {
  const selected = useCompare((state) => state.items.some((entry) => entry.id === item.id));
  const toggle = useCompare((state) => state.toggle);
  const onToggle = () => {
    const result = toggle(toCard(item));
    if (result === "full") {
      toast({
        title: `You can compare up to ${COMPARE_LIMIT} products`,
        description: "Remove one from the compare list to add another.",
      });
    }
  };
  return { selected, onToggle };
}

export function CompareIconButton({ item, className }: { item: ItemCard; className?: string }) {
  const { selected, onToggle } = useCompareToggle(item);
  return (
    <button
      type="button"
      aria-pressed={selected}
      aria-label={selected ? `Remove ${item.title} from compare` : `Add ${item.title} to compare`}
      onClick={onToggle}
      className={cn(
        "inline-flex size-9 items-center justify-center rounded-full bg-bg/80 text-ink-2 backdrop-blur-sm transition-colors duration-150 ease-out",
        "hover:bg-bg hover:text-ink pointer-coarse:size-11",
        selected && "bg-accent text-accent-ink hover:bg-accent hover:text-accent-ink",
        className,
      )}
    >
      <Scale className="size-[18px]" aria-hidden="true" />
    </button>
  );
}

export function CompareButton({ item, className }: { item: ItemCard; className?: string }) {
  const { selected, onToggle } = useCompareToggle(item);
  return (
    <Button variant="outline" size="lg" aria-pressed={selected} onClick={onToggle} className={className}>
      <Scale aria-hidden="true" />
      {selected ? "In compare" : "Compare"}
    </Button>
  );
}
