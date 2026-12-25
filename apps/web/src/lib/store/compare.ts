import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import type { ItemCard } from "../api/types";

export const COMPARE_LIMIT = 4;

interface CompareState {
  items: ItemCard[];
  /** Returns "added", "removed" or "full" so the caller can tell the visitor what happened. */
  toggle: (item: ItemCard) => "added" | "removed" | "full";
  remove: (id: number) => void;
  clear: () => void;
}

/** The compare list lives in the browser only (localStorage); the API never sees it. */
export const useCompare = create<CompareState>()(
  persist(
    (set, get) => ({
      items: [],
      toggle: (item) => {
        const { items } = get();
        if (items.some((entry) => entry.id === item.id)) {
          set({ items: items.filter((entry) => entry.id !== item.id) });
          return "removed";
        }
        if (items.length >= COMPARE_LIMIT) return "full";
        set({ items: [...items, item] });
        return "added";
      },
      remove: (id) => set((state) => ({ items: state.items.filter((entry) => entry.id !== id) })),
      clear: () => set({ items: [] }),
    }),
    {
      name: "rs-compare",
      version: 1,
      storage: createJSONStorage(() => localStorage),
      // Hydrated after mount (see Providers) so server and first client render agree.
      skipHydration: true,
    },
  ),
);
