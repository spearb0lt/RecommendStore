import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import type { ItemCard } from "../api/types";

const RECENT_LIMIT = 12;

interface RecentState {
  items: ItemCard[];
  push: (item: ItemCard) => void;
  clear: () => void;
}

/** Recently viewed products, kept in the browser only (localStorage). */
export const useRecent = create<RecentState>()(
  persist(
    (set) => ({
      items: [],
      push: (item) =>
        set((state) => {
          if (state.items[0]?.id === item.id) return state;
          return { items: [item, ...state.items.filter((entry) => entry.id !== item.id)].slice(0, RECENT_LIMIT) };
        }),
      clear: () => set({ items: [] }),
    }),
    {
      name: "rs-recent",
      version: 1,
      storage: createJSONStorage(() => localStorage),
      skipHydration: true,
    },
  ),
);
