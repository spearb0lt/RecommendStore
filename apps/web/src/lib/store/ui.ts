import { create } from "zustand";
import type { ItemCard } from "../api/types";

export type ToastTone = "neutral" | "success" | "danger";

export interface ToastMessage {
  id: number;
  title: string;
  description?: string;
  tone: ToastTone;
}

/** What the add-to-cart confirmation shows. */
export interface AddedToCart {
  item: ItemCard;
  quantity: number;
  /** The control that was used to add the item; focus goes back to it when the sheet closes. */
  opener?: HTMLElement | null;
}

interface UiState {
  cartOpen: boolean;
  setCartOpen: (open: boolean) => void;

  added: AddedToCart | null;
  showAdded: (added: AddedToCart) => void;
  closeAdded: () => void;

  toasts: ToastMessage[];
  toast: (toast: { title: string; description?: string; tone?: ToastTone }) => void;
  dismissToast: (id: number) => void;
}

let nextToastId = 1;

export const useUi = create<UiState>((set) => ({
  cartOpen: false,
  setCartOpen: (cartOpen) => set(cartOpen ? { cartOpen, added: null } : { cartOpen }),

  added: null,
  showAdded: (added) => set({ added, cartOpen: false }),
  closeAdded: () => set({ added: null }),

  toasts: [],
  toast: ({ title, description, tone = "neutral" }) =>
    set((state) => ({
      toasts: [...state.toasts.slice(-2), { id: nextToastId++, title, description, tone }],
    })),
  dismissToast: (id) => set((state) => ({ toasts: state.toasts.filter((toast) => toast.id !== id) })),
}));

/** Imperative helper for places that are not React components (mutation callbacks). */
export function toast(message: { title: string; description?: string; tone?: ToastTone }): void {
  useUi.getState().toast(message);
}
