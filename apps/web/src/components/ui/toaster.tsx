"use client";

import { Toast } from "radix-ui";
import { CircleAlert, CircleCheck, X } from "lucide-react";
import { useUi } from "@/lib/store/ui";
import { cn } from "@/lib/utils";

/** Brief, non-blocking status messages. Announced politely to screen readers by Radix. */
export function Toaster() {
  const toasts = useUi((state) => state.toasts);
  const dismiss = useUi((state) => state.dismissToast);
  return (
    <Toast.Provider swipeDirection="right" duration={4500} label="Notification">
      {toasts.map((toast) => (
        <Toast.Root
          key={toast.id}
          onOpenChange={(open) => {
            if (!open) dismiss(toast.id);
          }}
          className={cn(
            "flex items-start gap-3 rounded-2xl bg-bg p-4 shadow-pop ring-1 ring-hairline",
            "data-[state=open]:animate-rise-in data-[state=closed]:animate-fade-out",
          )}
        >
          {toast.tone === "success" ? (
            <CircleCheck className="mt-0.5 size-5 shrink-0 text-success" aria-hidden="true" />
          ) : toast.tone === "danger" ? (
            <CircleAlert className="mt-0.5 size-5 shrink-0 text-sale" aria-hidden="true" />
          ) : null}
          <div className="min-w-0 flex-1">
            <Toast.Title className="text-sm font-medium text-ink">{toast.title}</Toast.Title>
            {toast.description ? (
              <Toast.Description className="mt-0.5 text-sm text-ink-2">{toast.description}</Toast.Description>
            ) : null}
          </div>
          <Toast.Close
            aria-label="Dismiss"
            className="-m-1.5 inline-flex size-8 shrink-0 items-center justify-center rounded-full text-ink-3 hover:bg-surface-2 hover:text-ink pointer-coarse:size-11"
          >
            <X className="size-4" aria-hidden="true" />
          </Toast.Close>
        </Toast.Root>
      ))}
      <Toast.Viewport className="fixed right-0 bottom-0 z-[60] flex w-full max-w-sm flex-col gap-2 p-4 outline-none" />
    </Toast.Provider>
  );
}
