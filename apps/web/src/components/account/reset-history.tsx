"use client";

import { useState } from "react";
import { RotateCcw } from "lucide-react";
import { errorMessage, useResetHistory } from "@/lib/api/hooks";
import { useRecent } from "@/lib/store/recent";
import { toast } from "@/lib/store/ui";
import { Button } from "@/components/ui/button";
import { ConfirmDialog } from "@/components/ui/dialog";

/**
 * "Reset my history": asks first, then calls `POST /v1/session/reset-history`, which deletes this
 * visitor's events, cart and wishlist on the server. The browser-only "recently viewed" list is
 * cleared as well.
 */
export function ResetHistoryButton({ variant = "outline" }: { variant?: "outline" | "secondary" }) {
  const [open, setOpen] = useState(false);
  const reset = useResetHistory();

  const onConfirm = () =>
    reset.mutate(undefined, {
      onSuccess: () => {
        useRecent.getState().clear();
        setOpen(false);
        toast({
          title: "Your history has been reset",
          description: "Events, cart and wishlist were deleted for this visitor.",
          tone: "success",
        });
      },
      onError: (error) =>
        toast({ title: "Your history could not be reset", description: errorMessage(error), tone: "danger" }),
    });

  return (
    <>
      <Button variant={variant} onClick={() => setOpen(true)}>
        <RotateCcw aria-hidden="true" />
        Reset my history
      </Button>
      <ConfirmDialog
        open={open}
        onOpenChange={setOpen}
        title="Reset your history?"
        description="This deletes the views, clicks, cart additions and purchases logged for you, and empties your cart and wishlist. Recommendations will start again from nothing. This cannot be undone."
        confirmLabel="Reset my history"
        destructive
        pending={reset.isPending}
        onConfirm={onConfirm}
      />
    </>
  );
}
