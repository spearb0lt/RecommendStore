"use client";

import { useState, type FormEvent } from "react";
import Link from "next/link";
import { errorMessage, useSelectPersona, useSession, useSignIn, useSignOut, useSignUp } from "@/lib/api/hooks";
import type { Session, UserKind } from "@/lib/api/types";
import { useRecent } from "@/lib/store/recent";
import { toast } from "@/lib/store/ui";
import { HistoryPanel } from "@/components/account/history-panel";
import { ResetHistoryButton } from "@/components/account/reset-history";
import { PageHeader } from "@/components/layout/page-header";
import { ErrorState, LoadingStatus } from "@/components/states/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Segmented } from "@/components/ui/controls";
import { Field, Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";

const KIND_LABEL: Record<UserKind, string> = {
  anonymous: "Anonymous visitor",
  account: "Signed-in account",
  persona: "Demo persona",
};

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

function Profile({ session }: { session: Session }) {
  const signOut = useSignOut();
  const selectPersona = useSelectPersona();
  return (
    <section aria-labelledby="profile-heading" className="rounded-tile bg-surface p-6 sm:p-8">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <h2 id="profile-heading" className="text-xl font-semibold tracking-tight">
            {session.display_name}
          </h2>
          <div className="mt-2">
            <Badge>{KIND_LABEL[session.kind] ?? session.kind}</Badge>
          </div>
        </div>
        {session.kind === "account" ? (
          <Button
            variant="secondary"
            disabled={signOut.isPending}
            onClick={() =>
              signOut.mutate(undefined, {
                onSuccess: () => {
                  useRecent.getState().clear();
                  toast({ title: "You are signed out", tone: "success" });
                },
                onError: (error) =>
                  toast({ title: "Sign out failed", description: errorMessage(error), tone: "danger" }),
              })
            }
          >
            {signOut.isPending ? "Signing out…" : "Sign out"}
          </Button>
        ) : null}
      </div>

      <dl className="mt-6 grid gap-x-8 gap-y-4 text-sm sm:grid-cols-2">
        {session.email ? (
          <div>
            <dt className="text-ink-3">Email</dt>
            <dd className="break-all text-ink">{session.email}</dd>
          </div>
        ) : null}
        <div>
          <dt className="text-ink-3">Visitor ID</dt>
          <dd className="font-mono text-xs break-all text-ink">{session.visitor_id}</dd>
        </div>
        <div>
          <dt className="text-ink-3">Cart</dt>
          <dd>
            <Link href="/cart" className="text-ink underline underline-offset-4">
              {session.cart_count} {session.cart_count === 1 ? "item" : "items"}
            </Link>
          </dd>
        </div>
        <div>
          <dt className="text-ink-3">Wishlist</dt>
          <dd>
            <Link href="/wishlist" className="text-ink underline underline-offset-4">
              {session.wishlist_count} saved
            </Link>
          </dd>
        </div>
        <div>
          <dt className="text-ink-3">Orders</dt>
          <dd>
            <Link href="/orders" className="text-ink underline underline-offset-4">
              Order history
            </Link>
          </dd>
        </div>
      </dl>

      {session.persona ? (
        <div className="mt-6 flex flex-wrap items-center justify-between gap-3 rounded-2xl bg-bg p-4 ring-1 ring-hairline">
          <p className="min-w-0 flex-1 text-sm text-ink-2">
            You are shopping as the persona <span className="font-medium text-ink">{session.persona.label}</span>, a
            real user history from the dataset. Recommendations follow that history, not yours.
          </p>
          <Button
            variant="secondary"
            size="sm"
            disabled={selectPersona.isPending}
            onClick={() =>
              selectPersona.mutate(null, {
                onError: (error) =>
                  toast({ title: "Could not switch back", description: errorMessage(error), tone: "danger" }),
              })
            }
          >
            Back to myself
          </Button>
        </div>
      ) : null}
    </section>
  );
}

function AuthForms() {
  const [mode, setMode] = useState<"signin" | "signup">("signin");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [errors, setErrors] = useState<{ name?: string; email?: string; password?: string }>({});
  const [formError, setFormError] = useState<string | null>(null);
  const signIn = useSignIn();
  const signUp = useSignUp();
  const pending = signIn.isPending || signUp.isPending;

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    setFormError(null);
    const found: typeof errors = {};
    if (mode === "signup" && (name.trim().length < 1 || name.trim().length > 80)) {
      found.name = "Enter a name of 1 to 80 characters.";
    }
    if (!EMAIL_PATTERN.test(email.trim())) found.email = "Enter a valid email address.";
    if (mode === "signup" ? password.length < 8 || password.length > 128 : password.length < 1) {
      found.password = mode === "signup" ? "Use 8 to 128 characters." : "Enter your password.";
    }
    setErrors(found);
    const first = (["name", "email", "password"] as const).find((key) => found[key]);
    if (first) {
      document.getElementById(`auth-${first}`)?.focus();
      return;
    }
    const onSuccess = () => {
      setPassword("");
      toast({ title: mode === "signup" ? "Account created" : "Signed in", tone: "success" });
    };
    const onError = (error: unknown) =>
      setFormError(errorMessage(error, mode === "signup" ? "The account could not be created." : "Sign in failed."));
    if (mode === "signup") {
      signUp.mutate({ name: name.trim(), email: email.trim(), password }, { onSuccess, onError });
    } else {
      signIn.mutate({ email: email.trim(), password }, { onSuccess, onError });
    }
  };

  return (
    <section aria-labelledby="auth-heading" className="rounded-tile bg-surface p-6 sm:p-8">
      <h2 id="auth-heading" className="text-xl font-semibold tracking-tight">
        {mode === "signup" ? "Create an account" : "Sign in"}
      </h2>
      <p className="mt-2 max-w-prose text-sm text-ink-2">
        An account is optional. It only keeps your history, cart and wishlist between visits and devices. Creating
        one keeps the history you already have as a visitor.
      </p>
      <Segmented
        className="mt-5"
        label="Sign in or create an account"
        value={mode}
        onValueChange={(next) => {
          setMode(next);
          setErrors({});
          setFormError(null);
        }}
        options={[
          { value: "signin", label: "Sign in" },
          { value: "signup", label: "Create account" },
        ]}
      />
      <form onSubmit={onSubmit} noValidate className="mt-5 flex max-w-md flex-col gap-4">
        {mode === "signup" ? (
          <Field id="auth-name" label="Name" error={errors.name}>
            <Input
              id="auth-name"
              value={name}
              maxLength={80}
              autoComplete="name"
              aria-invalid={errors.name ? true : undefined}
              aria-describedby={errors.name ? "auth-name-error" : undefined}
              onChange={(event) => setName(event.target.value)}
            />
          </Field>
        ) : null}
        <Field id="auth-email" label="Email" error={errors.email}>
          <Input
            id="auth-email"
            type="email"
            value={email}
            autoComplete="email"
            inputMode="email"
            spellCheck={false}
            aria-invalid={errors.email ? true : undefined}
            aria-describedby={errors.email ? "auth-email-error" : undefined}
            onChange={(event) => setEmail(event.target.value)}
          />
        </Field>
        <Field
          id="auth-password"
          label="Password"
          error={errors.password}
          hint={
            mode === "signup"
              ? "At least 8 characters. This is a demo: do not reuse a password from anywhere else."
              : undefined
          }
        >
          <Input
            id="auth-password"
            type="password"
            value={password}
            maxLength={128}
            autoComplete={mode === "signup" ? "new-password" : "current-password"}
            aria-invalid={errors.password ? true : undefined}
            aria-describedby={errors.password ? "auth-password-error" : mode === "signup" ? "auth-password-hint" : undefined}
            onChange={(event) => setPassword(event.target.value)}
          />
        </Field>
        {formError ? (
          <p role="alert" className="rounded-control bg-sale-wash px-3 py-2 text-sm text-sale">
            {formError}
          </p>
        ) : null}
        <div>
          <Button type="submit" disabled={pending}>
            {pending ? "Working…" : mode === "signup" ? "Create account" : "Sign in"}
          </Button>
        </div>
      </form>
    </section>
  );
}

export function AccountView() {
  const session = useSession();

  return (
    <div className="container-page pt-8 md:pt-12">
      <PageHeader title="Account" description="Who you are to this demo, and the controls over what it remembers." />
      <div className="mt-8 flex max-w-3xl flex-col gap-4 md:gap-6">
        {session.isPending ? (
          <>
            <LoadingStatus label="Loading your account" />
            <Skeleton className="h-56 rounded-tile" />
            <Skeleton className="h-72 rounded-tile" />
          </>
        ) : session.isError ? (
          <ErrorState error={session.error} onRetry={() => void session.refetch()} />
        ) : (
          <>
            <Profile session={session.data} />
            {/* A new form for each identity, so nothing typed by one user is shown to the next. */}
            {session.data.kind === "account" ? null : <AuthForms key={session.data.visitor_id} />}

            <section aria-labelledby="history-heading" className="rounded-tile bg-surface p-6 sm:p-8">
              <h2 id="history-heading" className="text-xl font-semibold tracking-tight">
                Your history
              </h2>
              <p className="mt-2 max-w-prose text-sm text-ink-2">
                The store logs an anonymous visitor ID together with the recommendations you were shown and what you
                did with them: views, clicks, cart additions and simulated purchases. That log is what personalises
                the recommendations. You can delete it at any time.{" "}
                <Link href="/privacy" className="text-ink underline underline-offset-4">
                  Read the full privacy note
                </Link>
                .
              </p>
              <HistoryPanel />
              <div className="mt-6">
                <ResetHistoryButton />
              </div>
            </section>
          </>
        )}
      </div>
    </div>
  );
}
