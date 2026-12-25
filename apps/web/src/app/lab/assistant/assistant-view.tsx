"use client";

import { useEffect, useId, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import Link from "next/link";
import { ArrowUp, KeyRound, MessageSquare } from "lucide-react";
import { errorMessage, useAddCartLine, useAssistant, useLlmStatus, useSession } from "@/lib/api/hooks";
import type { AssistantResponse, CartSuggestion, ChatMessage } from "@/lib/api/types";
import { productHref } from "@/lib/rec";
import { cn, titleCase } from "@/lib/utils";
import { AssistantText } from "@/components/lab/assistant-text";
import { DEFAULT_CHOICE, useLabUpdate } from "@/components/lab/lab-bar";
import { PageHeader } from "@/components/layout/page-header";
import { ProductTile } from "@/components/product/product-tile";
import { EmptyState } from "@/components/states/states";
import { Button } from "@/components/ui/button";
import { Field, Input, Textarea } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";

/** Limits from `AssistantRequest` in the API schema. */
const MAX_MESSAGE_CHARS = 4000;
const MAX_MESSAGES = 30;

interface Turn {
  id: number;
  message: ChatMessage;
  /** Present on assistant turns. */
  response?: AssistantResponse;
}

const STARTERS = [
  "Find a gift under $30 for someone who likes cooking",
  "What goes well with the last thing I looked at?",
  "Show me well-reviewed headphones",
];

/**
 * The assistant can only propose an addition. The cart changes when the shopper presses the button,
 * through the same cart endpoint every other add uses.
 */
function Suggestion({ suggestion }: { suggestion: CartSuggestion }) {
  const add = useAddCartLine();
  const [added, setAdded] = useState(false);
  const { item, quantity } = suggestion;
  return (
    <li className="flex flex-wrap items-center gap-3 rounded-2xl bg-bg px-4 py-3 text-sm">
      <span className="min-w-0 flex-1">
        <span className="block text-xs text-ink-3">Suggested for your cart</span>
        <Link href={productHref(item.id)} className="font-medium text-ink underline-offset-4 hover:underline">
          {item.title}
        </Link>
        {quantity > 1 ? <span className="text-ink-2"> × {quantity}</span> : null}
      </span>
      <span aria-live="polite" className="flex items-center gap-3">
        {add.isError ? <span className="text-ink-3">{errorMessage(add.error, "Could not add it.")}</span> : null}
        <Button
          variant="secondary"
          size="sm"
          disabled={add.isPending || added}
          onClick={() => add.mutate({ item_id: item.id, quantity }, { onSuccess: () => setAdded(true) })}
        >
          {added ? "Added" : add.isPending ? "Adding" : "Add to cart"}
        </Button>
      </span>
    </li>
  );
}

function AssistantTurn({ turn }: { turn: Turn }) {
  const response = turn.response;
  const suggestions = response?.cart_suggestions ?? [];
  return (
    <li className="flex flex-col gap-3">
      <p className="text-xs font-medium text-ink-3">Assistant</p>
      <AssistantText text={turn.message.content} className="max-w-3xl text-ink" />
      {response && response.items.length > 0 ? (
        <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-4">
          {response.items.map((item) => (
            <li key={item.id}>
              <ProductTile item={item} size="compact" className="bg-bg" />
            </li>
          ))}
        </ul>
      ) : null}
      {suggestions.length > 0 ? (
        <ul className="flex max-w-3xl flex-col gap-2">
          {suggestions.map((suggestion) => (
            <Suggestion key={suggestion.item.id} suggestion={suggestion} />
          ))}
        </ul>
      ) : null}
      {response ? (
        <p className="font-mono text-xs break-words text-ink-3">
          {response.provider} · {response.model}
          {response.tool_calls.length > 0 ? ` · tools: ${response.tool_calls.join(", ")}` : ""}
        </p>
      ) : null}
    </li>
  );
}

export function AssistantView() {
  const session = useSession();
  const status = useLlmStatus();
  const assistant = useAssistant();
  const { apply, isPending: switching } = useLabUpdate();

  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [provider, setProvider] = useState<string>(DEFAULT_CHOICE);
  // The visitor's own key lives in this component's state only: never in storage, a cookie or a URL.
  const [apiKey, setApiKey] = useState("");
  const [failure, setFailure] = useState<string | null>(null);

  const nextId = useRef(1);
  const endRef = useRef<HTMLDivElement>(null);
  const keyId = useId();
  const providerId = useId();
  const draftId = useId();

  const mode = session.data?.llm_mode;
  const enabled = mode === "full";
  const busy = assistant.isPending;

  useEffect(() => {
    if (turns.length > 0 || busy) endRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [turns.length, busy]);

  const ask = (history: Turn[]) => {
    setFailure(null);
    assistant.mutate(
      {
        // The API accepts at most 30 messages, so only the most recent ones are sent.
        messages: history.slice(-MAX_MESSAGES).map((turn) => turn.message),
        provider: provider === DEFAULT_CHOICE ? null : provider,
        api_key: apiKey.trim() === "" ? null : apiKey.trim(),
      },
      {
        onSuccess: (response) =>
          setTurns((current) => [
            ...current,
            { id: nextId.current++, message: { role: "assistant", content: response.reply }, response },
          ]),
        onError: (error) => setFailure(errorMessage(error, "The assistant did not answer. Please try again.")),
      },
    );
  };

  const send = (text: string) => {
    const content = text.trim();
    if (!content || busy || !enabled) return;
    const history = [...turns, { id: nextId.current++, message: { role: "user" as const, content } }];
    setTurns(history);
    setDraft("");
    ask(history);
  };

  /** Re-send the conversation when the last message is the visitor's and got no reply. */
  const retry = () => {
    if (busy || turns[turns.length - 1]?.message.role !== "user") return;
    ask(turns);
  };

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    send(draft);
  };
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      send(draft);
    }
  };

  const providerOptions = [
    { value: DEFAULT_CHOICE, label: "Automatic", hint: "Let the server choose" },
    ...(status.data?.providers ?? []).map((entry) => ({
      value: entry.id,
      label: entry.name,
      hint: entry.configured ? "Configured on the server" : "Not configured: needs your own key",
    })),
  ];

  return (
    <div>
      <PageHeader
        eyebrow="The Lab"
        title="Shopping assistant"
        description="Ask for something in your own words. The assistant answers by calling the store's own search and recommendation endpoints, so everything it shows is a real product from this catalog."
      />

      {session.isPending ? (
        <Skeleton className="mt-8 h-96 rounded-tile" />
      ) : !enabled ? (
        <EmptyState
          icon={<MessageSquare aria-hidden="true" />}
          title="The assistant needs full LLM mode"
          description={
            mode
              ? `This session is in ${mode} mode, so no assistant calls are made. Switch to full mode to use it.`
              : "The session could not be loaded, so the LLM mode is unknown."
          }
          action={
            <>
              <Button disabled={switching || !mode} onClick={() => apply({ llm_mode: "full" })}>
                Switch to full mode
              </Button>
              <Button asChild variant="secondary">
                <Link href="/lab/llm">LLM settings</Link>
              </Button>
            </>
          }
          className="mt-8 rounded-tile bg-surface"
        />
      ) : (
        <div className="mt-8 grid gap-6 xl:grid-cols-[minmax(0,1fr)_19rem]">
          <section aria-label="Conversation" className="flex min-w-0 flex-col rounded-tile bg-surface p-4 sm:p-6">
            <div role="log" aria-live="polite" aria-label="Messages" className="flex min-h-72 flex-col">
              {turns.length === 0 ? (
                <div className="my-auto py-6">
                  <p className="text-lg font-semibold tracking-tight">What are you looking for?</p>
                  <p className="mt-1 text-sm text-ink-2">Try one of these, or write your own request below.</p>
                  <ul className="mt-4 flex flex-wrap gap-2">
                    {STARTERS.map((starter) => (
                      <li key={starter} className="max-w-full">
                        <Button
                          variant="outline"
                          size="sm"
                          className="h-auto min-h-9 max-w-full shrink bg-bg py-1.5 text-left whitespace-normal pointer-coarse:h-auto pointer-coarse:min-h-11"
                          disabled={busy}
                          onClick={() => send(starter)}
                        >
                          {starter}
                        </Button>
                      </li>
                    ))}
                  </ul>
                </div>
              ) : (
                <ol className="flex flex-col gap-7">
                  {turns.map((turn) =>
                    turn.message.role === "user" ? (
                      <li key={turn.id} className="flex flex-col items-end gap-1.5">
                        <p className="text-xs font-medium text-ink-3">You</p>
                        <div className="max-w-[85%] rounded-2xl bg-bg px-4 py-2.5 whitespace-pre-wrap text-ink">
                          {turn.message.content}
                        </div>
                      </li>
                    ) : (
                      <AssistantTurn key={turn.id} turn={turn} />
                    ),
                  )}
                </ol>
              )}
              {busy ? (
                <div className="mt-7 flex flex-col gap-2" role="status">
                  <p className="text-xs font-medium text-ink-3">Assistant</p>
                  <span className="sr-only">The assistant is working on a reply.</span>
                  <Skeleton className="h-4 w-2/3 max-w-md bg-surface-2" />
                  <Skeleton className="h-4 w-1/2 max-w-sm bg-surface-2" />
                </div>
              ) : null}
              {failure ? (
                <div role="alert" className="mt-6 flex flex-wrap items-center gap-3 rounded-2xl bg-bg px-4 py-3 text-sm">
                  <span className="min-w-0 flex-1 text-ink-2">
                    <span className="font-medium text-ink">No reply.</span> {failure}
                  </span>
                  <Button variant="secondary" size="sm" onClick={retry}>
                    Try again
                  </Button>
                </div>
              ) : null}
              <div ref={endRef} />
            </div>

            <form onSubmit={onSubmit} className="mt-6 flex items-end gap-2">
              <label htmlFor={draftId} className="sr-only">
                Message to the assistant
              </label>
              <Textarea
                id={draftId}
                rows={1}
                value={draft}
                maxLength={MAX_MESSAGE_CHARS}
                placeholder="Ask about products in the store"
                onChange={(event) => setDraft(event.target.value)}
                onKeyDown={onKeyDown}
                className="max-h-40 min-h-11 flex-1 resize-none"
              />
              <Button type="submit" size="icon" aria-label="Send message" disabled={busy || draft.trim() === ""}>
                <ArrowUp />
              </Button>
            </form>
            <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-ink-3">
              <p>Enter sends, Shift+Enter adds a line. Replies are generated and can be wrong.</p>
              {turns.length > 0 ? (
                <Button
                  variant="link"
                  className="text-xs"
                  disabled={busy}
                  onClick={() => {
                    setTurns([]);
                    setFailure(null);
                  }}
                >
                  Clear conversation
                </Button>
              ) : null}
            </div>
          </section>

          <aside aria-label="Assistant settings" className="flex flex-col gap-5 rounded-tile bg-surface p-5 xl:self-start">
            <div className="flex flex-col gap-1.5">
              <span id={providerId} className="text-sm font-medium text-ink">
                Provider
              </span>
              <Select
                aria-labelledby={providerId}
                value={provider}
                onValueChange={setProvider}
                options={providerOptions}
                className="w-full"
              />
              {status.isError ? <p className="text-xs text-ink-3">The provider list could not be loaded.</p> : null}
            </div>
            <Field
              id={keyId}
              label="Your own API key (optional)"
              hint="Held in memory only and never persisted. It is sent with each request to this store's API and is gone when you reload or leave the page."
            >
              <div className="relative">
                <KeyRound
                  className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-ink-3"
                  aria-hidden="true"
                />
                <Input
                  id={keyId}
                  type="password"
                  value={apiKey}
                  onChange={(event) => setApiKey(event.target.value)}
                  autoComplete="off"
                  autoCorrect="off"
                  autoCapitalize="off"
                  spellCheck={false}
                  data-1p-ignore=""
                  data-lpignore="true"
                  aria-describedby={`${keyId}-hint`}
                  className={cn("pl-9 font-mono text-sm")}
                />
              </div>
            </Field>
            {apiKey ? (
              <Button variant="secondary" size="sm" onClick={() => setApiKey("")}>
                Forget this key
              </Button>
            ) : null}
            <p className="text-xs text-ink-3">
              Session mode: <span className="font-medium text-ink-2">{titleCase(mode ?? "unknown")}</span>. Change it on
              the{" "}
              <Link href="/lab/llm" className="text-accent underline-offset-4 hover:underline">
                LLM page
              </Link>
              .
            </p>
          </aside>
        </div>
      )}
    </div>
  );
}
