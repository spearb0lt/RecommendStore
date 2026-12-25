/**
 * Browser-side outcome events (see README "Tracking contract").
 *
 *   seen   a recommended tile was at least 50% visible for 1 second; once per (request_id, item)
 *   click  a tile was opened; carries request_id + position when it came from a recommendation
 *   dwell  the visitor left a product page; carries dwell_ms
 *
 * add_to_cart, wishlist, purchase and remove are recorded by the server from the cart, wishlist
 * and order endpoints; the browser passes request_id and position to those endpoints instead.
 *
 * Events are batched: flushed every 3 seconds, as soon as 20 are queued, and when the page is
 * hidden or unloaded. Nothing here may ever throw into the UI.
 */
import { useEffect, type RefObject } from "react";
import { API_BASE } from "./api/client";
import type { EventIn } from "./api/types";
import type { RecContext } from "./rec";

const FLUSH_INTERVAL_MS = 3000;
const FLUSH_AT = 20;
const MAX_BATCH = 100; // EventBatch.events max_length
const MAX_QUEUE = 300;
const SEEN_RATIO = 0.5;
const SEEN_DELAY_MS = 1000;
const MAX_DWELL_MS = 3_600_000; // EventIn.dwell_ms upper bound

let queue: EventIn[] = [];
let timer: ReturnType<typeof setTimeout> | null = null;
let lifecycleBound = false;

function send(events: EventIn[], attempt: number): void {
  if (events.length === 0) return;
  try {
    void fetch(`${API_BASE}/events`, {
      method: "POST",
      credentials: "include",
      keepalive: true,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ events }),
    })
      .then((response) => {
        // Retry once on a server error; a 4xx means the batch itself is bad, so drop it.
        if (response.status >= 500 && attempt === 0) requeue(events);
      })
      .catch(() => {
        if (attempt === 0) requeue(events);
      });
  } catch {
    // fetch itself can throw (for example when keepalive quota is exceeded). Drop silently.
  }
}

const retried = new WeakSet<EventIn>();

function requeue(events: EventIn[]): void {
  const fresh = events.filter((event) => !retried.has(event));
  for (const event of fresh) retried.add(event);
  if (fresh.length === 0) return;
  queue = [...fresh, ...queue].slice(0, MAX_QUEUE);
  schedule();
}

function schedule(): void {
  if (timer !== null || typeof window === "undefined") return;
  timer = setTimeout(() => {
    timer = null;
    flushEvents();
  }, FLUSH_INTERVAL_MS);
}

/** Send everything that is queued, now. Safe to call at any time. */
export function flushEvents(): void {
  if (timer !== null) {
    clearTimeout(timer);
    timer = null;
  }
  while (queue.length > 0) {
    const batch = queue.slice(0, MAX_BATCH);
    queue = queue.slice(MAX_BATCH);
    send(batch, batch.every((event) => retried.has(event)) ? 1 : 0);
  }
}

function bindLifecycle(): void {
  if (lifecycleBound || typeof window === "undefined") return;
  lifecycleBound = true;
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") flushEvents();
  });
  window.addEventListener("pagehide", () => flushEvents());
}

/** Queue one event. Never throws. */
export function track(event: EventIn): void {
  if (typeof window === "undefined") return;
  try {
    bindLifecycle();
    queue.push(event);
    if (queue.length > MAX_QUEUE) queue = queue.slice(queue.length - MAX_QUEUE);
    // When the page is already on its way out there will be no later chance to flush.
    if (queue.length >= FLUSH_AT || document.visibilityState === "hidden") flushEvents();
    else schedule();
  } catch {
    // Tracking must never surface to the user.
  }
}

export function trackClick(itemId: number, rec?: RecContext | null): void {
  track({
    type: "click",
    item_id: itemId,
    request_id: rec?.requestId ?? null,
    position: rec?.position ?? null,
  });
}

// ----------------------------------------------------------------------------------------------
// seen: one shared IntersectionObserver
// ----------------------------------------------------------------------------------------------

interface SeenTarget {
  itemId: number;
  rec: RecContext;
  timer: ReturnType<typeof setTimeout> | null;
}

const seenKeys = new Set<string>();
const targets = new Map<Element, SeenTarget>();
let observer: IntersectionObserver | null = null;

const seenKey = (itemId: number, rec: RecContext) => `${rec.requestId}:${itemId}`;

function getObserver(): IntersectionObserver | null {
  if (observer || typeof IntersectionObserver === "undefined") return observer;
  observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        const target = targets.get(entry.target);
        if (!target) continue;
        const visible = entry.isIntersecting && entry.intersectionRatio >= SEEN_RATIO;
        if (visible && target.timer === null) {
          target.timer = setTimeout(() => {
            target.timer = null;
            const key = seenKey(target.itemId, target.rec);
            if (!seenKeys.has(key) && document.visibilityState === "visible") {
              seenKeys.add(key);
              track({
                type: "seen",
                item_id: target.itemId,
                request_id: target.rec.requestId,
                position: target.rec.position,
              });
            }
            if (seenKeys.has(key)) unobserve(entry.target);
          }, SEEN_DELAY_MS);
        } else if (!visible && target.timer !== null) {
          clearTimeout(target.timer);
          target.timer = null;
        }
      }
    },
    { threshold: [0, SEEN_RATIO, 1] },
  );
  return observer;
}

function unobserve(element: Element): void {
  const target = targets.get(element);
  if (target?.timer) clearTimeout(target.timer);
  targets.delete(element);
  observer?.unobserve(element);
}

/** Watch a recommended tile; returns the cleanup. No-op when the tile was already seen. */
export function observeSeen(element: Element, itemId: number, rec: RecContext): () => void {
  try {
    if (seenKeys.has(seenKey(itemId, rec))) return () => {};
    const io = getObserver();
    if (!io) return () => {};
    targets.set(element, { itemId, rec, timer: null });
    io.observe(element);
    return () => unobserve(element);
  } catch {
    return () => {};
  }
}

/** Attach `seen` tracking to a tile element. Does nothing for tiles that are not recommendations. */
export function useSeenTracking(ref: RefObject<Element | null>, itemId: number, rec?: RecContext | null): void {
  const requestId = rec?.requestId;
  const position = rec?.position;
  useEffect(() => {
    const element = ref.current;
    if (!element || requestId === undefined) return;
    return observeSeen(element, itemId, { requestId, position: position ?? null });
  }, [ref, itemId, requestId, position]);
}

// ----------------------------------------------------------------------------------------------
// dwell
// ----------------------------------------------------------------------------------------------

/**
 * Report how long a product page was in view. Fires once when the page is left: on navigation
 * (effect cleanup, which also runs when the router hides a preserved page) or on `pagehide`.
 * Time while the tab is in the background is not counted.
 */
export function useDwellTracking(itemId: number | null, rec?: RecContext | null): void {
  const requestId = rec?.requestId;
  const position = rec?.position;
  useEffect(() => {
    if (itemId === null) return;
    let visibleSince: number | null = document.visibilityState === "visible" ? performance.now() : null;
    let total = 0;
    let sent = false;

    const pause = () => {
      if (visibleSince !== null) {
        total += performance.now() - visibleSince;
        visibleSince = null;
      }
    };
    const report = () => {
      if (sent) return;
      pause();
      const dwell = Math.round(Math.min(total, MAX_DWELL_MS));
      if (dwell <= 0) return;
      sent = true;
      track({
        type: "dwell",
        item_id: itemId,
        dwell_ms: dwell,
        request_id: requestId ?? null,
        position: position ?? null,
      });
    };
    const onVisibility = () => {
      if (document.visibilityState === "hidden") pause();
      else if (visibleSince === null) visibleSince = performance.now();
    };
    const onPageHide = () => {
      report();
      flushEvents();
    };

    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("pagehide", onPageHide);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("pagehide", onPageHide);
      report();
    };
  }, [itemId, requestId, position]);
}
