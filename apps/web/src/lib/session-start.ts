/**
 * The session request, started from the document itself.
 *
 * Every other request waits for `GET /v1/session` (it creates the visitor's cookie). Left to the
 * application code, that request starts only after the page's scripts have been downloaded and
 * run. The inline script below starts it while they are still on their way and keeps the answer
 * on `window`; the first session query takes it from there (`takeEarlySession`).
 * Kept free of React imports so the root layout (a Server Component) can import it.
 */
export const SESSION_PATH = "/api/v1/session";

const SLOT = "__recoSession";

/** Resolves to the session JSON, or to null when the request failed for any reason. */
export const SESSION_START_SCRIPT = `(function(){try{window[${JSON.stringify(SLOT)}]=fetch(${JSON.stringify(
  SESSION_PATH,
)},{credentials:"include",headers:{Accept:"application/json"}}).then(function(r){return r.ok?r.json():null}).catch(function(){return null})}catch(e){}})()`;

/**
 * The answer the inline script asked for, once: later calls, and a page without the script, get
 * null and fetch as usual.
 */
export async function takeEarlySession<T>(): Promise<T | null> {
  if (typeof window === "undefined") return null;
  const slots = window as unknown as Record<string, Promise<unknown> | undefined>;
  const early = slots[SLOT];
  if (!early) return null;
  slots[SLOT] = undefined;
  try {
    return ((await early) as T | null) ?? null;
  } catch {
    return null;
  }
}
