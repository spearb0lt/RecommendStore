// Run with `npm test` (Node's own runner; Node 24 reads the TypeScript file directly).
import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import { SESSION_PATH, SESSION_START_SCRIPT, takeEarlySession } from "./session-start.ts";

/** Runs the inline script as a browser would, with `fetch` answered by `respond`. */
function runInlineScript(respond) {
  const calls = [];
  globalThis.window = {};
  const fetchStub = (url, init) => {
    calls.push({ url, init });
    return respond();
  };
  new Function("window", "fetch", SESSION_START_SCRIPT)(globalThis.window, fetchStub);
  return calls;
}

afterEach(() => {
  delete globalThis.window;
});

test("the inline script asks for the session once, with the cookie", () => {
  const calls = runInlineScript(() => Promise.resolve({ ok: true, json: async () => ({}) }));
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, SESSION_PATH);
  assert.equal(calls[0].init.credentials, "include");
});

test("the answer is handed over once; the next caller fetches for itself", async () => {
  runInlineScript(() => Promise.resolve({ ok: true, json: async () => ({ visitor_id: "v1" }) }));
  assert.deepEqual(await takeEarlySession(), { visitor_id: "v1" });
  assert.equal(await takeEarlySession(), null);
});

test("a refused or failed request hands over nothing", async () => {
  runInlineScript(() => Promise.resolve({ ok: false, json: async () => ({ detail: "no" }) }));
  assert.equal(await takeEarlySession(), null);
  runInlineScript(() => Promise.reject(new TypeError("network")));
  assert.equal(await takeEarlySession(), null);
  runInlineScript(() => {
    throw new Error("fetch is not available");
  });
  assert.equal(await takeEarlySession(), null);
});

test("without the inline script, or outside a browser, there is nothing to take", async () => {
  assert.equal(await takeEarlySession(), null);
  globalThis.window = {};
  assert.equal(await takeEarlySession(), null);
});
