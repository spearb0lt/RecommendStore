// Run with `npm test` (Node's own runner; Node 24 reads the TypeScript file directly).
import assert from "node:assert/strict";
import { test } from "node:test";
import { PHOTO_WIDTHS, photoAt, photoOrigin, photoSrcSet } from "./photo.ts";

const I = "https://m.media-amazon.com/images/I";

test("every address shape of the catalog gets a sized address that keeps its crop flag", () => {
  assert.equal(photoAt(`${I}/41z17ln0ZeL._AC_.jpg`, 320), `${I}/41z17ln0ZeL._AC_SL320_.jpg`);
  assert.equal(photoAt(`${I}/41z17ln0ZeL.jpg`, 320), `${I}/41z17ln0ZeL._SL320_.jpg`);
  assert.equal(photoAt(`${I}/61koCt5nZ-L._AC_SL1500_.jpg`, 800), `${I}/61koCt5nZ-L._AC_SL800_.jpg`);
  assert.equal(photoAt(`${I}/61koCt5nZ-L._SL1500_.jpg`, 800), `${I}/61koCt5nZ-L._SL800_.jpg`);
  assert.equal(photoAt(`${I}/61koCt5nZ-L._AC_UL1500_.jpg`, 800), `${I}/61koCt5nZ-L._AC_SL800_.jpg`);
  assert.equal(photoAt(`${I}/51tduqyx+oL._AC_.jpg`, 160), `${I}/51tduqyx+oL._AC_SL160_.jpg`);
});

test("addresses the rule does not cover are left alone", () => {
  for (const url of [
    null,
    undefined,
    "",
    "data:image/svg+xml;base64,AAAA",
    "https://example.com/images/I/abc._AC_.jpg",
    "http://m.media-amazon.com/images/I/abc._AC_.jpg",
    `${I}/abc._AC_.jpg?x=1`,
    `${I}/abc.gif`,
    `${I}/a/b._AC_.jpg`,
  ]) {
    assert.equal(photoAt(url, 320), null, String(url));
    assert.equal(photoSrcSet(url), undefined, String(url));
  }
  assert.equal(photoAt(`${I}/abc._AC_.jpg`, 0), null);
  assert.equal(photoAt(`${I}/abc._AC_.jpg`, 1.5), null);
});

test("the srcset lists each width once and stops at the size the address names", () => {
  const plain = photoSrcSet(`${I}/abc._AC_.jpg`);
  assert.equal(plain.split(", ").length, PHOTO_WIDTHS.length);
  assert.ok(plain.startsWith(`${I}/abc._AC_SL96_.jpg 96w, `));
  assert.ok(plain.endsWith(`${I}/abc._AC_SL1500_.jpg 1500w`));

  const capped = photoSrcSet(`${I}/abc._AC_SL1000_.jpg`);
  assert.ok(capped.endsWith("1000w") && !capped.includes("1500w"));
  assert.equal(photoSrcSet(`${I}/abc._AC_SL1000_.jpg`, [1200, 1500]), undefined);
  assert.equal(photoSrcSet(`${I}/abc._AC_.jpg`, [240, 480]), `${I}/abc._AC_SL240_.jpg 240w, ${I}/abc._AC_SL480_.jpg 480w`);
});

test("the origin is given for https photos only", () => {
  assert.equal(photoOrigin(`${I}/abc._AC_.jpg`), "https://m.media-amazon.com");
  assert.equal(photoOrigin("data:image/png;base64,AAAA"), null);
  assert.equal(photoOrigin("http://example.com/a.jpg"), null);
  assert.equal(photoOrigin(null), null);
});
