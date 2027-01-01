/**
 * A listing's first page of products, asked for from the document itself.
 *
 * A listing's products are fetched by the browser (their order depends on the visitor), so left
 * to the application code the request starts only after the page's scripts have been downloaded
 * and run, and the first photos only after its answer. The inline script written here runs in the
 * document head: on a department or category page opened without filters, sort or page in its
 * address it waits for the session (`lib/session-start`, the visitor's cookie must exist first),
 * asks for the products, and asks for the photos of the first tiles. The listing's first request
 * then takes that answer instead of fetching (`takeEarlyListing`), so the products are asked for
 * once and shown once, exactly as without the script.
 *
 * No imports: the root layout (a Server Component) and the unit tests both load this file, and
 * the caller passes in what the script must agree on with the rest of the application.
 */

const SLOT = "__recoListing";
const SESSION_SLOT = "__recoSession";

/** One `key=value` of a query string, in the order the API client writes them. */
export type QueryEntry = [string, string];

export interface ListingStartOptions {
  /** Path of the items endpoint, e.g. `/api/v1/items`. */
  itemsPath: string;
  /** Query of a category listing without filters; the value of `category_id` is replaced. */
  categoryQuery: QueryEntry[];
  /** Query of a department listing without filters; the value of `dept` is replaced. */
  deptQuery: QueryEntry[];
  /** How the photo component writes a `srcset`: see `lib/photo`. */
  photo: { pattern: RegExp; widths: readonly number[]; sizes: string };
  /** How many leading tiles ask for their photo at high priority (`ProductGrid`). */
  photoCount: number;
}

/** Text for a <script>: `<` never appears in it, so nothing in a value can end the element. */
function literal(value: unknown): string {
  return JSON.stringify(value).replace(/</g, "\\u003c");
}

export function listingStartScript(options: ListingStartOptions): string {
  const { itemsPath, categoryQuery, deptQuery, photo, photoCount } = options;
  return `(function(){try{
var w=window,s=w[${literal(SESSION_SLOT)}],l=location,m,q;
if(!s||l.search)return;
if((m=/^\\/c\\/(\\d{1,15})\\/?$/.exec(l.pathname))){q=${literal(categoryQuery)};q.forEach(function(e){if(e[0]==="category_id")e[1]=String(Number(m[1]))})}
else if((m=/^\\/d\\/([^\\/]+)\\/?$/.exec(l.pathname))){q=${literal(deptQuery)};q.forEach(function(e){if(e[0]==="dept")e[1]=decodeURIComponent(m[1])})}
else return;
var u=${literal(itemsPath)}+"?"+new URLSearchParams(q).toString();
var R=new RegExp(${literal(photo.pattern.source)}),W=${literal(photo.widths)},Z=${literal(photo.sizes)},N=${literal(photoCount)};
function P(a){(a&&a.items||[]).slice(0,N).forEach(function(t){
var i=t&&t.image;if(typeof i!=="string"||i.indexOf("https://")!==0)return;
var k=document.createElement("link");k.setAttribute("rel","preload");k.setAttribute("as","image");k.setAttribute("href",i);
var x=R.exec(i),o=[];if(x){var c=x[3]?Number(x[3]):null;W.forEach(function(n){if(c===null||c>=n)o.push(x[1]+"._"+(x[2]||"")+"SL"+n+"_."+x[4]+" "+n+"w")})}
if(o.length){k.setAttribute("imagesrcset",o.join(", "));k.setAttribute("imagesizes",Z)}
k.setAttribute("fetchpriority","high");k.setAttribute("referrerpolicy","no-referrer");document.head.appendChild(k)})}
w[${literal(SLOT)}]={url:u,at:Date.now(),answer:s.then(function(v){return v?fetch(u,{credentials:"include",headers:{Accept:"application/json"}}):null}).then(function(r){return r&&r.ok?r.json():null}).then(function(a){try{P(a)}catch(e){}return a}).catch(function(){return null})};
}catch(e){}})()`;
}

/** An early answer is for the page load that asked for it; after this long it is not used. */
export const EARLY_LISTING_MAX_AGE_MS = 60_000;

interface EarlyListing {
  url: string;
  /** `Date.now()` when the script ran. */
  at: number;
  answer: Promise<unknown>;
}

/**
 * The answer the inline script asked for, if it asked for exactly `url`; otherwise null, and the
 * caller fetches as usual. The first call empties the slot whatever it asks for: an early answer
 * is for the listing the page opened with, never for a later one.
 */
export async function takeEarlyListing<T>(url: string, now: number = Date.now()): Promise<T | null> {
  if (typeof window === "undefined") return null;
  const slots = window as unknown as Record<string, EarlyListing | undefined>;
  const early = slots[SLOT];
  if (!early) return null;
  slots[SLOT] = undefined;
  if (early.url !== url || !(now - early.at <= EARLY_LISTING_MAX_AGE_MS)) return null;
  try {
    return ((await early.answer) as T | null) ?? null;
  } catch {
    return null;
  }
}
