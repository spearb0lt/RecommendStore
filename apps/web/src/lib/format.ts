const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
const integer = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const compact = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 });
const oneDecimal = new Intl.NumberFormat("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const dateMedium = new Intl.DateTimeFormat("en-US", { dateStyle: "medium", timeZone: "UTC" });
const dateTime = new Intl.DateTimeFormat("en-US", { dateStyle: "medium", timeStyle: "short", timeZone: "UTC" });

/** Prices are historical dataset values in USD; they are never converted. */
export function formatMoney(value: number): string {
  return usd.format(value);
}

export function formatInt(value: number): string {
  return integer.format(value);
}

export function formatCompact(value: number): string {
  return compact.format(value);
}

export function formatRating(value: number): string {
  return oneDecimal.format(value);
}

/** A unitless metric: three decimals below 100, otherwise grouped digits. */
export function formatMetric(value: number, digits = 3): string {
  if (!Number.isFinite(value)) return "n/a";
  if (Math.abs(value) >= 1000) return integer.format(value);
  if (Number.isInteger(value) && Math.abs(value) >= 10) return integer.format(value);
  return value.toFixed(digits);
}

export function formatPercent(fraction: number, digits = 1): string {
  if (!Number.isFinite(fraction)) return "n/a";
  return `${(fraction * 100).toFixed(digits)}%`;
}

/** `0.123 [0.118, 0.129]`; the interval is omitted when either bound is missing. */
export function formatCi(value: number, low: number | null | undefined, high: number | null | undefined, digits = 3) {
  const head = formatMetric(value, digits);
  if (low === null || low === undefined || high === null || high === undefined) return head;
  return `${head} [${formatMetric(low, digits)}, ${formatMetric(high, digits)}]`;
}

function toDate(iso: string): Date | null {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? null : date;
}

/** Dates are shown in UTC, as the API sends them, so server and browser always agree. */
export function formatDate(iso: string | null | undefined): string {
  if (!iso) return "";
  const date = toDate(iso);
  return date ? dateMedium.format(date) : "";
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return "";
  const date = toDate(iso);
  return date ? `${dateTime.format(date)} UTC` : "";
}

export function pluralize(count: number, singular: string, plural = `${singular}s`): string {
  return `${formatInt(count)} ${count === 1 ? singular : plural}`;
}
