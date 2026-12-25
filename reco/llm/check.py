"""Live smoke check: one tiny prompt to every configured provider.

    uv run --no-sync python -m reco.llm.check            # all configured providers
    uv run --no-sync python -m reco.llm.check groq google

Prints provider, model, ok or failed, latency, and the HTTP status or error class. Nothing else is
printed: no key, no header, no response text. Unconfigured providers are listed as "not configured"
and are not called. The prompt is a fixed string with no user or machine data in it.
"""

from __future__ import annotations

import sys

from reco.llm.registry import ProviderRegistry
from reco.llm.settings import load_config


def run(only: list[str] | None = None, timeout_s: float = 30.0) -> list[dict]:
    registry = ProviderRegistry(load_config())
    rows = []
    for pid in registry.order:
        if only and pid not in only:
            continue
        provider = registry.providers[pid]
        if not provider.configured:
            rows.append(
                {
                    "provider": pid,
                    "model": provider.model,
                    "result": "not configured",
                    "latency": "",
                    "detail": "",
                }
            )
            continue
        health = registry.check(pid, timeout_s=timeout_s)
        rows.append(
            {
                "provider": pid,
                "model": health.model or provider.model,
                "result": "ok" if health.ok else "failed",
                "latency": "" if health.latency_ms is None else f"{health.latency_ms:.0f} ms",
                "detail": f"HTTP {health.status}" if health.ok else _detail(health.error, health.status),
            }
        )
    registry.close()
    return rows


def _detail(error: str | None, status: int | None) -> str:
    return f"{error or 'error'}" + ("" if status is None else f" (HTTP {status})")


def render(rows: list[dict]) -> str:
    cols = ["provider", "model", "result", "latency", "detail"]
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols} if rows else {}
    lines = ["  ".join(c.ljust(widths[c]) for c in cols), "  ".join("-" * widths[c] for c in cols)]
    lines += ["  ".join(str(r[c]).ljust(widths[c]) for c in cols) for r in rows]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    only = [a.lower() for a in (argv if argv is not None else sys.argv[1:])]
    rows = run(only or None)
    if not rows:
        print("no matching providers")
        return 2
    print(render(rows))
    configured = [r for r in rows if r["result"] != "not configured"]
    return 0 if configured and all(r["result"] == "ok" for r in configured) else 1


if __name__ == "__main__":
    raise SystemExit(main())
