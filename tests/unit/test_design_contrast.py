"""Colour contrast of the storefront's design tokens (PLAN.md section 5.4, WCAG 2.x level AA).

The tokens live in `apps/web/src/app/globals.css`, one set per theme. This test computes the WCAG
contrast ratio for every pair of tokens the components are allowed to combine, and scans the
components for the combinations that are not allowed. It runs without a browser, so it runs in CI;
the rendered pages are measured separately by `apps/web/e2e/a11y.spec.ts`, which needs a live site.

Thresholds: 4.5:1 for text (1.4.3), 3:1 for the boundary of a form control and for a focus ring
(1.4.11).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[2] / "apps" / "web" / "src"
CSS = WEB / "app" / "globals.css"
THEMES = {"light": ":root", "dark": '[data-theme="dark"]'}

TEXT = 4.5
NON_TEXT = 3.0

# (foreground, backgrounds): text that components put on these backgrounds.
TEXT_PAIRS: list[tuple[str, tuple[str, ...]]] = [
    ("ink", ("bg", "surface", "surface-2", "accent-wash", "hairline")),
    ("ink-2", ("bg", "surface", "surface-2", "accent-wash")),
    ("ink-3", ("bg", "surface", "surface-2", "accent-wash")),
    # Accent text: links, selected chips. Not allowed on surface-2 (see the scan below).
    ("accent", ("bg", "surface", "accent-wash")),
    ("sale", ("bg", "surface", "surface-2", "sale-wash")),
    ("success", ("bg", "surface", "surface-2", "success-wash")),
    ("warning", ("bg", "surface", "surface-2", "warning-wash")),
    # Button labels on their fills, at rest and on hover.
    ("accent-ink", ("accent", "accent-hover")),
    ("bg", ("ink", "sale")),
]

NON_TEXT_PAIRS: list[tuple[str, tuple[str, ...]]] = [
    ("field-border", ("bg", "surface", "surface-2")),
    ("accent", ("bg", "surface", "surface-2")),  # the focus ring
    ("image-well-ink", ("image-well",)),  # the "photo unavailable" glyph
]

VIZ = [f"viz-{n}" for n in range(1, 9)]
# Light theme only: these four chart colours are below 3:1 on white. The palette validator reports
# this as a warning that obliges a legend and a table view, which every chart has (checked below).
VIZ_RELIEF_LIGHT = {"viz-2", "viz-3", "viz-4", "viz-5"}


def _rgb(value: str) -> tuple[int, int, int]:
    return int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16)


def _luminance(colour: tuple[int, int, int]) -> float:
    def channel(v: int) -> float:
        c = v / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(v) for v in colour)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(_rgb(a)), _luminance(_rgb(b))), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def tokens(theme: str) -> dict[str, str]:
    css = CSS.read_text(encoding="utf-8")
    block = re.search(re.escape(THEMES[theme]) + r"\s*\{(.*?)\n\}", css, re.S)
    assert block, f"no token block for the {theme} theme"
    return dict(re.findall(r"--([\w-]+):\s*(#[0-9a-fA-F]{6})\b", block.group(1)))


def test_the_formula_matches_the_reference_values():
    assert contrast("#000000", "#ffffff") == pytest.approx(21.0)
    assert contrast("#777777", "#ffffff") == pytest.approx(4.48, abs=0.01)  # the well-known near miss
    assert contrast("#ffffff", "#ffffff") == pytest.approx(1.0)


def test_both_themes_define_the_same_tokens():
    assert set(tokens("light")) == set(tokens("dark"))


@pytest.mark.parametrize("theme", THEMES)
def test_text_tokens_meet_aa_on_every_background_they_are_used_on(theme):
    t = tokens(theme)
    low = {
        f"{fg} on {bg}": round(contrast(t[fg], t[bg]), 2)
        for fg, backgrounds in TEXT_PAIRS
        for bg in backgrounds
        if contrast(t[fg], t[bg]) < TEXT
    }
    assert not low, f"{theme}: below {TEXT}:1: {low}"


@pytest.mark.parametrize("theme", THEMES)
def test_control_boundaries_and_the_focus_ring_meet_three_to_one(theme):
    t = tokens(theme)
    low = {
        f"{fg} on {bg}": round(contrast(t[fg], t[bg]), 2)
        for fg, backgrounds in NON_TEXT_PAIRS
        for bg in backgrounds
        if contrast(t[fg], t[bg]) < NON_TEXT
    }
    assert not low, f"{theme}: below {NON_TEXT}:1: {low}"


def test_chart_colours_meet_three_to_one_or_are_covered_by_the_table_view():
    dark = tokens("dark")
    for surface in ("bg", "surface"):
        low = {name: round(contrast(dark[name], dark[surface]), 2) for name in VIZ}
        assert min(low.values()) >= NON_TEXT, f"dark, on {surface}: {low}"

    light = tokens("light")
    below = {name for name in VIZ if contrast(light[name], light["bg"]) < NON_TEXT}
    assert below == VIZ_RELIEF_LIGHT, "the list of light chart colours below 3:1 changed: update the note"
    # The relief those colours depend on: a legend and a table of the same numbers on every chart.
    charts = (WEB / "components" / "lab" / "charts.tsx").read_text(encoding="utf-8")
    assert "Show data" in charts and "<Legend" in charts


# --- what the components must not do -------------------------------------------------------------

LITERAL = r'"[^"\n]*"|\'[^\'\n]*\'|`[^`]*`'
STRING = re.compile(LITERAL)
TERNARY = re.compile(rf"\?\s*({LITERAL})\s*:\s*({LITERAL})")


def _literals(source: str) -> list[str]:
    return [m.group(0)[1:-1] for m in STRING.finditer(source)]


def _class_groups(source: str) -> list[str]:
    """Class lists that can land on one element together: each string literal, and each whole
    `cn(...)` call. The two branches of `x ? "a" : "b"` never apply together, so a call with such a
    choice is read twice, once per branch."""
    groups = _literals(source)
    for start in (m.end() for m in re.finditer(r"\bcn\(", source)):
        depth, end = 1, start
        while end < len(source) and depth:
            depth += {"(": 1, ")": -1}.get(source[end], 0)
            end += 1
        call = source[start:end]
        for keep in (1, 2):
            groups.append(" ".join(_literals(TERNARY.sub(lambda m, keep=keep: m.group(keep), call))))
    return groups


def _components() -> list[Path]:
    return sorted(WEB.rglob("*.tsx"))


def test_the_scan_sees_class_lists_split_across_a_cn_call():
    groups = _class_groups('cn("bg-surface-2 px-2", active && "text-accent")')
    assert any("bg-surface-2" in g and "text-accent" in g for g in groups)


def test_the_scan_keeps_the_branches_of_a_choice_apart():
    groups = _class_groups('cn("px-2", on ? "bg-accent-wash text-accent" : "text-ink hover:bg-surface-2")')
    assert not any("bg-surface-2" in g and "text-accent" in g for g in groups)
    assert any("px-2" in g and "bg-accent-wash" in g for g in groups)
    assert any("px-2" in g and "hover:bg-surface-2" in g for g in groups)


def test_components_take_colours_from_tokens_only():
    """A colour written into a component has no dark-theme value and is not covered by this file."""
    literal = re.compile(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b(?![\w-])|\brgba?\(")
    hits = [
        f"{path.relative_to(WEB).as_posix()}:{n}: {line.strip()[:100]}"
        for path in _components()
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if literal.search(line) and "prefers-color-scheme" not in line
    ]
    assert not hits, hits
    # The one exception is the browser's theme colour in the root layout, which cannot read a CSS
    # variable. It has to stay equal to the page background of each theme.
    layout = (WEB / "app" / "layout.tsx").read_text(encoding="utf-8")
    for theme in THEMES:
        found = re.search(rf'prefers-color-scheme: {theme}\)", color: "(#[0-9a-fA-F]{{6}})"', layout)
        assert found and found.group(1).lower() == tokens(theme)["bg"].lower(), theme


def test_accent_text_is_never_put_on_surface_2():
    """Accent on surface-2 is 4.37:1 in the light theme. The accent is the brand colour, so the rule
    is on the usage: accent text sits on bg, surface or its own wash."""
    t = tokens("light")
    assert contrast(t["accent"], t["surface-2"]) < TEXT, "the pair passes now: this rule can go"
    accent_text = re.compile(r"(?<![\w-])text-accent(?![\w-])")
    hits = [
        f"{path.relative_to(WEB).as_posix()}: {group.strip()[:120]}"
        for path in _components()
        for group in _class_groups(path.read_text(encoding="utf-8"))
        if "bg-surface-2" in group and accent_text.search(group)
    ]
    assert not hits, hits


def test_no_translucent_status_or_accent_fill_carries_text():
    """A translucent fill has no contrast of its own: it depends on what is underneath. Status
    badges use the opaque wash tokens and the accent button an opaque hover colour."""
    translucent = re.compile(r"bg-(?:success|sale|warning|accent)/\d+")
    allowed = {
        # Hover halo behind an icon button inside an accent-wash chip (an icon: 3:1 applies).
        "hover:bg-accent/15",
        # Hover of the danger button: bg (the label) on sale at 90% keeps 4.5:1 on every surface.
        "hover:bg-sale/90",
    }
    hits = [
        f"{path.relative_to(WEB).as_posix()}: {m.group(0)}"
        for path in _components()
        for m in re.finditer(r"[\w:\[\]&-]*" + translucent.pattern, path.read_text(encoding="utf-8"))
        if m.group(0) not in allowed
    ]
    assert not hits, hits


def _over(top: str, base: str, alpha: float) -> str:
    mixed = (round(a * alpha + b * (1 - alpha)) for a, b in zip(_rgb(top), _rgb(base), strict=True))
    return "#" + "".join(f"{v:02x}" for v in mixed)


@pytest.mark.parametrize("theme", THEMES)
def test_the_two_allowed_translucent_fills_keep_their_contrast(theme):
    t = tokens(theme)
    for surface in ("bg", "surface", "surface-2"):
        assert contrast(t["bg"], _over(t["sale"], t[surface], 0.9)) >= TEXT, (theme, surface)
    assert contrast(t["accent"], _over(t["accent"], t["accent-wash"], 0.15)) >= NON_TEXT, theme
