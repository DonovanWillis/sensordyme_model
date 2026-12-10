"""Increase Contrast: the app's text and line colours get stronger when asked.

ios/Sources/Theme.swift declares each adaptive token as
`.sdAdaptive(0xNORMAL, highContrast: 0xHIGH)`. These are checked here with the
WCAG 2.x contrast formula against every surface the tokens sit on:
  * text in high contrast: at least 7:1 (AAA) on page, card and raised surface;
  * text normally: primary/secondary/tertiary at least 4.5:1 (AA);
  * lines in high contrast: at least 3:1 (WCAG 1.4.11, non-text contrast).
"""

import re
from pathlib import Path

THEME = Path(__file__).resolve().parents[1] / "ios" / "Sources" / "Theme.swift"
SURFACES = {"background": 0x0A0B0C, "surface": 0x0F1112, "surfaceRaised": 0x141618}
ADAPTIVE = re.compile(r"static let (\w+) = Color\.sdAdaptive\(0x([0-9A-Fa-f]{6}), highContrast: 0x([0-9A-Fa-f]{6})\)")


def _lum(h: int) -> float:
    def ch(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (((h >> s) & 0xFF) / 255 for s in (16, 8, 0))
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def _ratio(a: int, b: int) -> float:
    hi, lo = sorted((_lum(a), _lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _tokens() -> dict[str, tuple[int, int]]:
    return {m.group(1): (int(m.group(2), 16), int(m.group(3), 16)) for m in ADAPTIVE.finditer(THEME.read_text())}


def test_the_contrast_sensitive_tokens_are_adaptive():
    assert {"textSecondary", "textTertiary", "textDisabled", "border", "borderStrong"} <= set(_tokens())


def test_high_contrast_text_reaches_aaa_on_every_surface():
    for name, (_, high) in _tokens().items():
        if not name.startswith("text"):
            continue
        for surface, bg in SURFACES.items():
            assert _ratio(high, bg) >= 7.0, f"{name} high-contrast on {surface}: {_ratio(high, bg):.2f}:1"


def test_normal_reading_text_stays_at_least_aa():
    for name in ("textSecondary", "textTertiary"):
        normal, _ = _tokens()[name]
        for surface, bg in SURFACES.items():
            assert _ratio(normal, bg) >= 4.5, f"{name} on {surface}: {_ratio(normal, bg):.2f}:1"


def test_high_contrast_lines_meet_non_text_contrast_on_every_surface():
    for name, (_, high) in _tokens().items():
        if not name.startswith("border"):
            continue
        for surface, bg in SURFACES.items():
            assert _ratio(high, bg) >= 3.0, f"{name} high-contrast on {surface}: {_ratio(high, bg):.2f}:1"


def test_high_contrast_is_never_weaker_than_normal():
    for name, (normal, high) in _tokens().items():
        assert _ratio(high, SURFACES["background"]) > _ratio(normal, SURFACES["background"]), name
