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
#: The surfaces text and lines sit on, per theme (page, card, raised).
SURFACES = {
    "light": {"background": 0xF6F5F2, "surface": 0xFFFFFF, "surfaceRaised": 0xF1F0EC},
    "dark": {"background": 0x0A0B0C, "surface": 0x0F1112, "surfaceRaised": 0x141618},
}
THEMED = re.compile(
    r"static let (\w+) = Color\.sdTheme\(light: 0x([0-9A-Fa-f]{6}), dark: 0x([0-9A-Fa-f]{6}),\s*"
    r"lightHC: 0x([0-9A-Fa-f]{6}), darkHC: 0x([0-9A-Fa-f]{6})\)")
PLAIN = re.compile(r"static let (\w+) = Color\.sdTheme\(light: 0x([0-9A-Fa-f]{6}), dark: 0x([0-9A-Fa-f]{6})\)")


def _lum(h: int) -> float:
    def ch(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (((h >> s) & 0xFF) / 255 for s in (16, 8, 0))
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def _ratio(a: int, b: int) -> float:
    hi, lo = sorted((_lum(a), _lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _tokens() -> dict[str, dict[str, tuple[int, int]]]:
    """name -> {"light": (normal, high), "dark": (normal, high)} for contrast-adaptive tokens."""
    out = {}
    for m in THEMED.finditer(THEME.read_text()):
        lo, da, lhc, dhc = (int(m.group(i), 16) for i in range(2, 6))
        out[m.group(1)] = {"light": (lo, lhc), "dark": (da, dhc)}
    return out


def _plain(name: str) -> dict[str, int]:
    for m in PLAIN.finditer(THEME.read_text()):
        if m.group(1) == name:
            return {"light": int(m.group(2), 16), "dark": int(m.group(3), 16)}
    raise AssertionError(f"{name} not found as a themed colour")


def test_the_contrast_sensitive_tokens_are_adaptive():
    assert {"textPrimary", "textSecondary", "textTertiary", "textDisabled", "border", "borderStrong"} <= set(_tokens())


def test_the_surfaces_in_the_test_are_the_themes_surfaces():
    for name in ("background", "surface", "surfaceRaised"):
        assert _plain(name) == {t: SURFACES[t][name] for t in SURFACES}, name


def test_high_contrast_text_reaches_aaa_on_every_surface():
    for name, themes in _tokens().items():
        if not name.startswith("text"):
            continue
        for theme, (_, high) in themes.items():
            for surface, bg in SURFACES[theme].items():
                assert _ratio(high, bg) >= 7.0, f"{name} ({theme}) high-contrast on {surface}: {_ratio(high, bg):.2f}:1"


def test_normal_reading_text_stays_at_least_aa():
    for name in ("textPrimary", "textSecondary", "textTertiary"):
        for theme, (normal, _) in _tokens()[name].items():
            for surface, bg in SURFACES[theme].items():
                assert _ratio(normal, bg) >= 4.5, f"{name} ({theme}) on {surface}: {_ratio(normal, bg):.2f}:1"


def test_high_contrast_lines_meet_non_text_contrast_on_every_surface():
    for name, themes in _tokens().items():
        if not name.startswith("border"):
            continue
        for theme, (_, high) in themes.items():
            for surface, bg in SURFACES[theme].items():
                assert _ratio(high, bg) >= 3.0, f"{name} ({theme}) high-contrast on {surface}: {_ratio(high, bg):.2f}:1"


def test_high_contrast_is_never_weaker_than_normal():
    for name, themes in _tokens().items():
        for theme, (normal, high) in themes.items():
            bg = SURFACES[theme]["background"]
            assert _ratio(high, bg) > _ratio(normal, bg), f"{name} ({theme})"


def test_the_light_accent_and_status_words_are_readable_on_white():
    # Light-theme links, status words and button labels sit on white cards.
    for name in ("accent", "success", "warning", "danger"):
        light = _plain(name)["light"]
        assert _ratio(light, 0xFFFFFF) >= 4.5, f"{name} on white: {_ratio(light, 0xFFFFFF):.2f}:1"
    assert _ratio(_plain("textOnAccent")["light"], _plain("accent")["light"]) >= 4.5


def test_light_glyphs_on_their_wash_keep_a_margin_over_aa():
    # Glyphs sit on their muted wash; the audit samples anti-aliased pixels,
    # so these keep at least 5.2:1 rather than the bare 4.5:1.
    for fg, wash in (("accent", "accentMuted"), ("success", "successMuted"),
                     ("warning", "warningMuted"), ("danger", "dangerMuted")):
        f, w = _plain(fg)["light"], _plain(wash)["light"]
        assert _ratio(f, w) >= 5.2, f"{fg} on {wash}: {_ratio(f, w):.2f}:1"
