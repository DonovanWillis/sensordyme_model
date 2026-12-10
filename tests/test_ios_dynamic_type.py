"""Every piece of app text follows Dynamic Type, except a short, justified list.

`.font(.system(size: N))` is a fixed point size: it ignores the reader's text
size setting entirely. The app had 54 of them across 20 files. They now use
`.sdScaledFont(N, relativeTo: style)` (ios/Sources/Theme.swift), which keeps the
design size at the default setting and scales from it. This test keeps new
ones from creeping back: a fixed size outside the allowlist fails.
"""

import re
from pathlib import Path

SOURCES = Path(__file__).resolve().parents[1] / "ios" / "Sources"

# file -> why a fixed size is right there. Keyed by file, counted, so a NEW
# fixed size in an allowlisted file still fails.
ALLOWED = {
    # Detection labels drawn over the live video: scaling them would cover
    # the picture they describe. The readable list of detections is elsewhere.
    "AIViewOverlay.swift": 4,
    # The brand mark's wordmark: sized from the mark's own geometry.
    "OrynBrand.swift": 1,
    # A spinner glyph whose size is the caller's parameter.
    "ProgressIndicator.swift": 2,
    # A 5 pt decorative separator dot.
    "EventDetailView.swift": 1,
    # The 90 pt camera-placeholder glyph: decorative, and already larger than
    # any text size it would sit beside.
    "FeedViews.swift": 1,
}

FIXED = re.compile(r"\.system\(size:")


def _fixed_sizes() -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in sorted(SOURCES.glob("*.swift")):
        if path.name == "Theme.swift":  # where the scaled helpers themselves live
            continue
        n = len(FIXED.findall(path.read_text()))
        if n:
            counts[path.name] = n
    return counts


def test_no_fixed_point_text_sizes_outside_the_allowlist():
    found = _fixed_sizes()
    unexpected = {name: n for name, n in found.items() if n > ALLOWED.get(name, 0)}
    assert not unexpected, (
        f"fixed `.system(size:)` fonts ignore Dynamic Type: {unexpected}. "
        "Use `.sdScaledFont(size, relativeTo: <text style>)` from Theme.swift, "
        "or add a justified entry to ALLOWED."
    )


def test_the_allowlist_has_no_stale_entries():
    found = _fixed_sizes()
    stale = {name: n for name, n in ALLOWED.items() if found.get(name, 0) < n}
    assert not stale, f"allowlist entries no longer needed (tighten them): {stale}"
