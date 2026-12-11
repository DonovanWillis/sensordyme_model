"""Source-level accessibility rules for the iOS app (ios/Sources).

These are the rules the app is held to that a compiler cannot check:

1. Motion respects Reduce Motion. Every `.animation(` and `withAnimation(`
   goes through `SD.Motion.resolved` (directly, or via the `sdAnimation` /
   `sdWithAnimation` helpers in Theme.swift). A raw spring slides and zooms
   for a reader who asked the system for no movement.
2. An icon-only button has a spoken name. A `Button` whose label is only an
   `Image(systemName:)` reads as the symbol's file name ("ellipsis circle")
   or as nothing; it must carry `.accessibilityLabel`.
3. Every icon-only button meets the 44 pt minimum hit target. An icon-only
   button with an explicit `.frame(width: N, height: N)` below 44 is flagged.

They are heuristics over source text, deliberately narrow: each match is a
real defect class found in the app, not a style preference.
"""

import re
from pathlib import Path

SOURCES = Path(__file__).resolve().parents[1] / "ios" / "Sources"


def _code(path: Path) -> str:
    """The file's text with `//` comments blanked (line numbers kept)."""
    lines = []
    for line in path.read_text().split("\n"):
        stripped = line.lstrip()
        if stripped.startswith("//"):
            lines.append("")
            continue
        # A trailing comment, outside a string literal (no quote after it).
        idx = line.find(" //")
        if idx >= 0 and line.count('"', 0, idx) % 2 == 0:
            line = line[:idx]
        lines.append(line)
    return "\n".join(lines)


def _match_brace(text: str, start: int) -> int:
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _line(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


# --- 1. Reduce Motion -------------------------------------------------------

RAW_ANIMATION = re.compile(r"(?<![\w.])\.animation\(|\bwithAnimation\(")


def test_every_animation_resolves_reduce_motion():
    offenders = []
    for path in sorted(SOURCES.glob("*.swift")):
        code = _code(path)
        for match in RAW_ANIMATION.finditer(code):
            # The statement that follows: the animation argument may wrap lines.
            window = code[match.start(): match.start() + 240]
            # TimelineView(.animation(...)) is a schedule, not an animation;
            # its callers pause it under Reduce Motion (MotionPolicy).
            if code[max(0, match.start() - 13):match.start()] == "TimelineView(":
                continue
            if "resolved(" in window.split(")\n")[0] or "resolved(" in window[:120]:
                continue
            # The helper's own definition in Theme.swift.
            if path.name == "Theme.swift" and "SD.Motion.resolved" in window:
                continue
            offenders.append(f"{path.name}:{_line(code, match.start())}")
    assert not offenders, (
        "animation without Reduce Motion: use `.sdAnimation(token, value:)` or "
        f"`sdWithAnimation(token)` from Theme.swift: {offenders}"
    )


def test_the_motion_helpers_exist_and_resolve():
    theme = (SOURCES / "Theme.swift").read_text()
    assert "func sdAnimation<" in theme
    assert "func sdWithAnimation<" in theme
    assert "UIAccessibility.isReduceMotionEnabled" in theme


# --- 2 and 3. Icon-only buttons ---------------------------------------------

# Something in the label that VoiceOver can read on its own.
SPOKEN = re.compile(r"\bText\(|\bLabel\(|accessibilityLabel|InstrumentKey|SDKeyLabel")


def _icon_only_buttons():
    """(path, line, label text, modifier tail) for each Button whose label is
    an SF Symbol and nothing readable."""
    for path in sorted(SOURCES.glob("*.swift")):
        code = _code(path)
        for match in re.finditer(r"\bButton\b", code):
            head = re.match(r"\s*(\((?:[^(){}]|\([^(){}]*\))*\))?\s*\{", code[match.end():])
            if not head:
                continue
            open_at = match.end() + head.end() - 1
            close_at = _match_brace(code, open_at)
            if close_at < 0:
                continue
            after = code[close_at + 1:]
            trailing_label = re.match(r"\s*label:\s*\{", after)
            if trailing_label:
                label_open = close_at + 1 + trailing_label.end() - 1
                label_close = _match_brace(code, label_open)
                label = code[label_open:label_close + 1]
                end = label_close
            elif head.group(1) and "action:" in head.group(1):
                label = code[open_at:close_at + 1]
                end = close_at
            else:
                continue  # Button("Title") { action }: titled.
            if "Image(systemName" not in label or SPOKEN.search(label):
                continue
            # The modifier chain: up to the next blank line or the next view.
            tail = code[end + 1:end + 1200]
            stop = re.search(r"\n\s*\n|\n\s*(?:Button|Spacer|Text|Image|HStack|VStack|ZStack|if |ForEach|\})\b",
                             tail)
            tail = tail[: stop.start()] if stop else tail
            yield path, _line(code, match.start()), label, tail


def test_icon_only_buttons_have_an_accessibility_label():
    missing = [f"{p.name}:{n}" for p, n, label, tail in _icon_only_buttons()
               if "accessibilityLabel" not in tail]
    assert not missing, f"icon-only Button without .accessibilityLabel: {missing}"


SMALL_FRAME = re.compile(r"\.frame\(\s*width:\s*(\d+)\s*,\s*height:\s*(\d+)")


MIN_FRAME = re.compile(r"\.frame\(\s*minWidth:\s*(\d+)\s*,\s*minHeight:\s*(\d+)")


def test_icon_only_buttons_are_at_least_44pt():
    """The outermost explicit frame is the hit target: a 32 pt circle drawn
    inside a 44 pt frame is fine; a button whose largest frame is under 44 is
    not. A button with no explicit frame is sized by its style (unchecked)."""
    small = []
    for path, line, label, tail in _icon_only_buttons():
        frames = [min(int(a), int(b)) for a, b in SMALL_FRAME.findall(label + tail)]
        frames += [min(int(a), int(b)) for a, b in MIN_FRAME.findall(label + tail)]
        if frames and max(frames) < 44:
            small.append(f"{path.name}:{line}")
    assert not small, f"icon-only Button with a hit target under 44 pt: {small}"


def test_an_icon_only_button_without_any_frame_is_given_one():
    """A plain-styled SF Symbol button with no frame is as small as its glyph
    (about 20 pt): it must say how large its target is."""
    unsized = []
    for path, line, label, tail in _icon_only_buttons():
        plain = ".buttonStyle(.plain)" in tail or ".buttonStyle(.borderless)" in tail
        if plain and not SMALL_FRAME.search(label + tail) and not MIN_FRAME.search(label + tail):
            unsized.append(f"{path.name}:{line}")
    assert not unsized, f"plain icon-only Button without a 44 pt frame: {unsized}"
