"""Guard: the live picture never carries a red alert treatment.

Detections reach the person as notifications and Recent Activity entries; the
video a product mode draws (annotate) and the runtime streams must not turn
red or say "ALERT". Source-level, so a reintroduction anywhere in these
drawing paths fails here even if no test happens to trigger that state.
"""

import inspect
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import services.runtime as runtime_module

RED_BGR = re.compile(r"\(\s*0\s*,\s*0\s*,\s*(1[5-9]\d|2\d\d)\s*\)")


def _product_annotators() -> list[Callable[..., Any]]:
    from modules.baby_monitoring import BabyMonitoringModule
    from modules.driver_attention import DriverAttentionModule
    from modules.occupancy import OccupancyModule

    return [
        BabyMonitoringModule.annotate,
        DriverAttentionModule.annotate,
        vars(DriverAttentionModule)["_draw_risk_bar"],  # drawn by annotate() on every frame
        OccupancyModule.annotate,
    ]


def test_runtime_has_no_alert_overlay():
    source = inspect.getsource(runtime_module)
    assert "_apply_alert_overlay" not in source
    assert "_flash_until" not in source
    assert "addWeighted" not in source


@pytest.mark.parametrize("annotate", _product_annotators(), ids=lambda f: f.__qualname__)
def test_product_overlays_are_never_red_and_never_say_alert(annotate):
    source = inspect.getsource(annotate)
    assert not RED_BGR.search(source), "red drawn on the live video"
    drawn_text = re.findall(r"[\"']([^\"'\n]*)[\"']", source)
    assert not [t for t in drawn_text if "alert" in t.lower()], "ALERT text drawn on the live video"


def test_dashboard_page_draws_no_alert_pill_or_flash_over_the_video():
    """The web dashboard's video card carries no pulsing ALERT pill and no red
    flash. /api/state still reports alert_active and flash_active (see
    test_dashboard.py); the page simply does not paint them over the picture."""
    from core import dashboard

    page = dashboard._PAGE
    assert "flashOverlay" not in page and "flash-overlay" not in page
    assert "@keyframes pulse" not in page
    assert '"ALERT"' not in page
    assert 'id="pill"' not in page


IOS_SOURCES = Path(__file__).resolve().parent.parent / "ios" / "Sources"


def _swift_block(file: str, start: str, end: str) -> str:
    """The Swift source from `start` up to the first `end` after it."""
    source = (IOS_SOURCES / file).read_text(encoding="utf-8")
    begin = source.index(start)
    return source[begin:source.index(end, begin)]


@pytest.mark.parametrize(
    ("file", "start", "end"),
    [
        # The inline camera's border: a device failure may be red, an alert never.
        ("CameraViews.swift", "private var frameColor: Color {", "\n    }\n"),
        # The legacy feed card (zone editor) and the boxes / chrome drawn over
        # the live picture by the AI view.
        ("FeedViews.swift", "struct FeedCard: View {", "\n}\n"),
        ("AIViewOverlay.swift", "static func make(_ d: LiveOverlay.Detection", "\n    }\n"),
        ("AIViewOverlay.swift", "struct AIViewChrome: View {", "\n}\n"),
        # Presentation Mode's picture and what is drawn on it. Its alert banner
        # lives in the side panel, beside the picture, and is not checked here.
        ("PresentationMode.swift", "private var video: some View {", "\n    }\n"),
    ],
    ids=["CameraViewport.frameColor", "FeedCard", "AIBoxStyle.make", "AIViewChrome", "PresentationMode.video"],
)
def test_ios_live_camera_paths_draw_no_red_for_an_alert(file, start, end):
    block = _swift_block(file, start, end)
    if start.startswith("private var frameColor"):
        assert ".alert" not in block, "the camera border still reacts to an alert"
    else:
        assert "SD.Colors.danger" not in block, f"red drawn over the live picture in {file}"
