"""The app must never be offered a preset setting value the device's role refuses.

presets.yaml lets driver_safety sliders go to 4.0 s (right for a general
device), while the driver_safety ROLE caps them at the shipped defaults
("presets may make them stricter, never looser"). The app read only the
global catalog, so on a driver device it offered 3.7 s and the device refused
it (QA D3, found by UI test23, 2026-12-11). /v1/devices/{id}/presets now
carries `setting_limits` from the role's floors so the app can narrow ranges.
"""

from pathlib import Path

import pytest
import yaml

pytest.importorskip("fastapi")

from cloud.app import _role_setting_limits
from core.roles import ROLES

PRESETS = yaml.safe_load((Path(__file__).resolve().parent.parent / "presets.yaml").read_text())["presets"]


def test_driver_role_limits_cover_every_floored_slider_that_is_wider():
    limits = _role_setting_limits(ROLES["driver_safety"], PRESETS["driver_safety"])
    assert limits["drowsy_seconds"] == {"max": 2.0}
    assert limits["phone_use_seconds"] == {"max": 2.0}
    assert limits["distraction_seconds"] == {"max": 3.0}
    assert limits["eyes_down_seconds"] == {"max": 2.5}
    # Every catalog slider wider than the role allows has a limit for the app.
    for setting in PRESETS["driver_safety"]["settings"]:
        floor = next((f for f in ROLES["driver_safety"].parameter_floors if f.key == setting["key"]), None)
        if floor is not None and floor.max is not None and float(setting.get("max", 0)) > floor.max:
            assert limits[setting["key"]]["max"] == floor.max


def test_a_role_without_floors_gets_no_limits():
    assert _role_setting_limits(ROLES["general"], PRESETS["driver_safety"]) == {}
    assert _role_setting_limits(None, PRESETS["driver_safety"]) == {}


def test_catalog_defaults_respect_every_role_floor():
    # The default the app pre-selects must itself be acceptable on that role.
    for role in ROLES.values():
        floors = {f.key: f for f in role.parameter_floors}
        for preset_name in role.allowed_presets or ():
            for setting in (PRESETS.get(preset_name) or {}).get("settings") or ():
                floor = floors.get(setting.get("key"))
                if floor is not None and setting.get("type") == "number":
                    assert floor.violation(float(setting["default"])) is None, (role.name, setting["key"])
