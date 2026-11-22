"""Each mode's definition has one source: presets.yaml.

Driver Safety used to declare no `alert_types`, so the device alerted on a
hand-kept copy in main.py (ALERT_EVENT_TYPES_PI) that nothing tied to the
catalogue. These tests pin that main.py now derives it from presets.yaml, that
every preset declares its alert set, and that the app's offline catalog
mirrors presets.yaml (names, variants and variant titles) rather than adding
anything of its own.
"""

import re
from pathlib import Path

import yaml

import main
from core.behavior.experimental import EXPERIMENTAL_ALERT_TYPES
from core.presets import load_presets

REPO_ROOT = Path(__file__).resolve().parent.parent
SWIFT_CATALOG = REPO_ROOT / "ios" / "Sources" / "Models.swift"

# What the pi profile alerted on before the set moved into presets.yaml, minus
# `fall`, which driver_attention never emits (asserted below). Written out once
# here, in a test, so a change to the driver alert set is a visible decision.
HISTORICAL_DRIVER_SET = {
    "drowsiness", "distraction", "fatigue_warning", "frequent_glancing", "eyes_down",
    "eyes_up", "phone_use", "attention_lost", "elevated_risk", "high_risk",
    "erratic_hand_movement",
}


def test_every_preset_declares_its_alert_types():
    missing = [name for name, preset in load_presets().items() if not preset.get("alert_types")]
    assert not missing, f"presets with no alert_types fall back to a second source: {missing}"


def test_pi_alert_set_is_derived_from_driver_safety():
    declared = set(load_presets()["driver_safety"]["alert_types"])
    assert declared == main.ALERT_EVENT_TYPES_PI
    assert main.ALERT_EVENT_TYPES_PI == HISTORICAL_DRIVER_SET


def test_main_holds_no_literal_copy_of_the_driver_set():
    source = (REPO_ROOT / "main.py").read_text()
    block = re.search(r"^ALERT_EVENT_TYPES_PI\s*=\s*(.+)$", source, re.MULTILINE)
    assert block is not None
    assert "{" not in block.group(1), "ALERT_EVENT_TYPES_PI must be read from presets.yaml"


def test_alert_types_for_uses_the_preset_for_driver_attention():
    preset = load_presets()["driver_safety"]
    assert main.alert_types_for("driver_attention", preset) == HISTORICAL_DRIVER_SET
    # No preset in force: the same set, not a different hand-kept one.
    assert main.alert_types_for("driver_attention") == HISTORICAL_DRIVER_SET


def test_dropping_fall_changes_nothing_for_the_driver_module():
    source = (REPO_ROOT / "modules" / "driver_attention.py").read_text()
    assert not re.search(r"""["']fall["']""", source), "driver_attention emits fall; list it again"


def test_experimental_families_stay_gated_not_removed():
    driver = set(load_presets()["driver_safety"]["alert_types"])
    assert driver >= EXPERIMENTAL_ALERT_TYPES, "the owner opt-in needs them to reach AlertManager"
    manager = main.build_alert_manager({"sinks": []}, is_pi=False)
    assert not any(manager.permits(t) for t in EXPERIMENTAL_ALERT_TYPES)


def test_every_driver_alert_type_has_a_tone_or_is_experimental():
    """An alert type with no tone in config.yaml would silently default."""
    alerts = yaml.safe_load((REPO_ROOT / "config.yaml").read_text())["alerts"]
    toned = set(alerts["loud_types"]) | set(alerts["soft_types"])
    driver = set(load_presets()["driver_safety"]["alert_types"])
    assert sorted(driver - toned - EXPERIMENTAL_ALERT_TYPES) == []


def _swift_catalog() -> dict[str, dict[str, str]]:
    text = SWIFT_CATALOG.read_text()
    start = text.index("static let catalog: [Preset]")
    body = text[start:text.index("\n    ]", start)]
    catalog: dict[str, dict[str, str]] = {}
    current = None
    for line in body.splitlines():
        preset = re.search(r'Preset\(name: "([a-z_]+)"', line)
        if preset:
            current = preset.group(1)
            catalog[current] = {}
        for name, title in re.findall(r'\.init\(name: "([a-z_]+)", title: "([^"]+)"\)', line):
            if current:
                catalog[current][name] = title
    return catalog


def test_swift_catalog_mirrors_presets_yaml_exactly():
    presets = load_presets()
    app = _swift_catalog()
    assert list(app) and set(app) == set(presets)
    for name, variants in app.items():
        expected = {k: str(v.get("title")) for k, v in (presets[name].get("variants") or {}).items()}
        assert variants == expected, f"{name}: app {variants} != presets.yaml {expected}"


def test_swift_catalog_carries_no_alert_or_settings_data():
    text = SWIFT_CATALOG.read_text()
    start = text.index("static let catalog: [Preset]")
    body = text[start:text.index("\n    ]", start)]
    for word in ("alert", "setting", "validat"):
        assert word not in body.lower(), f"the offline catalog must not define {word}"
