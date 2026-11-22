"""The preset command contract (core/presets.py): one length limit, minimal
encoding, and one parser for "mode:variant@key=value,...".

The regression behind it: the app sent every setting, defaults included, and the
backend wrote them all into the preset name. driver_safety came to 154 characters
(166 with a variant), more than the uplink's 128-character text limit. The device
dropped the command without reporting it, and the backend re-sent it for ever.
"""

from __future__ import annotations

import itertools

import pytest

from core import presets as cp

PRESETS = cp.load_presets()


def _all_heads():
    for base, preset in PRESETS.items():
        yield base, None, preset
        for variant in (preset or {}).get("variants") or {}:
            yield base, variant, preset


def _head(base, variant):
    return f"{base}:{variant}" if variant else base


def _longest_values(preset):
    """Every setting at the legal value whose text is longest (brute force)."""
    values = {}
    for key, s in cp.settings_schema(preset).items():
        if s.type == "bool":
            candidates = [True, False]
        elif s.type == "enum":
            candidates = list(s.options)
        else:
            count = round((s.max - s.min) / s.step)
            candidates = [s.coerce(round(s.min + k * s.step, 9)) for k in range(count + 1)]
        values[key] = max(candidates, key=lambda v: len(cp._format(v)))
    return values


# ---------------------------------------------------------------------- the limit
def test_limit_is_one_shared_constant_above_the_old_uplink_text_cap():
    # Anything at or below the old 128 would reproduce the driver_safety drop.
    assert cp.MAX_PRESET_COMMAND_LEN >= 256


@pytest.mark.parametrize("base", sorted(PRESETS))
def test_worst_case_command_fits_the_limit(base):
    assert cp.max_encoded_length(base) <= cp.MAX_PRESET_COMMAND_LEN


@pytest.mark.parametrize(("base", "variant", "preset"), list(_all_heads()))
def test_every_setting_at_its_longest_value_fits_and_matches_the_bound(base, variant, preset):
    values = _longest_values(preset)
    name = cp.encode_settings(_head(base, variant), values)
    assert len(name) <= cp.max_encoded_length(base) <= cp.MAX_PRESET_COMMAND_LEN
    # The name must still be one the device applies.
    canonical, _preset, overrides = cp.preset_overrides(name, PRESETS)
    assert canonical == name
    for key, value in values.items():
        assert overrides[key] == value


def test_bound_is_exact_for_the_longest_variant():
    # max_encoded_length is reached, not just an upper bound, when every value has
    # a reachable longest text.
    for base, preset in PRESETS.items():
        if not cp.settings_schema(preset):
            continue
        variants = list(preset.get("variants") or {})
        longest_head = max([base, *(f"{base}:{v}" for v in variants)], key=len)
        name = cp.encode_settings(longest_head, _longest_values(preset))
        assert len(name) == cp.max_encoded_length(base), base


def test_driver_safety_full_defaults_were_over_128_and_minimal_is_bare():
    """The production case: every default sent, as the app's settings form does."""
    preset = PRESETS["driver_safety"]
    full = {k: s.default for k, s in cp.settings_schema(preset).items()}
    assert len(cp.encode_settings("driver_safety", full)) > 128
    assert cp.encode_settings_minimal("driver_safety", full, PRESETS) == "driver_safety"


def test_max_encoded_length_for_a_preset_without_settings_is_its_longest_name():
    preset = {"variants": {"a": {}, "longer": {}}}
    assert cp.max_encoded_length("m", preset) == len("m:longer")
    assert cp.max_encoded_length("m", {}) == 1


def test_max_encoded_length_unknown_preset_raises():
    with pytest.raises(cp.PresetError):
        cp.max_encoded_length("no_such_mode_x")


def test_max_value_text_without_a_step_covers_any_float():
    s = cp.Setting(key="x", title="x", type="number", default=0.5, min=0.0, max=1.0)
    assert cp._max_value_text(s) >= len(cp._format(0.123456789))
    neg = cp.Setting(key="x", title="x", type="number", default=0.0, min=-1.0, max=1.0)
    assert cp._max_value_text(neg) >= len(cp._format(-0.000123456789))


# ---------------------------------------------------------------------- minimal encoding
@pytest.mark.parametrize(("base", "variant", "preset"), list(_all_heads()))
def test_minimal_encoding_of_the_effective_defaults_is_the_bare_name(base, variant, preset):
    head = _head(base, variant)
    defaults = cp.effective_settings(preset, variant)
    assert cp.encode_settings_minimal(head, defaults, PRESETS) == head
    # And the bare name runs the same values the full form asked for.
    _canonical, _preset, overrides = cp.preset_overrides(head, PRESETS)
    variant_overrides = ((preset.get("variants") or {}).get(variant) or {}).get("overrides") or {} if variant else {}
    for key in variant_overrides:
        if key in defaults:
            assert overrides[key] == defaults[key]


def test_minimal_encoding_keeps_only_changed_values():
    full = cp.effective_settings(PRESETS["driver_safety"])
    full["drowsy_seconds"] = 1.5
    full["enable_hands"] = not full["enable_hands"]
    name = cp.encode_settings_minimal("driver_safety", full, PRESETS)
    assert name == cp.encode_settings("driver_safety", {
        "drowsy_seconds": 1.5, "enable_hands": full["enable_hands"]})
    assert cp.parse_settings(name, PRESETS) == {"drowsy_seconds": 1.5, "enable_hands": full["enable_hands"]}


def test_minimal_encoding_keeps_a_schema_default_the_variant_overrides():
    """Dropping it would hand the setting back to the variant's value."""
    preset = PRESETS["driver_safety"]
    schema = cp.settings_schema(preset)
    found = False
    for variant, body in (preset.get("variants") or {}).items():
        for key, value in ((body or {}).get("overrides") or {}).items():
            if key in schema and not cp._same_value(value, schema[key].default):
                found = True
                name = cp.encode_settings_minimal(f"driver_safety:{variant}", {key: schema[key].default}, PRESETS)
                assert cp.parse_settings(name, PRESETS) == {key: schema[key].default}
    assert found, "no driver_safety variant overrides a setting; pick another fixture"


def test_minimal_encoding_does_not_treat_bool_and_number_as_equal():
    preset = {"settings": [
        {"key": "flag", "title": "F", "type": "bool", "default": True},
        {"key": "n", "title": "N", "type": "number", "default": 1, "min": 0, "max": 2, "step": 1},
    ]}
    presets = {"m": preset}
    assert cp.encode_settings_minimal("m", {"flag": 1, "n": True}, presets) == "m@flag=1,n=true"
    assert cp.encode_settings_minimal("m", {"flag": True, "n": 1.0}, presets) == "m"


def test_minimal_encoding_keeps_unknown_keys_so_validation_still_refuses_them():
    name = cp.encode_settings_minimal("driver_safety", {"not_a_setting": 1}, PRESETS)
    assert name == "driver_safety@not_a_setting=1"
    with pytest.raises(cp.PresetError):
        cp.parse_settings(name, PRESETS)


def test_minimal_encoding_of_unknown_preset_or_variant_is_the_plain_encoding():
    assert cp.encode_settings_minimal("nope", {"a": 1}, PRESETS) == "nope@a=1"
    assert cp.encode_settings_minimal("driver_safety:nope", {"drowsy_seconds": 2.0}, PRESETS) == \
        "driver_safety:nope@drowsy_seconds=2"


def test_minimal_encoding_strips_an_existing_suffix_and_handles_empty():
    assert cp.encode_settings_minimal("driver_safety@drowsy_seconds=1.5", None, PRESETS) == "driver_safety"
    assert cp.encode_settings_minimal("driver_safety@drowsy_seconds=1.5", {}, PRESETS) == "driver_safety"


# ---------------------------------------------------------------------- the parser
@pytest.mark.parametrize(("name", "expected"), [
    ("x", ("x", None, {})),
    ("x:v", ("x", "v", {})),
    ("x@k=v", ("x", None, {"k": "v"})),
    ("x:v@k=v", ("x", "v", {"k": "v"})),
    ("x:v@a=1,b=true", ("x", "v", {"a": "1", "b": "true"})),
])
def test_parse_preset_name(name, expected):
    assert cp.parse_preset_name(name) == expected


@pytest.mark.parametrize("name", ["x", "x:v", "x@k=v", "x:v@k=v"])
def test_parse_round_trip(name):
    base, variant, settings = cp.parse_preset_name(name)
    head = f"{base}:{variant}" if variant is not None else base
    assert cp.encode_settings(head, settings) == name


def test_parse_settings_without_variant_gives_the_base_the_dashboard_needs():
    """core/dashboard.py used name.partition(':')[0], which kept '@...' on the base."""
    base, variant, _ = cp.parse_preset_name("driver_safety@drowsy_seconds=1.5")
    assert base == "driver_safety" and variant is None and base in PRESETS


@pytest.mark.parametrize("name", ["x@", "x@k", "x@k=", "x@K=1", "x@k=1,k=2", "x:v@=1"])
def test_parse_rejects_malformed_suffix(name):
    with pytest.raises(cp.PresetError):
        cp.parse_preset_name(name)


def test_parse_empty_name():
    assert cp.parse_preset_name("") == ("", None, {})


def test_parse_agrees_with_preset_overrides_for_every_catalogue_name():
    for (base, variant, preset), with_settings in itertools.product(_all_heads(), (False, True)):
        head = _head(base, variant)
        values = _longest_values(preset) if with_settings else {}
        name = cp.encode_settings(head, values)
        parsed_base, parsed_variant, raw = cp.parse_preset_name(name)
        assert (parsed_base, parsed_variant) == (base, variant)
        assert set(raw) == set(values)
        assert cp.parse_settings(name, PRESETS) == values
