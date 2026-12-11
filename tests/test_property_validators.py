"""Property tests for pure validators and parsers.

Generated inputs against invariants that example tests can only sample:

  * core/taxonomy.py: `find` / `supported_ids` agree with the table for any
    mode or id, including ones that do not exist;
  * core/config_schema.py: `validate` is total (any YAML-shaped value gives
    (errors, warnings), never an exception), and an unknown top-level section
    only ever adds a warning; `parse_yolo_extra_classes` either refuses with
    ValueError or returns a mapping that keeps every stated rule;
  * core/local_auth.py (sd-local-v1) and core/command_auth.py (sd-auth-v1):
    header parsers refuse junk with their own error type only, valid headers
    round-trip, and a signed command verifies exactly when nothing bound to it
    changed.
"""

from __future__ import annotations

import json
import string
from pathlib import Path

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from core import command_auth as ca
from core import config_schema, taxonomy
from core import local_auth as la

FAST = settings(max_examples=150, deadline=500, database=None)

# ------------------------------------------------------------------ taxonomy
_MODES = sorted(taxonomy.TAXONOMY)


@FAST
@given(st.one_of(st.sampled_from(_MODES), st.text(max_size=20)), st.text(max_size=30))
def test_find_returns_the_tables_entry_or_none(mode, detection_id):
    entries = {d.id: d for d in taxonomy.TAXONOMY.get(mode, [])}
    assert taxonomy.find(mode, detection_id) == entries.get(detection_id)


@FAST
@given(st.sampled_from(_MODES))
def test_every_listed_id_is_found_and_supported_ids_are_exactly_the_runnable_ones(mode):
    for det in taxonomy.TAXONOMY[mode]:
        assert taxonomy.find(mode, det.id) is det
    runnable = [d.id for d in taxonomy.TAXONOMY[mode] if d.support in (taxonomy.SUPPORTED, taxonomy.PARTIAL)]
    assert taxonomy.supported_ids(mode) == runnable


@FAST
@given(st.text(max_size=20).filter(lambda m: m not in taxonomy.TAXONOMY))
def test_an_unknown_mode_supports_nothing(mode):
    assert taxonomy.supported_ids(mode) == []


def test_the_table_is_internally_honest():
    """Not generated, but the invariant every property above relies on."""
    levels = {taxonomy.SUPPORTED, taxonomy.PARTIAL, taxonomy.PLANNED, taxonomy.UNSUPPORTED}
    for mode, detections in taxonomy.TAXONOMY.items():
        ids = [d.id for d in detections]
        assert len(ids) == len(set(ids)), mode
        for d in detections:
            assert d.support in levels, (mode, d.id)
            if d.support in (taxonomy.PLANNED, taxonomy.UNSUPPORTED):
                assert d.requires, (mode, d.id)
            if d.support == taxonomy.PARTIAL:
                assert d.caveat, (mode, d.id)
    assert all(d.support == taxonomy.UNSUPPORTED and d.requires for d in taxonomy.REFUSALS.values())


# ------------------------------------------------------------------ config validation
_scalars = st.one_of(st.none(), st.booleans(), st.integers(-10**6, 10**6),
                     st.floats(allow_nan=True, allow_infinity=True), st.text(max_size=12))
_yamlish = st.recursive(_scalars, lambda inner: st.one_of(
    st.lists(inner, max_size=4), st.dictionaries(st.text(max_size=12), inner, max_size=4)), max_leaves=20)
_KNOWN = sorted(config_schema._KNOWN_TOP_LEVEL)


@FAST
@given(st.one_of(_yamlish, st.dictionaries(st.sampled_from(_KNOWN), _yamlish, max_size=8)))
def test_validate_is_total(config):
    errors, warnings = config_schema.validate(config)
    assert isinstance(errors, list) and all(isinstance(e, str) for e in errors)
    assert isinstance(warnings, list) and all(isinstance(w, str) for w in warnings)
    if not isinstance(config, dict):
        assert errors


@pytest.fixture(scope="module")
def shipped_config():
    yaml = pytest.importorskip("yaml")
    with open(Path(__file__).resolve().parent.parent / "config.yaml") as fh:
        return yaml.safe_load(fh)


@FAST
@given(key=st.text(min_size=1, max_size=20).filter(lambda k: k not in config_schema._KNOWN_TOP_LEVEL),
       value=_yamlish)
def test_an_unknown_section_only_adds_a_warning(shipped_config, key, value):
    base_errors, base_warnings = config_schema.validate(shipped_config)
    errors, warnings = config_schema.validate({**shipped_config, key: value})
    assert errors == base_errors
    assert sorted(warnings) == sorted([*base_warnings, f"unknown top-level section '{key}:' (typo?)"])


@FAST
@given(st.one_of(_yamlish, st.dictionaries(st.one_of(st.integers(-5, 200), st.text(max_size=4), st.booleans()),
                                           st.one_of(st.text(max_size=8), _scalars), max_size=5)))
def test_yolo_extra_classes_refuse_or_keep_every_rule(value):
    from core.accel import COCO_NAMES

    try:
        parsed = config_schema.parse_yolo_extra_classes(value)
    except ValueError:
        return
    assert list(parsed) == sorted(parsed)
    assert all(isinstance(c, int) and not isinstance(c, bool) and c >= 80 for c in parsed)
    names = list(parsed.values())
    assert all(isinstance(n, str) and n and n == n.strip() for n in names)
    assert len(names) == len(set(names))
    assert not set(names) & set(COCO_NAMES.values())


@FAST
@given(st.dictionaries(st.integers(80, 400), st.text(string.ascii_lowercase, min_size=3, max_size=10).map(
    lambda n: f"x_{n}"), max_size=5, min_size=1), st.booleans())
def test_valid_extra_classes_round_trip_from_yaml_or_json_keys(mapping, as_strings):
    assume(len(set(mapping.values())) == len(mapping))
    raw = {(str(k) if as_strings else k): v for k, v in mapping.items()}
    assert config_schema.parse_yolo_extra_classes(raw) == dict(sorted(mapping.items()))


# ------------------------------------------------------------------ sd-local-v1 headers
@FAST
@given(st.binary(max_size=128))
def test_b64u_round_trips(data):
    encoded = la.b64u(data)
    assert "=" not in encoded and all(c in string.ascii_letters + string.digits + "-_" for c in encoded)
    if data:
        assert la.b64u_decode(encoded) == data
        assert la.b64u_decode(encoded, len(data)) == data
        assert la.b64u_decode(encoded, len(data) + 1) is None


@FAST
@given(st.one_of(st.text(max_size=200), _scalars, st.binary(max_size=40)))
def test_local_header_parser_refuses_junk_with_its_own_error_only(value):
    try:
        client, challenge, sig = la.parse_header(value)
    except la.LocalAuthError:
        return
    assert len(client) == 16 and len(challenge) == 32 and len(sig) == 64


_hex = lambda n: st.text("0123456789abcdef", min_size=n, max_size=n)  # noqa: E731


@FAST
@given(_hex(16), _hex(32), st.binary(min_size=64, max_size=64))
def test_a_local_header_round_trips(client, challenge, signature):
    assert la.parse_header(la.format_header(client, challenge, signature)) == (client, challenge, signature)


# ------------------------------------------------------------------ sd-auth-v1 requests and commands
KEY = ca.DeviceKey("dk_" + "7f" * 24)
DEVICE = "SD-0A1B2C3D"


@FAST
@given(st.one_of(st.text(max_size=200), st.none()))
def test_request_header_parser_refuses_junk_with_its_own_error_only(value):
    try:
        parsed = ca.parse_request_header(value)
    except ca.AuthError:
        return
    assert len(parsed.kid) == 16 and len(parsed.nonce) == 32


@FAST
@given(st.sampled_from(["GET", "POST", "DELETE"]), st.from_regex(r"/[a-z0-9/_.-]{0,40}", fullmatch=True),
       st.binary(max_size=200), _hex(32), st.integers(0, 2_000_000_000))
def test_a_signed_request_parses_and_verifies_once(method, path, body, nonce, ts):
    header = ca.sign_request(KEY, method, path, body, nonce=nonce, issued_at=ts)
    parsed = ca.parse_request_header(header)
    nonces = ca.NonceCache()
    assert ca.verify_request(ca.Keyring(KEY), parsed, method, path, body, nonces=nonces, now=ts) is KEY
    with pytest.raises(ca.AuthError):
        ca.verify_request(ca.Keyring(KEY), parsed, method, path, body, nonces=nonces, now=ts)
    with pytest.raises(ca.AuthError):
        ca.verify_request(ca.Keyring(KEY), parsed, method, path, body + b"x", nonces=ca.NonceCache(), now=ts)


_json = st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(-10**9, 10**9), st.text(max_size=10),
              st.floats(allow_nan=False, allow_infinity=False)),
    lambda inner: st.one_of(st.lists(inner, max_size=3), st.dictionaries(st.text(max_size=6), inner, max_size=3)),
    max_leaves=12)
_commands = st.dictionaries(st.from_regex(r"set_[a-z_]{1,12}", fullmatch=True), _json, min_size=1, max_size=4)


@FAST
@given(_commands, _hex(32))
def test_a_signed_command_verifies_after_any_transport_reformatting(command, request_nonce):
    envelope = ca.sign_command(KEY, command, device=DEVICE, request_nonce=request_nonce, issued_at=1_800_000_000)
    reformatted = json.loads(json.dumps(command, indent=2, sort_keys=False))
    assert ca.verify_command(ca.Keyring(KEY), reformatted, envelope, devices={DEVICE},
                             request_nonce=request_nonce) == envelope


@FAST
@given(_commands, _hex(32), st.data())
def test_any_change_to_a_signed_command_is_refused(command, request_nonce, data):
    envelope = ca.sign_command(KEY, command, device=DEVICE, request_nonce=request_nonce, issued_at=1_800_000_000)
    key = data.draw(st.sampled_from(sorted(command)))
    replacement = data.draw(_json)
    assume(ca.canonical_json(replacement) != ca.canonical_json(command[key]))
    tampered = {**command, key: replacement}
    with pytest.raises(ca.AuthError) as exc:
        ca.verify_command(ca.Keyring(KEY), tampered, envelope, devices={DEVICE}, request_nonce=request_nonce)
    assert exc.value.reason == "body_mismatch"
    extra = data.draw(st.from_regex(r"set_[a-z_]{1,12}", fullmatch=True).filter(lambda k: k not in command))
    with pytest.raises(ca.AuthError) as exc:
        ca.verify_command(ca.Keyring(KEY), {**command, extra: 1}, envelope, devices={DEVICE},
                          request_nonce=request_nonce)
    assert exc.value.reason == "type_mismatch"
