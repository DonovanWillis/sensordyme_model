"""Shared by the sd-bind-v1 / sd-claim-v1 tests (docs/PAIRING_BACKEND_BINDING.md).

* `PhoneBind`: the phone's half of `backend?` / `attest` over a proven PoP
  session, built only from services/ble_pop.py primitives (the Swift client
  mirrors it).
* `build_vectors()`: the deterministic vectors in
  tests/fixtures/sd_bind_claim_vectors.json. Regenerate with
  `python tests/sd_bind_support.py` (TEST KEYS ONLY).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from core import command_auth as a  # noqa: E402
from services import ble_pop as pop  # noqa: E402

FIXTURE = HERE / "fixtures" / "sd_bind_claim_vectors.json"
POP_VECTORS = HERE / "ble_pop_vectors.json"


def canonical(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


class PhoneBind:
    """sd-bind-v1 requests from the phone, numbered 1, 2, 3, ... per session."""

    def __init__(self, keys: pop.SessionKeys) -> None:
        self.keys, self.n = keys, 0

    def message(self, request: dict, iv: bytes | None = None, n: int | None = None) -> bytes:
        if n is None:
            self.n += 1
            n = self.n
        iv = iv or os.urandom(12)
        ct = pop.seal_bind_request(self.keys, {**request, "n": n}, iv)
        return json.dumps({"op": "bind", "iv": pop.b64e(iv), "ct": pop.b64e(ct)}).encode()

    def open(self, raw: bytes) -> dict:
        """The device's answer: the sealed reply (checked to echo n), or the plaintext error."""
        msg = json.loads(raw)
        if msg.get("op") != "bound":
            return msg
        reply = pop.open_bind_response(self.keys, pop._b64d(msg["iv"], 12), pop._b64d(msg["ct"]))
        assert reply is not None, "the reply did not authenticate"
        return reply

    def ask(self, auth, request: dict) -> dict:
        reply = self.open(auth.handle(self.message(request)).encode())
        if reply.get("op") is None:
            assert reply["n"] == self.n, "the device echoed another request's number"
        return reply


# ---------------------------------------------------------------------- vectors
_DEVICE_IKM = "dk_test_vector_0123456789abcdef"  # TEST VALUE ONLY: cloud.device_key
_CHALLENGE = "a3" * 32
_REQUEST_NONCE = "0f" * 16
_BACKEND_ID = "bk_0123456789ab"


def build_vectors() -> dict:
    """Fixed keys, ivs and inputs -> every derived value, for the Swift client."""
    base = json.loads(POP_VECTORS.read_text(encoding="utf-8"))["cases"][0]
    keys = pop.SessionKeys(bytes.fromhex(base["k_mac"]), bytes.fromhex(base["k_enc"]),
                           bytes.fromhex(base["transcript"]))
    device_id = base["device_id"]
    key = a.DeviceKey(_DEVICE_IKM)
    claim_message = f"sd-claim-v1\nattest\n{device_id}\n{key.kid}\n{_CHALLENGE}"
    tag = a.claim_tag(key, device_id, _CHALLENGE)

    def envelope(name, aad_label, plaintext_obj, iv_hex, seal):
        iv = bytes.fromhex(iv_hex)
        ct = seal(keys, plaintext_obj, iv)
        return {"name": name, "aad_label": aad_label.decode(), "aad": (aad_label + keys.transcript).hex(),
                "iv": iv_hex, "plaintext": canonical(plaintext_obj).decode(), "ct": ct.hex(),
                "ct_b64": pop.b64e(ct), "message": {"op": "bind" if b"request" in aad_label else "bound",
                                                     "iv": pop.b64e(iv), "ct": pop.b64e(ct)}}

    attestation = {"t": "attestation", "v": 1, "device_id": device_id, "kid": key.kid,
                   "challenge": _CHALLENGE, "tag": tag, "n": 2}
    backend = {"t": "backend", "v": 1, "device_id": device_id, "kid": key.kid,
               "url": "https://sensordyme-backend.local:8787", "backend_id": _BACKEND_ID,
               "seen_at": 1765400000, "n": 1}
    envelopes = [
        envelope("backend_query", pop.BIND_REQUEST_AAD, {"t": "backend?", "n": 1}, "101112131415161718191a1b",
                 pop.seal_bind_request),
        envelope("backend_reply", pop.BIND_RESPONSE_AAD, backend, "202122232425262728292a2b",
                 pop.seal_bind_response),
        envelope("attest_request", pop.BIND_REQUEST_AAD, {"t": "attest", "challenge": _CHALLENGE, "n": 2},
                 "303132333435363738393a3b", pop.seal_bind_request),
        envelope("attestation_reply", pop.BIND_RESPONSE_AAD, attestation, "404142434445464748494a4b",
                 pop.seal_bind_response),
        envelope("error_reply", pop.BIND_RESPONSE_AAD, {"t": "error", "code": "attest_limit", "n": 5},
                 "505152535455565758595a5b", pop.seal_bind_response),
    ]
    backend_auth = a.sign_backend_id(key, request_nonce=_REQUEST_NONCE, backend_id=_BACKEND_ID)
    return {
        "contract": "sd-bind-v1 / sd-claim-v1 (docs/PAIRING_BACKEND_BINDING.md)",
        "note": ("TEST VALUES ONLY. device_ikm = cloud.device_key (HKDF ikm, UTF-8); claim_hmac_k = claim_key; "
                 "command_hmac_k = the sd-auth-v1 command-mac key. Session keys are case 'basic' of "
                 "tests/ble_pop_vectors.json."),
        "session": {"source": "tests/ble_pop_vectors.json#basic", "device_id": device_id, "k_enc": keys.enc.hex(),
                    "transcript": keys.transcript.hex()},
        "claim": {
            "device_ikm": _DEVICE_IKM, "device_ikm_utf8_hex": _DEVICE_IKM.encode().hex(),
            "hkdf_salt": "sensordyme/sd-auth-v1", "kid": key.kid,
            "claim_hmac_k": key._claim.hex(), "challenge": _CHALLENGE, "message": claim_message, "tag": tag,
        },
        "envelopes": envelopes,
        "backend_auth": {"device_ikm": _DEVICE_IKM, "command_hmac_k": key._command.hex(),
                         "request_nonce": _REQUEST_NONCE, "backend_id": _BACKEND_ID,
                         "message": f"sd-bind-v1\nbackend\n{key.kid}\n{_REQUEST_NONCE}\n{_BACKEND_ID}",
                         "backend_auth": backend_auth},
    }


if __name__ == "__main__":
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(build_vectors(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {FIXTURE.relative_to(HERE.parent)}")
