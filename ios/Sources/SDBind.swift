import CryptoKit
import Foundation

/// The phone's half of `sd-bind-v1` / `sd-claim-v1` (docs/PAIRING_BACKEND_BINDING.md
/// §4): inside a proven Bluetooth PoP session, ask the device which backend it
/// reports to (`backend?`), and have it vouch with its device key that this
/// account may own it (`attest`).
///
/// Wire framing (§4.3), on the PoP auth characteristic:
///
///     phone  -> {"op":"bind","iv":b64(12),"ct":b64(AES-GCM(K_enc, iv, P, aad="sd-bind-v1|request"||T))}
///     device -> {"op":"bound","iv","ct"}   aad = "sd-bind-v1|response"||T
///
/// `P` is canonical JSON with a per-session counter `n` that the device echoes.
/// Pure logic (CryptoKit + Foundation): BLEPoPFlow carries the bytes, and
/// ios/Tests/SDBindTests.swift checks it against the backend's vectors
/// (ios/Tests/fixtures/sd_bind_claim_vectors.json).
enum SDBind {
    static let requestAAD = Data("sd-bind-v1|request".utf8)
    static let responseAAD = Data("sd-bind-v1|response".utf8)
    static let hkdfSalt = Data("sensordyme/sd-auth-v1".utf8)

    /// The §4.1 answer: where the device reports, and which backend that is.
    struct BackendInfo: Equatable, Sendable {
        let deviceID: String
        let kid: String
        /// nil: a local-only device (no cloud uplink configured).
        let url: String?
        /// nil: configured but never confirmed (the device has not reached it yet).
        let backendID: String?
        let seenAt: Int?
    }

    /// The §4.2 answer: the device's tag over a backend challenge.
    struct Attestation: Equatable, Sendable {
        let deviceID: String
        let kid: String
        let challenge: String
        let tag: String
    }

    enum Reply: Equatable, Sendable {
        case backend(BackendInfo)
        case attestation(Attestation)
    }

    enum Failure: Error, Equatable, Sendable {
        /// An older device (unknown op), or one whose session is not proven any
        /// more. The app falls back to the typed claim code.
        case unsupported
        /// The device answered with an encrypted error code (§4.3).
        case refused(String)
        /// The reply did not authenticate, or is not for this request.
        case notAuthentic
        case malformed
        /// No answer in time.
        case timedOut
    }

    // MARK: - Requests

    static func backendQuery(n: Int) -> [String: Any] { ["n": n, "t": "backend?"] }

    /// nil when `challenge` is not 64 lowercase hex (the device would refuse it).
    static func attestRequest(n: Int, challenge: String) -> [String: Any]? {
        guard isHex(challenge, length: 64) else { return nil }
        return ["challenge": challenge, "n": n, "t": "attest"]
    }

    /// `json.dumps(obj, sort_keys=True, separators=(",",":"), ensure_ascii=False)`.
    static func canonical(_ object: [String: Any]) -> Data {
        (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .withoutEscapingSlashes]))
            ?? Data("{}".utf8)
    }

    /// The `bind` message for `payload`, sealed to this proven session.
    static func seal(_ payload: [String: Any], enc: SymmetricKey, transcript: Data, iv: Data) throws -> Data {
        let box = try AES.GCM.seal(canonical(payload), using: enc, nonce: AES.GCM.Nonce(data: iv),
                                   authenticating: requestAAD + transcript)
        let message: [String: Any] = ["op": "bind", "iv": iv.base64EncodedString(),
                                      "ct": (box.ciphertext + box.tag).base64EncodedString()]
        return (try? JSONSerialization.data(withJSONObject: message, options: [.sortedKeys])) ?? Data("{}".utf8)
    }

    // MARK: - Replies

    /// Open the device's answer to request number `n`.
    ///
    /// `challenge` is the one sent with an `attest` (the reply must echo it);
    /// nil for `backend?`. `deviceID` is the id proven in this session: an
    /// answer about another device is not authentic.
    static func open(_ wire: Data, enc: SymmetricKey, transcript: Data, n: Int, deviceID: String,
                     challenge: String? = nil) -> Result<Reply, Failure> {
        guard let msg = (try? JSONSerialization.jsonObject(with: wire)) as? [String: Any] else { return .failure(.malformed) }
        switch msg["op"] as? String {
        case "error":
            // Plaintext: not_proven, or malformed (an older device's "unknown op",
            // or a ct that did not authenticate). Neither is worth retrying here.
            return .failure(.unsupported)
        case "bound":
            break
        default:
            return .failure(.malformed)
        }
        guard let iv = (msg["iv"] as? String).flatMap({ Data(base64Encoded: $0) }), iv.count == 12,
              let ct = (msg["ct"] as? String).flatMap({ Data(base64Encoded: $0) }), ct.count > 16,
              let nonce = try? AES.GCM.Nonce(data: iv),
              let box = try? AES.GCM.SealedBox(nonce: nonce, ciphertext: ct.prefix(ct.count - 16), tag: ct.suffix(16)),
              let plaintext = try? AES.GCM.open(box, using: enc, authenticating: responseAAD + transcript)
        else { return .failure(.notAuthentic) }
        guard let reply = (try? JSONSerialization.jsonObject(with: plaintext)) as? [String: Any] else {
            return .failure(.malformed)
        }
        // The echoed counter ties the answer to THIS request: an older answer
        // replayed on the link is not one.
        guard (reply["n"] as? Int) == n else { return .failure(.notAuthentic) }
        switch reply["t"] as? String {
        case "error":
            return .failure(.refused(reply["code"] as? String ?? "unknown"))
        case "backend":
            guard reply["v"] as? Int == 1, let id = reply["device_id"] as? String, id == deviceID,
                  let kid = reply["kid"] as? String, isHex(kid, length: 16)
            else { return .failure(.malformed) }
            return .success(.backend(BackendInfo(deviceID: id, kid: kid, url: nonEmpty(reply["url"]),
                                                 backendID: nonEmpty(reply["backend_id"]),
                                                 seenAt: reply["seen_at"] as? Int)))
        case "attestation":
            guard reply["v"] as? Int == 1, let id = reply["device_id"] as? String, id == deviceID,
                  let kid = reply["kid"] as? String, isHex(kid, length: 16),
                  let echoed = reply["challenge"] as? String, echoed == challenge,
                  let tag = reply["tag"] as? String, isHex(tag, length: 64)
            else { return .failure(.malformed) }
            return .success(.attestation(Attestation(deviceID: id, kid: kid, challenge: echoed, tag: tag)))
        default:
            return .failure(.malformed)
        }
    }

    // MARK: - The claim tag (computed by the device and verified by the backend;
    // here for the vector test and test doubles of the device)

    static func hkdf(_ deviceKey: String, info: String, length: Int) -> SymmetricKey {
        HKDF<SHA256>.deriveKey(inputKeyMaterial: SymmetricKey(data: Data(deviceKey.utf8)), salt: hkdfSalt,
                               info: Data(info.utf8), outputByteCount: length)
    }

    static func kid(deviceKey: String) -> String { hex(hkdf(deviceKey, info: "key-id", length: 8)) }

    static func claimKey(deviceKey: String) -> SymmetricKey { hkdf(deviceKey, info: "claim-attest", length: 32) }

    static func claimMessage(deviceID: String, kid: String, challenge: String) -> Data {
        Data("sd-claim-v1\nattest\n\(deviceID)\n\(kid)\n\(challenge)".utf8)
    }

    static func claimTag(deviceKey: String, deviceID: String, challenge: String) -> String {
        let mac = HMAC<SHA256>.authenticationCode(
            for: claimMessage(deviceID: deviceID, kid: kid(deviceKey: deviceKey), challenge: challenge),
            using: claimKey(deviceKey: deviceKey))
        return Data(mac).map { String(format: "%02x", $0) }.joined()
    }

    // MARK: - The device's answer, as a decision

    /// What onboarding does with the device's backend (§6.2).
    enum Decision: Equatable, Sendable {
        /// Verified: this is the backend the device reports to. Bind to it.
        case bind(url: String, backendID: String)
        /// The device has no cloud uplink: nothing to bind, nothing to claim.
        case localOnly
        /// The phone is signed in to a different backend: stop, never cross-claim.
        case otherBackend
        /// Could not be verified from here (unreachable, or the id disagrees).
        case unverified(String)
    }

    /// The health check of the device's URL, from the phone.
    enum Health: Equatable, Sendable {
        case answered(id: String?)
        case unreachable
    }

    /// Decide from the device's answer, the phone's own health check of the URL
    /// the device gave, and the id this phone's session is bound to (nil:
    /// signed out, or nothing to compare against).
    ///
    /// A fresh device may not have reached its backend yet (`backend_id` null):
    /// the URL came over the authenticated channel, so the id the phone reads
    /// from that URL's `/v1/health` is accepted.
    static func decide(_ info: BackendInfo, health: Health, accountBackendID: String?) -> Decision {
        guard let url = info.url else { return .localOnly }
        let account = nonEmpty(accountBackendID)
        // Different from the account the phone is signed in to: say so, whatever
        // the URL does right now.
        if let account, let reported = info.backendID, reported != account { return .otherBackend }
        switch health {
        case .unreachable:
            // The device's own word, matching this phone's session, is enough
            // to know there is no conflict; the claim goes to the bound backend.
            if let account, info.backendID == account { return .bind(url: url, backendID: account) }
            return .unverified("This phone can't reach the server your SensorDyme reports to right now.")
        case .answered(let id):
            guard let id = nonEmpty(id) else {
                return .unverified("The server your SensorDyme reports to didn't identify itself.")
            }
            if let reported = info.backendID, reported != id {
                return .unverified("The server at your SensorDyme's address isn't the one it reports to.")
            }
            if let account, account != id { return .otherBackend }
            return .bind(url: url, backendID: id)
        }
    }

    // MARK: - Helpers

    static func isHex(_ text: String, length: Int) -> Bool {
        text.count == length && text.allSatisfy { ("0"..."9").contains($0) || ("a"..."f").contains($0) }
    }

    private static func nonEmpty(_ value: Any?) -> String? {
        guard let text = value as? String, !text.isEmpty else { return nil }
        return text
    }

    private static func hex(_ key: SymmetricKey) -> String {
        key.withUnsafeBytes { Data($0) }.map { String(format: "%02x", $0) }.joined()
    }
}
