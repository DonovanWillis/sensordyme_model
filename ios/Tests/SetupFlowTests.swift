import CryptoKit
import Foundation

// Run with ios/Tests/run.sh
// run.sh deps: SetupOnboarding BLEProvisioning BLETransport BLEPoPFlow BLEProofOfPossession ProvisioningStatus LocalAccess SDBind
//
// SetupFlow's seams -- Bluetooth to Wi-Fi to the account -- with a scripted
// link (a legacy device, so no setup code; the proof itself is covered by
// BLEProvisioningTests and the cross-language harness) and a scripted account.

var failures = 0
func check(_ condition: Bool, _ what: String) {
    if condition { print("  ok   \(what)") } else { print("  FAIL \(what)"); failures += 1 }
}

@MainActor
func settle(_ what: String, timeout: Double = 5, _ condition: () -> Bool) async {
    let deadline = Date().addingTimeInterval(timeout)
    while !condition() && Date() < deadline { try? await Task.sleep(nanoseconds: 10_000_000) }
    check(condition(), what)
}

@MainActor
final class LegacyDevice: BLETransport {
    var onEvent: ((BLETransportEvent) -> Void)?
    let peripheral = UUID()
    let deviceID: String
    init(deviceID: String) { self.deviceID = deviceID }
    func later(_ e: BLETransportEvent) { Task { @MainActor in self.onEvent?(e) } }
    func json(_ o: Any) -> Data { try! JSONSerialization.data(withJSONObject: o) }
    func startScan() {
        later(.radio(.poweredOn))
        later(.discovered(BLEAdvertisement(id: peripheral, advertisedName: "SensorDyme-3C4D", cachedName: nil, rssi: -50)))
    }
    func stopScan() {}
    func connect(_ id: UUID) -> Bool {
        later(.characteristics(id, [.deviceInfo, .credentials, .status, .networks, .command]))
        return true
    }
    func disconnect(_ id: UUID) {}
    func subscribe(_ c: ProvisioningCharacteristic, on id: UUID) {}
    func read(_ c: ProvisioningCharacteristic, on id: UUID) {
        switch c {
        case .deviceInfo: later(.value(id, c, json(["id": deviceID, "auth": "legacy"])))
        case .networks: later(.value(id, c, json([["ssid": "Home", "signal": 80, "secured": true]])))
        case .status: later(.value(id, c, json(["state": "provisioning", "provision": NSNull()])))
        default: break
        }
    }
    func write(_ data: Data, to c: ProvisioningCharacteristic, on id: UUID) {
        later(.wrote(id, c, error: nil))
        later(.value(id, .status, json(["state": "provisioning", "provision": ["state": "connecting", "attempt": 1]])))
        later(.value(id, .status, json(["state": "online", "provision": ["state": "ok", "ip": "192.0.2.10", "attempt": 1]])))
    }
}

@MainActor
final class ScriptedAccount: OnboardingAccount {
    struct Refusal: Error { let status: Int }
    var isSignedIn = true
    var devices: [Onboarding.AccountDevice] = []
    /// What the claim adds (the row the claim code belongs to).
    var claimAdds: Onboarding.AccountDevice?
    var validCode = "AB12-CD34-EF56"
    var activated: [(String, Int)] = []
    /// Polls before an added device reports online.
    var pollsUntilOnline = 1
    private var polls = 0

    func accountDevices() async throws -> [Onboarding.AccountDevice] {
        polls += 1
        if polls > pollsUntilOnline {
            devices = devices.map { .init(id: $0.id, name: $0.name, hardwareID: $0.hardwareID, online: true, activePreset: $0.activePreset) }
        }
        return devices
    }
    func claim(code: String) async throws {
        guard code == validCode else { throw Refusal(status: 404) }
        if let claimAdds { devices.append(claimAdds) }
    }
    func modes(deviceID: Int) async throws -> (modes: [Onboarding.Mode], active: String?) {
        ([.init(id: "home_security", title: "Home", detail: "", available: true, reason: nil)], nil)
    }
    func activate(mode: String, deviceID: Int) async throws { activated.append((mode, deviceID)) }
    func explain(_ error: Error, claiming: Bool) -> String {
        Onboarding.claimMessage(status: (error as? Refusal)?.status, code: nil, detail: nil)
    }

    // §6.2: binding and the attested claim.
    var accountBackendID: String? = "bk_test"
    /// What GET <url>/v1/health reports from the phone.
    var health: SDBind.Health = .answered(id: "bk_test")
    var adopted: [String] = []
    var challengesIssued = 0
    var attestedClaims: [SDBind.Attestation] = []
    /// The backend's verdict on an attested claim: nil = accept.
    var attestedRefusal: (status: Int, code: String)?
    /// The device key material the backend registered (to verify the tag).
    var registeredIKM = "scripted-test-ikm-0123456789"

    func backendHealth(at url: String) async -> SDBind.Health { health }
    func adoptDeviceBackend(url: String, backendID: String) { adopted.append(backendID) }
    func claimChallenge() async throws -> String {
        challengesIssued += 1
        return String(repeating: "ab", count: 32)
    }
    struct Coded: Error { let status: Int; let code: String }
    func claimAttested(_ attestation: SDBind.Attestation) async throws -> (deviceID: Int, alreadyOwned: Bool) {
        attestedClaims.append(attestation)
        if let attestedRefusal { throw Coded(status: attestedRefusal.status, code: attestedRefusal.code) }
        guard attestation.tag == SDBind.claimTag(deviceKey: registeredIKM, deviceID: attestation.deviceID,
                                                 challenge: attestation.challenge) else {
            throw Coded(status: 403, code: "attestation_invalid")
        }
        if let claimAdds { devices.append(claimAdds) }
        return (claimAdds?.id ?? 0, false)
    }
    func explainAttested(_ error: Error) -> (reason: String, ownedElsewhere: Bool)? {
        guard let coded = error as? Coded else { return nil }
        return Onboarding.attestedClaimMessage(status: coded.status, code: coded.code)
    }
}

/// A device with proof of possession and sd-bind-v1, answering as
/// services/ble_pop.py does (see BLEProvisioningTests.ScriptedDevice).
@MainActor
final class PoPDevice: BLETransport {
    var onEvent: ((BLETransportEvent) -> Void)?
    let peripheral = UUID()
    let deviceID = "SD-0A1B2C3D"
    let code = "ABCD-EFGH-JKMN"
    var bindSupported = true
    var backendID: String? = "bk_test"
    let deviceIKM = "scripted-test-ikm-0123456789"
    private(set) var ops: [String] = []
    private var keys: BLEProofOfPossession.SessionKeys?
    func later(_ e: BLETransportEvent) { Task { @MainActor in self.onEvent?(e) } }
    func json(_ o: Any) -> Data { try! JSONSerialization.data(withJSONObject: o, options: [.sortedKeys]) }
    func startScan() {
        later(.radio(.poweredOn))
        later(.discovered(BLEAdvertisement(id: peripheral, advertisedName: "SensorDyme-3C4D", cachedName: nil, rssi: -50)))
    }
    func stopScan() {}
    func connect(_ id: UUID) -> Bool {
        later(.connected(id))
        later(.characteristics(id, Set(ProvisioningCharacteristic.allCases)))
        return true
    }
    func disconnect(_ id: UUID) {}
    func subscribe(_ c: ProvisioningCharacteristic, on id: UUID) {}
    func read(_ c: ProvisioningCharacteristic, on id: UUID) {
        switch c {
        case .deviceInfo: later(.value(id, c, json(["id": deviceID, "auth": "pop"])))
        case .networks: later(.value(id, c, json([["ssid": "Home", "signal": 80, "secured": true]])))
        case .status: later(.value(id, c, json(["state": "provisioning", "provision": NSNull()])))
        default: break
        }
    }
    func write(_ data: Data, to c: ProvisioningCharacteristic, on id: UUID) {
        later(.wrote(id, c, error: nil))
        guard c == .auth, let msg = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
        ops.append(msg["op"] as? String ?? "?")
        later(.value(id, .auth, reply(msg)))
        if msg["op"] as? String == "creds" {
            later(.value(id, .status, json(["state": "provisioning", "provision": ["state": "connecting", "attempt": 1]])))
            later(.value(id, .status, json(["state": "online", "provision": ["state": "ok", "ip": "192.0.2.10", "attempt": 1]])))
        }
    }
    private func open(_ msg: [String: Any], aad: Data) -> Data? {
        guard let keys, let iv = (msg["iv"] as? String).flatMap({ Data(base64Encoded: $0) }),
              let ct = (msg["ct"] as? String).flatMap({ Data(base64Encoded: $0) }),
              let box = try? AES.GCM.SealedBox(nonce: AES.GCM.Nonce(data: iv), ciphertext: ct.dropLast(16), tag: ct.suffix(16))
        else { return nil }
        return try? AES.GCM.open(box, using: keys.enc, authenticating: aad + keys.transcript)
    }
    private func reply(_ msg: [String: Any]) -> Data {
        switch msg["op"] as? String {
        case "hello":
            let na = Data(base64Encoded: msg["na"] as! String)!
            let nd = Data(repeating: 9, count: 16)
            keys = BLEProofOfPossession.sessionKeys(
                codeKey: try! BLEProofOfPossession.codeKey(code: code, deviceID: deviceID), deviceID: deviceID,
                nonceApp: na, nonceDevice: nd)
            return json(["op": "challenge", "v": 1, "id": deviceID, "nd": nd.base64EncodedString()])
        case "proof":
            return json(["op": "proven", "tag": BLEProofOfPossession.deviceProof(keys!).base64EncodedString()])
        case "creds":
            return json(["op": "accepted"])
        case "bind" where bindSupported:
            guard let plain = open(msg, aad: SDBind.requestAAD),
                  let request = try? JSONSerialization.jsonObject(with: plain) as? [String: Any],
                  let n = request["n"] as? Int else { return json(["op": "error", "error": "malformed"]) }
            var answer: [String: Any]
            if request["t"] as? String == "backend?" {
                answer = ["t": "backend", "v": 1, "device_id": deviceID, "kid": SDBind.kid(deviceKey: deviceIKM),
                          "url": "https://backend.example", "backend_id": backendID ?? NSNull(), "seen_at": NSNull()]
            } else {
                let challenge = request["challenge"] as! String
                answer = ["t": "attestation", "v": 1, "device_id": deviceID, "kid": SDBind.kid(deviceKey: deviceIKM),
                          "challenge": challenge,
                          "tag": SDBind.claimTag(deviceKey: deviceIKM, deviceID: deviceID, challenge: challenge)]
            }
            answer["n"] = n
            let iv = Data(repeating: 3, count: 12)
            let sealed = try! AES.GCM.seal(SDBind.canonical(answer), using: keys!.enc, nonce: AES.GCM.Nonce(data: iv),
                                           authenticating: SDBind.responseAAD + keys!.transcript)
            return json(["op": "bound", "iv": iv.base64EncodedString(),
                         "ct": (sealed.ciphertext + sealed.tag).base64EncodedString()])
        default:
            return json(["op": "error", "error": "malformed", "message": "unknown op"])
        }
    }
}

/// A PoP device set up to the Wi-Fi step.
@MainActor
func provenFlow(_ account: ScriptedAccount, device: PoPDevice) async -> SetupFlow {
    let flow = SetupFlow(ble: BLEProvisioner(transport: device), localLink: nil, account: account)
    flow.pollSeconds = 0.05
    flow.start()
    await settle("found") { !flow.ble.discovered.isEmpty }
    flow.connect(to: flow.ble.discovered[0])
    await settle("asks for the setup code") { if case .enteringSetupCode = flow.state { return true }; return false }
    flow.prove(entry: "SDSETUP:1:SD-0A1B2C3D:ABCD-EFGH-JKMN")
    await settle("proven, then bound (and vouched for, signed in)", timeout: 15) {
        switch flow.state {
        case .choosingNetwork, .failed: return true
        default: return false
        }
    }
    return flow
}

@MainActor
func joinedFlow(_ account: ScriptedAccount, deviceID: String = "SD-0A1B2C3D") async -> SetupFlow {
    let flow = SetupFlow(ble: BLEProvisioner(transport: LegacyDevice(deviceID: deviceID)), localLink: nil, account: account)
    flow.pollSeconds = 0.05
    flow.start()
    await settle("found") { !flow.ble.discovered.isEmpty }
    flow.connect(to: flow.ble.discovered[0])
    await settle("a legacy device goes straight to the networks") {
        if case .choosingNetwork = flow.state { return true }; return false
    }
    flow.send(ssid: "Home", password: "correct-horse")
    await settle("joined, then the account step") {
        switch flow.state {
        case .claimCodeOffered, .enteringClaimCode, .waitingForDevice, .choosingMode: return true
        default: return false
        }
    }
    return flow
}

@MainActor
func main() async {
    print("first time: claim, wait for it to report, choose a mode:")
    let account = ScriptedAccount()
    account.claimAdds = .init(id: 7, name: "SensorDyme", hardwareID: "SD-0A1B2C3D", online: false, activePreset: nil)
    let flow = await joinedFlow(account)
    check({ if case .claimCodeOffered = flow.state { return true }; return false }(),
          "a legacy device can't vouch: the claim code is offered, not shown")
    flow.chooseClaimCode()
    check({ if case .enteringClaimCode = flow.state { return true }; return false }(), "chosen: it asks for the claim code")
    check(flow.ble.state == .idle, "Bluetooth was let go once the device joined")
    check(!flow.submitClaim(code: "  "), "an empty claim code is not sent")
    _ = flow.submitClaim(code: "ZZZZ-0000-0000")
    await settle("an unknown code is explained") {
        if case .enteringClaimCode(let p) = flow.state { return p?.contains("isn't one the server knows") == true }
        return false
    }
    _ = flow.submitClaim(code: "ab12-cd34-ef56")
    await settle("on the account and reported in: choose a mode") {
        if case .choosingMode(7) = flow.state { return true }; return false
    }
    await settle("the mode list loaded, one recommended") { flow.recommendedMode == "home_security" }
    flow.chooseMode("home_security")
    await settle("finished in that mode") {
        if case .finished(let o) = flow.state { return o.mode == "home_security" && o.accountDeviceID == 7 && !o.alreadyOwned }
        return false
    }
    check(account.activated.count == 1 && account.activated[0].1 == 7, "activated on the right device")
    check(flow.transitions.filter { if case .waitTick = $0.event { return true }; return false }.count <= 2,
          "waiting ticks once per second at most (no restart loop)")

    print("\nalready on the account: no claim asked:")
    let owned = ScriptedAccount()
    owned.devices = [.init(id: 4, name: "Hall", hardwareID: "SD-0A1B2C3D", online: true, activePreset: "home_security")]
    let again = await joinedFlow(owned)
    await settle("straight to the mode") { if case .choosingMode(4) = again.state { return true }; return false }
    again.skipMode()
    check({ if case .finished(let o) = again.state { return o.alreadyOwned && o.mode == nil }; return false }(),
          "finished as already owned, mode untouched")

    print("\na claim code for another unit is caught:")
    let other = ScriptedAccount()
    other.claimAdds = .init(id: 9, name: "Garage", hardwareID: "SD-0BADC0DE", online: true, activePreset: nil)
    let wrong = await joinedFlow(other)
    wrong.chooseClaimCode()
    _ = wrong.submitClaim(code: other.validCode)
    await settle("refused, naming both") {
        if case .failed(let f) = wrong.state { return f.reason.contains("SD-0BADC0DE") && f.reason.contains("SD-0A1B2C3D") }
        return false
    }

    print("\na device that never reports in:")
    let silent = ScriptedAccount()
    silent.claimAdds = .init(id: 3, name: "Quiet", hardwareID: "SD-0A1B2C3D", online: false, activePreset: nil)
    silent.pollsUntilOnline = 1_000
    let quiet = await joinedFlow(silent)
    quiet.reportBudgetSeconds = 1
    quiet.chooseClaimCode()
    _ = quiet.submitClaim(code: silent.validCode)
    await settle("says so, and offers to keep waiting", timeout: 8) {
        if case .failed(let f) = quiet.state { return f.stage == .online && f.recoveries == [.keepWaiting] }
        return false
    }
    quiet.stop()

    print("\nsd-bind-v1 / sd-claim-v1: the device names its server and vouches; nothing typed (§6.2):")
    let signedIn = ScriptedAccount()
    signedIn.claimAdds = .init(id: 11, name: "SensorDyme", hardwareID: "SD-0A1B2C3D", online: false, activePreset: nil)
    let popDevice = PoPDevice()
    let auto = await provenFlow(signedIn, device: popDevice)
    check(auto.transitions.map(\.to).contains(.bindingBackend) && auto.transitions.map(\.to).contains(.attesting),
          "bound, then attested, while proven")
    check(popDevice.ops == ["hello", "proof", "bind", "bind"], "backend? and attest before any Wi-Fi credentials")
    check(signedIn.challengesIssued == 1, "one challenge")
    auto.send(ssid: "Home", password: "correct-horse")
    await settle("added with its own attestation, then reports in", timeout: 10) {
        if case .choosingMode(11) = auto.state { return true }; return false
    }
    check(auto.transitions.contains { $0.to == .claimingAutomatically }, "the attested claim ran")
    check(!auto.transitions.contains { if case .enteringClaimCode = $0.to { return true }; return false },
          "no claim code was ever asked for")
    check(signedIn.attestedClaims.count == 1 && signedIn.attestedClaims[0].deviceID == "SD-0A1B2C3D",
          "the backend verified the device's tag")
    auto.stop()

    print("\nsigned in to another server than the device's: stop, never claim:")
    let elsewhere = ScriptedAccount()
    elsewhere.accountBackendID = "bk_mine"
    let mismatch = await provenFlow(elsewhere, device: PoPDevice())
    if case .failed(let failure) = mismatch.state {
        check(failure.reason.contains("different SensorDyme server"), "says so")
        check(failure.recoveries == [.closeSetup, .searchAgain], "close or start over")
    } else { check(false, "stopped: \(mismatch.state)") }
    check(elsewhere.challengesIssued == 0 && elsewhere.adopted.isEmpty, "no challenge, nothing adopted")
    mismatch.stop()

    print("\nan older device (unknown op): Wi-Fi goes ahead, the claim code is offered:")
    let olderDevice = PoPDevice()
    olderDevice.bindSupported = false
    let older = ScriptedAccount()
    let oldFlow = await provenFlow(older, device: olderDevice)
    check({ if case .choosingNetwork = oldFlow.state { return true }; return false }(), "on to the Wi-Fi")
    check(older.challengesIssued == 0, "no challenge spent on a device that can't answer")
    oldFlow.send(ssid: "Home", password: "correct-horse")
    await settle("joined; the claim code is offered behind a button", timeout: 10) {
        if case .claimCodeOffered(let reason) = oldFlow.state { return reason == Onboarding.legacyClaimReason }
        return false
    }
    oldFlow.stop()

    print("\nthe backend refuses the attestation: plain reason + \"Enter a claim code instead\":")
    let refusing = ScriptedAccount()
    refusing.attestedRefusal = (404, "device_unknown")
    let refusedFlow = await provenFlow(refusing, device: PoPDevice())
    refusedFlow.send(ssid: "Home", password: "correct-horse")
    await settle("refused, with the reason", timeout: 10) {
        if case .failed(let f) = refusedFlow.state {
            return f.reason.contains("doesn't know this device") && f.recoveries.first == .enterClaimCode
        }
        return false
    }
    refusedFlow.chooseClaimCode()
    check({ if case .enteringClaimCode = refusedFlow.state { return true }; return false }(), "the code, when chosen")
    refusedFlow.stop()

    print("\nanother account owns it: said once, no retry loop:")
    let owned2 = ScriptedAccount()
    owned2.attestedRefusal = (409, "owned_elsewhere")
    let ownedFlow = await provenFlow(owned2, device: PoPDevice())
    ownedFlow.send(ssid: "Home", password: "correct-horse")
    await settle("belongs to another account", timeout: 10) {
        if case .failed(let f) = ownedFlow.state {
            return f.reason.contains("belongs to another account") && f.recoveries == [.closeSetup]
        }
        return false
    }
    check(owned2.attestedClaims.count == 1, "asked once")
    ownedFlow.stop()
}

await main()
print("\n\(failures == 0 ? "all passed" : "\(failures) FAILED")")
exit(failures == 0 ? 0 : 1)
