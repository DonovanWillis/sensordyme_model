import CryptoKit
import Foundation

// Run with ios/Tests/run.sh
// run.sh deps: BLEProofOfPossession LocalAccess SDBind

var failures = 0
func check(_ condition: Bool, _ what: String) {
    if condition { print("  ok   \(what)") } else { print("  FAIL \(what)"); failures += 1 }
}

/// A device that holds `code`, speaking protocol v1 over the auth characteristic.
final class FakeDevice {
    let deviceID: String
    let code: String
    let nonceDevice = Data((0..<16).map { UInt8($0 + 100) })
    var keys: BLEProofOfPossession.SessionKeys?
    var received: (ssid: String, psk: String?)?
    var lieAboutProof = false
    let deviceKey = P256.Signing.PrivateKey()
    var enrolledName: String?
    var enrollRefusal = false
    /// A look-alike answering the enrolment under some other key.
    var sealEnrolledWith: SymmetricKey?

    init(deviceID: String, code: String) {
        self.deviceID = deviceID
        self.code = code
    }

    func json(_ object: [String: Any]) -> Data {
        try! JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
    }

    func reply(to data: Data) -> Data {
        let msg = try! JSONSerialization.jsonObject(with: data) as! [String: Any]
        switch msg["op"] as? String {
        case "hello":
            let na = Data(base64Encoded: msg["na"] as! String)!
            let codeKey = try! BLEProofOfPossession.codeKey(code: code, deviceID: deviceID)
            keys = BLEProofOfPossession.sessionKeys(codeKey: codeKey, deviceID: deviceID, nonceApp: na,
                                                   nonceDevice: nonceDevice)
            return json(["op": "challenge", "v": 1, "id": deviceID, "nd": nonceDevice.base64EncodedString()])
        case "proof":
            let tag = Data(base64Encoded: msg["tag"] as! String)!
            guard tag == BLEProofOfPossession.appProof(keys!) else {
                return json(["op": "error", "error": "wrong_code", "message": "no"])
            }
            var proof = BLEProofOfPossession.deviceProof(keys!)
            if lieAboutProof { proof[0] ^= 0xFF }
            return json(["op": "proven", "tag": proof.base64EncodedString()])
        case "creds":
            let iv = Data(base64Encoded: msg["iv"] as! String)!
            let ct = Data(base64Encoded: msg["ct"] as! String)!
            let box = try! AES.GCM.SealedBox(nonce: AES.GCM.Nonce(data: iv), ciphertext: ct.dropLast(16),
                                             tag: ct.suffix(16))
            let plain = try! AES.GCM.open(box, using: keys!.enc,
                                          authenticating: Data("wifi-credentials".utf8) + keys!.transcript)
            let creds = try! JSONSerialization.jsonObject(with: plain) as! [String: Any]
            received = (creds["ssid"] as! String, creds["psk"] as? String)
            return json(["op": "accepted"])
        case "enroll":
            // services/ble_pop.py `_enroll`: open with the session key, enrol, seal the answer.
            if enrollRefusal { return json(["op": "error", "error": "refused", "message": "no", "reason": "too_many_clients"]) }
            let iv = Data(base64Encoded: msg["iv"] as! String)!
            let ct = Data(base64Encoded: msg["ct"] as! String)!
            let box = try! AES.GCM.SealedBox(nonce: AES.GCM.Nonce(data: iv), ciphertext: ct.dropLast(16),
                                             tag: ct.suffix(16))
            let plain = try! AES.GCM.open(box, using: keys!.enc, authenticating: Data("local-enroll".utf8) + keys!.transcript)
            let doc = try! JSONSerialization.jsonObject(with: plain) as! [String: String]
            enrolledName = doc["name"]
            let phoneKey = LocalAccess.b64uDecode(doc["public_key"], length: 65)!
            let answer = LocalEnrollmentBLE.canonical([
                "client_id": LocalAccess.clientID(publicKey: phoneKey), "device_id": deviceID,
                "device_public_key": LocalAccess.b64u(deviceKey.publicKey.x963Representation)])
            let replyIV = Data(repeating: 7, count: 12)
            let sealed = try! AES.GCM.seal(answer, using: sealEnrolledWith ?? keys!.enc, nonce: AES.GCM.Nonce(data: replyIV),
                                           authenticating: Data("local-enrolled".utf8) + keys!.transcript)
            return json(["op": "enrolled", "iv": replyIV.base64EncodedString(),
                         "ct": (sealed.ciphertext + sealed.tag).base64EncodedString()])
        default:
            return json(["op": "error", "error": "malformed"])
        }
    }
}

/// Runs the flow against the device until it ends; returns the last action.
func run(_ flow: BLEPoPFlow, _ device: FakeDevice) -> (BLEPoPFlow.Action, writes: Int) {
    var action = flow.start()
    var writes = 0
    while case .write(let data) = action {
        writes += 1
        action = flow.handle(reply: device.reply(to: data))
        if writes > 10 { break }
    }
    return (action, writes)
}

let id = "SD-0A1B2C3D"
let code = "ABCD-EFGH-JKMN"

print("setup code entry:")
func entry(_ text: String, _ connected: String?) -> Result<BLEProofOfPossession.SetupLabel, SetupCodeEntry.Problem> {
    SetupCodeEntry.label(from: text, connectedDeviceID: connected)
}
check(try! entry(code, id).get() == .init(deviceID: id, code: "ABCDEFGHJKMN"), "typed code + connected id")
check(try! entry("abcd efgh jkmn", id).get().code == "ABCDEFGHJKMN", "case and spaces normalised")
check(try! entry("SDSETUP:1:\(id):\(code)", id).get().deviceID == id, "QR text for this device")
check(entry("SDSETUP:1:SD-OTHER:\(code)", id) == .failure(.wrongDevice(label: "SD-OTHER", connected: id)),
      "a QR label for another device is refused")
check(entry("SDSETUP:1:\(id):\(code)", nil) == .success(.init(deviceID: id, code: "ABCDEFGHJKMN")),
      "a QR label works before the device has said its id")
check(entry(code, nil) == .failure(.deviceUnknown), "a typed code needs the device's id")
check(entry("", id) == .failure(.empty), "empty")
check(entry("ABCD", id) == .failure(.malformed), "too short")
check(entry("SDSETUP:2:\(id):\(code)", id) == .failure(.malformed), "unknown label version")
check(SetupCodeEntry.message(.wrongDevice(label: "A", connected: "B")).contains("label is for A"), "says which device")

print("\nthe full exchange with the right code:")
let device = FakeDevice(deviceID: id, code: code)
let label = try! entry(code, id).get()
let flow = BLEPoPFlow(session: try! BLEProofOfPossession.Session(label: label), ssid: "Home", psk: "s3cret")
let (end, writes) = run(flow, device)
check(end == .accepted, "accepted")
check(writes == 3, "hello, proof, creds: three writes")
check(device.received?.ssid == "Home" && device.received?.psk == "s3cret", "the device decrypted the credentials")
check(flow.step == .accepted, "flow ends accepted")

print("\nan open network sends psk null:")
let openDevice = FakeDevice(deviceID: id, code: code)
let openFlow = BLEPoPFlow(session: try! BLEProofOfPossession.Session(label: label), ssid: "Cafe", psk: nil)
check(run(openFlow, openDevice).0 == .accepted && openDevice.received?.psk == nil, "psk is null")

print("\na wrong code sends nothing secret:")
let wrong = FakeDevice(deviceID: id, code: "ZZZZ-ZZZZ-ZZZZ")
let wrongFlow = BLEPoPFlow(session: try! BLEProofOfPossession.Session(label: label), ssid: "Home", psk: "s3cret")
let (wrongEnd, wrongWrites) = run(wrongFlow, wrong)
check(wrongEnd == .failed("The setup code was wrong. Check the label and try again."), "the device's refusal in words")
check(wrongWrites == 2 && wrong.received == nil, "no credentials were written")

print("\na device that can't prove the code gets nothing:")
let impostor = FakeDevice(deviceID: id, code: code)
impostor.lieAboutProof = true
let impostorFlow = BLEPoPFlow(session: try! BLEProofOfPossession.Session(label: label), ssid: "Home", psk: "s3cret")
let (impostorEnd, impostorWrites) = run(impostorFlow, impostor)
if case .failed(let why) = impostorEnd { check(why.contains("couldn't prove"), "refused as not authentic") }
else { check(false, "an impostor must fail") }
check(impostorWrites == 2 && impostor.received == nil, "credentials never left the phone")

print("\na challenge from another device id is refused:")
let other = FakeDevice(deviceID: "SD-FFFFFFFF", code: code)
let otherFlow = BLEPoPFlow(session: try! BLEProofOfPossession.Session(label: label), ssid: "Home", psk: "x")
if case .failed(let why) = run(otherFlow, other).0 { check(why.contains("SD-FFFFFFFF"), "names the other device") }
else { check(false, "another device must fail") }

print("\ndevice errors and out-of-order replies:")
let locked = BLEPoPFlow(session: try! BLEProofOfPossession.Session(label: label), ssid: "Home", psk: "x")
_ = locked.start()
let lockedReply = Data(#"{"op":"error","error":"locked","retry_after_s":31}"#.utf8)
check(locked.handle(reply: lockedReply) == .failed("Too many wrong codes, so the device is refusing for now. Try again in 31 s."),
      "lockout with the device's wait")
let early = BLEPoPFlow(session: try! BLEProofOfPossession.Session(label: label), ssid: "Home", psk: "x")
check(early.handle(reply: Data("{}".utf8)) == .failed("unexpected reply from the device"), "a reply before start")
check(BLEPoPFlow.deviceError("busy", retryAfter: nil).contains("busy"), "busy")
check(BLEPoPFlow.deviceError(nil, retryAfter: nil) == "The device refused the setup.", "no code")

print("\nprove first, credentials later (onboarding):")
let later = FakeDevice(deviceID: id, code: code)
let session = try! BLEProofOfPossession.Session(label: label)
let proveOnly = BLEPoPFlow(session: session)
let (provedEnd, provedWrites) = run(proveOnly, later)
check(provedEnd == .proven && proveOnly.step == .proven, "stops at proven")
check(provedWrites == 2 && later.received == nil, "hello and proof only: nothing secret yet")
var sendAction = proveOnly.sendCredentials(ssid: "Home", psk: "s3cret")
if case .write(let creds) = sendAction { sendAction = proveOnly.handle(reply: later.reply(to: creds)) }
check(sendAction == .accepted && later.received?.ssid == "Home", "the credentials follow on the same session")
let notYet = BLEPoPFlow(session: try! BLEProofOfPossession.Session(label: label))
check(notYet.sendCredentials(ssid: "Home", psk: "x") == .failed("The device hasn't confirmed the setup code yet."),
      "credentials before a proof are refused on the phone")

print("\nM12: enrol this phone for local access inside the proven session:")
do {
    let phone = SoftwareSigner()
    let cam = FakeDevice(deviceID: id, code: code)
    let flow = BLEPoPFlow(session: try! BLEProofOfPossession.Session(label: label))
    check(BLEPoPFlow(session: try! BLEProofOfPossession.Session(label: label))
            .sendEnrollment(publicKey: phone.publicKey, name: "x") == .failed("The device hasn't confirmed the setup code yet."),
          "no enrolment before the device has proven the code")
    check(run(flow, cam).0 == .proven, "proven first")
    var action = flow.sendEnrollment(publicKey: phone.publicKey, name: " Owner's iPhone ")
    check(flow.step == .awaitingEnrolled, "enroll sent")
    if case .write(let data) = action { action = flow.handle(reply: cam.reply(to: data)) }
    if case .enrolled(let enrollment) = action {
        check(enrollment.clientID == phone.clientID && enrollment.deviceID == id, "the device enrolled THIS phone's key")
        check(enrollment.devicePublicKeyBytes == cam.deviceKey.publicKey.x963Representation,
              "and handed back its own public key, sealed to the session")
    } else {
        check(false, "enrolled (got \(action))")
    }
    check(cam.enrolledName == "Owner's iPhone", "the name went trimmed")
    check(flow.step == .proven, "still proven: Wi-Fi credentials may follow")
    var creds = flow.sendCredentials(ssid: "Home", psk: "pw")
    if case .write(let data) = creds { creds = flow.handle(reply: cam.reply(to: data)) }
    check(creds == .accepted, "and they do, on the same session (re-pair without changing Wi-Fi is just: stop here)")

    let refusing = FakeDevice(deviceID: id, code: code)
    refusing.enrollRefusal = true
    let refusedFlow = BLEPoPFlow(session: try! BLEProofOfPossession.Session(label: label))
    _ = run(refusedFlow, refusing)
    var refused = refusedFlow.sendEnrollment(publicKey: phone.publicKey, name: "x")
    if case .write(let data) = refused { refused = refusedFlow.handle(reply: refusing.reply(to: data)) }
    check(refused == .enrollRefused("This camera already trusts 16 phones. Remove one, then pair this iPhone again."),
          "a refusal reads its `reason` (too_many_clients) and says what to do")
    check(refusedFlow.step == .proven, "and the proof still stands")
    check(BLEPoPFlow.enrollRefusal(error: "unsupported", reason: nil).contains("doesn't support"), "unsupported firmware")

    let forger = FakeDevice(deviceID: id, code: code)
    forger.sealEnrolledWith = SymmetricKey(size: .bits256)
    let forgedFlow = BLEPoPFlow(session: try! BLEProofOfPossession.Session(label: label))
    _ = run(forgedFlow, forger)
    var forged = forgedFlow.sendEnrollment(publicKey: phone.publicKey, name: "x")
    if case .write(let data) = forged { forged = forgedFlow.handle(reply: forger.reply(to: data)) }
    check(forged == .failed("The camera's pairing answer didn't authenticate, so nothing was kept.")
          && forgedFlow.rejection?.endsLink == true,
          "an answer not sealed to this session is refused and ends the link")
}

print("\na renewed session: same code key, fresh nonce, still proves:")
let renewed = session.renewed()
check(renewed.nonceApp != session.nonceApp && renewed.label == session.label, "new nonce, same label")
let renewedDevice = FakeDevice(deviceID: id, code: code)
check(run(BLEPoPFlow(session: renewed, ssid: "Home", psk: "s3cret"), renewedDevice).0 == .accepted,
      "a renewed handshake is accepted")

print("\nrejections say what to do and whether the link is over:")
func rejection(of reply: String) -> BLEPoPFlow.Rejection? {
    let flow = BLEPoPFlow(session: try! BLEProofOfPossession.Session(label: label))
    _ = flow.start()
    _ = flow.handle(reply: Data(reply.utf8))
    return flow.rejection
}
let lockStart = rejection(of: #"{"op":"error","error":"wrong_code","retry_after_s":31}"#)
check(lockStart?.kind == .wrongCode && lockStart?.retryAfterSeconds == 31, "the wrong code that starts a lockout keeps the wait")
check(lockStart?.message.contains("refuse for 31 s") == true, "and says it, in the device's number")
check(rejection(of: #"{"op":"error","error":"locked","retry_after_s":7}"#)?.kind == .locked, "locked")
check(rejection(of: #"{"op":"error","error":"busy"}"#)?.endsLink == false, "busy keeps the link")
let impostorChallenge = rejection(of: #"{"op":"challenge","v":1,"id":"SD-FFFFFFFF","nd":"AAAAAAAAAAAAAAAAAAAAAA=="}"#)
check(impostorChallenge?.kind == .wrongDevice && impostorChallenge?.endsLink == true, "another device's challenge ends the link")
check(rejection(of: "not json")?.kind == .malformedReply && rejection(of: "not json")?.endsLink == true,
      "an unreadable reply ends the link")
check(BLEPoPFlow.rejection(code: "unexpected", retryAfter: nil).kind == .expired, "unexpected is an expired proof")
check(BLEPoPFlow.rejection(code: "malformed", retryAfter: nil).kind == .refusedMessage, "malformed is a refused message")

print("\n\(failures == 0 ? "all passed" : "\(failures) FAILED")")
exit(failures == 0 ? 0 : 1)
