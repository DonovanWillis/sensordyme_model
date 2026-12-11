import Foundation

// Run with ios/Tests/run.sh

var failures = 0
func check(_ condition: Bool, _ what: String) {
    if condition { print("  ok   \(what)") } else { print("  FAIL \(what)"); failures += 1 }
}

typealias S = Onboarding.State
typealias E = Onboarding.Event

/// Walk `events` from `start`; the states visited, or nil at the first illegal move.
func walk(_ start: S, _ events: [E], _ context: Onboarding.Context = .init(signedIn: true, ssid: "Home")) -> [S]? {
    var state = start
    var visited = [state]
    for event in events {
        guard let next = Onboarding.next(state, event, context: context) else {
            print("       illegal: \(event) from \(state)")
            return nil
        }
        state = next
        visited.append(state)
    }
    return visited
}

print("first-time setup, start to finish (sd-bind-v1 / sd-claim-v1: no code typed):")
// docs/PAIRING_BACKEND_BINDING.md §6.2: proven -> backend? -> verify -> bind ->
// (signed in) challenge -> attest -> Wi-Fi -> join -> attested claim.
var attestedContext = Onboarding.Context(signedIn: true, ssid: "Home", accountDeviceID: 7)
attestedContext.attestationHeld = true
let firstTime = walk(.discovering, [
    .deviceChosen(name: "SensorDyme-3D16"), .identified(requiresCode: true), .proofStarted, .proven,
    .backendVerified, .attestationHeld,
    .networkSent(ssid: "Home"), .deviceJoining, .deviceJoined, .needsClaim, .claimed,
    .waitTick(elapsed: 3), .deviceOnline(deviceID: 7), .modeChosen("home_security"), .modeActivated("home_security"),
], attestedContext)
check(firstTime != nil, "every step is a legal move")
check(firstTime?.map(\.stage) == [.find, .connect, .prove, .prove, .prove, .prove, .network, .network, .join,
                                   .account, .account, .online, .online, .mode, .mode, .mode],
      "the checklist stage follows the journey")
check(firstTime?.contains(.claimingAutomatically) == true, "the claim is the attested one")
check(firstTime?.contains { if case .enteringClaimCode = $0 { return true }; return false } == false,
      "the claim-code field is never shown")
if case .finished(let outcome)? = firstTime?.last {
    check(outcome.mode == "home_security" && outcome.accountDeviceID == 7 && outcome.onAccount && !outcome.alreadyOwned,
          "finished on the account in the chosen mode")
} else { check(false, "finished") }

print("\nan older device: the claim code only behind \"Enter a claim code instead\":")
let legacyClaim = walk(.proving, [.proven, .backendNotBound(reason: nil), .networkSent(ssid: "Home"), .deviceJoined,
                                  .needsClaim])
check(legacyClaim?.last == .claimCodeOffered(reason: Onboarding.legacyClaimReason), "offered, with the reason")
check(Onboarding.next(.claimCodeOffered(reason: "x"), .claimSubmitted) == nil, "no code is sent before it is chosen")
check(walk(.claimCodeOffered(reason: "x"), [.claimCodeChosen, .claimSubmitted, .claimed])?.last
      == .waitingForDevice(elapsed: 0), "chosen: the typed code works as before")
check(walk(.connecting(name: "x"), [.identified(requiresCode: false), .networkSent(ssid: "Home"), .deviceJoined, .needsClaim])?
        .last == .claimCodeOffered(reason: Onboarding.legacyClaimReason),
      "a device without proof of possession (auth: legacy) is offered the code too")
var withProblem = Onboarding.Context(signedIn: true, ssid: "Home")
withProblem.claimProblem = "Your SensorDyme didn't answer in time."
check(Onboarding.next(.associating(ssid: "Home"), .needsClaim, context: withProblem)
      == .claimCodeOffered(reason: "Your SensorDyme didn't answer in time."), "the reason it couldn't vouch is said")

print("\nbinding outcomes:")
check(walk(.bindingBackend, [.backendVerified], .init(signedIn: false))?.last == .choosingNetwork(problem: nil),
      "signed out: verified and bound, straight to Wi-Fi (nothing to vouch for)")
check(walk(.bindingBackend, [.backendVerified])?.last == .attesting, "signed in: the device vouches next")
check(walk(.attesting, [.attestationUnavailable("no key")])?.last == .choosingNetwork(problem: nil),
      "no attestation: Wi-Fi still goes ahead")
if case .failed(let failure)? = walk(.bindingBackend, [.backendMismatch("another server")])?.last {
    check(failure.stage == .prove, "a different server stops setup at the step in flight (Wi-Fi not shown as done)")
    check(failure.recoveries == [.closeSetup, .searchAgain], "close, or start again -- never claim")
    check(walk(.failed(failure), [.recover(.closeSetup)], .init(signedIn: true))?.last
          == .finished(.init(ssid: nil, onAccount: false)), "closing finishes off the account")
} else { check(false, "a mismatch fails") }
check(Onboarding.next(.bindingBackend, .networkSent(ssid: "x")) == nil, "no Wi-Fi while the binding is being checked")
check(walk(.bindingBackend, [.recover(.searchAgain)])?.last == .discovering, "starting over is possible")

print("\nattested claim refusals (§7):")
if case .failed(let failure)? = walk(.claimingAutomatically, [.attestRefused("belongs to another account", ownedElsewhere: true)])?.last {
    check(failure.recoveries == [.closeSetup], "owned by another account: no retry loop, no claim code")
} else { check(false, "owned elsewhere fails") }
if case .failed(let failure)? = walk(.claimingAutomatically, [.attestRefused("unknown", ownedElsewhere: false)])?.last {
    check(failure.recoveries.first == .enterClaimCode, "refused: \"Enter a claim code instead\" is offered")
    check(walk(.failed(failure), [.recover(.enterClaimCode)])?.last == .enteringClaimCode(problem: nil), "and works")
} else { check(false, "refused fails") }
if case .failed(let failure)? = walk(.claimingAutomatically, [.claimRefused("offline")])?.last {
    check(failure.recoveries == [.retryClaim, .enterClaimCode], "server not reached: try again")
} else { check(false, "offline fails") }
check(walk(.claimingAutomatically, [.alreadyOnAccount(deviceID: 4)])?.last == .waitingForDevice(elapsed: 0),
      "already on this account: idempotent")
check(Onboarding.attestedClaimMessage(status: 409, code: "owned_elsewhere").ownedElsewhere,
      "owned_elsewhere ends the claim")
check(Onboarding.attestedClaimMessage(status: 409, code: "owned_elsewhere").reason.contains("belongs to another account"),
      "in the contract's words")
check(!Onboarding.attestedClaimMessage(status: 400, code: "challenge_invalid").ownedElsewhere, "an expired challenge does not")
check(Onboarding.attestedClaimMessage(status: 404, code: nil).reason.contains("can't add devices automatically"),
      "an older backend without the endpoint")

print("\na legacy device skips the code:")
check(walk(.connecting(name: "x"), [.identified(requiresCode: false)])?.last == .choosingNetwork(problem: nil),
      "straight to the network list")

print("\nwrong codes, lockout and the device's own wait:")
let until = Date(timeIntervalSince1970: 1_000)
let refused = walk(.enteringSetupCode(problem: nil, lockedUntil: nil), [
    .proofStarted, .proofRefused(message: "wrong", lockedUntil: nil),
    .proofStarted, .proofRefused(message: "locked", lockedUntil: until),
])
check(refused?.last == .enteringSetupCode(problem: "locked", lockedUntil: until), "the lockout time is the one reported")
check(refused?.last?.stage == .prove, "still on the proving step: nothing was sent")

print("\na refused password returns to the list with the device's reason; the link is kept:")
check(walk(.choosingNetwork(problem: nil), [.networkSent(ssid: "Home"), .deviceJoining, .joinRefused("not accepted")])?.last
      == .choosingNetwork(problem: "not accepted"), "back to choosing, reason attached")

print("\nBluetooth lost mid-join: the outcome is unknown, so offer to check:")
if case .failed(let failure)? = walk(.joining(ssid: "Home"), [.linkFailed("dropped")])?.last {
    check(failure.stage == .join && failure.recoveries == [.checkOnline, .searchAgain], "check online, or search again")
    check(walk(.failed(failure), [.recover(.checkOnline)])?.last == .associating(ssid: "Home"), "checking goes to the account")
} else { check(false, "a failure") }
if case .failed(let failure)? = walk(.joining(ssid: "Home"), [.linkFailed("dropped")], .init(signedIn: false))?.last {
    check(failure.recoveries == [.searchAgain], "signed out: only search again")
}

print("\nan already-claimed device is not claimed again:")
let owned = walk(.associating(ssid: "Home"), [.alreadyOnAccount(deviceID: 4), .deviceOnline(deviceID: 4), .modeSkipped],
                 .init(signedIn: true, ssid: "Home", accountDeviceID: 4, alreadyOwned: true))
if case .finished(let outcome)? = owned?.last {
    check(outcome.alreadyOwned && outcome.accountDeviceID == 4 && outcome.mode == nil, "finished as already owned")
} else { check(false, "finished") }

print("\nclaim refusals and a silent device:")
check(walk(.enteringClaimCode(problem: nil), [.claimSubmitted, .claimRefused("unknown")])?.last
      == .enteringClaimCode(problem: "unknown"), "a refused claim asks again with the reason")
if case .failed(let failure)? = walk(.waitingForDevice(elapsed: 0), [.deviceSilent("quiet")])?.last {
    check(failure.stage == .online && failure.recoveries == [.keepWaiting], "keep waiting is offered")
    check(walk(.failed(failure), [.recover(.keepWaiting)], .init(signedIn: true, ssid: "Home", accountDeviceID: 3))?.last
          == .waitingForDevice(elapsed: 0), "and waits again")
}
check(walk(.associating(ssid: "Home"), [.noAccount(found: true)], .init(signedIn: false, ssid: "Home"))?.last
      == .finished(.init(ssid: "Home")), "signed out: Wi-Fi only, finished when it answers locally")

print("\na refused mode can be chosen again or skipped:")
if case .failed(let failure)? = walk(.activatingMode(deviceID: 2, mode: "baby_monitor"), [.modeRefused("role")])?.last {
    check(failure.recoveries == [.chooseMode, .skipMode], "choose again or skip")
    check(walk(.failed(failure), [.recover(.chooseMode)], .init(signedIn: true, accountDeviceID: 2))?.last
          == .choosingMode(deviceID: 2), "choose again")
}

print("\nillegal moves are refused and change nothing:")
check(Onboarding.next(.discovering, .proven) == nil, "no proof before a device")
check(Onboarding.next(.enteringSetupCode(problem: nil, lockedUntil: nil), .networkSent(ssid: "x")) == nil,
      "no network before the proof")
check(Onboarding.next(.choosingNetwork(problem: nil), .claimed) == nil, "no claim before the join")
check(Onboarding.next(.associating(ssid: "x"), .modeChosen("x")) == nil, "no mode before the device is on the account")
check(Onboarding.next(.joining(ssid: "x"), .recover(.searchAgain)) == nil, "no restart while the device is joining")
check(Onboarding.next(.failed(.init(stage: .mode, reason: "x", recoveries: [.skipMode])), .recover(.retryClaim)) == nil,
      "only an offered recovery")
check(Onboarding.next(.failed(.init(stage: .mode, reason: "x", recoveries: [.skipMode])), .recover(.searchAgain))
      == .discovering, "searching again is always possible")
check(Onboarding.next(.identifying(name: "x"), .bluetoothOff) == .bluetoothUnavailable, "Bluetooth off before sending")

print("\nmatching the account's device to the one on Bluetooth:")
let rows = [
    Onboarding.AccountDevice(id: 1, name: "Car", hardwareID: "SD-1A2B3C4D", online: true, activePreset: "driver_safety"),
    Onboarding.AccountDevice(id: 2, name: "Hall", hardwareID: nil, online: false, activePreset: nil),
]
check(Onboarding.match(rows, hardwareID: "sd-1a2b3c4d")?.id == 1, "by the SD- id, case-insensitive")
check(Onboarding.match(rows, hardwareID: nil) == nil, "never by guessing")
check(Onboarding.match(rows, hardwareID: "SD-99999999") == nil, "an unknown id matches nothing")
let after = rows + [Onboarding.AccountDevice(id: 3, name: "Other", hardwareID: "SD-0BADC0DE", online: true, activePreset: nil)]
check(Onboarding.claimedOther(before: rows, after: after, hardwareID: "SD-FEEDFACE")?.id == 3,
      "a claim that added another unit is noticed")
check(Onboarding.claimedOther(before: rows, after: after, hardwareID: "SD-0BADC0DE") == nil, "the right unit is fine")
check(Onboarding.claimedOther(before: [], after: [rows[1]], hardwareID: "SD-FEEDFACE") == nil,
      "a new row that has not reported (no id) is not held against the claim")

print("\nclaim codes and refusals:")
check(Onboarding.normalizeClaimCode(" ab12-cd34 ef56 ") == "AB12-CD34EF56", "case and spaces forgiven")
check(Onboarding.normalizeClaimCode("") == nil && Onboarding.normalizeClaimCode("AB;12") == nil, "junk refused")
check(Onboarding.claimMessage(status: 409, code: "device_already_claimed", detail: nil).contains("another account"),
      "already claimed")
check(Onboarding.claimMessage(status: 409, code: "device_already_claimed", detail: nil).contains("sign in with the account that first added it")
      && !Onboarding.claimMessage(status: 409, code: nil, detail: nil).contains("remove it"),
      "already claimed: a recovery that exists (M8.4), never a removal nobody can do")
check(Onboarding.claimMessage(status: 404, code: nil, detail: nil).contains("isn't one the server knows"), "unknown code")
check(Onboarding.claimMessage(status: 429, code: nil, detail: nil).contains("Too many"), "rate limited")

print("\nthe recommended mode:")
let modes = [
    Onboarding.Mode(id: "driver_safety", title: "Driver", detail: "", available: false, reason: "role"),
    Onboarding.Mode(id: "home_security", title: "Home", detail: "", available: true, reason: nil),
    Onboarding.Mode(id: "baby_monitor", title: "Baby", detail: "", available: true, reason: nil),
]
check(Onboarding.recommendedMode(modes, active: "baby_monitor:strict")?.id == "baby_monitor", "what it already runs")
check(Onboarding.recommendedMode(modes, active: "driver_safety")?.id == "home_security", "never an unavailable one")
check(Onboarding.recommendedMode(modes, active: nil)?.id == "home_security", "else the first available")

print("\n\(failures == 0 ? "all passed" : "\(failures) FAILED")")
exit(failures == 0 ? 0 : 1)
