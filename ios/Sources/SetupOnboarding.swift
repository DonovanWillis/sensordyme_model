import Foundation

/// First-time onboarding (and moving an installed device to a new network), as
/// an explicit state machine:
///
///   find -> connect -> prove the setup code -> learn and verify the device's
///        server (sd-bind-v1) -> the device vouches for this account (sd-claim-v1)
///        -> choose Wi-Fi -> send (encrypted) -> the device joins -> add it to
///        the account (attested; a typed claim code only for older devices)
///        -> it reports in -> choose a monitoring mode -> done
///
/// docs/PAIRING_BACKEND_BINDING.md §6.2 for the binding and claim steps.
///
/// The same discipline as the device's side (services/ble_pop.py
/// TRANSITIONS): `next` lists every legal move, anything else is refused and
/// leaves the state as it was. No radio, no network here: `SetupFlow` turns
/// what Bluetooth and the backend report into `Event`s and acts on the state
/// that results; ios/Tests/SetupOnboardingTests.swift walks every path, and the
/// cross-language harness (ios/Tests/OnboardingHarness) drives it against the
/// device's real Python state machine.
enum Onboarding {
    /// The checklist rows, in order.
    enum Stage: Int, CaseIterable, Comparable, Sendable {
        case find, connect, prove, network, join, account, online, mode

        static func < (a: Stage, b: Stage) -> Bool { a.rawValue < b.rawValue }

        var title: String {
            switch self {
            case .find: "Find your SensorDyme"
            case .connect: "Connect over Bluetooth"
            case .prove: "Prove it's yours"
            case .network: "Choose its Wi-Fi"
            case .join: "Device joins the network"
            case .account: "Add it to your account"
            case .online: "Device reports in"
            case .mode: "Choose what it watches for"
            }
        }
    }

    /// What the person can do about a failure. Every failure offers at least one.
    enum Recovery: String, Equatable, Sendable, CaseIterable {
        /// Back to the device list (the Bluetooth link is gone).
        case searchAgain
        /// Enter the setup code again (the link is still up).
        case enterCodeAgain
        /// Pick a network / retype the password (the link is still up).
        case chooseNetwork
        /// Look for the device on the account even though Bluetooth lost it:
        /// it may well have joined.
        case checkOnline
        case retryClaim
        /// The typed claim code, when the device could not vouch for itself.
        case enterClaimCode
        /// Stop here: the device keeps whatever it already has (its Wi-Fi, if
        /// it was sent) and is not added to this account.
        case closeSetup
        case keepWaiting
        /// Pick another monitoring mode.
        case chooseMode
        /// Leave the mode as it is and finish.
        case skipMode

        var title: String {
            switch self {
            case .searchAgain: "Search again"
            case .enterCodeAgain: "Enter the code again"
            case .chooseNetwork: "Choose a network"
            case .checkOnline: "Check if it's online"
            case .retryClaim: "Try again"
            case .enterClaimCode: "Enter a claim code instead"
            case .closeSetup: "Close setup"
            case .keepWaiting: "Keep waiting"
            case .chooseMode: "Choose another mode"
            case .skipMode: "Finish without a mode"
            }
        }
    }

    struct Failure: Equatable, Sendable {
        let stage: Stage
        let reason: String
        let recoveries: [Recovery]
    }

    /// How setup ended.
    struct Outcome: Equatable, Sendable {
        var ssid: String?
        /// The account's id for the device, when it is on the account.
        var accountDeviceID: Int?
        /// It was on this account already (re-provisioning, or a second run).
        var alreadyOwned = false
        /// The monitoring mode it was left in, if one was chosen here.
        var mode: String?
        /// Whether the account step happened at all (signed out: Wi-Fi only).
        var onAccount = false
    }

    enum State: Equatable, Sendable {
        case bluetoothUnavailable
        case discovering
        case connecting(name: String)
        /// Connected; reading what the device is and how it takes credentials.
        case identifying(name: String)
        /// The device requires its setup code. `problem` is why the last try
        /// did not work, in words; `lockedUntil` is the device's own wait.
        case enteringSetupCode(problem: String?, lockedUntil: Date?)
        case proving
        /// Proven. Asking the device which server it reports to, and checking
        /// that server from the phone (sd-bind-v1).
        case bindingBackend
        /// The device's server is this account's: asking the device to vouch
        /// for this account (challenge -> attest), held for after it joins.
        case attesting
        case choosingNetwork(problem: String?)
        case sending(ssid: String)
        case joining(ssid: String)
        /// Joined. Asking the account whether this device is already on it.
        case associating(ssid: String)
        /// The device can't add itself (older software, or it couldn't vouch):
        /// the typed claim code is offered, never shown unasked.
        case claimCodeOffered(reason: String)
        case enteringClaimCode(problem: String?)
        case claiming
        /// Adding the device with its attestation: no input from the person.
        case claimingAutomatically
        /// On the account; waiting for it to report in over its new network.
        case waitingForDevice(elapsed: Int)
        case choosingMode(deviceID: Int)
        case activatingMode(deviceID: Int, mode: String)
        case finished(Outcome)
        case failed(Failure)

        var stage: Stage {
            switch self {
            case .bluetoothUnavailable, .discovering: .find
            case .connecting, .identifying: .connect
            case .enteringSetupCode, .proving, .bindingBackend, .attesting: .prove
            case .choosingNetwork, .sending: .network
            case .joining: .join
            case .associating, .claimCodeOffered, .enteringClaimCode, .claiming, .claimingAutomatically: .account
            case .waitingForDevice: .online
            case .choosingMode, .activatingMode, .finished: .mode
            case .failed(let failure): failure.stage
            }
        }
    }

    enum Event: Equatable, Sendable {
        case bluetoothOff
        case bluetoothOn
        case deviceChosen(name: String)
        /// Connected and identified: whether it takes credentials only after the setup code.
        case identified(requiresCode: Bool)
        case proofStarted
        case proven
        /// The device refused the proof; the link is up for another try.
        case proofRefused(message: String, lockedUntil: Date?)
        /// The device's server was verified (and bound, signed out).
        case backendVerified
        /// No binding: an older device, a local-only one, or one that could not
        /// be verified from here. `reason` is kept for the claim step.
        case backendNotBound(reason: String?)
        /// The phone is signed in to another server than the device's.
        case backendMismatch(String)
        /// The device vouched for this account; the attestation is held.
        case attestationHeld
        case attestationUnavailable(String)
        case networkSent(ssid: String)
        case deviceJoining
        case deviceJoined
        /// The device tried the network and could not join; the link is up.
        case joinRefused(String)
        /// Bluetooth ended or broke (dropped, refused, wrong device, timed out).
        case linkFailed(String)
        /// No account to add the device to (signed out, demo): Wi-Fi only.
        case noAccount(found: Bool)
        case alreadyOnAccount(deviceID: Int)
        case needsClaim
        case claimCodeChosen
        case claimSubmitted
        /// The backend refused the attestation (`ownedElsewhere`: another
        /// account has it, which no retry changes).
        case attestRefused(String, ownedElsewhere: Bool)
        case claimRefused(String)
        case claimed
        case waitTick(elapsed: Int)
        case deviceOnline(deviceID: Int)
        case deviceSilent(String)
        case modeChosen(String)
        case modeActivated(String)
        case modeRefused(String)
        case modeSkipped
        case recover(Recovery)
    }

    /// The state after `event`, or nil when `event` is not a legal move from `state`.
    static func next(_ state: State, _ event: Event, context: Context = .init()) -> State? {
        switch (state, event) {
        // Bluetooth off/on matters only before anything was sent.
        case (.discovering, .bluetoothOff), (.connecting, .bluetoothOff), (.identifying, .bluetoothOff):
            return .bluetoothUnavailable
        case (.bluetoothUnavailable, .bluetoothOn):
            return .discovering

        case (.discovering, .deviceChosen(let name)):
            return .connecting(name: name)
        case (.connecting(let name), .identified):
            // Firmware without a device-info characteristic is ready straight away.
            return next(.identifying(name: name), event, context: context)
        case (.identifying, .identified(let requiresCode)):
            return requiresCode ? .enteringSetupCode(problem: nil, lockedUntil: nil) : .choosingNetwork(problem: nil)
        case (.connecting, .linkFailed(let reason)), (.identifying, .linkFailed(let reason)):
            return .failed(.init(stage: .connect, reason: reason, recoveries: [.searchAgain]))

        case (.enteringSetupCode, .proofStarted):
            return .proving
        case (.proving, .proven):
            return .bindingBackend
        case (.bindingBackend, .backendVerified):
            return context.signedIn ? .attesting : .choosingNetwork(problem: nil)
        case (.bindingBackend, .backendNotBound), (.attesting, .attestationHeld), (.attesting, .attestationUnavailable):
            return .choosingNetwork(problem: nil)
        case (.bindingBackend, .backendMismatch(let reason)), (.attesting, .backendMismatch(let reason)):
            // Marked on the row that was in flight: Wi-Fi and the join never
            // happened, and the checklist must not show them done.
            return .failed(.init(stage: .prove, reason: reason, recoveries: [.closeSetup, .searchAgain]))
        case (.bindingBackend, .linkFailed(let reason)), (.attesting, .linkFailed(let reason)):
            return .failed(.init(stage: .prove, reason: reason, recoveries: [.searchAgain]))
        case (.proving, .proofRefused(let message, let lockedUntil)):
            return .enteringSetupCode(problem: message, lockedUntil: lockedUntil)
        case (.enteringSetupCode, .linkFailed(let reason)), (.proving, .linkFailed(let reason)):
            return .failed(.init(stage: .prove, reason: reason, recoveries: [.searchAgain]))

        case (.choosingNetwork, .networkSent(let ssid)):
            return .sending(ssid: ssid)
        case (.choosingNetwork, .linkFailed(let reason)):
            return .failed(.init(stage: .network, reason: reason, recoveries: [.searchAgain]))
        case (.sending(let ssid), .deviceJoining):
            return .joining(ssid: ssid)
        case (.sending(let ssid), .deviceJoined), (.joining(let ssid), .deviceJoined):
            return .associating(ssid: ssid)
        case (.sending, .joinRefused(let reason)), (.joining, .joinRefused(let reason)):
            return .choosingNetwork(problem: reason)
        case (.sending, .proofRefused(let message, let lockedUntil)):
            // The proof lapsed and could not be renewed: the code again, then the network.
            return .enteringSetupCode(problem: message, lockedUntil: lockedUntil)
        case (.sending, .linkFailed(let reason)), (.joining, .linkFailed(let reason)):
            // The outcome is unknown: the device may well have joined.
            return .failed(.init(stage: .join, reason: reason,
                                 recoveries: context.signedIn ? [.checkOnline, .searchAgain] : [.searchAgain]))

        case (.associating, .noAccount(let found)):
            return found ? .finished(.init(ssid: context.ssid))
                : .failed(.init(stage: .online,
                                reason: "Your SensorDyme said it joined \(context.ssid ?? "the network"), but this phone can't see it yet. "
                                    + "Check your phone is on the same Wi-Fi.",
                                recoveries: [.keepWaiting, .searchAgain]))
        case (.associating, .alreadyOnAccount):
            return .waitingForDevice(elapsed: 0)
        case (.associating, .needsClaim):
            if context.attestationHeld { return .claimingAutomatically }
            return .claimCodeOffered(reason: context.claimProblem ?? Onboarding.legacyClaimReason)
        case (.claimCodeOffered, .claimCodeChosen):
            return .enteringClaimCode(problem: nil)
        case (.claimingAutomatically, .claimed), (.claimingAutomatically, .alreadyOnAccount):
            return .waitingForDevice(elapsed: 0)
        case (.claimingAutomatically, .attestRefused(let reason, let ownedElsewhere)):
            return .failed(.init(stage: .account, reason: reason,
                                 recoveries: ownedElsewhere ? [.closeSetup] : [.enterClaimCode, .closeSetup]))
        case (.claimingAutomatically, .claimRefused(let reason)):
            // Not refused: the server could not be asked. The held attestation
            // can go again while its challenge lives.
            return .failed(.init(stage: .account, reason: reason, recoveries: [.retryClaim, .enterClaimCode]))
        case (.associating, .claimRefused(let reason)):
            // The account could not be asked (offline, server down).
            return .failed(.init(stage: .account, reason: reason, recoveries: [.retryClaim]))
        case (.enteringClaimCode, .claimSubmitted):
            return .claiming
        case (.claiming, .claimRefused(let reason)):
            return .enteringClaimCode(problem: reason)
        case (.claiming, .claimed):
            return .waitingForDevice(elapsed: 0)
        case (.waitingForDevice, .waitTick(let elapsed)):
            return .waitingForDevice(elapsed: elapsed)
        case (.waitingForDevice, .deviceOnline(let deviceID)):
            return .choosingMode(deviceID: deviceID)
        case (.waitingForDevice, .deviceSilent(let reason)):
            return .failed(.init(stage: .online, reason: reason, recoveries: [.keepWaiting]))
        case (.waitingForDevice, .claimRefused(let reason)):
            // The claim went through, but the device that reported in is another one.
            return .failed(.init(stage: .account, reason: reason, recoveries: [.retryClaim]))

        case (.choosingMode(let deviceID), .modeChosen(let mode)):
            return .activatingMode(deviceID: deviceID, mode: mode)
        case (.choosingMode(let deviceID), .modeSkipped):
            return .finished(.init(ssid: context.ssid, accountDeviceID: deviceID, alreadyOwned: context.alreadyOwned,
                                   onAccount: true))
        case (.activatingMode(let deviceID, _), .modeActivated(let mode)):
            return .finished(.init(ssid: context.ssid, accountDeviceID: deviceID, alreadyOwned: context.alreadyOwned,
                                   mode: mode, onAccount: true))
        case (.activatingMode, .modeRefused(let reason)):
            return .failed(.init(stage: .mode, reason: reason, recoveries: [.chooseMode, .skipMode]))
        case (.failed(let failure), .recover(let recovery)) where failure.recoveries.contains(recovery):
            return recover(recovery, from: failure, context: context)
        case (.failed, .recover(.searchAgain)):
            // Always possible: starting over never needs the old link.
            return .discovering

        // Starting over from anywhere before the device has its network.
        case (.connecting, .recover(.searchAgain)), (.identifying, .recover(.searchAgain)),
             (.enteringSetupCode, .recover(.searchAgain)), (.choosingNetwork, .recover(.searchAgain)),
             (.bindingBackend, .recover(.searchAgain)), (.attesting, .recover(.searchAgain)),
             (.claimCodeOffered, .recover(.searchAgain)),
             (.bluetoothUnavailable, .recover(.searchAgain)), (.discovering, .recover(.searchAgain)):
            return .discovering
        default:
            return nil
        }
    }

    private static func recover(_ recovery: Recovery, from failure: Failure, context: Context) -> State? {
        switch recovery {
        case .searchAgain: return .discovering
        case .enterCodeAgain: return .enteringSetupCode(problem: nil, lockedUntil: nil)
        case .chooseNetwork: return .choosingNetwork(problem: nil)
        case .checkOnline: return .associating(ssid: context.ssid ?? "")
        case .retryClaim: return context.signedIn ? .associating(ssid: context.ssid ?? "") : nil
        case .enterClaimCode: return context.signedIn ? .enteringClaimCode(problem: nil) : nil
        case .closeSetup:
            return .finished(.init(ssid: context.ssid, accountDeviceID: context.accountDeviceID,
                                   alreadyOwned: context.alreadyOwned, onAccount: context.accountDeviceID != nil))
        case .keepWaiting:
            // On the account already: wait for it to report. Otherwise look again.
            return context.accountDeviceID != nil ? .waitingForDevice(elapsed: 0) : .associating(ssid: context.ssid ?? "")
        case .chooseMode:
            return context.accountDeviceID.map { .choosingMode(deviceID: $0) }
        case .skipMode:
            return .finished(.init(ssid: context.ssid, accountDeviceID: context.accountDeviceID,
                                   alreadyOwned: context.alreadyOwned, onAccount: context.accountDeviceID != nil))
        }
    }

    /// What the machine needs to know beyond the state itself.
    struct Context: Equatable, Sendable {
        var signedIn = false
        var ssid: String?
        var accountDeviceID: Int?
        var alreadyOwned = false
        /// The device vouched for this account during setup (sd-claim-v1).
        var attestationHeld = false
        /// Why the device can't add itself, when that is known (said with the
        /// claim-code offer).
        var claimProblem: String?

        init(signedIn: Bool = false, ssid: String? = nil, accountDeviceID: Int? = nil, alreadyOwned: Bool = false) {
            self.signedIn = signedIn
            self.ssid = ssid
            self.accountDeviceID = accountDeviceID
            self.alreadyOwned = alreadyOwned
        }
    }

    // MARK: The account side, as pure decisions

    /// A device as the account lists it (GET /v1/devices), reduced to what onboarding needs.
    struct AccountDevice: Equatable, Sendable {
        let id: Int
        let name: String
        /// The SD- id the device reported (its health `device_id`); nil until it has reported.
        let hardwareID: String?
        let online: Bool
        let activePreset: String?
    }

    /// The account's row for the device on the other end of the Bluetooth link.
    ///
    /// Matched by the SD- id the device itself reported over Bluetooth, never
    /// by name or by "the only one": an account with two cameras would
    /// otherwise finish setting up the wrong one.
    static func match(_ devices: [AccountDevice], hardwareID: String?) -> AccountDevice? {
        guard let hardwareID, !hardwareID.isEmpty else { return nil }
        return devices.first { $0.hardwareID?.caseInsensitiveCompare(hardwareID) == .orderedSame }
    }

    /// After a claim: a device the claim added that has reported a DIFFERENT
    /// SD- id than the one set up over Bluetooth -- the claim code was for
    /// another unit. nil while nothing contradicts the claim.
    static func claimedOther(before: [AccountDevice], after: [AccountDevice], hardwareID: String?) -> AccountDevice? {
        let known = Set(before.map(\.id))
        return after.first { device in
            !known.contains(device.id) && device.hardwareID != nil
                && device.hardwareID?.caseInsensitiveCompare(hardwareID ?? "") != .orderedSame
        }
    }

    /// What the claim-code offer says for a device that cannot vouch for itself.
    static let legacyClaimReason =
        "This SensorDyme can't add itself to your account automatically. Its software may need an update."

    /// The backend's refusal of an attested claim (POST /v1/claims/attested),
    /// in the person's terms (§5, §7). `ownedElsewhere` ends the claim: no
    /// retry and no claim code can change it.
    static func attestedClaimMessage(status: Int?, code: String?) -> (reason: String, ownedElsewhere: Bool) {
        switch code {
        case "owned_elsewhere":
            return ("This SensorDyme belongs to another account, so it can't be added to this one. "
                    + "If it's yours, sign in with the account that first added it.", true)
        case "challenge_invalid":
            return ("Setup took too long, so your SensorDyme's confirmation expired.", false)
        case "device_unknown":
            return ("Your SensorDyme server doesn't know this device yet.", false)
        case "attestation_invalid":
            return ("Your SensorDyme server couldn't confirm this device is the one it knows.", false)
        default:
            break
        }
        switch status {
        case 409: return claimMessageOwnedElsewhere
        case 404: return ("Your SensorDyme server can't add devices automatically yet.", false)
        case 429: return ("Too many tries. Wait a few minutes, then try again.", false)
        case 401: return ("You've been signed out. Sign in again, then add the device.", false)
        default: return ("Your SensorDyme server couldn't add the device.", false)
        }
    }

    private static let claimMessageOwnedElsewhere = (
        reason: "This SensorDyme belongs to another account, so it can't be added to this one. "
            + "If it's yours, sign in with the account that first added it.", ownedElsewhere: true)

    /// A claim code as printed on the card: case and spaces forgiven, nothing else changed.
    static func normalizeClaimCode(_ text: String) -> String? {
        let cleaned = text.uppercased().filter { !$0.isWhitespace }
        guard !cleaned.isEmpty, cleaned.count <= 64,
              cleaned.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-") }) else { return nil }
        return cleaned
    }

    /// The backend's refusal of a claim, in the person's terms.
    static func claimMessage(status: Int?, code: String?, detail: String?) -> String {
        if code == "device_already_claimed" || status == 409 {
            // M8.4: "its owner has to remove it first" named a step that exists
            // nowhere -- neither the app nor the server can release a device.
            return "This SensorDyme is already on another account, so it can't be added to this one. "
                + "If it's yours, sign in with the account that first added it. Its Wi-Fi is set up "
                + "either way, so you can close setup."
        }
        switch status {
        case 404: return "That claim code isn't one the server knows. Check it against the card that came with your SensorDyme."
        case 429: return "Too many tries. Wait a few minutes, then enter the claim code again."
        case 401: return "You've been signed out. Sign in again, then add the device."
        default: return detail.map { "The server couldn't add the device: \($0)" } ?? "The server couldn't add the device. Try again."
        }
    }

    /// A monitoring mode the device can run, as onboarding offers it.
    struct Mode: Equatable, Sendable {
        let id: String
        let title: String
        let detail: String
        let available: Bool
        /// Why it is unavailable, when it is.
        let reason: String?
    }

    /// The mode to preselect: the one the device already runs, else the first
    /// available. Never one the device says it cannot run.
    static func recommendedMode(_ modes: [Mode], active: String?) -> Mode? {
        let usable = modes.filter(\.available)
        if let active, let current = usable.first(where: { $0.id == active || active.hasPrefix($0.id + ":") }) {
            return current
        }
        return usable.first
    }
}
