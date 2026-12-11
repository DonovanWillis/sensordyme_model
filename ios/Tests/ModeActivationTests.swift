import Foundation

// Run with ios/Tests/run.sh
// run.sh deps: ModeSwitchState PresetLibrary PresetName
//
// ModeActivation with a fake transport: the transport is chosen once, a local
// success withdraws the cloud's pending request (after the person has been
// told), a cloud request is tracked by its preset_command, and refusals are
// worded from the backend's code.

var failures = 0
func check(_ condition: Bool, _ what: String) {
    if condition { print("  ok   \(what)") } else { print("  FAIL \(what)"); failures += 1 }
}

let t0 = Date(timeIntervalSince1970: 1_000_000)

@MainActor
final class FakeTransport: ModeActivationTransport {
    var localReady: Bool
    var localReply: LocalSwitchReply = .confirmed("Switched — the camera confirmed the new mode.")
    var cloudReply: Result<PresetCommand?, ModeActivationCloudError> = .success(nil)
    var withdrawError: ModeActivationCloudError?
    private(set) var log: [String] = []

    init(localReady: Bool) { self.localReady = localReady }

    func switchLocally(_ name: String) async -> LocalSwitchReply {
        log.append("local \(name)")
        return localReply
    }

    func requestViaCloud(_ name: String, settings: [String: JSONValue]) async throws -> PresetCommand? {
        log.append("cloud \(name) \(settings.keys.sorted().joined(separator: ","))")
        return try cloudReply.get()
    }

    func withdrawCloudPending(commandID: String?) async throws {
        log.append("withdraw \(commandID ?? "-")")
        if let withdrawError { throw withdrawError }
    }
}

@MainActor
func run() async {
    print("the transport is chosen once:")
    check(ModeActivation.transport(for: .init(base: "a"), localReady: true) == .local, "local when the camera answers")
    check(ModeActivation.transport(for: .init(base: "a"), localReady: false) == .cloud, "cloud otherwise")
    check(ModeActivation.transport(for: .init(base: "a", changedSettings: ["k": .number(1)]), localReady: true) == .cloud,
          "changed settings always go through the cloud (validated, minimally encoded)")
    check(ModeActivation.Request(base: "driver_safety", variant: "strict").name == "driver_safety:strict", "name with variant")
    check(ModeActivation.Request(base: "driver_safety", variant: "").name == "driver_safety", "empty variant is the base")

    print("\na local switch: started, confirmed, then the cloud's pending request withdrawn:")
    do {
        let fake = FakeTransport(localReady: true)
        var updates: [ModeActivation.Update] = []
        var logAtFinish: [String] = []
        let result = await ModeActivation.activate(
            .init(base: "elderly_monitoring", knownCloudCommandID: "c9"), via: fake, now: { t0 }) { update in
                updates.append(update)
                if case .finished = update { logAtFinish = fake.log }
            }
        if case .started(let pending)? = updates.first {
            check(pending.transport == .local && pending.targetBase == "elderly_monitoring", "started: tagged local")
            check(pending.timeout == ModeActivation.localWindow, "with the local window")
        } else { check(false, "the first update is .started") }
        if case .confirmed(let confirmation, _) = result {
            check(confirmation == .init(base: "elderly_monitoring", at: t0), "confirmed by the camera, with when")
        } else { check(false, "a confirmed local switch is .confirmed (\(result))") }
        check(fake.log == ["local elderly_monitoring", "withdraw c9"],
              "the local POST, then DELETE pending for the known command (\(fake.log))")
        check(updates.count == 2, "exactly started + finished")
        check(logAtFinish == ["local elderly_monitoring"],
              "the person is told before the withdrawal runs (it never delays the confirmation)")
        check(ModeActivation.apply(result) == .init(pending: nil, failure: nil), "nothing left spinning or failed")
    }

    print("\na withdrawal that fails does not undo a confirmed local switch:")
    do {
        let fake = FakeTransport(localReady: true)
        fake.withdrawError = .init(message: "Can't reach the server", isUnreachable: true)
        let result = await ModeActivation.activate(.init(base: "baby_monitoring"), via: fake, now: { t0 })
        if case .confirmed = result { check(true, "still confirmed") } else { check(false, "still confirmed (\(result))") }
        check(fake.log.last == "withdraw -", "withdrawal attempted without a command id")
    }

    print("\nlocal outcomes that are not a switch:")
    do {
        let fake = FakeTransport(localReady: true)
        fake.localReply = .refused("role 'driver_safety' requires driver_attention")
        let refused = await ModeActivation.activate(.init(base: "baby_monitoring"), via: fake, now: { t0 })
        if case .failed(let f) = refused {
            check(f.failureKind == .refused && f.reason == "role 'driver_safety' requires driver_attention"
                  && f.transport == .local, "a role-floor refusal is a refusal with the camera's reason")
        } else { check(false, "refused") }
        check(!fake.log.contains { $0.hasPrefix("withdraw") }, "nothing withdrawn after a refusal")
        fake.localReply = .notConfirmed("The camera hasn't confirmed the new mode yet.")
        if case .failed(let f) = await ModeActivation.activate(.init(base: "baby_monitoring"), via: fake, now: { t0 }) {
            check(f.failureKind == .timedOut, "accepted but never reported: not confirmed in time")
        } else { check(false, "not confirmed") }
        fake.localReply = .failed("The camera isn't reachable on this network.")
        if case .failed(let f) = await ModeActivation.activate(.init(base: "baby_monitoring"), via: fake, now: { t0 }) {
            check(f.failureKind == .transport && f.reason == "The camera isn't reachable on this network.", "unreachable")
        } else { check(false, "transport failure") }
        check(!fake.log.contains { $0.hasPrefix("cloud") }, "a local attempt never silently doubles up on the cloud")
    }

    print("\na cloud switch is tracked by its preset_command:")
    do {
        let fake = FakeTransport(localReady: false)
        fake.cloudReply = .success(PresetCommand(id: "c1", target: "baby_monitoring", outcome: .pending,
                                                 requestedAt: t0, ageS: 0.2, timeoutS: 45,
                                                 deadlineAt: t0.addingTimeInterval(45)))
        let result = await ModeActivation.activate(.init(base: "baby_monitoring"), via: fake, now: { t0 })
        if case .awaitingDevice(let pending) = result {
            check(pending.commandID == "c1" && pending.stage == .pending && pending.transport == .cloud,
                  "tagged with the command id, stage pending, transport cloud")
            check(pending.timeout == 45 + ModeSwitchState.serverGrace, "the server's window")
            check(pending.requestedAt == t0.addingTimeInterval(-0.2), "the server's request time (by age_s)")
        } else { check(false, "awaiting the device (\(result))") }
        check(fake.log == ["cloud baby_monitoring "], "one POST, no settings, nothing withdrawn")
    }
    do {
        let fake = FakeTransport(localReady: true)
        fake.cloudReply = .success(nil)  // an older backend
        let result = await ModeActivation.activate(
            .init(base: "driver_safety", variant: "strict", changedSettings: ["drowsy_seconds": .number(1.5)]),
            via: fake, now: { t0 })
        if case .awaitingDevice(let pending) = result {
            check(pending.commandID == nil && pending.timeout == nil && pending.requestedAt == t0,
                  "no lifecycle record: the tap's time and the default window")
        } else { check(false, "awaiting") }
        check(fake.log == ["cloud driver_safety:strict drowsy_seconds"], "settings in the body, not the name")
    }

    print("\ncloud refusals:")
    func cloudFailure(_ error: ModeActivationCloudError) async -> ModeActivation.Result {
        let fake = FakeTransport(localReady: false)
        fake.cloudReply = .failure(error)
        return await ModeActivation.activate(.init(base: "driver_safety"), via: fake, now: { t0 })
    }
    if case .failed(let f) = await cloudFailure(.init(message: "this mode with these settings is 154 characters",
                                                      code: "preset_too_long", status: 400)) {
        check(f.failureKind == .refused && f.reason?.hasPrefix("Too many changed settings") == true,
              "preset_too_long is worded: \(f.reason ?? "nil")")
    } else { check(false, "preset_too_long") }
    if case .failed(let f) = await cloudFailure(.init(message: "Not Found", status: 404, endpointMissing: true)) {
        check(f.reason == ServerSupport.notSupported, "an older backend: not supported")
    } else { check(false, "endpoint missing") }
    if case .failed(let f) = await cloudFailure(.init(message: "timed out", isUnreachable: true)) {
        check(f.failureKind == .transport && f.reason == nil, "a transport failure keeps the generic wording")
    } else { check(false, "transport") }
    if case .sessionExpired(let m) = await cloudFailure(.init(message: "session expired", status: 401, isAuthFailure: true)) {
        check(m == "session expired", "a 401 ends the session")
    } else { check(false, "auth failure") }
}

await run()

print("\n\(failures == 0 ? "PASSED" : "\(failures) FAILED")")
exit(failures == 0 ? 0 : 1)
