import Foundation

// Run with ios/Tests/run.sh
// run.sh deps: PresetLibrary PresetName

var failures = 0
func check(_ condition: Bool, _ what: String) {
    if condition { print("  ok   \(what)") } else { print("  FAIL \(what)"); failures += 1 }
}

let t0 = Date(timeIntervalSince1970: 1_000_000)

func state(
    for name: String, active: String, custom: Bool = false,
    pending: ModeSwitchState.PendingSwitch? = nil, online: Bool = true,
    failure: ModeSwitchState.PendingSwitch? = nil, at offset: TimeInterval = 0
) -> ModeRowState {
    ModeSwitchState.state(
        for: name, activeBase: active, customMonitoringActive: custom,
        pending: pending, deviceOnline: online, failure: failure,
        now: t0.addingTimeInterval(offset)
    )
}

print("the plain cases:")
check(state(for: "driver_safety", active: "driver_safety") == .active,
      "the mode the device reports running shows active")
check(state(for: "baby_monitoring", active: "driver_safety") == .inactive,
      "every other mode shows inactive")

print("\ncustom monitoring suppresses every preset's active state:")
check(state(for: "driver_safety", active: "driver_safety", custom: true) == .inactive,
      "not even the preset that precedes custom monitoring reads as active")

print("\na switch in progress:")
let switchingToBaby = ModeSwitchState.PendingSwitch(targetBase: "baby_monitoring", requestedAt: t0)
check(state(for: "baby_monitoring", active: "driver_safety", pending: switchingToBaby) == .switching,
      "the targeted row shows switching")
check(state(for: "driver_safety", active: "driver_safety", pending: switchingToBaby) == .active,
      "the mode being switched AWAY from stays showing active until the new one " +
      "actually confirms — the device is still genuinely running it, and blanking " +
      "the row early would flash \"nothing active\" during every transition")
check(state(for: "elderly_monitoring", active: "driver_safety", pending: switchingToBaby) == .inactive,
      "an unrelated row is unaffected")

print("\noffline: queued, not spinning as if imminent:")
let switchingOffline = ModeSwitchState.PendingSwitch(targetBase: "security_monitoring", requestedAt: t0)
check(state(for: "security_monitoring", active: "driver_safety", pending: switchingOffline, online: false) == .queuedOffline,
      "an offline device shows queued, not switching")
check(state(for: "security_monitoring", active: "driver_safety", pending: switchingOffline, online: true) == .switching,
      "the same pending switch shows switching once the device is online")

print("\nno infinite spinner — a switch times out:")
let oldSwitch = ModeSwitchState.PendingSwitch(targetBase: "baby_monitoring", requestedAt: t0)
check(state(for: "baby_monitoring", active: "driver_safety", pending: oldSwitch, at: 5) == .switching,
      "still within the timeout window, still switching")
check(state(for: "baby_monitoring", active: "driver_safety", pending: oldSwitch, at: ModeSwitchState.switchTimeout - 0.01) == .switching,
      "just under the timeout, still switching")
if case .failed = state(for: "baby_monitoring", active: "driver_safety", pending: oldSwitch, at: ModeSwitchState.switchTimeout + 0.01) {
    print("  ok   just past the timeout, shows failed rather than spinning forever")
} else {
    print("  FAIL a switch past the timeout must not still show as switching"); failures += 1
}

print("\nan explicit failed state, distinct from just reverting to inactive:")
let failedSwitch = ModeSwitchState.PendingSwitch(targetBase: "elderly_monitoring", requestedAt: t0)
if case let .failed(message) = state(for: "elderly_monitoring", active: "driver_safety", failure: failedSwitch) {
    check(!message.isEmpty, "the failed state carries a message the user can act on")
} else {
    print("  FAIL a failed switch must render as .failed, not silently as .inactive"); failures += 1
}
check(state(for: "driver_safety", active: "driver_safety", failure: failedSwitch) == .active,
      "a failure on one row does not affect the row that is genuinely active")

print("\na retry after failure supersedes the old failure (rapid re-tap):")
// The caller clears `failure` the moment a new attempt starts — this asserts
// the state function itself does not need pending to "win" over a stale
// failure once the caller has cleared it.
check(state(for: "elderly_monitoring", active: "driver_safety",
            pending: ModeSwitchState.PendingSwitch(targetBase: "elderly_monitoring", requestedAt: t0),
            failure: nil) == .switching,
      "a fresh retry shows switching, not the old failure")

print("\nevery AI Custom transition the product spec calls out, both directions:")
let presets = ["driver_safety", "baby_monitoring", "elderly_monitoring", "security_monitoring"]
for target in presets {
    // AI Custom -> preset: nothing reads as active while custom is in charge,
    // and the moment a switch to `target` is requested it (and only it) shows
    // switching.
    let pending = ModeSwitchState.PendingSwitch(targetBase: target, requestedAt: t0)
    for candidate in presets {
        let expected: ModeRowState = candidate == target ? .switching : .inactive
        check(state(for: candidate, active: "driver_safety", custom: true, pending: pending) == expected,
              "AI Custom -> \(target): row for \(candidate) is \(expected)")
    }
}
for target in presets {
    // preset -> AI Custom is not itself representable as a ModeRowState (AI
    // Custom has no preset row) — what must hold is that once the device
    // confirms custom monitoring, no preset row claims to be active.
    check(state(for: target, active: target, custom: true) == .inactive,
          "\(target) -> AI Custom: \(target)'s own row stops reading as active")
}

print("\nreload() must not clobber a pendingSwitch written after it started fetching:")
// The bug found during the production QA pass: reload() and setMode() write
// and read `pendingSwitch` through two independent LatestRequestGuard
// instances that know nothing about each other. A tap that lands (writes
// pendingSwitch) AFTER a concurrent reload's network fetch already left the
// phone, but BEFORE that reload's response comes back, must not be erased by
// data that necessarily predates the tap.
do {
    let tapHappensAt = t0.addingTimeInterval(5)      // the user's tap
    let reloadStartedBeforeTap = t0.addingTimeInterval(4)  // reload() began fetching a moment earlier
    let freshTap = ModeSwitchState.PendingSwitch(targetBase: "baby_monitoring", requestedAt: tapHappensAt)
    check(!ModeSwitchState.shouldSyncPendingSwitch(current: freshTap, reloadStartedAt: reloadStartedBeforeTap),
          "a reload that started BEFORE the tap must not sync over it")
}
do {
    let reloadStartedAfterTap = t0.addingTimeInterval(10)
    let oldTap = ModeSwitchState.PendingSwitch(targetBase: "baby_monitoring", requestedAt: t0.addingTimeInterval(1))
    check(ModeSwitchState.shouldSyncPendingSwitch(current: oldTap, reloadStartedAt: reloadStartedAfterTap),
          "a reload that started AFTER the tap safely reflects it — sync is allowed")
}
check(ModeSwitchState.shouldSyncPendingSwitch(current: nil, reloadStartedAt: t0),
      "nothing pending means nothing to protect — always safe to sync")
do {
    // The exact instant they coincide: treated as safe (<=), matching how a
    // reload started in the SAME instant a tap that hasn't happened yet
    // cannot describe it.
    let sameInstant = ModeSwitchState.PendingSwitch(targetBase: "baby_monitoring", requestedAt: t0)
    check(ModeSwitchState.shouldSyncPendingSwitch(current: sameInstant, reloadStartedAt: t0),
          "a tap at exactly the reload's start time is treated as syncable")
}

print("\nrapid switching across every mode, ending on AI Custom, must not revert:")
// The exact scenario from the production QA report: a person taps through
// several modes quickly, landing on AI Custom last. A reload that started
// BEFORE that final tap — and so necessarily carries a server snapshot that
// predates it — must never be allowed to clobber it back to whatever mode was
// active a moment earlier. Modeled as a sequence of taps, each one
// immediately followed by a reload that was already in flight when the tap
// landed (the realistic race: the 10s poll timer firing mid-sequence).
do {
    let tapTimes: [(target: String, at: TimeInterval)] = [
        ("baby_monitoring", 1), ("elderly_monitoring", 2),
        ("security_monitoring", 3), ("driver_safety", 4),
    ]
    var current: ModeSwitchState.PendingSwitch?
    for tap in tapTimes {
        current = ModeSwitchState.PendingSwitch(
            targetBase: tap.target, requestedAt: t0.addingTimeInterval(tap.at))
    }
    // A reload that began before the very last tap must not sync over it.
    let reloadInFlightDuringSequence = t0.addingTimeInterval(3.5)
    check(!ModeSwitchState.shouldSyncPendingSwitch(current: current, reloadStartedAt: reloadInFlightDuringSequence),
          "a reload started mid-sequence must not clobber the tap that landed after it")

    // The final tap in the rapid sequence lands on AI Custom itself. Nothing
    // reads as active while it is pending — not even the mode it was
    // switching away from mid-flight — and a stale reload that predates it
    // must still be rejected the same way.
    let finalTapToCustom = t0.addingTimeInterval(5)
    for candidate in presets {
        check(state(for: candidate, active: "driver_safety", custom: true, pending: nil, at: 5) == .inactive,
              "once AI Custom is confirmed active, \(candidate) reads inactive even with nothing pending")
    }
    check(!ModeSwitchState.shouldSyncPendingSwitch(
        current: ModeSwitchState.PendingSwitch(targetBase: "", requestedAt: finalTapToCustom),
        reloadStartedAt: t0.addingTimeInterval(4.9)),
          "a reload that started just before the tap landing on AI Custom must not revert it")
}

print("\na refusal the backend explained is shown, not \"Didn't switch\":")
do {
    let refused = ModeSwitchState.PendingSwitch(
        targetBase: "baby_monitoring", requestedAt: t0,
        reason: "this device's role is 'driver_safety': preset 'baby_monitoring' would stop driver_attention")
    check(state(for: "baby_monitoring", active: "driver_safety", failure: refused)
          == .failed("this device's role is 'driver_safety': preset 'baby_monitoring' would stop driver_attention"),
          "the backend's detail is the row's message")
    let unexplained = ModeSwitchState.PendingSwitch(targetBase: "baby_monitoring", requestedAt: t0)
    check(state(for: "baby_monitoring", active: "driver_safety", failure: unexplained)
          == .failed("Didn't switch — tap to try again"),
          "a failure with no explanation keeps the generic message")
}

print("\na mode this device's role forbids is shown unavailable, with why:")
func roleState(_ name: String, active: String = "driver_safety", custom: Bool = false,
               unavailable: String?) -> ModeRowState {
    ModeSwitchState.state(for: name, activeBase: active, customMonitoringActive: custom,
                          pending: nil, deviceOnline: true, failure: nil, now: t0, unavailable: unavailable)
}
check(roleState("baby_monitoring", unavailable: "Not available for this device's role (Driver safety)")
      == .unavailable("Not available for this device's role (Driver safety)"), "unavailable carries its reason")
check(roleState("driver_safety", unavailable: "stale table") == .active,
      "a mode the device reports running is active, whatever the role table says")
check(roleState("baby_monitoring", unavailable: nil) == .inactive, "an allowed mode is just inactive")

print("\ncustom rules running ALONGSIDE the mode leave the mode active:")
// DeviceDetailView passes customMonitoringActive = true only when custom rules
// REPLACE the modes (AI Custom); on an additive role the mode keeps running.
check(state(for: "driver_safety", active: "driver_safety", custom: false) == .active,
      "additive: the driver mode row stays active beside the rules")
check(state(for: "driver_safety", active: "driver_safety", custom: true) == .inactive,
      "replacing: the mode row is not active")

print("\nevery row state is spoken, not only drawn:")
check(ModeRowState.active.spokenValue == "Active", "active says Active")
check(ModeRowState.switching.spokenValue == "Switching", "switching says so")
check(ModeRowState.failed("x").spokenValue == "Switch failed", "a failure says so")
check(ModeRowState.unavailable("role").spokenValue == "Not available on this device", "unavailable says so")
check(ModeRowState.queuedOffline.spokenValue.contains("reconnect"), "queued says it waits for the device")
check(ModeRowState.inactive.spokenValue.isEmpty, "an idle row adds nothing")

print("\nselected is not the same as monitoring:")
let notMonitoring = ModeSwitchState.state(for: "driver_safety", activeBase: "driver_safety", customMonitoringActive: false,
                                          pending: nil, deviceOnline: true, failure: nil, now: t0,
                                          notMonitoring: "Not monitoring — face model missing")
check(notMonitoring == .activeNotMonitoring("Not monitoring — face model missing"),
      "a failed device's mode is never plain active")
check(notMonitoring.isSelected && !(notMonitoring == .active), "it is still the selected mode")
check(ModeRowState.active.isSelected && !ModeRowState.inactive.isSelected, "isSelected")
check(ModeSwitchState.state(for: "elderly_monitoring", activeBase: "driver_safety", customMonitoringActive: false,
                            pending: nil, deviceOnline: true, failure: nil, now: t0,
                            notMonitoring: "x") == .inactive, "only the running mode carries it")
check(notMonitoring.spokenValue == "Selected, not monitoring", "spoken")

print("\nan unconfirmed status (stale health) is never the green check (M8.1):")
let unconfirmed = ModeSwitchState.state(for: "driver_safety", activeBase: "driver_safety", customMonitoringActive: false,
                                        pending: nil, deviceOnline: true, failure: nil, now: t0,
                                        unconfirmed: "Status unknown — not updated for 45 s")
check(unconfirmed == .activeUnconfirmed("Status unknown — not updated for 45 s"), "stale status: not .active")
check(unconfirmed.isSelected && !(unconfirmed == .active), "still the selected mode")
check(unconfirmed.spokenValue == "Selected, status unknown", "spoken")
check(ModeSwitchState.state(for: "driver_safety", activeBase: "driver_safety", customMonitoringActive: false,
                            pending: nil, deviceOnline: true, failure: nil, now: t0,
                            notMonitoring: "Stopped", unconfirmed: "Status unknown")
      == .activeNotMonitoring("Stopped"), "a reported failure/stop outranks unknown")
check(ModeSwitchState.state(for: "elderly_monitoring", activeBase: "driver_safety", customMonitoringActive: false,
                            pending: nil, deviceOnline: true, failure: nil, now: t0,
                            unconfirmed: "x") == .inactive, "only the running mode carries it")


// MARK: - WP8: reconciling with the backend's preset_command

let driverName = "driver_safety@distraction_seconds=3,drowsy_seconds=2,enable_hands=true,eyes_down_seconds=2.5,glance_min_count=5,perclos_threshold=0.15,phone_use_seconds=2"
func command(_ target: String, _ outcome: PresetCommand.Outcome, id: String = "c1", age: Double? = 3,
             timeout: Double? = 45, code: String? = nil, reason: String? = nil, acked: Bool = false) -> PresetCommand {
    PresetCommand(id: id, target: target, outcome: outcome, requestedAt: t0.addingTimeInterval(-(age ?? 0)),
                  ageS: age, timeoutS: timeout, ackedAt: acked ? t0 : nil, code: code, reason: reason)
}
func reconcile(_ pending: ModeSwitchState.PendingSwitch?, failure: ModeSwitchState.PendingSwitch? = nil,
               desired: String?, _ cmd: PresetCommand?, refusal: String? = nil,
               startedAt: TimeInterval = 100, now: TimeInterval = 100) -> ModeSwitchState.Reconciled {
    ModeSwitchState.reconcile(pending: pending, failure: failure, desiredPreset: desired, command: cmd,
                              deviceRefusal: refusal, reloadStartedAt: t0.addingTimeInterval(startedAt),
                              now: t0.addingTimeInterval(now))
}

print("\na stale desired_preset whose request timed out does not re-arm the spinner (A1-2, BE-2):")
do {
    // The production state: desired_preset still names the 154-char driver
    // request, preset_command says it timed out, nothing is being tracked.
    let stale = command(driverName, .timedOut, age: 600, code: "timed_out")
    let after = reconcile(nil, desired: driverName, stale)
    check(after.pending == nil, "no switch is tracked from a leftover desired_preset")
    check(after.failure == nil, "and no failure is invented for a request this view never made")
    check(ModeSwitchState.state(for: "driver_safety", activeBase: "elderly_monitoring", customMonitoringActive: false,
                                pending: after.pending, deviceOnline: true, failure: after.failure,
                                now: t0.addingTimeInterval(100)) == .inactive,
          "the Driver Safety row reads plainly inactive, not Switching / Didn't confirm")
    // On every following reload too.
    let again = reconcile(after.pending, failure: after.failure, desired: driverName, stale, startedAt: 104, now: 104)
    check(again.pending == nil && again.failure == nil, "a second reload still does not re-arm it")
    // The old behaviour, for contrast: with no lifecycle record desired_preset is believed.
    check(reconcile(nil, desired: driverName, nil).pending?.targetBase == "driver_safety",
          "(an older backend without preset_command still tracks desired_preset)")
}

print("\nthis view's own cloud switch follows its preset_command:")
do {
    let mine = ModeSwitchState.PendingSwitch(targetBase: "baby_monitoring", requestedAt: t0.addingTimeInterval(90),
                                             transport: .cloud, commandID: "c1", stage: .pending)
    let pending = reconcile(mine, desired: "baby_monitoring", command("baby_monitoring", .pending))
    check(pending.pending?.requestedAt == mine.requestedAt, "pending: keeps the tap's own time")
    check(pending.pending?.timeout == 45 + ModeSwitchState.serverGrace, "and takes the server's window, not 20 s")
    check(pending.pending?.stage == .pending, "stage pending")
    let applying = reconcile(mine, desired: "baby_monitoring", command("baby_monitoring", .pending, acked: true))
    check(applying.pending?.stage == .applying, "the device said it is applying it: stage applying")
    let timedOut = reconcile(mine, desired: nil, command("baby_monitoring", .timedOut, code: "timed_out"))
    check(timedOut.pending == nil && timedOut.failure?.failureKind == .timedOut, "timed_out ends it as a timeout")
    let refused = reconcile(mine, desired: nil, command("baby_monitoring", .refused, code: "switch_failed",
                                                       reason: "the device could not start this mode"))
    check(refused.failure?.failureKind == .refused && refused.failure?.reason == "the device could not start this mode",
          "refused carries the device's reason")
    let tooLong = reconcile(mine, desired: nil, command("baby_monitoring", .refused, code: "preset_too_long",
                                                       reason: "this mode is 154 characters; max_len 128"))
    check(tooLong.failure?.reason?.contains("settings") == true, "a developer-worded reason is replaced by words")
    let local = reconcile(mine, desired: nil, command("baby_monitoring", .superseded, code: "local_switch",
                                                     reason: "'elderly_monitoring' was chosen on the device"))
    check(local.failure?.failureKind == .superseded, "superseded by a choice on the device says so")
    let withdrawn = reconcile(mine, desired: nil, command("baby_monitoring", .superseded, code: "withdrawn"))
    check(withdrawn.pending == nil && withdrawn.failure == nil, "withdrawn by this app: nothing to explain")
    let confirmed = reconcile(mine, desired: nil, command("baby_monitoring", .confirmed))
    check(confirmed.pending == nil && confirmed.failure == nil, "confirmed: the row goes by the device's report")
    let other = reconcile(mine, desired: "baby_monitoring", command("baby_monitoring", .timedOut, id: "old"))
    check(other.failure == nil, "an older request's outcome is not this switch's failure")
}

print("\na switch first noticed from the server takes the server's age, not 'now':")
do {
    let noticed = reconcile(nil, desired: "security_monitoring", command("security_monitoring", .pending, age: 30),
                            now: 0)
    check(noticed.pending?.requestedAt == t0.addingTimeInterval(-30), "requested 30 s ago by the server's clock")
    check(noticed.pending?.commandID == "c1" && noticed.pending?.transport == .cloud, "tagged with its command")
}

print("\na local switch in flight is not cleared by a reload (A1-6):")
do {
    let local = ModeSwitchState.PendingSwitch(targetBase: "elderly_monitoring", requestedAt: t0.addingTimeInterval(50),
                                              transport: .local, timeout: 32)
    // The reload started AFTER the tap, sees no desired_preset at all.
    let after = reconcile(local, desired: nil, nil, startedAt: 60, now: 60)
    check(after.pending == local, "desired_preset nil does not clear it")
    let afterCmd = reconcile(local, desired: nil, command("driver_safety", .timedOut), startedAt: 60, now: 60)
    check(afterCmd.pending == local, "nor does an unrelated cloud outcome")
    check(ModeSwitchState.state(for: "elderly_monitoring", activeBase: "driver_safety", customMonitoringActive: false,
                                pending: local, deviceOnline: true, failure: nil,
                                now: t0.addingTimeInterval(50 + 25)) == .switching,
          "still switching 25 s in (its own 32 s window, not the 20 s default)")
    if case .failed = ModeSwitchState.state(for: "elderly_monitoring", activeBase: "driver_safety",
                                            customMonitoringActive: false, pending: local, deviceOnline: true,
                                            failure: nil, now: t0.addingTimeInterval(50 + 33)) {
        check(true, "and past its window it stops spinning")
    } else { check(false, "a local switch past its window must not spin for ever") }
}

print("\na device refusal still wins over waiting:")
do {
    let mine = ModeSwitchState.PendingSwitch(targetBase: "baby_monitoring", requestedAt: t0, commandID: "c1")
    let after = reconcile(mine, desired: "baby_monitoring", command("baby_monitoring", .pending), refusal: "Role forbids it")
    check(after.pending == nil && after.failure?.reason == "Role forbids it" && after.failure?.failureKind == .refused,
          "the device's reason is the failure")
}

print("\nthe camera's local confirmation outranks a stale cloud report for a while:")
do {
    let confirmation = ModeSwitchState.LocalConfirmation(base: "elderly_monitoring", at: t0)
    check(ModeSwitchState.effectiveActiveBase(cloud: "driver_safety", local: confirmation, now: t0.addingTimeInterval(5))
          == "elderly_monitoring", "just confirmed locally: the local mode")
    check(ModeSwitchState.effectiveActiveBase(cloud: "driver_safety", local: confirmation,
                                              now: t0.addingTimeInterval(ModeSwitchState.localConfirmationHold + 1))
          == "driver_safety", "after the hold the cloud's report is believed again")
    check(ModeSwitchState.effectiveActiveBase(cloud: "driver_safety", local: nil, now: t0) == "driver_safety", "no local: cloud")
}

print("\none phase vocabulary: requested -> pending -> applying -> active | degraded | unavailable | failed:")
do {
    var p = ModeSwitchState.PendingSwitch(targetBase: "baby_monitoring", requestedAt: t0)
    check(ModeSwitchState.phase(.switching, pending: p, failure: nil) == .requested, "requested")
    p.stage = .pending
    check(ModeSwitchState.phase(.switching, pending: p, failure: nil) == .pending, "pending")
    p.stage = .applying
    check(ModeSwitchState.phase(.switching, pending: p, failure: nil) == .applying, "applying")
    check(ModeSwitchState.phase(.active, pending: nil, failure: nil) == .active, "active")
    check(ModeSwitchState.phase(.activeNotMonitoring("x"), pending: nil, failure: nil) == .degraded("x"), "degraded")
    check(ModeSwitchState.phase(.unavailable("r"), pending: nil, failure: nil) == .unavailable("r"), "unavailable")
    var f = p; f.failureKind = .refused
    check(ModeSwitchState.phase(.failed("no"), pending: nil, failure: f) == .failed(.refused, "no"), "failed, refused")
    check(ModeSwitchState.phase(.failed("late"), pending: p, failure: nil) == .failed(.timedOut, "late"),
          "a pending switch past its window is a timeout")
}

print("\neach transition is announced to VoiceOver once:")
do {
    var announcer = ModeSwitchAnnouncer()
    let title = "Baby Monitoring"
    check(announcer.announcement(mode: "baby", title: title, phase: .idle) == nil, "the first state is only remembered")
    check(announcer.announcement(mode: "baby", title: title, phase: .requested) == "Switching to Baby Monitoring",
          "idle -> switching is said")
    check(announcer.announcement(mode: "baby", title: title, phase: .pending) == nil,
          "requested -> pending is the same 'Switching' and is not repeated")
    check(announcer.announcement(mode: "baby", title: title, phase: .applying) == nil, "nor applying")
    check(announcer.announcement(mode: "baby", title: title, phase: .active) == "Baby Monitoring is running", "running")
    check(announcer.announcement(mode: "baby", title: title, phase: .active) == nil, "the next reload says nothing")
    check(announcer.announcement(mode: "baby", title: title, phase: .failed(.timedOut, "a"))?.contains("didn't switch") == true,
          "a failure is said")
    check(announcer.announcement(mode: "baby", title: title, phase: .failed(.timedOut, "b")) == nil,
          "a reworded reason is not a new transition")
    check(announcer.announcement(mode: "other", title: "Other", phase: .active) == nil,
          "another mode's first sighting is silent too")
}

print("\n\(failures == 0 ? "PASSED" : "\(failures) FAILED")")
exit(failures == 0 ? 0 : 1)
