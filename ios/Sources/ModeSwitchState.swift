import Foundation

/// What a single mode row on the Monitoring mode card should show, derived
/// from explicit facts rather than inferred from strings that mean something
/// else. Before this, "is this row active" was `activeBase == preset.name`
/// and "is this row switching" was `Preset.split(switchingTo).base ==
/// preset.name` — two independent boolean checks with no shared state
/// machine between them, no distinct failure state (a failed switch just
/// cleared `switchingTo` and showed a generic banner, so the row silently
/// reverted to "inactive" with nothing explaining why), and no distinct
/// offline state (a switch requested against an offline device span forever,
/// because nothing timed it out or knew the device wasn't there to confirm).
enum ModeRowState: Equatable {
    /// Not the active mode, and nothing is happening to it.
    case inactive
    /// A switch to this mode was just requested and the device is online —
    /// expected to confirm within a poll cycle or two.
    case switching
    /// A switch to this mode was requested, but the device isn't currently
    /// online to receive it. Not a failure: the command is stored server-side
    /// (`desired_preset`) and will apply the moment the device reconnects —
    /// see cloud/app.py's convergence logic. Showing this as "switching"
    /// would imply imminent completion that may not come for hours.
    case queuedOffline
    /// The device has confirmed this mode is what it's actually running.
    case active
    /// The device runs this mode but is NOT monitoring (failed, or stopped),
    /// with what it says. Never a green checkmark: selected is not protected.
    case activeNotMonitoring(String)
    /// The device runs this mode, but whether it is monitoring can't be
    /// confirmed right now (stale health, or the status is unknown). Never the
    /// green check, and not a failure either (M8.1).
    case activeUnconfirmed(String)
    /// A switch to this mode was requested and did not succeed — either the
    /// request itself failed, or it never confirmed before the timeout.
    case failed(String)
    /// This device cannot run this mode (its deployment role forbids it), with
    /// the reason. Shown, not hidden: the person should see why it is not there.
    case unavailable(String)

    var isUnavailable: Bool {
        if case .unavailable = self { return true }
        return false
    }

    /// The device runs this mode, whether or not it is monitoring.
    var isSelected: Bool {
        switch self {
        case .active, .activeNotMonitoring, .activeUnconfirmed: true
        default: false
        }
    }

    /// The row's state for VoiceOver. On screen it is a checkmark, a spinner or
    /// an icon; the reason texts are already read as part of the row's label.
    var spokenValue: String {
        switch self {
        case .inactive: ""
        case .switching: "Switching"
        case .queuedOffline: "Waiting for the device to reconnect"
        case .active: "Active"
        case .activeNotMonitoring: "Selected, not monitoring"
        case .activeUnconfirmed: "Selected, status unknown"
        case .failed: "Switch failed"
        case .unavailable: "Not available on this device"
        }
    }
}

enum ModeSwitchState {
    /// A switch that hasn't confirmed within this long is treated as failed
    /// rather than left spinning forever. Generous relative to the uplink's
    /// default 5s poll interval (core/uplink.py's poll_interval_s) — a normal
    /// switch confirms within one or two poll cycles, so 20s gives real
    /// margin for a slow network without approaching what a user would
    /// perceive as "stuck."
    static let switchTimeout: TimeInterval = 20

    /// One request the UI is tracking: which mode was asked for, and when —
    /// the "when" is what makes the timeout above possible to enforce.
    ///
    /// `targetBase` is the preset's base name with any ":variant" suffix
    /// already stripped (Preset.split does this in Models.swift). Splitting
    /// happens on the caller's side rather than in this file on purpose: this
    /// file has no dependency on Models.swift, which is what lets
    /// ios/Tests/run.sh compile and run it standalone, concatenated only with
    /// its own test file — the same convention every other pure-logic file in
    /// this app follows.
    struct PendingSwitch: Equatable {
        /// Which path carries a switch. A local one is the camera's own answer
        /// on this network and is never cleared by a cloud reload; a cloud
        /// one is reconciled against the backend's preset_command.
        enum Transport: String, Equatable, Sendable {
            case cloud, local
        }

        /// How far a switch has got (requested -> pending -> applying).
        enum Stage: String, Equatable, Sendable {
            /// Tapped; no one has acknowledged it yet.
            case requested
            /// The server stored it and is delivering it to the device.
            case pending
            /// The device said it is applying it (a model load can take a while).
            case applying
        }

        /// Why a switch did not happen, for wording and for VoiceOver.
        enum FailureKind: String, Equatable, Sendable {
            /// The device or the backend refused it, with a reason.
            case refused
            /// Not confirmed within its window.
            case timedOut = "timed_out"
            /// Something newer replaced it (a mode chosen on the device).
            case superseded
            /// The request never got through.
            case transport
        }

        let targetBase: String
        let requestedAt: Date
        /// For a failure: what the backend said when it refused the switch (a
        /// role that forbids the mode, say). nil = no explanation available,
        /// so the generic "Didn't switch" applies.
        var reason: String? = nil
        var transport: Transport = .cloud
        /// The backend's preset_command id, once it answered: only THAT
        /// request's outcome resolves this switch.
        var commandID: String? = nil
        var stage: Stage = .requested
        /// How long to keep saying "Switching" before it reads as not
        /// confirmed. nil = `ModeSwitchState.switchTimeout`. A cloud request
        /// takes the server's own window (preset_command), so the phone does
        /// not give up at 20 s while the server still waits 45.
        var timeout: TimeInterval? = nil
        /// For a failure: what kind. nil = unexplained.
        var failureKind: FailureKind? = nil

        var window: TimeInterval { timeout ?? ModeSwitchState.switchTimeout }
    }

    /// A switch the camera itself confirmed over the local link. Until the
    /// cloud reports the same mode (the camera reports on its next poll), this
    /// is the freshest truth about what runs: without it the row fell back to
    /// the old mode right after "Switched" (audit A1-6).
    struct LocalConfirmation: Equatable {
        let base: String
        let at: Date
    }

    /// How long a local confirmation outranks a cloud report that disagrees.
    /// A few uplink polls: by then the cloud has heard from the camera.
    static let localConfirmationHold: TimeInterval = 30

    /// The mode the row should treat as running: the cloud's report, unless
    /// the camera confirmed a different one over the local link moments ago.
    static func effectiveActiveBase(cloud: String, local: LocalConfirmation?, now: Date) -> String {
        guard let local, !local.base.isEmpty, local.base != cloud,
              now.timeIntervalSince(local.at) <= localConfirmationHold else { return cloud }
        return local.base
    }

    /// Pure derivation — no I/O, no SwiftUI, fully unit-testable. Every
    /// argument is a fact already available on DeviceDetailView; this
    /// function's only job is to not let any of them get inferred wrong.
    ///
    /// - Parameters:
    ///   - customMonitoringActive: custom rules REPLACE the modes (AI Custom).
    ///     False when they run beside the mode (an additive role), where the
    ///     mode the device runs is still active.
    ///   - unavailable: why this device cannot run this mode, or nil.
    ///   - notMonitoring: when the device reports it is not monitoring (failed
    ///     or stopped), what to say; the active row then never reads active.
    static func state(
        for presetName: String,
        activeBase: String,
        customMonitoringActive: Bool,
        pending: PendingSwitch?,
        deviceOnline: Bool,
        failure: PendingSwitch?,
        now: Date,
        unavailable: String? = nil,
        notMonitoring: String? = nil,
        unconfirmed: String? = nil
    ) -> ModeRowState {
        // A failure is scoped to the specific mode it happened for. Once the
        // user taps a DIFFERENT mode, the old failure is superseded (the
        // caller clears it) rather than following them to a row it no longer
        // describes.
        if let failure, failure.targetBase == presetName {
            return .failed(failure.reason ?? "Didn't switch — tap to try again")
        }

        if let pending, pending.targetBase == presetName {
            if now.timeIntervalSince(pending.requestedAt) > pending.window {
                // Ambiguous whether the command is still sitting queued
                // server-side or genuinely lost — either way, "still
                // switching" stops being an honest description at this point.
                return .failed("Didn't confirm in time — tap to try again")
            }
            return deviceOnline ? .switching : .queuedOffline
        }

        // No base mode reads as active while a custom configuration is in
        // charge — see DeviceDetailView's existing customMonitoringActive
        // handling, unchanged by this state machine.
        if !customMonitoringActive && activeBase == presetName {
            if let notMonitoring { return .activeNotMonitoring(notMonitoring) }
            if let unconfirmed { return .activeUnconfirmed(unconfirmed) }
            return .active
        }

        // After `.active`: a device reporting it runs this mode is believed,
        // whatever the role table says.
        if let unavailable {
            return .unavailable(unavailable)
        }

        return .inactive
    }

    /// Whether a `reload()` that started at `reloadStartedAt` is allowed to
    /// overwrite (or clear) `current`.
    ///
    /// The race this closes: `reload()` is one of three independent triggers
    /// (on-appear, a timer, pull-to-refresh) and takes two network round
    /// trips. A user's tap can write a fresh `pendingSwitch` optimistically
    /// AFTER an in-flight reload's fetch already left the phone but BEFORE
    /// that reload's response comes back and tries to reconcile — at which
    /// point the fetch describes server state from before the tap even
    /// existed. Applying it would silently erase a switch the user just
    /// started, with no error and no visual explanation: the exact "looks
    /// like nothing happened" shape as the bugs LatestRequestGuard already
    /// fixed, but LatestRequestGuard's own token ordering can't catch this
    /// one — `pendingSwitch` is written by setMode() and read by reload(),
    /// two independent guards that don't know about each other.
    ///
    /// The fix is ordering by TIME rather than by request sequence: a
    /// `pendingSwitch` written after this reload's fetch began is provably
    /// describing something the fetch could not have known about, so this
    /// reload must leave it alone. The NEXT reload cycle starts after that
    /// write and will resolve it correctly.
    static func shouldSyncPendingSwitch(current: PendingSwitch?, reloadStartedAt: Date) -> Bool {
        guard let current else { return true }  // nothing to protect
        return current.requestedAt <= reloadStartedAt
    }

    // MARK: reconciling with the backend (preset_command)

    /// What a reload does to the tracked switch and failure.
    struct Reconciled: Equatable {
        var pending: PendingSwitch?
        var failure: PendingSwitch?
    }

    /// The switch a reload should leave on screen, from the backend's own
    /// record of the request (`preset_command`) when it has one, else from
    /// `desired_preset` as before.
    ///
    /// - A switch made over the local link is never touched here: the camera's
    ///   answer settles it (ModeActivation), and a cloud snapshot cannot know
    ///   about it (audit A1-6). Its own window still times it out in `state`.
    /// - A request the backend says is over (timed_out, refused, superseded,
    ///   confirmed) never re-arms the spinner, even while an old backend row
    ///   still carries its desired_preset (audit A1-2, BE-2). It is shown as a
    ///   failure only when it is THIS switch's request.
    /// - `deviceRefusal`: the device's own refusal of the tracked switch
    ///   (DeviceRefusal.forPreset), which wins over waiting.
    static func reconcile(
        pending current: PendingSwitch?,
        failure: PendingSwitch?,
        desiredPreset: String?,
        command: PresetCommand?,
        deviceRefusal: String? = nil,
        reloadStartedAt: Date,
        now: Date
    ) -> Reconciled {
        let unchanged = Reconciled(pending: current, failure: failure)
        guard shouldSyncPendingSwitch(current: current, reloadStartedAt: reloadStartedAt) else { return unchanged }
        if current?.transport == .local { return unchanged }

        if let current, let deviceRefusal {
            var refused = current
            refused.reason = deviceRefusal
            refused.failureKind = .refused
            return Reconciled(pending: nil, failure: refused)
        }

        if let command {
            let base = command.base
            let mine = current.map { $0.targetBase == base && ($0.commandID == nil || $0.commandID == command.id) } ?? false
            switch command.outcome {
            case .pending:
                var tracked = PendingSwitch(
                    targetBase: base,
                    requestedAt: mine ? current!.requestedAt : (command.requestedAt(relativeTo: now) ?? now),
                    transport: .cloud, commandID: command.id,
                    stage: command.ackedAt != nil ? .applying : .pending,
                    timeout: command.waitWindow.map { $0 + serverGrace })
                if mine, let current, current.stage == .applying { tracked.stage = .applying }
                return Reconciled(pending: tracked, failure: failure?.targetBase == base ? nil : failure)
            case .confirmed:
                if mine { return Reconciled(pending: nil, failure: failure?.targetBase == base ? nil : failure) }
            case .refused, .timedOut, .superseded, .unknown:
                if mine, let current {
                    var ended = current
                    ended.commandID = command.id
                    switch command.outcome {
                    case .refused:
                        ended.failureKind = .refused
                        ended.reason = refusalText(command)
                    case .timedOut:
                        ended.failureKind = .timedOut
                        ended.reason = "The device didn't confirm in time — tap to try again"
                    case .superseded where command.code == "local_switch":
                        ended.failureKind = .superseded
                        ended.reason = "Replaced by a mode chosen on the device"
                    default:
                        // Withdrawn by this app, or AI Custom took over: nothing to explain.
                        return Reconciled(pending: nil, failure: failure)
                    }
                    return Reconciled(pending: nil, failure: ended)
                }
            }
            // The command is over, or not this switch's: a desired_preset for the
            // same request is a leftover, never a reason to spin again.
            if !command.isPending, let desired = desiredPreset, PresetName.parse(desired).base == base,
               command.target == desired || current == nil {
                let keep = current.flatMap { $0.targetBase == base ? nil : $0 }
                return Reconciled(pending: keep, failure: failure)
            }
        }

        // No lifecycle record (an older backend): desired_preset is the authority.
        guard let desired = desiredPreset else { return Reconciled(pending: nil, failure: failure) }
        let desiredBase = PresetName.parse(desired).base
        if current?.targetBase == desiredBase { return unchanged }
        return Reconciled(pending: PendingSwitch(targetBase: desiredBase, requestedAt: now, stage: .pending),
                          failure: failure)
    }

    /// Slack on top of the server's window before the phone itself calls a
    /// cloud switch late: the server resolves it first, on the device's poll.
    static let serverGrace: TimeInterval = 5

    private static func refusalText(_ command: PresetCommand) -> String {
        if let reason = command.reason.flatMap(PresetAvailability.readableReason) { return reason }
        switch command.code {
        case "role_forbids_preset": return "Not available for this device's role"
        case "preset_too_long": return "Too many changed settings for the device — reset some to defaults"
        default: return "The device couldn't start this mode"
        }
    }

    // MARK: one vocabulary for the whole switch

    /// The switch's lifecycle as one state machine, for the picker and the
    /// active-monitoring card: requested -> pending -> applying -> active |
    /// degraded | unavailable | failed.
    enum Phase: Equatable {
        case idle
        case requested
        case pending
        /// Waiting for a device that is not online: stored, applies on reconnect.
        case queuedOffline
        case applying
        case active
        /// Selected but not (or not confirmably) monitoring.
        case degraded(String)
        case unavailable(String)
        case failed(PendingSwitch.FailureKind?, String)

        /// A short word for the state, for the row and for VoiceOver.
        var word: String {
            switch self {
            case .idle: ""
            case .requested, .pending, .applying: "Switching"
            case .queuedOffline: "Waiting for the device"
            case .active: "Running"
            case .degraded: "Selected, not confirmed monitoring"
            case .unavailable: "Not available"
            case .failed: "Didn't switch"
            }
        }

        /// Comparable identity for "is this a new state" (reasons may be
        /// reworded between reloads without being a new transition).
        var key: String {
            switch self {
            case .idle: "idle"
            case .requested, .pending, .applying: "switching"
            case .queuedOffline: "queued"
            case .active: "active"
            case .degraded: "degraded"
            case .unavailable: "unavailable"
            case .failed: "failed"
            }
        }
    }

    static func phase(_ row: ModeRowState, pending: PendingSwitch?, failure: PendingSwitch?) -> Phase {
        switch row {
        case .inactive: return .idle
        case .switching:
            switch pending?.stage ?? .requested {
            case .requested: return .requested
            case .pending: return .pending
            case .applying: return .applying
            }
        case .queuedOffline: return .queuedOffline
        case .active: return .active
        case .activeNotMonitoring(let text), .activeUnconfirmed(let text): return .degraded(text)
        case .unavailable(let text): return .unavailable(text)
        case .failed(let text):
            let kind = failure?.failureKind ?? (pending != nil ? .timedOut : nil)
            return .failed(kind, text)
        }
    }
}

/// Says each mode-switch transition to VoiceOver exactly once (audit A6-8).
///
/// The first state seen for a mode is only remembered: opening the screen must
/// not read out every row. After that, a change of phase (switching, running,
/// didn't switch, ...) produces one sentence; the same phase seen again on the
/// next reload produces nothing, even if its reason was reworded.
struct ModeSwitchAnnouncer {
    private var last: [String: String] = [:]

    init() {}

    mutating func announcement(mode: String, title: String, phase: ModeSwitchState.Phase) -> String? {
        let key = phase.key
        defer { last[mode] = key }
        guard let previous = last[mode], previous != key else { return nil }
        switch phase {
        case .idle, .unavailable:
            return nil
        case .requested, .pending, .applying:
            return "Switching to \(title)"
        case .queuedOffline:
            return "\(title) will start when the device reconnects"
        case .active:
            return "\(title) is running"
        case .degraded(let text):
            return "\(title) is selected. \(text)"
        case .failed(_, let text):
            return "\(title) didn't switch. \(text)"
        }
    }

    /// Forget a mode, so its next state is remembered silently again.
    mutating func reset(_ mode: String? = nil) {
        if let mode { last[mode] = nil } else { last = [:] }
    }
}
