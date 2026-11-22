import Foundation

// One way to switch a device's monitoring mode, for every surface that offers
// it (the mode picker, variant chips, the Advanced/preset screen, Presentation
// mode, the local-only device screen).
//
// There used to be three paths with two transports and two payload shapes
// (audit A1-3, A6-3): the preset screen always went through the cloud with
// every setting; the picker went local when the camera answered this phone and
// never told the cloud, so the cloud's older request flipped the device back
// on its next poll (A7-6). Here the transport is chosen once, a local success
// withdraws whatever the cloud still holds, and the switch the UI tracks
// carries its transport so a cloud reload never clears a local one (A1-6).
//
// Foundation only: the real transport (APIClient + LocalAccessCenter) lives in
// API.swift as LiveModeActivationTransport; ios/Tests/ModeActivationTests.swift
// drives this file with a fake one.

/// What a cloud request failed with, in the terms ModeActivation needs.
/// (APIError lives in API.swift, which this file must not depend on.)
struct ModeActivationCloudError: Error, Equatable {
    var message: String
    var code: String? = nil
    var status: Int = 0
    var isAuthFailure = false
    var endpointMissing = false
    /// No server was reached at all.
    var isUnreachable = false
}

/// How the camera answered a signed local switch.
enum LocalSwitchReply: Equatable, Sendable {
    /// It reports running the requested mode.
    case confirmed(String)
    /// It accepted the request but has not reported the mode yet.
    case notConfirmed(String)
    /// It refused (its role floor), with its reason.
    case refused(String)
    /// The request did not get through (unreachable, session, malformed).
    case failed(String)
}

/// The world as one activation sees it. @MainActor because the live one reads
/// LocalAccessCenter, and the view applies every update on the main actor.
@MainActor
protocol ModeActivationTransport {
    /// The camera answers this phone on this network right now.
    var localReady: Bool { get }
    /// Signed POST /api/preset to the camera, confirmed from its own report.
    func switchLocally(_ name: String) async -> LocalSwitchReply
    /// POST /v1/devices/{id}/preset. Returns the backend's lifecycle record,
    /// or nil from a backend that predates it. Throws ModeActivationCloudError.
    func requestViaCloud(_ name: String, settings: [String: JSONValue]) async throws -> PresetCommand?
    /// DELETE /v1/devices/{id}/preset/pending (best effort).
    func withdrawCloudPending(commandID: String?) async throws
}

enum ModeActivation {
    /// What a surface asks for.
    struct Request: Equatable {
        var base: String
        /// nil or "" for the preset's first variant.
        var variant: String? = nil
        /// Only the settings that mean something (PresetSettingsForm.payload
        /// with `initial`). Non-empty settings always go through the cloud:
        /// the backend validates them against the schema and the role floors
        /// and encodes the shortest name the device accepts.
        var changedSettings: [String: JSONValue] = [:]
        /// The cloud request this phone knows is still being delivered
        /// (preset_command.id while pending). After a local switch only THAT
        /// one is withdrawn; a newer one from another phone stays.
        var knownCloudCommandID: String? = nil

        /// The name sent: "base" or "base:variant". Settings travel in the
        /// body, never as an "@..." suffix.
        var name: String {
            guard let variant, !variant.isEmpty else { return base }
            return "\(base):\(variant)"
        }
    }

    /// Where an activation is in its life, as the view needs to show it.
    enum Update: Equatable {
        /// Show "Switching" now, before any round trip.
        case started(ModeSwitchState.PendingSwitch)
        /// Over (see Result).
        case finished(Result)
    }

    enum Result: Equatable {
        /// The camera confirmed it over the local link.
        case confirmed(ModeSwitchState.LocalConfirmation, message: String)
        /// The cloud stored it; keep tracking this switch (tagged with the
        /// server's command id, its requested_at and its window) until a reload
        /// sees its outcome.
        case awaitingDevice(ModeSwitchState.PendingSwitch)
        /// It did not happen; show this failure on the row.
        case failed(ModeSwitchState.PendingSwitch)
        /// The session is dead: send the person to sign in.
        case sessionExpired(String)
    }

    /// How long the camera gets to report the new mode on the local link
    /// before the phone says it has not confirmed. A model load can take a
    /// while; the old budget (12 polls x up to 7 s) could run ~84 s past the
    /// row's own 20 s timeout.
    static let localConfirmBudget: TimeInterval = 25
    /// The row's window for a local switch: the budget plus a request.
    static let localWindow: TimeInterval = localConfirmBudget + 7

    /// Which path a request takes. Chosen once per activation.
    static func transport(for request: Request, localReady: Bool) -> ModeSwitchState.PendingSwitch.Transport {
        localReady && request.changedSettings.isEmpty ? .local : .cloud
    }

    /// Switch mode. `onUpdate` is called with `.started` before any request
    /// leaves the phone, and with `.finished` once the outcome is known; the
    /// same Result is returned. After a confirmed local switch the cloud's
    /// pending request is withdrawn (after `.finished`, so the person never
    /// waits on it), or the cloud would re-send its older mode.
    @MainActor
    @discardableResult
    static func activate(
        _ request: Request,
        via transport: ModeActivationTransport,
        now: () -> Date = { Date() },
        onUpdate: (Update) -> Void = { _ in }
    ) async -> Result {
        let path = Self.transport(for: request, localReady: transport.localReady)
        let started = now()
        let pending = ModeSwitchState.PendingSwitch(
            targetBase: request.base, requestedAt: started, transport: path,
            timeout: path == .local ? localWindow : nil)
        onUpdate(.started(pending))

        func failure(_ kind: ModeSwitchState.PendingSwitch.FailureKind, _ reason: String?) -> ModeSwitchState.PendingSwitch {
            var failed = pending
            failed.reason = reason
            failed.failureKind = kind
            return failed
        }

        let result: Result
        switch path {
        case .local:
            switch await transport.switchLocally(request.name) {
            case .confirmed(let message):
                result = .confirmed(.init(base: request.base, at: now()), message: message)
            case .notConfirmed(let message):
                result = .failed(failure(.timedOut, message))
            case .refused(let message):
                result = .failed(failure(.refused, message))
            case .failed(let message):
                result = .failed(failure(.transport, message))
            }
        case .cloud:
            do {
                let command = try await transport.requestViaCloud(request.name, settings: request.changedSettings)
                result = .awaitingDevice(tracked(pending, command: command, now: now()))
            } catch let error as ModeActivationCloudError {
                if error.isAuthFailure {
                    result = .sessionExpired(error.message)
                } else if error.endpointMissing {
                    result = .failed(failure(.refused, ServerSupport.notSupported))
                } else if let code = error.code {
                    result = .failed(failure(.refused, PresetActivationError.message(code: code, detail: error.message)))
                } else {
                    // A transport failure keeps the generic "Didn't switch".
                    result = .failed(failure(.transport, nil))
                }
            } catch {
                result = .failed(failure(.transport, nil))
            }
        }
        onUpdate(.finished(result))

        if case .confirmed = result {
            // Best effort: nothing pending is not an error, a newer request from
            // another phone answers 409 and stays, and an unreachable cloud
            // learns of the switch from the camera's own next report.
            try? await transport.withdrawCloudPending(commandID: request.knownCloudCommandID)
        }
        return result
    }

    /// The tracked switch once the cloud answered: its command id, the
    /// server's view of when it was made, and the server's window.
    static func tracked(_ pending: ModeSwitchState.PendingSwitch, command: PresetCommand?,
                        now: Date) -> ModeSwitchState.PendingSwitch {
        var out = pending
        out.stage = .pending
        guard let command, command.base == pending.targetBase else { return out }
        out = ModeSwitchState.PendingSwitch(
            targetBase: pending.targetBase,
            // Never later than the tap: the row's window counts from the tap.
            requestedAt: min(pending.requestedAt, command.requestedAt(relativeTo: now) ?? pending.requestedAt),
            transport: .cloud, commandID: command.id, stage: .pending,
            timeout: command.waitWindow.map { $0 + ModeSwitchState.serverGrace })
        return out
    }

    /// What the view's tracked switch and failure become for a Result.
    static func apply(_ result: Result) -> ModeSwitchState.Reconciled {
        switch result {
        case .confirmed, .sessionExpired:
            return .init(pending: nil, failure: nil)
        case .awaitingDevice(let pending):
            return .init(pending: pending, failure: nil)
        case .failed(let failure):
            return .init(pending: nil, failure: failure)
        }
    }
}
