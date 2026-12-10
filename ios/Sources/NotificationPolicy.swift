import Foundation

/// Decides which detections are allowed to interrupt someone, and how often.
///
/// Pulled out of the notifier as a plain function so it can be tested. The
/// behaviour it encodes is easy to state and was easy to get wrong: a
/// driver-safety device watching a driver produces a continuous stream of
/// genuine observations, and notifying on all of them turns a safety product
/// into a phone that buzzes because the AI is working.
///
/// THE POLICY (product spec, stated explicitly, and matching cloud/notify.py
/// exactly so the two paths — local notifications posted by the app, and a
/// push delivered by the OS whether the app is open or not — never disagree
/// about the same moment):
///   - only the red alert (or something the user explicitly configured)
///     notifies; warnings belong in the timeline
///   - the same event never notifies twice — identity-based, via `alreadySeen`
///   - at most one notification per 20-second cooldown, GLOBALLY (not
///     per-event-type, not bypassed by a configured rule — "configured"
///     bypasses the severity filter above, never the cooldown itself)
///   - nothing here filters what is DETECTED or RECORDED. Every event still
///     reaches the history; this drops the interruption, never the record.
///
/// This file has flipped policy twice: an earlier revision replaced the
/// cooldown with pure identity dedup (distinct alerts always notified,
/// however close together) because that felt like the safety-correct
/// default; the product decision, stated explicitly afterward, reversed
/// that back to a cooldown because pure identity dedup meant a burst of
/// distinct alerts became a burst of notifications. This is the current,
/// active policy — the cooldown is real and intentional, not a leftover.
///
/// PRIORITY EVENTS (owner's brief, 2026-12-10): a high-priority safety or
/// security event is never held back by that ORDINARY cooldown. Exactly what
/// cloud/notify.py does, checked against the same table
/// (tests/fixtures/notification_priority_cases.json): a confirmed fall, and a
/// zone violation from the security module. Each occurrence notifies once
/// (`PriorityLedger`), and one camera gets one bypass per type per window, so
/// a detector re-firing cannot become the flood again. Every other red alert
/// keeps the 20-second cooldown.
enum NotificationPolicy {
    /// Event types that may bypass the cooldown, and the module that must have
    /// produced each (the event's `model.module`). See cloud/notify.py
    /// PRIORITY_SOURCES for the evidence, and for why choking_hazard (PARTIAL)
    /// and unusual_stillness (low motion only) are excluded.
    static let prioritySources: [String: String] = [
        "fall": "fall_detection",
        "zone_violation": "occupancy",
    ]
    /// The lowest confidence the fall module assigns a confirmed fall.
    static let priorityMinConfidence = 0.55

    /// Which occurrence a priority event is, and the (camera, type) scope its
    /// bypass is limited within.
    struct PriorityClaim: Equatable {
        let identity: String
        let scope: String
    }

    /// The event's priority claim, or nil for the ordinary cooldown. Fails
    /// closed: anything missing, malformed or uncertain is ordinary, which
    /// still notifies -- just not ahead of the cooldown.
    static func priorityClaim(
        type: String?, severity: String?, confidence: Double?, module: String?,
        simulated: Bool, experimental: Bool,
        deviceID: Int, episode: String?, eventKey: String?
    ) -> PriorityClaim? {
        guard let type, let source = prioritySources[type] else { return nil }
        guard severity == "loud", !simulated, !experimental, module == source else { return nil }
        guard let confidence, confidence.isFinite, confidence >= 0, confidence <= 1,
              confidence >= priorityMinConfidence else { return nil }
        let identity: String
        if let episode, !episode.isEmpty {
            identity = "\(deviceID)|episode|\(episode.prefix(128))"
        } else if let eventKey, !eventKey.isEmpty {
            identity = "\(deviceID)|key|\(eventKey.prefix(128))"
        } else {
            return nil  // nothing proves this is a distinct occurrence
        }
        return PriorityClaim(identity: identity, scope: "\(deviceID)|\(type)")
    }

    /// What has already been sent as a priority notification. In memory, like
    /// the backend's: a cooldown is about the last few seconds.
    struct PriorityLedger: Equatable {
        static let capacity = 512
        private(set) var identities: [String] = []
        private(set) var scopeAt: [String: Date] = [:]

        init() {}

        func hasSeen(_ claim: PriorityClaim) -> Bool { identities.contains(claim.identity) }
        func lastBypass(_ claim: PriorityClaim) -> Date? { scopeAt[claim.scope] }

        mutating func record(_ claim: PriorityClaim, at now: Date, cooldown: TimeInterval) {
            if !identities.contains(claim.identity) { identities.append(claim.identity) }
            if identities.count > Self.capacity { identities.removeFirst(identities.count - Self.capacity) }
            scopeAt = scopeAt.filter { now.timeIntervalSince($0.value) < cooldown }
            scopeAt[claim.scope] = now
        }
    }

    enum Decision: Equatable {
        case notify
        /// Recorded, not notified — with the reason, so it can be shown.
        case suppress(Reason)

        enum Reason: Equatable {
            case notCritical
            case withinCooldown(secondsRemaining: Int)
            case alreadySeen
        }
    }

    static func decide(
        isCritical: Bool,
        isConfigured: Bool = false,
        alreadySeen: Bool,
        now: Date,
        lastNotifiedAt: Date?,
        cooldown: TimeInterval,
        isPriority: Bool = false,
        lastPriorityAt: Date? = nil
    ) -> Decision {
        if alreadySeen { return .suppress(.alreadySeen) }
        // Something the user explicitly configured always qualifies, whatever
        // severity it carries — asking to be told about it IS the instruction.
        // This bypasses the severity filter only; the cooldown check below
        // still applies to a configured alert exactly as it does to any other.
        if !isCritical && !isConfigured { return .suppress(.notCritical) }
        // A priority event (`priorityClaim`) is not held back by the ordinary
        // cooldown -- unless this camera already bypassed for this type within
        // the window, in which case the ordinary cooldown below decides.
        if isPriority && isCritical {
            if lastPriorityAt.map({ now.timeIntervalSince($0) >= cooldown }) ?? true { return .notify }
        }
        if let last = lastNotifiedAt {
            let elapsed = now.timeIntervalSince(last)
            if elapsed < cooldown {
                return .suppress(.withinCooldown(secondsRemaining: Int((cooldown - elapsed).rounded(.up))))
            }
        }
        return .notify
    }

    /// Which of one device's events are new since the last poll, and the
    /// high-water mark to store for that device afterwards.
    ///
    /// Replaces a single global set of "announced" ids trimmed to the newest
    /// 500. The poller re-reads each device's latest 25 events on every tick,
    /// so on an account with a busy camera and a quiet one, the quiet camera's
    /// ids became the smallest in the set, were evicted on every save, and were
    /// announced again on the next poll — one day-old "Fall" re-posted every
    /// ~30 seconds, for ever. A per-device mark cannot be evicted by another
    /// device's traffic, and needs no size bound.
    ///
    /// The first sight of a device (no mark) SEEDS the mark without reporting
    /// anything fresh: on a new install, after another account signed in, or on
    /// entering the demo, everything the poller sees is history, and announcing
    /// it posted the oldest critical event in the window — possibly days old,
    /// with nothing in the notification to say so.
    ///
    /// Event ids are monotonic per backend (sqlite AUTOINCREMENT), so "new" is
    /// "greater than the mark". A device whose newest id is BELOW its mark has a
    /// different history (the backend was reset), so it is re-seeded rather than
    /// silenced for ever.
    ///
    /// `baselined` is false on the first poll of a device since the app last
    /// started watching (launch, or coming back to the foreground): that poll
    /// SEEDS the mark exactly like a first sight. The app does not watch while
    /// it is in the background, so whatever arrived meanwhile is history by the
    /// time it looks again -- in the timeline, never announced (and never
    /// sounded) as if it were happening now, possibly hours later.
    ///
    /// - Returns: the fresh ids, oldest first, and the mark to store.
    static func freshEvents(ids: [Int], mark: Int?, baselined: Bool = true) -> (fresh: [Int], mark: Int) {
        let newest = ids.max()
        guard baselined else { return ([], newest ?? mark ?? 0) }
        guard let mark else { return ([], newest ?? 0) }
        if let newest, newest < mark { return ([], newest) }
        let fresh = Set(ids.filter { $0 > mark }).sorted()
        return (fresh, max(mark, newest ?? mark))
    }
}

/// Where a tapped notification goes. It used to fall back to the account's
/// first device whenever its own device wasn't in the list: that device's
/// screen then ignored the alert (it belongs to another device), so the tap
/// opened the wrong camera and showed nothing, with no word of why.
enum NotificationRouting {
    enum Route: Equatable {
        case open(Int)
        /// The alert's device is not on this account (removed, or another account).
        case deviceNotOnAccount
        /// An old notification without a device id, on an account with several.
        case ambiguous
    }

    static func route(pendingDeviceID: Int?, deviceIDs: [Int]) -> Route {
        if let pendingDeviceID {
            return deviceIDs.contains(pendingDeviceID) ? .open(pendingDeviceID) : .deviceNotOnAccount
        }
        return deviceIDs.count == 1 ? .open(deviceIDs[0]) : .ambiguous
    }

    static func message(_ route: Route) -> String? {
        switch route {
        case .open: nil
        case .deviceNotOnAccount:
            "That alert's device is no longer on this account, so it can't be opened here."
        case .ambiguous:
            "That alert doesn't say which device it came from. Open the device and its Event history to find it."
        }
    }
}
