import Foundation

// Run with ios/Tests/run.sh

var failures = 0
func check(_ condition: Bool, _ what: String) {
    if condition { print("  ok   \(what)") } else { print("  FAIL \(what)"); failures += 1 }
}

let t0 = Date(timeIntervalSince1970: 1_000_000)
let cooldown: TimeInterval = 20

func decide(critical: Bool = true, configured: Bool = false,
            seen: Bool = false, at offset: TimeInterval = 0,
            lastAt: TimeInterval? = nil) -> NotificationPolicy.Decision {
    NotificationPolicy.decide(
        isCritical: critical, isConfigured: configured, alreadySeen: seen,
        now: t0.addingTimeInterval(offset),
        lastNotifiedAt: lastAt.map { t0.addingTimeInterval($0) },
        cooldown: cooldown)
}

print("only the red alert interrupts:")
check(decide(critical: true) == .notify, "a red alert notifies")
check(decide(critical: false) == .suppress(.notCritical),
      "a warning does NOT notify (it still reaches the timeline)")
// The spam: BOTH severities used to notify. On a real device that was 942
// 'loud' plus 608 'soft' in a day, from a driver-monitor doing its job.

print("\nthe 20-second cooldown, from the product's own worked example:")
// 10:00:00 notify, then :05 :10 :15 suppressed, :20 eligible again.
check(decide(at: 0, lastAt: nil) == .notify, "10:00:00 first alert notifies")
for (offset, label) in [(5.0, "10:00:05"), (10.0, "10:00:10"), (15.0, "10:00:15")] {
    if case .suppress(.withinCooldown) = decide(at: offset, lastAt: 0) {
        print("  ok   \(label) suppressed")
    } else {
        print("  FAIL \(label) should be suppressed"); failures += 1
    }
}
check(decide(at: 20, lastAt: 0) == .notify, "10:00:20 eligible again")
check(decide(at: 20.001, lastAt: 0) == .notify, "just past the boundary is eligible")

print("\nthe cooldown reports how long is left, so suppression can be shown:")
if case let .suppress(.withinCooldown(remaining)) = decide(at: 7, lastAt: 0) {
    check(remaining == 13, "13s remaining at 10:00:07 (got \(remaining))")
} else {
    check(false, "should report remaining seconds"); failures += 1
}

print("\nedge cases:")
check(decide(seen: true) == .suppress(.alreadySeen),
      "an event already considered is never reconsidered")
check(decide(critical: false, at: 100, lastAt: 0) == .suppress(.notCritical),
      "a warning outside the cooldown still does not notify")
check(decide(critical: true, at: 100, lastAt: 0) == .notify,
      "a genuinely new alert long after the last one notifies")
// A different high-priority event inside the window is still suppressed: the
// cooldown is about how often the phone may interrupt, not about sameness —
// this is the explicit product decision (global cooldown), not a bug.
if case .suppress(.withinCooldown) = decide(critical: true, at: 3, lastAt: 0) {
    print("  ok   a DIFFERENT red alert inside the window is also suppressed (by design)")
} else {
    print("  FAIL different-alert-in-window should be suppressed under the global-cooldown policy"); failures += 1
}
check(decide(critical: true, lastAt: nil) == .notify,
      "first ever alert, with no previous notification, notifies")

print("\nsomething the user configured always qualifies for consideration:")
check(decide(critical: false, configured: true) == .notify,
      "a configured rule notifies even at warning severity")
check(decide(critical: false, configured: false) == .suppress(.notCritical),
      "a preset's own warning still does not")
if case .suppress(.withinCooldown) = decide(critical: false, configured: true, at: 5, lastAt: 0) {
    print("  ok   a configured rule still respects the cooldown — 'configured' bypasses severity, not the rate limit")
} else {
    print("  FAIL configured rules must not bypass the cooldown — one policy, no per-source exceptions"); failures += 1
}

// ------------------------------------------------ what counts as new, per device
print("\nnew means newer than this device's high-water mark:")
check(NotificationPolicy.freshEvents(ids: [12, 11, 10], mark: 10) == ([11, 12], 12),
      "only ids above the mark are fresh, oldest first, and the mark moves up")
check(NotificationPolicy.freshEvents(ids: [12, 11], mark: 12) == ([], 12),
      "nothing new: nothing fresh, mark unchanged")
check(NotificationPolicy.freshEvents(ids: [], mark: 7) == ([], 7), "no events: mark kept")

print("\nthe first sight of a device is history, not news (fresh install, new account, demo):")
check(NotificationPolicy.freshEvents(ids: [300, 200, 100], mark: nil) == ([], 300),
      "seeded at the newest id, announcing nothing — a day-old fall is not posted as if it just happened")
check(NotificationPolicy.freshEvents(ids: [], mark: nil) == ([], 0),
      "a device with no events yet: everything after this is new")
check(NotificationPolicy.freshEvents(ids: [5, 4], mark: 900) == ([], 5),
      "a device whose ids fell below its mark (backend reset) is re-seeded, not silenced for ever")

// The regression: one global set trimmed to the newest 500 ids. A quiet
// camera's window became the smallest ids once a busy camera on the same
// account logged 500 events, was evicted on every save, and its old "fall" was
// announced again on every other poll. Replayed here against the poller's real
// shape: 25-event window per device, both devices every tick.
print("\na busy camera cannot make a quiet camera's old alert news again:")
do {
    var marks: [String: Int] = [:]
    var reannounced = 0
    func poll(_ device: String, _ window: [Int]) -> [Int] {
        let (fresh, mark) = NotificationPolicy.freshEvents(ids: window, mark: marks[device])
        marks[device] = mark
        return fresh
    }
    _ = poll("quiet", [1000])            // first sight: seeded
    _ = poll("busy", [999])
    var newest = 1000
    for _ in 0..<800 {                   // far past the old 500-id bound
        newest += 1
        _ = poll("busy", Array((max(1001, newest - 24)...newest).reversed()))
        reannounced += poll("quiet", [1000]).count
    }
    check(reannounced == 0, "the quiet camera's event 1000 is never fresh again (was: re-posted ~every 30s)")
    check(poll("quiet", [newest + 1, 1000]) == [newest + 1], "while its genuinely new event still is")
}

// The app watches only in the foreground. Whatever arrived while it was not
// watching is history when it looks again: never announced, never sounded.
print("\nthe first poll after the app (re)starts watching is history, not news:")
check(NotificationPolicy.freshEvents(ids: [42, 41, 40], mark: 30, baselined: false) == ([], 42),
      "events that arrived while the app was in the background are not announced on return; the mark moves to the newest")
check(NotificationPolicy.freshEvents(ids: [], mark: 30, baselined: false) == ([], 30),
      "no events: the mark is kept")
check(NotificationPolicy.freshEvents(ids: [5], mark: 900, baselined: false) == ([], 5),
      "a reset backend is re-seeded on the baseline poll too")
check(NotificationPolicy.freshEvents(ids: [300], mark: nil, baselined: false) == ([], 300),
      "a never-seen device: the same seed as before")
do {
    // One watch: launch (baseline), then a new alert arrives while in the foreground.
    var mark: Int? = 30
    var baselined = false
    func poll(_ ids: [Int]) -> [Int] {
        let (fresh, next) = NotificationPolicy.freshEvents(ids: ids, mark: mark, baselined: baselined)
        mark = next
        baselined = true
        return fresh
    }
    check(poll([41, 40]) == [], "launch: the backlog (40, 41) is not announced")
    check(poll([42, 41, 40]) == [42], "then a genuinely new alert (42) is, exactly once")
    check(poll([42, 41, 40]) == [], "and the next poll does not announce it again")
    baselined = false                    // backgrounded, then back in the foreground
    check(poll([44, 43, 42]) == [], "what arrived in the background (43, 44) stays history on return")
    check(poll([45, 44, 43]) == [45], "and the next new one is announced")
}

print("\na tapped notification opens its own device, or says why it can't:")
check(NotificationRouting.route(pendingDeviceID: 7, deviceIDs: [3, 7]) == .open(7), "its device")
check(NotificationRouting.route(pendingDeviceID: 9, deviceIDs: [3, 7]) == .deviceNotOnAccount,
      "a device no longer on the account is said (was: opened the first device, which then ignored the alert)")
check(NotificationRouting.route(pendingDeviceID: nil, deviceIDs: [3]) == .open(3),
      "an old notification without a device id opens the only device")
check(NotificationRouting.route(pendingDeviceID: nil, deviceIDs: [3, 7]) == .ambiguous,
      "and with several devices does not guess")
check(NotificationRouting.route(pendingDeviceID: 7, deviceIDs: []) == .deviceNotOnAccount, "no devices at all")
check(NotificationRouting.message(.deviceNotOnAccount)?.contains("no longer on this account") == true,
      "the reason is said in words")
check(NotificationRouting.message(.open(3)) == nil, "nothing to say when it opens")

// ------------------------------------------- priority events (owner's brief)
// A confirmed fall, or a zone violation in security mode, is not held back by
// the ordinary 20 s cooldown; every other red alert still is. Mirrors
// cloud/notify.py, and is checked against the SAME table the backend tests use.
print("\npriority classification matches the backend's table (tests/fixtures/notification_priority_cases.json):")
do {
    struct Case: Decodable {
        let name: String; let type: String?; let severity: String; let confidence: Double?
        let module: String?; let simulated: Bool; let experimental: Bool; let priority: Bool
    }
    struct Table: Decodable { let cases: [Case] }
    let url = URL(fileURLWithPath: "tests/fixtures/notification_priority_cases.json")
    if let data = try? Data(contentsOf: url), let table = try? JSONDecoder().decode(Table.self, from: data) {
        check(table.cases.count >= 20, "the shared table loaded (\(table.cases.count) cases)")
        for c in table.cases {
            let claim = NotificationPolicy.priorityClaim(
                type: c.type, severity: c.severity, confidence: c.confidence, module: c.module,
                simulated: c.simulated, experimental: c.experimental,
                deviceID: 7, episode: nil, eventKey: "k1")
            check((claim != nil) == c.priority, "parity: \(c.name) -> \(c.priority ? "priority" : "ordinary")")
        }
    } else {
        check(false, "the shared parity table must be readable from the repo root (run via ios/Tests/run.sh)")
    }
}

func claim(_ type: String = "fall", module: String = "fall_detection", device: Int = 7,
           key: String? = "k1", episode: String? = nil) -> NotificationPolicy.PriorityClaim? {
    NotificationPolicy.priorityClaim(type: type, severity: "loud", confidence: 0.85, module: module,
                                     simulated: false, experimental: false,
                                     deviceID: device, episode: episode, eventKey: key)
}

print("\npriority identity:")
check(claim(key: nil, episode: nil) == nil, "no event key and no episode: nothing proves it is distinct, no bypass")
check(claim(key: "a", episode: "ep")?.identity == claim(key: "b", episode: "ep")?.identity,
      "one device episode is one occurrence, whatever key re-records it")
check(claim(key: "a")?.identity != claim(key: "b")?.identity, "distinct keys are distinct occurrences")
check(claim(device: 1)?.scope != claim(device: 2)?.scope, "the bypass scope is per camera")
check(claim("fall")?.scope != claim("zone_violation", module: "occupancy")?.scope, "and per type")

/// The notifier's sequence, exactly as Notifications.swift runs it.
struct Notifier {
    var ledger = NotificationPolicy.PriorityLedger()
    var lastNotifiedAt: Date?
    var held = 0
    mutating func offer(at offset: TimeInterval, _ c: NotificationPolicy.PriorityClaim? = nil) -> Bool {
        let now = t0.addingTimeInterval(offset)
        let decision = NotificationPolicy.decide(
            isCritical: true, alreadySeen: c.map(ledger.hasSeen) ?? false, now: now,
            lastNotifiedAt: lastNotifiedAt, cooldown: cooldown,
            isPriority: c != nil, lastPriorityAt: c.flatMap(ledger.lastBypass))
        switch decision {
        case .notify:
            lastNotifiedAt = now
            if let c { ledger.record(c, at: now, cooldown: cooldown) }
            return true
        case .suppress(.withinCooldown): held += 1; return false
        case .suppress: return false
        }
    }
}

print("\nthe gate (same sequences as tests/test_notification_priority.py):")
do {
    var n = Notifier()
    check(n.offer(at: 0), "an ordinary red alert notifies")
    check(n.offer(at: 3, claim(key: "a")), "a fall 3 s later is NOT held back by the cooldown")
}
do {
    var n = Notifier()
    check(n.offer(at: 0, claim("fall", device: 1, key: "a")), "fall on camera 1")
    check(n.offer(at: 2, claim("zone_violation", module: "occupancy", device: 2, key: "b")),
          "a security breach on camera 2, 2 s later, also notifies")
    check(n.offer(at: 4, claim("zone_violation", module: "occupancy", device: 1, key: "c")),
          "a breach on camera 1, 4 s later, also notifies (other type)")
}
do {
    var n = Notifier()
    check(n.offer(at: 0, claim(key: "a")), "a fall notifies")
    check(!n.offer(at: 1, claim(key: "a")), "the same fall again does not")
    check(!n.offer(at: 500, claim(key: "a")), "not even long after the cooldown")
    check(n.held == 0, "and a repeat is not counted as 'one more'")
}
do {
    var n = Notifier()
    var sent: [Bool] = []
    for t in stride(from: 0, to: 20, by: 2) {
        sent.append(n.offer(at: TimeInterval(t), claim("zone_violation", module: "occupancy", device: 1, key: "k\(t)")))
    }
    check(sent == [true] + Array(repeating: false, count: 9),
          "one camera re-firing every 2 s: one immediate notification, the rest held (no flood)")
    check(n.held == 9, "and all nine are counted, not dropped")
}
do {
    var n = Notifier()
    check(n.offer(at: 0, claim(key: "a")), "a fall")
    check(!n.offer(at: 5), "an ordinary alert right after waits for the cooldown")
    check(n.offer(at: 21, claim(key: "b")), "the same camera may bypass again after the window")
}
do {
    var n = Notifier()
    check(n.offer(at: 0), "flood regression: the first ordinary red alert")
    var more = 0
    for t in 1..<20 where n.offer(at: TimeInterval(t)) { more += 1 }
    check(more == 0, "ordinary red alerts inside 20 s stay held (the ~960-pushes bug stays fixed)")
}
do {
    var ledger = NotificationPolicy.PriorityLedger()
    for i in 0..<2000 {
        if let c = claim(key: "k\(i)") { ledger.record(c, at: t0.addingTimeInterval(TimeInterval(i * 30)), cooldown: cooldown) }
    }
    check(ledger.identities.count <= NotificationPolicy.PriorityLedger.capacity, "remembered identities are bounded")
}

print("\n\(failures == 0 ? "PASSED" : "\(failures) FAILED")")
exit(failures == 0 ? 0 : 1)
