// run.sh deps: BackendResolution
import Foundation

// The session token belongs to one backend id (docs/PAIRING_BACKEND_BINDING.md
// §6.1). The reproduction these pin: a backend reached by typed/built-in URL
// went away, another SensorDyme backend answered at a candidate address, the
// app accepted it (an explicit address had no expected id), sent it the token,
// got 401 and signed the user out as "session expired".

var failures = 0
func check(_ condition: Bool, _ what: String) {
    if condition { print("  ok   \(what)") } else { print("  FAIL \(what)"); failures += 1 }
}

let mine = "bk_mine"
let stranger = "bk_stranger"

print("the reproduction: an explicit address now answered by another backend")
// Before binding, the resolver's rule for a typed/built-in address was "no
// expectation": anything that said service == sensordyme-cloud was accepted.
let oldExpected: String? = nil  // AppState.expectedBackendID for an explicit URL, pre-binding
check(BackendResolution.healthIdentityMatches(reported: stranger, expected: oldExpected),
      "(documenting the old rule) a stranger at an explicit address was accepted")
let newExpected = SessionBinding.expectedID(signedIn: true, bound: mine, isExplicitAddress: true, remembered: "")
check(newExpected == mine, "signed in and bound: even an explicit address must report the bound id")
check(!SessionBinding.healthAccepted(reported: stranger, expected: newExpected, strict: true),
      "a stranger at the explicit address is not accepted")
check(!SessionBinding.mayCarryToken(bound: mine, reported: stranger),
      "and the token is never sent to it")
check(SessionBinding.mayCarryToken(bound: mine, reported: mine), "the bound backend gets the token")
check(!SessionBinding.mayCarryToken(bound: mine, reported: nil),
      "a backend that reports no id cannot prove it is ours: no token")
check(!SessionBinding.healthAccepted(reported: nil, expected: mine, strict: true),
      "bound: an id-less backend is not accepted as ours")

print("\na 401 ends the session only when the bound id said it")
check(SessionBinding.meaningOf401(bound: mine, reportedNow: mine) == .sessionEnded, "401 from the bound id: signed out")
check(SessionBinding.meaningOf401(bound: mine, reportedNow: stranger) == .otherBackend,
      "401 from another id: not an expiry")
check(SessionBinding.meaningOf401(bound: mine, reportedNow: nil) == .otherBackend,
      "401 and the address no longer identifies: not an expiry")
check(SessionBinding.meaningOf401(bound: nil, reportedNow: stranger) == .sessionEnded,
      "unbound legacy session: a 401 is what it always was")

print("\nbinding and the remembered id")
check(SessionBinding.boundID(stored: mine, remembered: stranger) == mine, "a stored binding wins")
check(SessionBinding.boundID(stored: nil, remembered: mine) == mine,
      "a session from before binding is bound to the id the app already remembered")
check(SessionBinding.boundID(stored: "  ", remembered: "") == nil, "nothing known: unbound")
check(SessionBinding.idToBind(healthID: " bk_x ") == "bk_x", "the health id is recorded, trimmed")
check(SessionBinding.idToBind(healthID: nil) == nil, "an id-less backend records nothing")
check(SessionBinding.rememberedID(bound: mine, current: "") == mine,
      "once bound, the remembered discovery id is always set (re-find the same id)")
check(SessionBinding.rememberedID(bound: mine, current: stranger) == mine,
      "and it is the bound one, whatever discovery last saw")
check(SessionBinding.rememberedID(bound: nil, current: stranger) == stranger, "unbound: unchanged")
check(SessionBinding.mayCarryToken(bound: nil, reported: stranger),
      "unbound legacy session: unchanged behaviour until its first authenticated exchange binds it")

print("\nthe resolver's expectation when not bound is the pre-binding rule")
check(SessionBinding.expectedID(signedIn: false, bound: mine, isExplicitAddress: true, remembered: mine) == nil,
      "signed out: an explicit address is the user's choice")
check(SessionBinding.expectedID(signedIn: false, bound: nil, isExplicitAddress: false, remembered: mine) == mine,
      "signed out: a discovered address must lead back to the remembered id")
check(SessionBinding.healthAccepted(reported: nil, expected: mine, strict: false),
      "not bound: an older id-less backend still passes")
check(SessionBinding.healthAccepted(reported: stranger, expected: nil, strict: true), "no expectation: anything")

print("\nthe words: never 'session expired' for the wrong backend")
check(!SessionBinding.serverUnreachable.lowercased().contains("expired"), "headline")
check(!SessionBinding.serverUnreachableDetail.lowercased().contains("expired"), "detail")
check(!SessionBinding.serverUnreachableDetail.contains("http"), "no URL to type")

print("\nrenewal well before the 30-day expiry")
let now = Date(timeIntervalSince1970: 2_000_000_000)
check(SessionBinding.shouldRenew(lastRenewed: nil, now: now), "never renewed: renew")
check(!SessionBinding.shouldRenew(lastRenewed: now.addingTimeInterval(-3600), now: now), "an hour ago: not yet")
check(SessionBinding.shouldRenew(lastRenewed: now.addingTimeInterval(-25 * 3600), now: now), "a day ago: renew")
check(SessionBinding.shouldRenew(lastRenewed: now.addingTimeInterval(3600), now: now), "clock went back: renew")

if failures > 0 { print("\n\(failures) FAILED"); exit(1) }
print("\nall passed")
