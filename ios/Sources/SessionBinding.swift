import Foundation

/// Which backend the signed-in session belongs to, and the rules that keep its
/// token from ever reaching any other one (docs/PAIRING_BACKEND_BINDING.md §6.1).
///
/// The bug this exists to remove (reproduced 2026-12-10): a backend reached by
/// URL never had its id recorded, so when it went away the resolver accepted
/// whichever other SensorDyme backend answered, sent it the session token, got
/// a 401, and signed the user out with "Your session has expired". Nothing was
/// expired; the app had been talking to a stranger.
///
/// The fix is an invariant, not a heuristic: sign-in, sign-up and refresh
/// record the backend's `/v1/health` id with the session (Keychain, beside the
/// token), the token is only ever sent to a base URL whose current health id
/// equals it, and a 401 means "signed out" only when it came from that id.
///
/// Foundation only, so ios/Tests/run.sh can run SessionBindingTests.swift.
enum SessionBinding {
    /// Keychain item holding the bound id (the token is "authToken").
    static let keychainKey = "authBackendID"

    /// The headline the app shows when the bound backend is not the one
    /// answering, for whatever reason. Never "session expired".
    static let serverUnreachable = "Can't reach your SensorDyme server."
    static let serverUnreachableDetail =
        "Your SensorDyme server isn't reachable right now. ORYN EDGE keeps trying and reconnects on its own; "
        + "you can also tap Retry."

    // MARK: - Which id the session is bound to

    /// The id the session's token belongs to, or nil when it is not bound.
    ///
    /// A session from a build that predates binding has no stored id. The
    /// remembered discovery id (`knownBackendID`) is then the best statement
    /// of which backend the session came from, and is used. With neither, the
    /// session is unbound until its first authenticated 2xx (`idToBind`).
    static func boundID(stored: String?, remembered: String) -> String? {
        if let stored = clean(stored) { return stored }
        return clean(remembered)
    }

    /// The id to record after an authenticated exchange (sign-in, sign-up,
    /// refresh) whose base URL reported `healthID`. nil when the backend
    /// reports none (it predates `/v1/health` ids): nothing is recorded, and
    /// the session behaves as before binding existed.
    static func idToBind(healthID: String?) -> String? { clean(healthID) }

    /// The remembered discovery id once the session is bound: always the bound
    /// one (§6.4), so Bonjour only ever re-finds the same backend.
    static func rememberedID(bound: String?, current: String) -> String {
        clean(bound) ?? current
    }

    // MARK: - May the token go there?

    /// May the session token be sent to a base URL whose `/v1/health` reports
    /// `reported` right now?
    ///
    /// Unbound (a legacy session with nothing remembered): yes, as before;
    /// the first authenticated 2xx then binds it. Bound: only to the same id.
    /// A backend reporting no id at all cannot prove it is the bound one, so it
    /// does not receive the token either.
    static func mayCarryToken(bound: String?, reported: String?) -> Bool {
        guard let bound = clean(bound) else { return true }
        guard let reported = clean(reported) else { return false }
        return reported == bound
    }

    // MARK: - What a 401 means

    enum Unauthorized: Equatable {
        /// The bound backend itself refused the session: really signed out.
        case sessionEnded
        /// Something that is not the bound backend answered. Not an expiry:
        /// the user's own server is simply not the one at that address.
        case otherBackend
    }

    /// Classify a 401, given the id the answering base URL reports NOW (a fresh
    /// health check after the refusal). Only the bound id can end a session.
    static func meaningOf401(bound: String?, reportedNow: String?) -> Unauthorized {
        guard let bound = clean(bound) else { return .sessionEnded }
        return clean(reportedNow) == bound ? .sessionEnded : .otherBackend
    }

    // MARK: - Which backend the resolver may accept

    /// The id a candidate address must report to be accepted, or nil for "any".
    ///
    /// Signed in and bound: the bound id, for EVERY candidate, typed and
    /// built-in addresses included. A typed URL used to be accepted whatever
    /// answered there, which is how a different backend at a reused address got
    /// the token. Otherwise the pre-binding rule: an explicit address is the
    /// user's choice, a discovered one must lead back to the remembered id.
    static func expectedID(signedIn: Bool, bound: String?, isExplicitAddress: Bool, remembered: String) -> String? {
        if signedIn, let bound = clean(bound) { return bound }
        if isExplicitAddress { return nil }
        return clean(remembered)
    }

    /// Whether a health answer is acceptable for `expected`. Strict when the
    /// session is bound (an id-less backend is not ours), lenient otherwise
    /// (BackendResolution.healthIdentityMatches: an id-less older backend passes).
    static func healthAccepted(reported: String?, expected: String?, strict: Bool) -> Bool {
        guard let expected = clean(expected) else { return true }
        guard let reported = clean(reported) else { return !strict }
        return reported == expected
    }

    // MARK: - Keeping the session alive

    /// How long after a renewal another one is worth doing. The token lives 30
    /// days from issue; renewing at most daily keeps an app that is used, even
    /// one left running for weeks, from ever reaching expiry.
    static let renewalInterval: TimeInterval = 24 * 60 * 60

    /// Should the app trade its session for a fresh one now?
    static func shouldRenew(lastRenewed: Date?, now: Date) -> Bool {
        guard let lastRenewed else { return true }
        // A clock that went backwards is not a reason to stop renewing.
        if lastRenewed > now { return true }
        return now.timeIntervalSince(lastRenewed) >= renewalInterval
    }

    private static func clean(_ value: String?) -> String? {
        guard let trimmed = value?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty else { return nil }
        return trimmed
    }
}
