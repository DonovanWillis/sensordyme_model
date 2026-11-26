import Foundation

// Standalone, run by ios/Tests/run.sh (which concatenates the subject file with
// this one and runs it as main.swift).
//
// What these pin down is the live feed showing a black screen with a permanent
// "reconnecting…" badge while the device was healthy and streaming. The reader
// could not tell a callback from a URLSession it had deliberately cancelled from
// a genuine stream drop, so every teardown scheduled a reconnect that tore down
// its own replacement. Sessions multiplied, at least one became orphaned and
// impossible to cancel, and the badge -- which was only ever cleared inside the
// "a frame decoded" branch -- stayed on.
//
// MJPEGReader itself (FeedViews.swift) needs URLSession delegates and UIKit, so
// it cannot be compiled here. Every decision it makes is in MJPEGStream.swift
// instead -- `CurrentConnection` (which callbacks may act), `MJPEGReaderPolicy`
// (restart, completion, re-resolve) -- and the reader calls exactly those, so
// the tests below exercise the reader's real logic, not a description of it.

var failures = 0
func check(_ condition: Bool, _ what: String) {
    if condition { print("  ok   \(what)") } else { print("  FAIL \(what)"); failures += 1 }
}

func jpeg(_ payload: [UInt8]) -> Data { Data([0xFF, 0xD8] + payload + [0xFF, 0xD9]) }
func part(_ frame: Data) -> Data {
    var out = Data("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: \(frame.count)\r\n\r\n".utf8)
    out.append(frame)
    out.append(Data("\r\n".utf8))
    return out
}

// ------------------------------------------------------------------ framing
print("framing JPEGs out of the device's multipart stream:")
do {
    var parser = MJPEGFrameParser()
    let a = jpeg([1, 2, 3]), b = jpeg([4, 5, 6, 7])
    var stream = Data("HTTP-ish boundary preamble".utf8)
    stream.append(part(a)); stream.append(part(b))
    let frames = parser.append(stream)
    check(frames.count == 2, "two complete frames are recovered from one chunk")
    check(frames.first == a && frames.last == b, "frames come back byte-for-byte, in order")
    check(parser.discardedBytes > 0, "the multipart boundary text is discarded, not treated as image data")
}

do {
    // The real delivery shape: URLSession hands over arbitrary slices.
    var parser = MJPEGFrameParser()
    let a = jpeg(Array(repeating: 0x41, count: 500))
    let whole = part(a)
    var recovered: [Data] = []
    for i in stride(from: 0, to: whole.count, by: 7) {
        recovered += parser.append(whole.subdata(in: i..<min(i + 7, whole.count)))
    }
    check(recovered == [a], "a frame split across many small chunks is reassembled exactly")
}

do {
    var parser = MJPEGFrameParser()
    // A marker split precisely across a chunk boundary is the classic MJPEG bug.
    let a = jpeg([9, 9, 9])
    let whole = part(a)
    // The part is header + frame + "\r\n", so the EOI sits at count-4/count-3.
    // Cut between its two bytes -- the split that actually matters.
    let cut = whole.count - 3
    var frames = parser.append(whole.subdata(in: 0..<cut))
    check(frames.isEmpty, "an incomplete frame yields nothing yet")
    frames += parser.append(whole.subdata(in: cut..<whole.count))
    check(frames == [a], "a frame completed by the next chunk is still recovered")
}

do {
    var parser = MJPEGFrameParser()
    _ = parser.append(Data([0xFF]))  // an SOI split across the chunk boundary
    let frames = parser.append(Data([0xD8, 0x11, 0xFF, 0xD9]))
    check(frames == [Data([0xFF, 0xD8, 0x11, 0xFF, 0xD9])],
          "an SOI split across two chunks is not lost")
}

do {
    var parser = MJPEGFrameParser(maxBufferBytes: 1000)
    // A stream that never completes a frame must not grow without bound.
    for _ in 0..<50 { _ = parser.append(Data(repeating: 0x00, count: 100)) }
    check(parser.buffer.count <= 1000, "a stream that never yields a frame cannot grow past the cap")
    check(parser.discardedBytes > 0, "and it says how much it threw away")
}

do {
    var parser = MJPEGFrameParser(maxBufferBytes: 200)
    _ = parser.append(Data([0xFF, 0xD8]) + Data(repeating: 0x55, count: 400))
    let tail = jpeg([7])
    let frames = parser.append(tail)
    check(frames == [tail],
          "after an oversized partial frame is dropped, the NEXT frame still decodes")
}

do {
    // The failure mode two concurrent connections produce: bytes from socket A
    // spliced onto bytes from socket B. reset() on reconnect is what prevents it.
    var parser = MJPEGFrameParser()
    _ = parser.append(Data([0xFF, 0xD8]) + Data(repeating: 0xAA, count: 50))  // half of A's frame
    parser.reset()
    let b = jpeg([3, 3])
    check(parser.append(b) == [b], "reset() drops a half-frame so a new connection cannot splice onto it")
}

// ------------------------------------------------------------------ backoff
print("\nreconnect backoff — quick at first, capped, never runaway:")
do {
    let policy = MJPEGRetryPolicy()
    check(policy.delay(forAttempt: 0) == 0.5, "the first retry is immediate enough to hide a Wi-Fi blip")
    check(policy.delay(forAttempt: 1) == 1.0, "then it backs off")
    check(policy.delay(forAttempt: 2) == 2.0, "exponentially")
    check(policy.delay(forAttempt: 8) == 8.0, "and is capped so a long outage does not become a long silence")
    check(policy.delay(forAttempt: 100_000) == 8.0,
          "a huge attempt count stays finite (pow() overflows to infinity if unclamped)")
    check(policy.delay(forAttempt: 100_000).isFinite, "the delay is always a real number")
}

// ------------------------------------------------------------------ states
print("\nconnection states say what is actually wrong:")
do {
    check(MJPEGStreamState.streaming.message == nil, "a healthy stream shows no badge over the video")
    check(MJPEGStreamState.idle.message == nil, "a stopped reader says nothing")
    check(MJPEGStreamState.waitingForFrames.message?.contains("camera") == true,
          "a device that answers but sends no frames blames the camera, not the network")
    check(MJPEGStreamState.reconnecting(attempt: 1, reason: nil).message == "reconnecting…",
          "the first retry is not made to sound alarming")
    check(MJPEGStreamState.reconnecting(attempt: 4, reason: nil).message?.contains("attempt 4") == true,
          "a repeated retry admits how many times it has tried")
    check(MJPEGStreamState.unauthorized(hasToken: true).message?.contains("Bluetooth setup") == true,
          "a refused iPhone names what fixes it: pairing again")
    check(MJPEGStreamState.unauthorized(hasToken: true).message?.contains("token") == false
          && MJPEGStreamState.unauthorized(hasToken: false).message?.contains("token") == false,
          "the user is never sent to find a device token")
    check(MJPEGStreamState.unusableAddress.message?.contains("Settings") == true,
          "an unusable address names the setting that fixes it")
}

print("\nonly states that can heal on their own are retried:")
do {
    check(MJPEGStreamState.reconnecting(attempt: 3, reason: nil).isRecoverableAutomatically,
          "a dropped connection keeps retrying")
    check(MJPEGStreamState.waitingForFrames.isRecoverableAutomatically,
          "a stalled camera keeps retrying — it may come back")
    check(!MJPEGStreamState.unauthorized(hasToken: true).isRecoverableAutomatically,
          "a rejected token does NOT retry: no amount of waiting supplies a token")
    check(!MJPEGStreamState.unusableAddress.isRecoverableAutomatically,
          "an invalid address does NOT retry: it needs a human to correct it")
    check(MJPEGStreamState.streaming.isShowingLiveVideo, "only streaming counts as live video")
    check(!MJPEGStreamState.reconnecting(attempt: 1, reason: nil).isShowingLiveVideo,
          "reconnecting is not live video, even while the last frame is still on screen")
}

// ------------------------------------------------------------------ address
print("\nthe device address is validated before it can become an endless retry:")
do {
    check(MJPEGStreamURL.streamURL(forBase: "http://192.168.1.20:8899")?.absoluteString
          == "http://192.168.1.20:8899/stream",
          "a normal LAN address gets /stream appended")
    check(MJPEGStreamURL.streamURL(forBase: "  http://192.168.1.20:8899  ")?.absoluteString
          == "http://192.168.1.20:8899/stream",
          "surrounding whitespace from a text field is tolerated")
    check(MJPEGStreamURL.streamURL(forBase: "https://device.local:8899")?.absoluteString
          == "https://device.local:8899/stream",
          "https is accepted too")
    check(MJPEGStreamURL.streamURL(forBase: "192.168.1.20:8899") == nil,
          "an address with no scheme is rejected — URL(string:) accepts it as a relative URL, "
          + "which then fails at connect time and looks like a broken camera")
    check(MJPEGStreamURL.streamURL(forBase: "") == nil, "an empty address is not an address")
    check(MJPEGStreamURL.streamURL(forBase: "   ") == nil, "whitespace is not an address")
    check(MJPEGStreamURL.streamURL(forBase: "ftp://192.168.1.20") == nil,
          "a scheme the stream cannot use is rejected")
    check(MJPEGStreamURL.streamURL(forBase: "http://") == nil, "a scheme with no host is rejected")
}


// ------------------------------------------------------- authenticated request
// The device gates /stream on X-Device-Token (core/dashboard.py `_authorized`).
// These pin down that the header is on the request the reader actually sends --
// the first one and, because every connect goes through this same builder, every
// reconnect after it.
print("\nthe /stream request carries the device token:")
do {
    let request = MJPEGStreamRequest.make(base: "http://11.33.0.129:8899", token: "pi-secret")
    check(request?.url?.absoluteString == "http://11.33.0.129:8899/stream", "it targets /stream on the device")
    check(request?.value(forHTTPHeaderField: "X-Device-Token") == "pi-secret",
          "X-Device-Token is present, with the token verbatim")
    check(MJPEGStreamRequest.tokenHeader == "X-Device-Token",
          "the header name matches the one the device checks, spelled once")
}

do {
    // A reconnect is not a different code path -- it rebuilds through the same
    // function with the same stored token. Building twice must be identical.
    let first = MJPEGStreamRequest.make(base: "http://11.33.0.129:8899", token: "pi-secret")
    let retry = MJPEGStreamRequest.make(base: "http://11.33.0.129:8899", token: "pi-secret")
    check(retry?.value(forHTTPHeaderField: "X-Device-Token") == "pi-secret",
          "a reconnect request carries the token too — it cannot silently become anonymous")
    check(first?.value(forHTTPHeaderField: "X-Device-Token")
          == retry?.value(forHTTPHeaderField: "X-Device-Token"),
          "the retry's credentials are identical to the first attempt's")
}

do {
    let pasted = MJPEGStreamRequest.make(base: "http://11.33.0.129:8899", token: "  pi-secret\n")
    check(pasted?.value(forHTTPHeaderField: "X-Device-Token") == "pi-secret",
          "whitespace from a paste is stripped — the device compares byte for byte, "
          + "so a trailing newline makes the CORRECT token return 401")

    let none = MJPEGStreamRequest.make(base: "http://11.33.0.129:8899", token: "")
    check(none != nil, "a device with no token configured still gets a request")
    check(none?.value(forHTTPHeaderField: "X-Device-Token") == nil,
          "and no empty header is sent, which the device would reject")

    let blank = MJPEGStreamRequest.make(base: "http://11.33.0.129:8899", token: "   ")
    check(blank?.value(forHTTPHeaderField: "X-Device-Token") == nil,
          "a whitespace-only token is treated as no token, not as a token of spaces")

    check(MJPEGStreamRequest.make(base: "11.33.0.129:8899", token: "pi-secret") == nil,
          "an address with no scheme yields no request at all, rather than an unauthenticated one")
}

do {
    let request = MJPEGStreamRequest.make(base: "http://11.33.0.129:8899", token: "t", idleTimeout: 15)
    check(request?.timeoutInterval == 15, "the idle timeout is what detects a device that went quiet")
    check(request?.cachePolicy == .reloadIgnoringLocalAndRemoteCacheData,
          "a live video stream is never served from cache")
}

// ------------------------------------------------------- 401 vs 403 vs a drop
print("\nauthentication failure is not treated as a stream drop:")
do {
    check(!MJPEGStreamState.unauthorized(hasToken: true).isRecoverableAutomatically,
          "a rejected token stops retrying — retrying cannot supply a token")
    check(!MJPEGStreamState.unauthorized(hasToken: false).isRecoverableAutomatically,
          "a device that requires a token the app doesn't have also stops retrying")
    check(MJPEGStreamState.unauthorized(hasToken: false).message?.contains("isn't paired") == true,
          "with NO credential, it asks for pairing instead of claiming the credential was wrong")
    check(MJPEGStreamState.unauthorized(hasToken: true).message?.contains("rejected") == true,
          "with a credential, it says the camera rejected this iPhone")
    check(MJPEGStreamState.unauthorized(hasToken: false).message
          != MJPEGStreamState.unauthorized(hasToken: true).message,
          "the two cases need different actions, so they read differently")
}

// ------------------------------------------------------- why it is reconnecting
print("\na reconnect says what went wrong, so waiting is not the only advice:")
do {
    let unreachable = NSError(domain: NSURLErrorDomain, code: NSURLErrorCannotConnectToHost)
    let reason = MJPEGStreamDiagnosis.describe(unreachable)
    check(reason?.contains("new address") == true, "an unreachable host mentions a changed address")
    check(reason?.contains("Local Network") == true,
          "and Local Network permission — iOS reports both with the same code, so both are named")
    check(MJPEGStreamState.reconnecting(attempt: 2, reason: reason).message?.contains("Local Network") == true,
          "the reason reaches the badge instead of a bare 'reconnecting…'")

    check(MJPEGStreamDiagnosis.describe(NSError(domain: NSURLErrorDomain, code: NSURLErrorTimedOut))?
            .contains("didn't answer") == true, "a timeout is reported as the device not answering")
    check(MJPEGStreamDiagnosis.describe(nil) == nil, "no error means nothing to explain")
    check(MJPEGStreamDiagnosis.describe(
            NSError(domain: NSURLErrorDomain, code: NSURLErrorCancelled)) == nil,
          "a cancellation we caused ourselves is not reported as a fault")
}

// ------------------------------- what the badge says while an attempt is open
print("\nan attempt in flight keeps the reason it already knows:")
do {
    // The bug: `connect()` set a bare `.connecting` for EVERY attempt. A stale
    // device address on a network that blackholes it takes the full ~16s request
    // timeout to fail, while the `reconnecting` state carrying the reason is only
    // up for the retry delay (0.5s at first). So the badge read "connecting…" for
    // most of every cycle and the explanation flashed past — indistinguishable,
    // to the person watching, from a connect that never finishes.
    let reason = "the device didn't answer in time"

    check(MJPEGStreamState.inFlight(hasImage: false, current: .idle, attempt: 0, reason: nil)
          == .connecting,
          "a genuine first attempt with nothing known says 'connecting…'")

    check(MJPEGStreamState.inFlight(hasImage: false, current: .connecting, attempt: 1, reason: reason)
          == .reconnecting(attempt: 1, reason: reason),
          "the second attempt keeps the reason instead of reverting to 'connecting…'")
    check(MJPEGStreamState.inFlight(hasImage: false, current: .connecting, attempt: 7, reason: reason)
          == .reconnecting(attempt: 7, reason: reason),
          "and so does the eighth")

    // The symptom, stated as a property: after one failure the badge must never
    // again be the bare word that implies nothing is known.
    check(MJPEGStreamState.inFlight(hasImage: false, current: .connecting, attempt: 1, reason: reason)
          != .connecting,
          "after any failure the badge is never a bare 'connecting…' again")
    check(MJPEGStreamState.inFlight(hasImage: false, current: .connecting, attempt: 1, reason: reason)
          .message?.contains(reason) == true,
          "the reason is actually in the text the user reads")

    check(MJPEGStreamState.inFlight(hasImage: false, current: .idle, attempt: 3, reason: nil)
          == .reconnecting(attempt: 3, reason: nil),
          "a retry whose cause is genuinely unknown still reports itself as a retry")
    check(MJPEGStreamState.inFlight(hasImage: false, current: .idle, attempt: 0, reason: reason)
          == .reconnecting(attempt: 1, reason: reason),
          "a known reason with attempt 0 is a retry, not a first connect")
}

print("\na picture already on screen is never covered by a badge:")
do {
    let reason = "the device didn't answer in time"
    check(MJPEGStreamState.inFlight(hasImage: true, current: .streaming, attempt: 0, reason: nil)
          == .streaming,
          "a healthy stream reconnecting in the background keeps streaming")
    check(MJPEGStreamState.inFlight(hasImage: true, current: .streaming, attempt: 4, reason: reason)
          == .streaming,
          "even on a late attempt, the last good frame is not blanked")
}

print("\nthe terminal states are never turned back into a retry:")
do {
    // These two need a human to change a setting. Re-entering a retry state
    // would turn a one-line settings mistake back into a permanent spinner.
    check(!MJPEGStreamState.unauthorized(hasToken: true).isRecoverableAutomatically,
          "a rejected token is not retried")
    check(!MJPEGStreamState.unusableAddress.isRecoverableAutomatically,
          "nor is an address that cannot be a URL")
    check(MJPEGStreamState.connecting.isRecoverableAutomatically, "but connecting is")
    check(MJPEGStreamState.reconnecting(attempt: 9, reason: "x").isRecoverableAutomatically,
          "and so is reconnecting, however many attempts in")
}

print("\nthe timing that made this invisible, as arithmetic:")
do {
    // Not a tautology: it pins the relationship that produced the symptom, so if
    // the retry cap ever grows past the request timeout, this is the place that
    // says the ratio has changed.
    let requestTimeout = MJPEGReaderPolicy.idleTimeout   // what MJPEGReader uses
    let policy = MJPEGRetryPolicy()
    check(policy.delay(forAttempt: 0) < requestTimeout,
          "the first retry delay is far shorter than a connection timeout")
    check(policy.maximumDelay <= requestTimeout,
          "even the capped delay does not exceed it — so a bare 'connecting…' would always dominate")
}

// ------------------------------------------------- which callbacks may act
print("\nonly the current connection's callbacks act (the session storm):")
do {
    final class Session {}
    let gate = CurrentConnection<Session>()
    let a = Session(), b = Session(), c = Session()
    gate.replace(with: a)
    check(gate.isCurrent(a), "the open connection's callbacks act")
    // stop() then start(): A is cancelled, B opens before A's completion arrives.
    gate.clear()
    gate.replace(with: b)
    check(!gate.isCurrent(a), "A's late completion is dropped -- it must not tear down B (the storm)")
    check(gate.isCurrent(b), "B's callbacks act")
    gate.replace(with: c)
    check(!gate.isCurrent(b) && gate.isCurrent(c), "each replacement supersedes the one before")
    gate.clear()
    check(!gate.isCurrent(c), "after stop(), nothing acts")
}

// ------------------------------------------------------- what start() does
print("\nstart() restarts only when something changed:")
do {
    func restart(stopped: Bool = false, state: MJPEGStreamState = .streaming,
                 base: String = "http://d:8899", token: String = "t") -> Bool {
        MJPEGReaderPolicy.needsRestart(stopped: stopped, state: state,
                                       currentBase: "http://d:8899", currentToken: "t",
                                       base: base, token: token)
    }
    check(!restart(), "the same target on a healthy stream is left alone (no stutter)")
    check(!restart(state: .reconnecting(attempt: 2, reason: nil)), "nor is one already retrying")
    check(!restart(state: .unauthorized(hasToken: true)),
          "a refused token with the same token stays refused rather than looping")
    check(restart(token: "new"), "a new token reconnects")
    check(restart(base: "http://e:8899"), "a new address reconnects")
    check(restart(stopped: true), "a stopped reader starts")
    check(restart(state: .idle), "an idle reader starts")
}

// ------------------------------------------------- what a finished stream means
print("\na finished connection is classified by what actually answered:")
do {
    let timeout = NSError(domain: NSURLErrorDomain, code: NSURLErrorTimedOut)
    let refused = NSError(domain: NSURLErrorDomain, code: NSURLErrorCannotConnectToHost)
    check(MJPEGReaderPolicy.completion(status: 401, error: nil, hasToken: true) == .unauthorized(hasToken: true),
          "401 is a token problem, not a drop")
    check(MJPEGReaderPolicy.completion(status: 403, error: nil, hasToken: false) == .unauthorized(hasToken: false),
          "and so is 403, remembering whether a token was sent")
    check(MJPEGReaderPolicy.completion(status: 200, error: timeout, hasToken: true)
          == .reconnect(reason: MJPEGReaderPolicy.cameraStalledReason, countsAsTransportFailure: false),
          "200 then silence is a stalled CAMERA -- not 'the device didn't answer', and no reason to re-resolve")
    if case let .reconnect(reason, counts) = MJPEGReaderPolicy.completion(status: nil, error: refused, hasToken: true) {
        check(counts, "nothing answering counts toward re-resolving the address")
        check(reason?.contains("new address") == true, "and says why")
    } else {
        check(false, "a refused connection is retried")
    }
    if case let .reconnect(_, counts) = MJPEGReaderPolicy.completion(status: 404, error: nil, hasToken: true) {
        check(counts, "a 404 from whatever now holds the address counts too")
    } else {
        check(false, "a 404 is retried")
    }
}

print("\nre-resolving the address is rate-limited:")
do {
    check(!MJPEGReaderPolicy.shouldReresolve(consecutiveFailures: 2, sinceLastRecheck: 999),
          "two failures are not enough")
    check(MJPEGReaderPolicy.shouldReresolve(consecutiveFailures: 3, sinceLastRecheck: 20), "three are")
    check(!MJPEGReaderPolicy.shouldReresolve(consecutiveFailures: 9, sinceLastRecheck: 5),
          "but not again within the recheck interval")
}

// ------------------------------------------------- M8.3: heartbeats and bounded connect
print("\nM8.3: the request asks for heartbeats; connecting is bounded:")
do {
    let request = MJPEGStreamRequest.make(base: "http://11.33.0.129:8899", token: "pi-secret")
    check(request?.value(forHTTPHeaderField: "X-Stream-Heartbeat") == "1",
          "every /stream request asks for heartbeat parts (old firmware ignores the header)")
    check(request?.value(forHTTPHeaderField: "X-Device-Token") == "pi-secret",
          "and still carries the token in the header: the opt-in grants nothing by itself")
    check(MJPEGReaderPolicy.connectTimeout < MJPEGReaderPolicy.idleTimeout,
          "a connect attempt is abandoned well before the 15 s idle timeout")
    check(MJPEGReaderPolicy.livenessTick <= 0.5, "liveness is re-evaluated at least twice a second")
}


print("\nM12: a local session as the feed's credential:")
do {
    let session = MJPEGStreamRequest.sessionCredential("abc123")
    let request = MJPEGStreamRequest.make(base: "http://192.168.1.20:8899", token: session)
    check(request?.value(forHTTPHeaderField: "X-SD-Session") == "abc123", "a session goes out as X-SD-Session")
    check(request?.value(forHTTPHeaderField: MJPEGStreamRequest.tokenHeader) == nil, "and never as the device token")
    check(request?.url?.query == nil, "and never in the URL")
    let legacy = MJPEGStreamRequest.make(base: "http://192.168.1.20:8899", token: "secret")
    check(legacy?.value(forHTTPHeaderField: MJPEGStreamRequest.tokenHeader) == "secret"
          && legacy?.value(forHTTPHeaderField: "X-SD-Session") == nil, "a legacy token still goes as X-Device-Token")
    check(MJPEGReaderPolicy.completion(status: 401, error: nil, hasToken: true, usesSession: true) == .renewSession,
          "401 on a session: renew it and reconnect, not 'rejected the token'")
    check(MJPEGReaderPolicy.completion(status: 403, error: nil, hasToken: true, usesSession: true) == .needsPairing,
          "403 on a session: this iPhone must be paired again")
    check(!MJPEGStreamState.needsPairing.isRecoverableAutomatically
          && MJPEGStreamState.needsPairing.message == "this iPhone needs to be paired with the camera again",
          "needsPairing is not retried, and says what fixes it")
    let renewed = MJPEGStreamRequest.sessionCredential("def456")
    check(!MJPEGReaderPolicy.needsRestart(stopped: false, state: .streaming, currentBase: "http://a:1",
                                          currentToken: session, base: "http://a:1", token: renewed),
          "a renewed session does not interrupt a healthy stream")
    check(MJPEGReaderPolicy.credentialUpdate(currentToken: session, token: renewed) == renewed,
          "but is kept for the next connection")
    check(MJPEGReaderPolicy.needsRestart(stopped: false, state: .reconnecting(attempt: 1, reason: nil),
                                         currentBase: "http://a:1", currentToken: session, base: "http://a:1", token: renewed),
          "a stream that is reconnecting picks the new session up at once")
    check(MJPEGReaderPolicy.needsRestart(stopped: false, state: .streaming, currentBase: "http://a:1",
                                         currentToken: "secret", base: "http://a:1", token: session),
          "moving from the legacy token to a session reconnects")
}

print("\nM13: sd-overlay/1 rides with its own frame:")
do {
    let request = MJPEGStreamRequest.make(base: "http://192.168.1.20:8899", token: "secret")
    check(request?.value(forHTTPHeaderField: "X-Stream-Overlay") == "1",
          "every /stream request asks for clean frames + the analysis")
    check(MJPEGResponse.overlayCapable(headers: ["X-Stream-Overlay": "sd-overlay/1"]),
          "a device that answers sd-overlay/1 sends it")
    check(!MJPEGResponse.overlayCapable(headers: ["Content-Type": "multipart/x-mixed-replace"]),
          "older firmware (no answer) does not")
    check(!MJPEGResponse.overlayCapable(headers: ["x-stream-overlay": "sd-overlay/2"]), "another schema is not read")

    // Byte-stream framing: each part's overlay arrives with THAT part's JPEG.
    func overlayPart(_ frame: Data, seq: Int, overlay: String?) -> Data {
        var head = "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: \(frame.count)\r\nX-Frame-Seq: \(seq)\r\n"
        if let overlay { head += "X-SD-Overlay: \(overlay)\r\n" }
        var out = Data((head + "\r\n").utf8)
        out.append(frame)
        out.append(Data("\r\n".utf8))
        return out
    }
    let doc = String(repeating: "eyJzY2hlbWEiOiJzZC1vdmVybGF5LzEifQ", count: 60)  // ~2 KB, like the device's
    var parser = MJPEGFrameParser()
    var stream = overlayPart(jpeg([1]), seq: 1, overlay: doc)
    stream.append(overlayPart(jpeg([2]), seq: 2, overlay: nil))  // a camera fallback part: no analysis
    stream.append(overlayPart(jpeg([3]), seq: 3, overlay: "abc"))
    // Split mid-header, the way TCP delivers it.
    let cut = 1500
    var parts = parser.appendParts(stream.prefix(cut))
    parts += parser.appendParts(stream.suffix(from: cut))
    let metas: [MJPEGPartMeta] = parts.compactMap { if case let .frame(_, m) = $0 { return m }; return nil }
    check(metas.map(\.seq) == [1, 2, 3], "three frames, in order")
    check(metas.map(\.overlay) == [doc, nil, "abc"], "each with its own overlay; the fallback part with none")

    let huge = String(repeating: "A", count: MJPEGPartMeta.maxOverlayBytes + 1)
    let refused = MJPEGPartMeta.from(fields: ["x-sd-overlay": huge])
    check(refused.overlay == nil && refused.overlayRefused, "an oversized overlay is refused, never kept")
    if case .frameHeader(let meta) = MJPEGResponse.classify(status: 200, mimeType: "image/jpeg",
                                                            headers: ["X-SD-Overlay": "abc", "X-Frame-Seq": "9"]) {
        check(meta.overlay == "abc" && meta.seq == 9, "URLSession's per-part response carries it too")
    } else {
        check(false, "a part response is a frame header")
    }
}

print("\nOne credential helper for every camera request:")
// One credential helper for every camera request: a paired session goes out as
// X-SD-Session, a legacy token as X-Device-Token, never both, nothing when empty.
do {
    var session = URLRequest(url: URL(string: "http://cam.local:8899/api/health")!)
    MJPEGStreamRequest.authorize(&session, credential: MJPEGStreamRequest.sessionCredential("abc"))
    check(session.value(forHTTPHeaderField: "X-SD-Session") == "abc"
          && session.value(forHTTPHeaderField: "X-Device-Token") == nil, "a session goes out as X-SD-Session only")
    var legacy = URLRequest(url: URL(string: "http://cam.local:8899/api/health")!)
    MJPEGStreamRequest.authorize(&legacy, credential: " tok\n")
    check(legacy.value(forHTTPHeaderField: "X-Device-Token") == "tok"
          && legacy.value(forHTTPHeaderField: "X-SD-Session") == nil, "a legacy token goes out trimmed as X-Device-Token only")
    var none = URLRequest(url: URL(string: "http://cam.local:8899/api/health")!)
    MJPEGStreamRequest.authorize(&none, credential: "  ")
    check(none.allHTTPHeaderFields?.isEmpty ?? true, "no credential: no auth header")
}

print(failures == 0 ? "\nPASSED" : "\n\(failures) FAILURE(S)")
exit(failures == 0 ? 0 : 1)
