import XCTest

/// The scenario controller (scripts/sim/uitest_control.py) on 127.0.0.1:8790.
/// The UI-test runner is a Simulator process, so 127.0.0.1 is the Mac it runs on.
///
/// Test isolation: every test (journeys and audits alike) starts with `fresh`,
/// from its setUp. The controller then replaces the whole world: a new backend
/// process with an empty database (new JWT secret; no events, rules, zones or
/// AI drafts; empty login and claim limiters), a new account, a newly
/// provisioned virtual device with a new identity, proxy faults off, and the
/// device claimed and READY unless the test asks for it unclaimed. Nothing one
/// test does can reach another, so the suite passes in any order (alphabetical,
/// or XCTest's random ordering: scripts/sim/ios_uitest.sh with ORDER=random).
/// The tests run one at a time (one controller, fixed ports, one Simulator, one
/// app install): parallel testing stays off — XcodeGen's scheme default, and
/// forced off on the xcodebuild command line by scripts/sim/ios_uitest.sh.
enum Stack {
    static let control = URL(string: "http://127.0.0.1:8790")!

    static var reachable: Bool { (try? request("GET", "/state")) != nil }

    /// Skips when the controller is not running (the tests started from Xcode
    /// on their own), but FAILS in a run scripts/sim/ios_uitest.sh started
    /// (ORYN_UITEST_REQUIRE_STACK=1): a run that skipped every test is no pass.
    static func requireController() throws {
        if reachable { return }
        let message = "the scenario controller is not running (scripts/sim/ios_uitest.sh)"
        if ProcessInfo.processInfo.environment["ORYN_UITEST_REQUIRE_STACK"] == "1" {
            throw ControllerError(message: message)
        }
        throw XCTSkip(message)
    }

    /// A new world for this test (see above). `claimed: false` leaves the new
    /// device unclaimed, for the journey that pairs it through Add device.
    /// Throws, failing the test in setUp, when the controller could not build it.
    /// `dashboard: true` (M12) also serves the device's local API on
    /// 127.0.0.1:8899, with a dashboard token, for the direct-connection journey.
    /// `scenario` (M13) starts the new device with that sim/scenario.py scenario
    /// (`showcase`: a repeating simulated distraction for presentation mode).
    /// `ble: true` (pairing journeys) leaves the new device unpaired in its box:
    /// only its simulated Bluetooth side runs (127.0.0.1:8791), and it starts
    /// reporting to backend A once the app has given it Wi-Fi.
    static func fresh(for test: XCTestCase, claimed: Bool = true, dashboard: Bool = false,
                      scenario: String = "attentive", ble: Bool = false) throws {
        let tag = testName(test)
        let answer = try request("POST", "/fresh?claimed=\(claimed ? 1 : 0)&dashboard=\(dashboard ? 1 : 0)"
                                 + "&scenario=\(scenario)&ble=\(ble ? 1 : 0)&tag=\(tag)", timeout: 150)
        let ready = ble ? answer["ble_running"] as? Bool == true : answer["device_running"] as? Bool == true
        guard ready, (answer["device_id"] is Int) == claimed else {
            throw ControllerError(message: "the fresh state for \(tag) is not what was asked for: \(answer)")
        }
        if let ids = answer["backend_ids"] as? [String] { backendIDs = ids }
    }

    /// The stack's backend ids (fixed, distinct: uitest_control.py BACKEND_A_ID/B_ID).
    /// Every launch passes them as the app's backend allowlist, so discovery can
    /// never adopt a backend outside the stack -- e.g. a real one on this Mac.
    private(set) static var backendIDs: [String] = []

    /// `-orynBackendAllow <id>,<id>` (DEBUG only; the harness rule in
    /// docs/E2E_PAIRING_MATRIX.md): appended to every launch, journeys and audits.
    static var backendAllowArguments: [String] {
        if backendIDs.isEmpty, let ids = state()["backend_ids"] as? [String] { backendIDs = ids }
        return backendIDs.isEmpty ? [] : ["-orynBackendAllow", backendIDs.joined(separator: ",")]
    }

    /// The unpaired device's label (pairing journeys): device id, setup code, QR text, port.
    static func bleLabel() -> [String: Any] { get("/ble/label") }

    /// The app requests the proxy saw after `since`, each with the id of the
    /// backend that answered it, and the sequence number to ask from next.
    static func proxyRequests(since: Int) -> (requests: [[String: Any]], next: Int) {
        let answer = get("/proxy/requests?since=\(since)")
        return (answer["requests"] as? [[String: Any]] ?? [], answer["next"] as? Int ?? since)
    }

    /// "test03_Discovery" from "-[OrynJourneysUITests test03_Discovery]".
    static func testName(_ test: XCTestCase) -> String {
        String(test.name.split(separator: " ").last?.dropLast() ?? "")
    }

    struct ControllerError: Error, CustomStringConvertible {
        let message: String
        var description: String { message }
    }

    static func state() -> [String: Any] {
        (try? request("GET", "/state")) ?? [:]
    }

    static func session() -> (token: String, email: String) {
        let answer = (try? request("GET", "/session")) ?? [:]
        return (answer["token"] as? String ?? "", answer["email"] as? String ?? "")
    }

    @discardableResult
    static func post(_ path: String) -> [String: Any] {
        (try? request("POST", path)) ?? [:]
    }

    static func get(_ path: String) -> [String: Any] {
        (try? request("GET", path)) ?? [:]
    }

    /// A bounded wait on something only the controller can see (no UI to watch).
    static func waitUntil(timeout: TimeInterval, _ condition: @escaping () -> Bool) -> Bool {
        let predicate = NSPredicate { _, _ in condition() }
        return XCTWaiter().wait(for: [XCTNSPredicateExpectation(predicate: predicate, object: nil)],
                                timeout: timeout) == .completed
    }

    /// Extra launch arguments for every launch (e.g. a text size), from the runner's
    /// environment: ORYN_UITEST_ARGS, space-separated (TEST_RUNNER_ORYN_UITEST_ARGS).
    static var extraLaunchArguments: [String] {
        (ProcessInfo.processInfo.environment["ORYN_UITEST_ARGS"] ?? "")
            .split(separator: " ").map(String.init) + backendAllowArguments
    }

    /// The app binds its session to the backend id (docs/PAIRING_BACKEND_BINDING.md
    /// §6.1). Until that ships, a journey that takes the stack's backend away lets
    /// discovery adopt another backend and get a 401 (journeys 20, 29, 31, 32):
    /// those run inside XCTExpectFailure with this reason. ORYN_UITEST_BINDING_FIXED=1
    /// (TEST_RUNNER_ORYN_UITEST_BINDING_FIXED) runs them as ordinary tests; once
    /// the fix is in, flip the default here.
    static var backendBindingFixed: Bool {
        ProcessInfo.processInfo.environment["ORYN_UITEST_BINDING_FIXED"] == "1"
    }
    static let backendBindingReason =
        "KNOWN DEFECT (docs/PAIRING_BACKEND_BINDING.md §1, §6.1): the session is not bound to the backend id; "
        + "with the stack's backend away, Bonjour discovery adopts another backend, sends it the token, gets 401 "
        + "and the app says 'session expired'"

    /// Runs `body` as an expected failure (strict: an unexpected pass fails, so
    /// the marker is removed) while the backend-binding defect is open.
    static func expectingBackendBindingDefect(_ body: () throws -> Void) rethrows {
        if backendBindingFixed { try body(); return }
        let options = XCTExpectedFailure.Options()
        options.isStrict = true
        try XCTExpectFailure(backendBindingReason, options: options) { try body() }
    }

    /// Runs `body` as an expected failure for a reported product defect
    /// (docs/E2E_PAIRING_MATRIX.md "Defects"). Strict; ORYN_UITEST_DEFECTS_FIXED=1 runs it plain.
    static func expectingKnownDefect(_ id: String, _ reason: String, _ body: () throws -> Void) rethrows {
        if ProcessInfo.processInfo.environment["ORYN_UITEST_DEFECTS_FIXED"] == "1" { try body(); return }
        let options = XCTExpectedFailure.Options()
        options.isStrict = true
        try XCTExpectFailure("KNOWN DEFECT \(id) (docs/E2E_PAIRING_MATRIX.md): " + reason, options: options) {
            try body()
        }
    }

    /// Runs `body` as an expected failure for a contract step the app or the
    /// device does not implement yet (docs/PAIRING_BACKEND_BINDING.md). Strict:
    /// once it passes the marker must go. ORYN_UITEST_CONTRACT_DONE=1 runs them plain.
    static func expectingContractGap(_ reason: String, _ body: () throws -> Void) rethrows {
        if ProcessInfo.processInfo.environment["ORYN_UITEST_CONTRACT_DONE"] == "1" { try body(); return }
        let options = XCTExpectedFailure.Options()
        options.isStrict = true
        try XCTExpectFailure("NOT YET IMPLEMENTED: " + reason, options: options) { try body() }
    }

    /// Kept in the result bundle, and written as a PNG when ORYN_UITEST_SHOTS names a folder.
    static func saveScreenshot(_ screenshot: XCUIScreenshot, name: String, test: XCTestCase) {
        let attachment = XCTAttachment(screenshot: screenshot)
        attachment.name = name
        attachment.lifetime = .keepAlways
        test.add(attachment)
        if let dir = ProcessInfo.processInfo.environment["ORYN_UITEST_SHOTS"], !dir.isEmpty {
            try? screenshot.pngRepresentation.write(to: URL(fileURLWithPath: dir).appendingPathComponent("\(name).png"))
        }
    }

    /// Kept in the result bundle, and written as a .txt when ORYN_UITEST_SHOTS names a folder.
    static func saveText(_ text: String, name: String, test: XCTestCase) {
        let attachment = XCTAttachment(string: text)
        attachment.name = name
        attachment.lifetime = .keepAlways
        test.add(attachment)
        if let dir = ProcessInfo.processInfo.environment["ORYN_UITEST_SHOTS"], !dir.isEmpty {
            try? text.write(to: URL(fileURLWithPath: dir).appendingPathComponent("\(name).txt"),
                            atomically: true, encoding: .utf8)
        }
    }

    /// Up to three attempts on a fresh connection each: one dropped connection
    /// (-1005) once launched the app with no session and failed two journeys.
    /// Only a transport failure is tried again; an answer from the controller
    /// saying something failed is final.
    private static func request(_ method: String, _ path: String, timeout: TimeInterval = 20) throws -> [String: Any] {
        var lastError: Error = URLError(.unknown)
        for _ in 0..<3 {
            do {
                return try attempt(method, path, timeout: timeout)
            } catch let error as ControllerError {
                throw error
            } catch {
                lastError = error
            }
        }
        throw lastError
    }

    private static let urlSession = URLSession(configuration: .ephemeral)

    private static func attempt(_ method: String, _ path: String, timeout: TimeInterval) throws -> [String: Any] {
        var request = URLRequest(url: URL(string: path, relativeTo: control)!)
        request.httpMethod = method
        request.timeoutInterval = timeout
        request.setValue("close", forHTTPHeaderField: "Connection")
        var result: Result<Data, Error> = .failure(URLError(.timedOut))
        let done = DispatchSemaphore(value: 0)
        urlSession.dataTask(with: request) { data, response, error in
            if let error {
                result = .failure(error)
            } else if let http = response as? HTTPURLResponse, http.statusCode == 200, let data {
                result = .success(data)
            } else {
                // The controller says why ("claim failed (429): ..."): keep it for the failure.
                let status = (response as? HTTPURLResponse)?.statusCode ?? 0
                let body = data.flatMap { String(data: $0, encoding: .utf8) } ?? ""
                result = .failure(ControllerError(message: "\(method) \(path): HTTP \(status) \(body)"))
            }
            done.signal()
        }.resume()
        _ = done.wait(timeout: .now() + timeout + 5)
        let data = try result.get()
        return (try JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
    }
}
