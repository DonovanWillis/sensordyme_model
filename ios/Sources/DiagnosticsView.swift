import SwiftUI

/// Connection doctor: runs the whole chain in order and shows exactly which
/// stage fails — backend config, backend reachability, auth, device config,
/// device reachability, live stream. Each failure says what to fix.
struct DiagnosticsView: View {
    @EnvironmentObject private var state: AppState
    @State private var results: [StageResult] = []
    @State private var running = false
    /// The app's own shared live-feed connection, as measured (StreamMetrics):
    /// nil until a feed has been opened in this app session.
    @State private var feedMetrics: String?

    struct StageResult: Identifiable {
        let id = UUID()
        let name: String
        let passed: Bool?   // nil = skipped
        let detail: String
    }

    var body: some View {
        Form {
            Group {
            Section {
                Button {
                    Task { await runAll() }
                } label: {
                    if running {
                        HStack { ProgressView(); Text("Running checks…") }
                    } else {
                        Label(results.isEmpty ? "Run all checks" : "Run again", systemImage: "stethoscope")
                    }
                }
                .disabled(running)
            } footer: {
                Text("Checks run top to bottom: server, account, device, live feed. The first one that fails is where to start.")
            }

            if !results.isEmpty {
                Section {
                    ForEach(results) { result in
                        HStack(alignment: .firstTextBaseline, spacing: SD.Space.sm) {
                            Image(systemName: icon(for: result.passed))
                                .foregroundStyle(color(for: result.passed))
                                .accessibilityHidden(true)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(result.name)
                                    .font(SD.Typography.label.weight(.semibold))
                                    .foregroundStyle(SD.Colors.textPrimary)
                                    .fixedSize(horizontal: false, vertical: true)
                                Text(result.detail)
                                    .font(SD.Typography.caption)
                                    .foregroundStyle(SD.Colors.textSecondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        // The result as a word too: the glyph's colour is not the only carrier.
                        .accessibilityElement(children: .combine)
                        .accessibilityValue(word(for: result.passed))
                    }
                } header: {
                    Text("Results")
                } footer: {
                    if let first = results.first(where: { $0.passed == false }) {
                        Text("Start with \u{201C}\(first.name)\u{201D}.")
                    } else if results.allSatisfy({ $0.passed != false }) {
                        Text("Nothing failed. A skipped check (—) depends on one before it.")
                    }
                }
            }
            // M8.4: what the app's own feed connection measured -- delivered
            // fps, frame age, duplicates, reconnects -- read from the shared
            // reader (no new connection is opened to show it).
            Section {
                Text(feedMetrics ?? "No live feed has been opened since the app started.")
                    .font(feedMetrics == nil ? SD.Typography.caption : SD.Typography.caption.monospaced())
                    .foregroundStyle(SD.Colors.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
                    .accessibilityIdentifier("doctor.feedMetrics")
            } header: {
                Text("Live feed in this app")
            } footer: {
                Text("Counted by this phone for the camera feed it has open or had open: frames per second delivered, how old frames were when they arrived, and how often the connection dropped.")
            }

            // docs/PAIRING_BACKEND_BINDING.md §6.5: a recovery tool, kept, but
            // out of the normal Settings path. Pairing a SensorDyme tells the
            // app which server it belongs to; nothing points people here.
            Section {
                NavigationLink {
                    ManualBackendView()
                } label: {
                    Label("Manual server address", systemImage: "slider.horizontal.3")
                }
                .accessibilityIdentifier("doctor.manualServer")
            } header: {
                Text("Advanced")
            } footer: {
                Text("For troubleshooting only. A typed address is checked before it's saved, and you stay signed in only if it's the same server.")
            }
        }
            .orynRows()
        }
        .orynFormStyle()
        .onAppear { refreshFeedMetrics() }
        .navigationTitle("Connection doctor")
        .navigationBarTitleDisplayMode(.inline)
    }

    private func refreshFeedMetrics() {
        let reader = LiveFeedSession.shared.reader
        feedMetrics = reader.metrics.connectionOpens > 0 ? reader.metricsSummary() : nil
    }

    private func word(for passed: Bool?) -> String {
        switch passed {
        case .some(true): "Passed"
        case .some(false): "Failed"
        case .none: "Skipped"
        }
    }

    private func icon(for passed: Bool?) -> String {
        switch passed {
        case .some(true): "checkmark.circle.fill"
        case .some(false): "xmark.circle.fill"
        case .none: "minus.circle"
        }
    }

    private func color(for passed: Bool?) -> Color {
        switch passed {
        case .some(true): SD.Colors.success
        case .some(false): SD.Colors.danger
        case .none: SD.Colors.textTertiary
        }
    }

    /// One device's monitoring state and capability health as a check row.
    static func monitoringResult(_ device: Device) -> StageResult {
        let name = "Monitoring — \(device.name)"
        guard let presentation = device.monitoringPresentation else {
            return .init(name: name, passed: nil,
                         detail: "this server doesn't report whether the device is monitoring (older backend)")
        }
        let capabilities = CapabilityHealth.rows(status: device.status, online: device.isLive())
        let impaired = capabilities.rows.filter { $0.state == .impaired }
        var detail = presentation.detail
        if !impaired.isEmpty {
            detail += ". Impaired: " + impaired.map { "\($0.title) (\($0.detail))" }.joined(separator: "; ")
        } else if let notice = capabilities.notice {
            detail += ". Capabilities: \(notice)"
        } else {
            let available = capabilities.rows.filter { $0.state == .available }.map(\.title)
            if !available.isEmpty { detail += ". Producing results: " + available.joined(separator: ", ") }
        }
        let passed: Bool?
        switch presentation.phase {
        case .ready: passed = impaired.isEmpty ? true : false
        case .unknown, .starting: passed = nil
        case .degraded, .stopped, .failed: passed = false
        }
        return .init(name: name, passed: passed, detail: detail)
    }

    // ------------------------------------------------------------------ checks
    private func runAll() async {
        running = true
        defer { running = false; refreshFeedMetrics() }
        results = []

        if state.isDemo {
            results.append(.init(name: "Demo mode", passed: false,
                                 detail: "You're in demo mode — everything is simulated. Sign out and log into a real account to test the real chain."))
        }

        // 0. What the app currently believes, stated before anything is re-tested.
        //
        // Worth its own line because "discovered" and "healthy" are different
        // facts and the app used to report them as one — so this is the check that
        // says whether the address below is one that actually answered, or merely
        // one that is configured.
        switch state.backendStatus {
        case .connected(let url):
            results.append(.init(name: "Server connection", passed: true,
                                 detail: "verified at \(url)"))
        case .searching:
            results.append(.init(name: "Server connection", passed: nil,
                                 detail: "still looking for the server on this network"))
        case .reconnecting(let attempt, let reason):
            // `passed: nil`, not false: automatic recovery is still running, and
            // a doctor that reports a red cross mid-retry sends someone to debug
            // a network that is about to work.
            results.append(.init(name: "Server connection", passed: nil,
                                 detail: "reconnecting (attempt \(attempt)) — \(reason)"))
        case .unreachable(let reason):
            results.append(.init(name: "Server connection", passed: false, detail: reason))
        case .unknown:
            results.append(.init(name: "Server connection", passed: nil,
                                 detail: "not checked yet this launch"))
        }

        // 1. cloud backend configured
        let base = state.effectiveBaseURL
        if base.isEmpty {
            results.append(.init(name: "Cloud backend configured", passed: false,
                                 detail: "No server found on this Wi-Fi yet. Settings → Server → Find my server."))
        } else if base.contains("localhost") || base.contains("127.0.0.1") {
            #if targetEnvironment(simulator)
            results.append(.init(name: "Cloud backend configured", passed: true, detail: base))
            #else
            results.append(.init(name: "Cloud backend configured", passed: false,
                                 detail: "\(base) — on a phone, localhost is the phone itself. Settings → Server → Find my server."))
            #endif
        } else {
            results.append(.init(name: "Cloud backend configured", passed: true, detail: base))
        }

        // 2. cloud reachable
        //
        // Through `BackendLocator.answers`, the same check the app itself uses to
        // decide whether it is connected — not a second implementation. This used
        // to make its own request and accept any HTTP 200, so a doctor that said
        // "reachable" and an app that refused the same address could both be
        // right, which is the one thing a diagnostic must never do. `answers`
        // additionally requires the body to identify the service as ours.
        if URL(string: base) != nil {
            let ok = await BackendLocator.answers(base)
            results.append(.init(
                name: "Cloud backend reachable",
                passed: ok,
                detail: ok
                    ? "answered /v1/health as the SensorDyme backend"
                    : "nothing at \(URL(string: base)?.host ?? base) answered as the SensorDyme backend — is it running, and is this the right address?"
            ))
        } else {
            results.append(.init(name: "Cloud backend reachable", passed: nil, detail: "skipped — no valid backend address"))
        }

        // 3. account/auth
        if state.isSignedIn && !state.isDemo {
            do {
                _ = try await state.api.devices()
                results.append(.init(name: "Account & session", passed: true, detail: "signed in as \(state.accountEmail); token accepted"))
            } catch {
                results.append(.init(name: "Account & session", passed: false, detail: error.localizedDescription))
            }
        } else if !state.isDemo {
            results.append(.init(name: "Account & session", passed: nil, detail: "not signed in"))
        }

        // 3b. what each device says about its own monitoring and capabilities
        //
        // From `status` on the device list (DeviceStatus.swift): green only
        // when the device itself reports `ready` and nothing is impaired; a
        // device that is not reporting is "unknown", never a pass.
        if state.isSignedIn {
            do {
                for device in try await state.backend.devices() {
                    results.append(Self.monitoringResult(device))
                }
            } catch {
                results.append(.init(name: "Device monitoring", passed: false,
                                     detail: "couldn't read the device list: \(error.localizedDescription)"))
            }
        }

        // 4. device address configured
        let device = state.deviceLocalURL
        if device.isEmpty {
            results.append(.init(name: "Device address configured", passed: false,
                                 detail: "No device address. Settings → Live feed → Find my device (phone must be on the same Wi-Fi as the device)."))
        } else {
            results.append(.init(name: "Device address configured", passed: true, detail: device))
        }

        // This iPhone's credential for the camera: its paired session, or an
        // older install's legacy token.
        let credential = device.isEmpty ? "" : (await LocalAccessCenter.shared.credential(baseURL: device) ?? state.deviceToken)

        // 5. device reachable (its on-device health monitor answers)
        if !device.isEmpty {
            do {
                let health = try await DeviceHealth.fetch(baseURL: device, token: credential)
                let summary = health.components
                    .filter { $0.value.state != "ok" }
                    .map { "\($0.key): \($0.value.state)" }
                    .joined(separator: ", ")
                results.append(.init(name: "Device reachable", passed: true,
                                     detail: "overall \(health.state)\(summary.isEmpty ? "" : " (\(summary))")"))
            } catch let error as APIError where error.status == 401 || error.status == 403 {
                // The device answered and refused this iPhone: a pairing problem,
                // so no advice about Wi-Fi or power, which cannot fix it.
                results.append(.init(name: "Device reachable", passed: false,
                                     detail: "the device answered but \(error.message)"))
            } catch {
                results.append(.init(name: "Device reachable", passed: false,
                                     detail: "\(error.localizedDescription) Same Wi-Fi? Device powered?"))
            }
        } else {
            results.append(.init(name: "Device reachable", passed: nil, detail: "skipped"))
        }

        // 6. live stream produces a decodable frame
        //
        // Built on the same URL validation and framing the live feed itself uses,
        // so this check can never pass on something the feed would fail on. Two
        // things it deliberately does NOT do any more: treat "any byte arrived" as
        // success (the multipart boundary text arrives even when the camera is
        // producing nothing, so the old check passed on a dead camera), and report
        // a device that answered 200 and then went quiet as a transport failure.
        if device.isEmpty {
            results.append(.init(name: "Live stream", passed: nil, detail: "skipped"))
        } else if let url = MJPEGStreamURL.streamURL(forBase: device) {
            var req = URLRequest(url: url)
            req.timeoutInterval = 6
            req.cachePolicy = .reloadIgnoringLocalAndRemoteCacheData
            MJPEGStreamRequest.authorize(&req, credential: credential)
            var connected = false
            do {
                let (bytes, resp) = try await URLSession.shared.bytes(for: req)
                let status = (resp as? HTTPURLResponse)?.statusCode ?? 0
                if status == 401 || status == 403 {
                    results.append(.init(name: "Live stream", passed: false,
                                         detail: "the camera refused this iPhone (\(status)) — pair it again with Bluetooth setup"))
                } else if status == 200 {
                    connected = true
                    var parser = MJPEGFrameParser()
                    var chunk = Data()
                    var frameBytes: Int?
                    let deadline = Date().addingTimeInterval(5)
                    for try await byte in bytes {
                        chunk.append(byte)
                        if chunk.count >= 4096 {
                            if let frame = parser.append(chunk).first { frameBytes = frame.count; break }
                            chunk.removeAll(keepingCapacity: true)
                        }
                        if Date() >= deadline { break }
                    }
                    if frameBytes == nil, !chunk.isEmpty, let frame = parser.append(chunk).first {
                        frameBytes = frame.count
                    }
                    if let frameBytes {
                        results.append(.init(name: "Live stream", passed: true,
                                             detail: "receiving video — decoded a \(frameBytes / 1024) KB frame"))
                    } else {
                        results.append(.init(name: "Live stream", passed: false,
                                             detail: "connected to the device, but no complete video frame in 5s — the camera or the detector is not producing frames (check Device reachable, above, for the camera component)"))
                    }
                } else {
                    results.append(.init(name: "Live stream", passed: false, detail: "unexpected response (\(status))"))
                }
            } catch {
                // A failure AFTER a 200 is the device going quiet, not an
                // unreachable device -- saying "request timed out" there sends
                // someone to check their Wi-Fi over a camera problem.
                results.append(.init(
                    name: "Live stream", passed: false,
                    detail: connected
                        ? "device accepted the connection then stopped sending — the camera is not producing frames (\(error.localizedDescription))"
                        : error.localizedDescription))
            }
        } else {
            results.append(.init(name: "Live stream", passed: false,
                                 detail: "the device address isn't a valid URL — it needs a scheme, e.g. http://192.168.1.20:8899"))
        }
    }
}
