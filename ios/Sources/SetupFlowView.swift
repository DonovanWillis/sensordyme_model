import CoreBluetooth
import SwiftUI

/// Adding a SensorDyme, start to finish, from the phone.
///
/// One screen that changes rather than a stack to walk: setup is a single
/// errand, and the only question at any moment is "what is happening now". The
/// checklist stays on screen throughout so the answer is always visible,
/// including the part where the device vanishes from Bluetooth to join its new
/// network -- the moment that most looks like a failure and is not.
///
/// The journey itself is `Onboarding` (SetupOnboarding.swift), driven by
/// `SetupFlow`; this view only renders the state and hands back what the
/// person typed or chose. Bluetooth problems are named as what they are
/// (SetupBluetoothStatus: permission, restriction, power, no Bluetooth), from
/// what the radio reported. Nothing here simulates a device: the simulated
/// peripheral is reachable only in a DEBUG build launched with
/// `-orynSimulatedBLE` (BLETransports.make).
struct SetupFlowView: View {
    @Environment(\.dismiss) private var dismiss
    @EnvironmentObject private var appState: AppState
    @StateObject private var flow = SetupFlow.app()
    /// Called after setup finished and the person tapped Done (e.g. reload the device list).
    var onFinished: (() async -> Void)?

    @State private var selectedSSID = ""
    @State private var selectedSecured = true
    @State private var showPasswordEntry = false
    /// The setup code as typed, pasted or scanned. Kept only while the code is
    /// being asked for: cleared as soon as setup moves on (§6.3, never stored).
    @State private var setupCode = ""
    @State private var showScanner = false
    @State private var codeProblem: String?
    @State private var claimCode = ""
    @State private var chosenMode: String?
    /// M12: why this iPhone could not be paired with the camera, if it couldn't.
    @State private var pairingProblem: String?
    /// The clock, for the device's lockout countdown only. It ticks while a
    /// lockout runs (`.task(id: lockedUntil)` below); a 1 Hz timer used to
    /// redraw this whole screen every second of setup for it.
    @State private var now = Date()
    @FocusState private var codeFocused: Bool
    @FocusState private var claimFocused: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    init(onFinished: (() async -> Void)? = nil) {
        self.onFinished = onFinished
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: SD.Space.lg) {
                    // Where setup is, always at the top, from the same
                    // reading as the checklist; hidden while Bluetooth itself
                    // is the problem (nothing has started yet).
                    if radioProblem == nil {
                        DSStepTrack(steps: steps)
                    }
                    header
                    content
                    SetupDebugPanel(flow: flow, ble: flow.ble)
                        .padding(.top, SD.Space.lg)
                }
                .padding(.horizontal, SD.Space.md)
                .padding(.top, SD.Space.sm)
                .padding(.bottom, SD.Space.xl)
                .animation(SD.Motion.resolved(SD.Motion.standard, reduceMotion: reduceMotion), value: flow.state)
            }
            .scrollDismissesKeyboard(.interactively)
            .orynScreen()
            .navigationTitle("Add a SensorDyme")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Close") { flow.stop(); dismiss() }
                }
            }
            .task {
                flow.attach(account: appState.isSignedIn ? AppStateOnboardingAccount(appState) : nil)
                flow.start()
            }
            .onDisappear {
                flow.stop()
                setupCode = ""
            }
            .task(id: lockedUntil) {
                guard let until = lockedUntil else { return }
                while !Task.isCancelled, Date() < until.addingTimeInterval(1) {
                    now = Date()
                    try? await Task.sleep(for: .seconds(1))
                }
                now = Date()
            }
            #if DEBUG
            .task { await debugAdvance() }
            #endif
            .onChange(of: flow.recommendedMode) { _, mode in
                if chosenMode == nil { chosenMode = mode }
            }
            // M12 (LOCAL_ACCESS.md §4.1): once the device has proven the setup
            // code, pair this iPhone with it inside the same encrypted session,
            // before (or instead of) Wi-Fi. Works for a first setup and for
            // re-pairing a camera that is already online.
            .onChange(of: flow.state) { _, newState in
                if case .choosingNetwork = newState, flow.ble.localEnrollment == .idle { pairThisPhone() }
                // The setup code is needed only while it is being asked for.
                switch newState {
                case .enteringSetupCode, .proving: break
                default: setupCode = ""
                }
            }
            .sheet(isPresented: $showScanner) {
                SetupCodeScannerSheet { text in
                    showScanner = false
                    setupCode = text
                    proveEntry()
                }
            }
            .onChange(of: flow.ble.localEnrollment) { _, enrollment in
                guard case .enrolled(let result) = enrollment else { return }
                let owner = appState.isSignedIn && !appState.isDemo ? appState.accountEmail : ""
                if !LocalAccessCenter.shared.adopt(result, name: "SensorDyme \(result.deviceID)", via: .bluetooth,
                                                   owner: owner) {
                    pairingProblem = "The camera's answer wasn't for this iPhone's key, so nothing was kept."
                }
            }
        }
        .tint(SD.Colors.accent)
    }

    #if DEBUG
    /// DEBUG renders of the later steps against the simulated peripheral
    /// (`-orynSimulatedBLE`), without touching the screen:
    /// `-orynSetupAdvance connect|code|wifi` taps Connect on the first device
    /// found, then (`code`, `wifi`) fills in `-orynSetupCode <code>`, and
    /// (`wifi`) proves it. Nothing here exists in a Release build.
    private func debugAdvance() async {
        let args = ProcessInfo.processInfo.arguments
        guard let index = args.firstIndex(of: "-orynSetupAdvance"), args.indices.contains(index + 1) else { return }
        let stage = args[index + 1]
        for _ in 0..<40 {
            try? await Task.sleep(for: .milliseconds(500))
            if case .discovering = flow.state, let device = flow.ble.discovered.first {
                flow.connect(to: device)
                break
            }
        }
        guard stage != "connect", let codeIndex = args.firstIndex(of: "-orynSetupCode"),
              args.indices.contains(codeIndex + 1) else { return }
        for _ in 0..<40 {
            try? await Task.sleep(for: .milliseconds(500))
            if case .enteringSetupCode = flow.state {
                setupCode = args[codeIndex + 1]
                if stage == "wifi" { proveEntry() }
                return
            }
        }
    }
    #endif

    /// The device's refusal of codes until this time, while it lasts.
    private var lockedUntil: Date? {
        if case .enteringSetupCode(_, let until?) = flow.state { return until }
        return nil
    }

    // MARK: Bluetooth itself

    /// What is wrong with Bluetooth, if anything, while setup is still looking.
    /// From the radio's own report and the app's permission; once a device is
    /// connected the flow handles a radio change itself.
    private var radioProblem: SetupBluetoothStatus.Problem? {
        switch flow.state {
        case .bluetoothUnavailable, .discovering:
            return SetupBluetoothStatus.problem(radio: Self.radio(flow.ble.radio), access: Self.access)
        default:
            return nil
        }
    }

    private static func radio(_ radio: BLERadioState?) -> SetupBluetoothStatus.Radio? {
        switch radio {
        case .poweredOn?: .on
        case .poweredOff?: .off
        case .unauthorized?: .unauthorized
        case .unsupported?: .unsupported
        case .other?: .unknown
        case nil: nil
        }
    }

    /// The app's Bluetooth permission. Reading it never prompts.
    private static var access: SetupBluetoothStatus.Access {
        switch CBManager.authorization {
        case .notDetermined: .notDetermined
        case .denied: .denied
        case .restricted: .restricted
        case .allowedAlways: .allowed
        @unknown default: .notDetermined
        }
    }

    // MARK: Header

    private enum Tone { case neutral, working, attention, failed, done }

    @ViewBuilder private var header: some View {
        if let radioProblem {
            headline(radioProblem.title, nil, symbol: radioProblem.symbol, tone: .attention)
        } else {
            switch flow.state {
            case .bluetoothUnavailable:
                // The radio has not said why yet.
                headline("Waiting for Bluetooth", "ORYN EDGE sets up your SensorDyme's Wi-Fi over Bluetooth.",
                         symbol: "dot.radiowaves.left.and.right", tone: .working)
            case .discovering where !flow.ble.discovered.isEmpty:
                headline(flow.ble.discovered.count == 1 ? "SensorDyme found" : "\(flow.ble.discovered.count) SensorDymes found",
                         "Tap Connect to set it up.", symbol: "dot.radiowaves.left.and.right", tone: .neutral)
            case .discovering:
                headline("Looking for your SensorDyme",
                         "Plug it in and stand within a few metres of it. Bluetooth doesn't reach much further.",
                         symbol: "magnifyingglass", tone: .working)
            case .connecting(let name), .identifying(let name):
                headline("Connecting to \(name)", "Over Bluetooth, to this device only.",
                         symbol: "dot.radiowaves.left.and.right", tone: .working)
            case .enteringSetupCode:
                headline("Prove it's yours",
                         "Being nearby isn't enough: enter the setup code from the label on your SensorDyme, or scan its QR code.",
                         symbol: "lock.shield", tone: .neutral)
            case .proving:
                headline("Checking the setup code", "Your SensorDyme proves it knows the code too, before anything is sent.",
                         symbol: "lock.shield", tone: .working)
            case .bindingBackend:
                headline("Finding your SensorDyme's server", "Your SensorDyme says which server it reports to, and this phone checks it.",
                         symbol: "server.rack", tone: .working)
            case .attesting:
                headline("Confirming it's yours", "Your SensorDyme vouches that it may join your account.",
                         symbol: "checkmark.shield", tone: .working)
            case .choosingNetwork:
                headline("Choose a Wi-Fi network",
                         "These are the networks your SensorDyme can see from where it is — not the ones your phone can see.",
                         symbol: "wifi", tone: .neutral)
            case .sending(let ssid):
                headline("Sending \(ssid)", "Encrypted, to this device only.", symbol: "lock", tone: .working)
            case .joining(let ssid):
                headline("Joining \(ssid)", "Your SensorDyme is connecting. It leaves Bluetooth when it does — that's expected.",
                         symbol: "wifi", tone: .working)
            case .associating:
                headline("Checking your account", nil, symbol: "person.crop.circle", tone: .working)
            case .claimingAutomatically:
                headline("Adding it to your account", "With your SensorDyme's own confirmation. Nothing to type.",
                         symbol: "person.crop.circle.badge.plus", tone: .working)
            case .claimCodeOffered:
                headline("Add it to your account", nil, symbol: "person.crop.circle.badge.plus", tone: .attention)
            case .enteringClaimCode, .claiming:
                headline("Add it to your account",
                         "Enter the claim code printed on the card that came with your SensorDyme.",
                         symbol: "person.crop.circle.badge.plus", tone: .neutral)
            case .waitingForDevice:
                headline("Waiting for your SensorDyme",
                         "It's on \(flow.targetSSID.isEmpty ? "its network" : flow.targetSSID) and connecting to the server.",
                         symbol: "antenna.radiowaves.left.and.right", tone: .working)
            case .choosingMode, .activatingMode:
                headline("What should it watch for?", "You can change this any time from the device's screen.",
                         symbol: "square.grid.2x2", tone: .neutral)
            case .finished(let outcome):
                headline("SensorDyme is set up",
                         outcome.alreadyOwned ? "It's on \(outcome.ssid ?? "its new network") and still on your account."
                             : (outcome.ssid.map { "Connected to \($0)." } ?? nil),
                         symbol: "checkmark", tone: .done)
            case .failed:
                headline("Setup didn't finish", nil, symbol: "exclamationmark.triangle", tone: .failed)
            }
        }
    }

    /// The state as a symbol in a soft circle, the title and one line of why.
    /// The circle's colour follows the state's meaning (amber attention, red
    /// failure); "done" stays blue — the device screen is where "working" is
    /// said in green, from its own telemetry.
    private func headline(_ title: String, _ detail: String?, symbol: String, tone: Tone) -> some View {
        DSHero(symbol: symbol, tone: dsTone(tone), title: title, detail: detail, working: tone == .working,
               titleIdentifier: "setup.title")
            .padding(.top, SD.Space.xs)
    }

    private func dsTone(_ tone: Tone) -> DSTone {
        switch tone {
        case .neutral, .done, .working: .accent
        case .attention: .warning
        case .failed: .danger
        }
    }

    // MARK: Body

    @ViewBuilder private var content: some View {
        if let radioProblem {
            radioProblemCard(radioProblem)
        } else {
            switch flow.state {
            case .bluetoothUnavailable:
                busyCard("Waiting for Bluetooth to answer…")
            case .discovering:
                deviceList
            case .connecting:
                busyCard("Pairing…")
            case .identifying:
                busyCard("Asking it what it is…")
            case .enteringSetupCode(let problem, let lockedUntil):
                setupCodeCard(problem: problem, lockedUntil: lockedUntil)
            case .proving:
                busyCard("Checking the setup code. The device proves it back before anything is sent.")
            case .bindingBackend:
                busyCard("Asking your SensorDyme which server it reports to…")
            case .attesting:
                busyCard("Your SensorDyme is confirming it may join your account…")
            case .claimingAutomatically:
                busyCard("Adding your SensorDyme to your account…")
            case .claimCodeOffered(let reason):
                claimOfferCard(reason: reason)
            case .choosingNetwork(let problem):
                VStack(alignment: .leading, spacing: SD.Space.md) {
                    localPairingCard
                    if let problem { warning(problem) }
                    networkList
                        // One message at a time on the secure session: the
                        // pairing answer comes first, then the Wi-Fi.
                        .disabled(flow.ble.localEnrollment == .enrolling)
                }
            case .sending, .joining, .associating, .claiming, .activatingMode:
                progressCard
            case .enteringClaimCode(let problem):
                claimCard(problem: problem)
            case .waitingForDevice(let elapsed):
                VStack(alignment: .leading, spacing: SD.Space.md) {
                    if elapsed > 30 {
                        warning("Still waiting. If \(flow.targetSSID) needs a browser sign-in (hotel or campus Wi-Fi) the device can't get through it.")
                    }
                    progressCard
                }
            case .choosingMode:
                modeCard
            case .finished:
                readySummary
            case .failed(let failure):
                failureCard(failure)
            }
        }
    }

    // MARK: Pairing this iPhone (M12)

    private func pairThisPhone() {
        pairingProblem = nil
        guard let deviceID = flow.ble.deviceID,
              let signer = LocalAccessCenter.shared.prepareKey(for: deviceID) else {
            pairingProblem = "This iPhone couldn't create its key for the camera, so it can't be paired directly. Wi-Fi setup still works."
            return
        }
        flow.ble.enrollLocal(publicKey: signer.publicKey, name: LocalAccessCenter.phoneName)
    }

    @ViewBuilder private var localPairingCard: some View {
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            switch flow.ble.localEnrollment {
            case .idle:
                EmptyView()
            case .enrolling:
                HStack(spacing: SD.Space.sm) {
                    ProgressView().controlSize(.small)
                    Text("Pairing this iPhone with the camera…")
                        .font(SD.Typography.callout)
                        .foregroundStyle(SD.Colors.textSecondary)
                }
                .accessibilityElement(children: .combine)
            case .enrolled:
                DSNotice("It can open the camera directly on its network, with or without the server or your account.",
                         title: "This iPhone is paired", symbol: "checkmark.shield.fill", tone: .accent)
                    .accessibilityIdentifier("setup.paired")
                Button {
                    flow.stop()
                    // Finishing here is still finishing: the presenter reloads
                    // (the camera list) exactly as after Done.
                    Task {
                        await onFinished?()
                        dismiss()
                    }
                } label: {
                    Text("Keep its current Wi-Fi and finish")
                }
                .buttonStyle(SDButtonStyle(kind: .secondary))
                .accessibilityHint("For a camera that is already online: nothing about its network changes.")
                .accessibilityIdentifier("setup.keepWifi")
            case .refused(let reason):
                warning(reason)
                Button("Try pairing again") { pairThisPhone() }
                    .buttonStyle(SDButtonStyle(kind: .tertiary))
                    .accessibilityIdentifier("setup.pairAgain")
            }
            if let pairingProblem { warning(pairingProblem) }
        }
    }

    /// One Bluetooth problem, its fix, and — where the fix is in Settings —
    /// the button that opens ORYN EDGE's page there. Power comes back by
    /// itself (the radio reports it), so that case waits instead of offering a
    /// button iOS gives apps no way to honour.
    private func radioProblemCard(_ problem: SetupBluetoothStatus.Problem) -> some View {
        VStack(alignment: .leading, spacing: SD.Space.md) {
            Text(problem.detail)
                .font(SD.Typography.body)
                .foregroundStyle(SD.Colors.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("setup.bluetooth.problem")
            if problem.opensAppSettings {
                Button {
                    if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                } label: {
                    Label("Open Settings", systemImage: "gear")
                }
                .buttonStyle(SDButtonStyle(kind: .primary))
                .accessibilityHint("Opens ORYN EDGE's page in Settings, where Bluetooth can be allowed.")
                .accessibilityIdentifier("setup.bluetooth.settings")
            } else if problem == .poweredOff {
                HStack(spacing: SD.Space.xs) {
                    ProgressView().controlSize(.small).tint(SD.Colors.textSecondary)
                    Text("Waiting for Bluetooth to be turned on")
                        .font(SD.Typography.callout)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .accessibilityElement(children: .combine)
            }
        }
        .dsCard()
    }

    /// Something in flight: what is happening in words beside a spinner, and
    /// the checklist under it, every row from what the device reported.
    private func busyCard(_ text: String) -> some View {
        VStack(alignment: .leading, spacing: SD.Space.md) {
            HStack(spacing: SD.Space.sm) {
                ProgressView().controlSize(.small).tint(SD.Colors.accent)
                Text(text)
                    .font(SD.Typography.callout)
                    .foregroundStyle(SD.Colors.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .accessibilityElement(children: .combine)
            DSRowDivider(inset: 0)
            DSSetupChecklist(steps: steps)
        }
        .dsCard()
    }

    private func warning(_ text: String) -> some View {
        DSNotice(text, symbol: "exclamationmark.triangle.fill", tone: .warning)
            .accessibilityIdentifier("setup.problem")
    }

    private var deviceList: some View {
        VStack(alignment: .leading, spacing: SD.Space.lg) {
            if flow.ble.discovered.isEmpty {
                VStack(alignment: .leading, spacing: SD.Space.sm) {
                    HStack(spacing: SD.Space.sm) {
                        ProgressView().controlSize(.small).tint(SD.Colors.accent)
                        Text(flow.searchingSeconds > 0 ? "Searching… \(flow.searchingSeconds) s" : "Searching…")
                            .font(SD.Typography.callout.monospacedDigit())
                            .foregroundStyle(SD.Colors.textSecondary)
                    }
                    .accessibilityElement(children: .combine)
                    if flow.searchingSeconds > 20 {
                        DSRowDivider(inset: 0)
                        Text("Still nothing after \(flow.searchingSeconds) s")
                            .font(SD.Typography.label.weight(.semibold))
                            .foregroundStyle(SD.Colors.warning)
                        Text("Check the device is powered on and you are within a few metres of it.")
                            .font(SD.Typography.caption)
                            .foregroundStyle(SD.Colors.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                        Button("Search again") { flow.recover(.searchAgain) }
                            .buttonStyle(SDButtonStyle(kind: .secondary, fullWidth: false))
                    }
                }
                .dsCard()
                DSGroup("Good to know") {
                    // The device advertises a custom service, which iOS Settings
                    // does not list. Someone who looks there sees nothing.
                    hint("eye.slash",
                         "Your SensorDyme won't appear in the iPhone's Bluetooth settings — only here. That's normal.")
                    DSRowDivider()
                    // A device already on Wi-Fi accepts Bluetooth setup only for a
                    // few minutes after it starts (services/provisioning.py).
                    hint("arrow.clockwise",
                         "Moving one that's already set up to a new network? Unplug it for a few seconds and plug it back in — it accepts Bluetooth setup for 5 minutes after it starts.")
                }
            } else if flow.ble.discovered.count == 1, let device = flow.ble.discovered.first {
                VStack(alignment: .leading, spacing: SD.Space.md) {
                    HStack(spacing: SD.Space.md) {
                        DSIconTile(symbol: "sensor.tag.radiowaves.forward.fill", tone: .accent, size: 48)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(device.name).font(SD.Typography.headline).foregroundStyle(SD.Colors.textPrimary)
                            Label(device.proximity, systemImage: "wave.3.right")
                                .font(SD.Typography.caption)
                                .foregroundStyle(SD.Colors.textTertiary)
                        }
                        Spacer(minLength: 0)
                    }
                    .accessibilityElement(children: .combine)
                    Button("Connect") { flow.connect(to: device) }
                        .buttonStyle(SDButtonStyle(kind: .primary))
                        .accessibilityIdentifier("setup.connect")
                }
                .dsCard()
            } else {
                DSGroup("Nearby") {
                    ForEach(flow.ble.discovered) { device in
                        DeviceRow(device: device) { flow.connect(to: device) }
                            .padding(.horizontal, SD.Space.xxs)
                        if device.id != flow.ble.discovered.last?.id { DSRowDivider(inset: SD.Space.md) }
                    }
                }
            }
        }
    }

    private func hint(_ symbol: String, _ text: String) -> some View {
        HStack(alignment: .top, spacing: SD.Space.sm) {
            DSIconTile(symbol: symbol, tone: .neutral)
            Text(text)
                .font(SD.Typography.callout)
                .foregroundStyle(SD.Colors.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, SD.Space.md)
        .padding(.vertical, SD.Space.sm)
        .accessibilityElement(children: .combine)
    }

    // MARK: Proof of possession

    private func setupCodeCard(problem: String?, lockedUntil: Date?) -> some View {
        let remaining = lockedUntil.map { Int($0.timeIntervalSince(now).rounded(.up)) } ?? 0
        let locked = remaining > 0
        return VStack(alignment: .leading, spacing: SD.Space.md) {
            VStack(alignment: .leading, spacing: SD.Space.sm) {
                Button {
                    showScanner = true
                } label: {
                    Label("Scan the QR code on the label", systemImage: "qrcode.viewfinder")
                }
                .buttonStyle(SDButtonStyle(kind: .secondary))
                .disabled(locked)
                .accessibilityIdentifier("setup.code.scan")

                HStack(spacing: SD.Space.sm) {
                    Rectangle().fill(SD.Colors.border).frame(height: 0.5)
                    Text("or type it")
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .fixedSize()
                    Rectangle().fill(SD.Colors.border).frame(height: 0.5)
                }
                .accessibilityHidden(true)

                TextField("XXXX-XXXX-XXXX", text: $setupCode)
                    .font(SD.Typography.title.monospaced())
                    .multilineTextAlignment(.center)
                    .textInputAutocapitalization(.characters)
                    .autocorrectionDisabled()
                    .textContentType(.oneTimeCode)
                    .focused($codeFocused)
                    .padding(.vertical, SD.Space.xs)
                    .sdFieldSurface(focused: codeFocused)
                    .accessibilityLabel("Setup code")
                    .accessibilityIdentifier("setup.code")
                Button {
                    if let text = UIPasteboard.general.string { setupCode = text }
                } label: {
                    Label("Paste the QR code's text", systemImage: "doc.on.clipboard")
                        .font(SD.Typography.caption.weight(.medium))
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(SDRowButtonStyle(minHeight: 44))
                .foregroundStyle(SD.Colors.accent)
                .accessibilityIdentifier("setup.code.paste")
            }
            .dsCard()

            if let message = codeProblem ?? problem {
                DSNotice(message, symbol: "exclamationmark.circle.fill", tone: .danger)
                    .accessibilityIdentifier("setup.code.problem")
            }
            if locked {
                // The device's own number, counted down: never a guess.
                DSNotice("Your SensorDyme will accept a code again in \(remaining) s.",
                         symbol: "lock.fill", tone: .warning)
                    .accessibilityIdentifier("setup.code.locked")
            }
            Button(locked ? "Wait \(remaining) s" : "Continue") { proveEntry() }
                .buttonStyle(SDButtonStyle(kind: .primary))
                .disabled(setupCode.trimmingCharacters(in: .whitespaces).isEmpty || locked)
                .accessibilityIdentifier("setup.prove")
            Label("Your SensorDyme proves it knows this code too, before your Wi-Fi password is sent — encrypted, to this device only.",
                  systemImage: "lock.shield")
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textTertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func proveEntry() {
        codeFocused = false
        if let entryProblem = flow.prove(entry: setupCode) {
            codeProblem = SetupCodeEntry.message(entryProblem)
        } else {
            codeProblem = nil
        }
    }

    // MARK: Wi-Fi

    private var networkList: some View {
        VStack(alignment: .leading, spacing: SD.Space.xs) {
            HStack(alignment: .center, spacing: SD.Space.xs) {
                Text(flow.ble.networks.isEmpty ? "Networks" : (flow.ble.networks.count == 1 ? "1 network" : "\(flow.ble.networks.count) networks"))
                    .font(SD.Typography.headline)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .accessibilityAddTraits(.isHeader)
                Spacer(minLength: SD.Space.xs)
                if flow.ble.scanningNetworks {
                    HStack(spacing: SD.Space.xxs) {
                        ProgressView().controlSize(.small)
                        Text("Refreshing").font(SD.Typography.caption).foregroundStyle(SD.Colors.textTertiary)
                    }
                    .frame(minHeight: 44)
                    .accessibilityElement(children: .combine)
                } else {
                    Button { flow.ble.refreshNetworks() } label: {
                        Label("Refresh", systemImage: "arrow.clockwise")
                            .font(SD.Typography.caption.weight(.semibold))
                            .frame(minHeight: 44)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(SD.Colors.accent)
                }
            }
            .padding(.horizontal, SD.Space.xxs)

            VStack(alignment: .leading, spacing: 0) {
                if flow.ble.networks.isEmpty, flow.ble.scanningNetworks {
                    HStack(spacing: SD.Space.sm) {
                        ProgressView().controlSize(.small)
                        Text("Scanning for Wi-Fi…").font(SD.Typography.callout).foregroundStyle(SD.Colors.textSecondary)
                    }
                    .frame(maxWidth: .infinity, minHeight: 56, alignment: .leading)
                    .padding(.horizontal, SD.Space.md)
                } else if let problem = flow.ble.networkProblem {
                    // "The app never managed to ask", not "the device saw nothing".
                    VStack(alignment: .leading, spacing: SD.Space.sm) {
                        DSNotice(problem, symbol: "exclamationmark.triangle.fill", tone: .warning)
                        Button("Try again") { flow.ble.refreshNetworks() }
                            .buttonStyle(SDButtonStyle(kind: .secondary, fullWidth: false))
                    }
                    .padding(SD.Space.sm)
                } else if flow.ble.networks.isEmpty {
                    VStack(alignment: .leading, spacing: SD.Space.xs) {
                        Text("Your SensorDyme can't see any Wi-Fi from where it is.")
                            .font(SD.Typography.callout)
                            .foregroundStyle(SD.Colors.textPrimary)
                        Text("Move it closer to your router, or choose Other network below.")
                            .font(SD.Typography.caption)
                            .foregroundStyle(SD.Colors.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                        Button("Search again") { flow.ble.refreshNetworks() }
                            .buttonStyle(SDButtonStyle(kind: .secondary, fullWidth: false))
                    }
                    .padding(SD.Space.md)
                } else {
                    ForEach(flow.ble.networks) { network in
                        NetworkRow(network: network, isSelected: selectedSSID == network.ssid) {
                            selectedSSID = network.ssid
                            selectedSecured = network.secured
                            showPasswordEntry = true
                        }
                        .padding(.horizontal, SD.Space.xxs)
                        if network.id != flow.ble.networks.last?.id { DSRowDivider(inset: SD.Space.md + 24 + SD.Space.sm) }
                    }
                }
                DSRowDivider(inset: 0)
                Button {
                    // Hidden networks never appear in a scan.
                    selectedSSID = ""
                    selectedSecured = true
                    showPasswordEntry = true
                } label: {
                    DSRow("Other network…", symbol: "plus", tone: .neutral, accessory: .none,
                          titleColor: SD.Colors.accent)
                }
                .buttonStyle(DSRowButtonStyle())
                .accessibilityIdentifier("setup.wifi.other")
            }
            .background(DSCardBackground())
            .clipShape(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous))
            .sdElevation(0.8)
        }
        .sheet(isPresented: $showPasswordEntry) {
            // The sheet keeps its own copy of what is typed: this screen
            // re-renders on every scan tick and status push.
            PasswordSheet(initialSSID: selectedSSID, secured: selectedSecured) { ssid, password in
                showPasswordEntry = false
                flow.send(ssid: ssid, password: password)
            }
        }
    }

    // MARK: Account

    /// The device can't add itself (docs/PAIRING_BACKEND_BINDING.md §6.2): say
    /// why, and offer the typed claim code behind one button, never unasked.
    private func claimOfferCard(reason: String) -> some View {
        VStack(alignment: .leading, spacing: SD.Space.md) {
            DSNotice(reason, symbol: "info.circle.fill", tone: .warning)
                .accessibilityIdentifier("setup.claim.reason")
            Button(Onboarding.Recovery.enterClaimCode.title) { flow.chooseClaimCode() }
                .buttonStyle(SDButtonStyle(kind: .primary))
                .accessibilityIdentifier("setup.claim.useCode")
            Button(Onboarding.Recovery.closeSetup.title) { flow.stop(); dismiss() }
                .buttonStyle(SDButtonStyle(kind: .secondary))
                .accessibilityIdentifier("setup.claim.close")
            checklistCard
        }
    }

    private func claimCard(problem: String?) -> some View {
        VStack(alignment: .leading, spacing: SD.Space.md) {
            VStack(alignment: .leading, spacing: SD.Space.sm) {
                TextField("1A2B-3C4D-5E6F", text: $claimCode)
                    .font(SD.Typography.title.monospaced())
                    .multilineTextAlignment(.center)
                    .textInputAutocapitalization(.characters)
                    .autocorrectionDisabled()
                    .focused($claimFocused)
                    .padding(.vertical, SD.Space.xs)
                    .sdFieldSurface(focused: claimFocused)
                    .accessibilityLabel("Claim code")
                    .accessibilityIdentifier("setup.claimCode")
                Label("Not the setup code: the claim code links this SensorDyme to your account. It's on the card in the box.",
                      systemImage: "creditcard")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .dsCard()
            if let problem {
                DSNotice(problem, symbol: "exclamationmark.circle.fill", tone: .danger)
                    .accessibilityIdentifier("setup.claim.problem")
            }
            Button("Add to my account") {
                claimFocused = false
                if flow.submitClaim(code: claimCode) { claimCode = "" }
            }
            .buttonStyle(SDButtonStyle(kind: .primary))
            .disabled(Onboarding.normalizeClaimCode(claimCode) == nil)
            .accessibilityIdentifier("setup.claim")
        }
    }

    // MARK: Monitoring mode

    private var modeCard: some View {
        VStack(alignment: .leading, spacing: SD.Space.md) {
            VStack(alignment: .leading, spacing: 0) {
                if flow.modes.isEmpty {
                    HStack(spacing: SD.Space.sm) {
                        ProgressView().controlSize(.small)
                        Text("Asking what it can run…").font(SD.Typography.callout).foregroundStyle(SD.Colors.textSecondary)
                    }
                    .frame(maxWidth: .infinity, minHeight: 56, alignment: .leading)
                    .padding(.horizontal, SD.Space.md)
                    .accessibilityElement(children: .combine)
                }
                ForEach(flow.modes, id: \.id) { mode in
                    if mode.id != flow.modes.first?.id { DSRowDivider(inset: SD.Space.md + 24 + SD.Space.sm) }
                    Button {
                        if mode.available { chosenMode = mode.id }
                    } label: {
                        HStack(alignment: .center, spacing: SD.Space.sm) {
                            Image(systemName: chosenMode == mode.id ? "checkmark.circle.fill" : "circle")
                                .sdScaledFont(20, relativeTo: .title3)
                                .foregroundStyle(mode.available ? (chosenMode == mode.id ? SD.Colors.accent : SD.Colors.borderStrong)
                                                 : SD.Colors.textDisabled)
                                .frame(width: 24)
                                .accessibilityHidden(true)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(mode.title)
                                    .font(SD.Typography.body.weight(chosenMode == mode.id ? .semibold : .regular))
                                    .foregroundStyle(mode.available ? SD.Colors.textPrimary : SD.Colors.textTertiary)
                                Text(mode.available ? mode.detail : (mode.reason ?? "Not available on this device"))
                                    .font(SD.Typography.caption)
                                    .foregroundStyle(SD.Colors.textTertiary)
                                    .fixedSize(horizontal: false, vertical: true)
                                    .multilineTextAlignment(.leading)
                            }
                            Spacer(minLength: 0)
                        }
                        .padding(.horizontal, SD.Space.md)
                        .padding(.vertical, SD.Space.sm)
                        .frame(minHeight: 56)
                        .background(chosenMode == mode.id ? SD.Colors.accentMuted : Color.clear)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .disabled(!mode.available)
                    .accessibilityIdentifier("setup.mode.\(mode.id)")
                    .accessibilityAddTraits(chosenMode == mode.id ? .isSelected : [])
                }
            }
            .background(DSCardBackground())
            .clipShape(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous))
            .sdElevation(0.8)
            Button("Start watching") { if let chosenMode { flow.chooseMode(chosenMode) } }
                .buttonStyle(SDButtonStyle(kind: .primary))
                .disabled(chosenMode == nil)
                .accessibilityIdentifier("setup.mode.start")
            Button("Not now") { flow.skipMode() }
                .buttonStyle(SDButtonStyle(kind: .tertiary))
                .accessibilityIdentifier("setup.mode.skip")
        }
    }

    // MARK: Progress, done, failure

    private var checklistCard: some View {
        DSSetupChecklist(steps: steps).dsCard()
    }

    private var progressCard: some View {
        checklistCard
    }

    private var readySummary: some View {
        VStack(alignment: .leading, spacing: SD.Space.md) {
            if flow.localURL != nil { DeviceReadinessCard(baseURL: flow.localURL) }
            checklistCard
            Button("Done") {
                flow.stop()
                Task {
                    await onFinished?()
                    dismiss()
                }
            }
            .buttonStyle(SDButtonStyle(kind: .primary))
            .accessibilityIdentifier("setup.done")
        }
    }

    private func failureCard(_ failure: Onboarding.Failure) -> some View {
        VStack(alignment: .leading, spacing: SD.Space.md) {
            DSNotice(failure.reason, symbol: "exclamationmark.triangle.fill", tone: .danger)
                .accessibilityIdentifier("setup.failure")
            ForEach(Array(failure.recoveries.enumerated()), id: \.element) { index, recovery in
                Button(recovery.title) { flow.recover(recovery) }
                    .buttonStyle(SDButtonStyle(kind: index == 0 ? .primary : .secondary))
                    .accessibilityIdentifier("setup.recover.\(recovery.rawValue)")
            }
            checklistCard
        }
    }

    /// The checklist, derived from the flow rather than from a timer.
    private var steps: [SetupStep] {
        SetupStep.checklist(for: flow.state, requiresCode: flow.requiresCode, signedIn: flow.context.signedIn,
                            networksFound: flow.ble.networks.count, scanning: flow.ble.scanningNetworks, now: now)
    }
}

/// Asks for the Wi-Fi password, and nothing else.
///
/// Separate from the network list so the keyboard cannot cover the list behind
/// it, and so the password lives in exactly one place that is easy to audit.
private struct PasswordSheet: View {
    let initialSSID: String
    let secured: Bool
    let onSubmit: (String, String) -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var ssid: String
    @State private var password = ""
    @State private var reveal = false
    @FocusState private var focus: Field?

    private enum Field { case ssid, password }

    init(initialSSID: String, secured: Bool, onSubmit: @escaping (String, String) -> Void) {
        self.initialSSID = initialSSID
        self.secured = secured
        self.onSubmit = onSubmit
        _ssid = State(initialValue: initialSSID)
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: SD.Space.lg) {
                    DSHero(symbol: secured ? "wifi" : "wifi.exclamationmark", tone: .accent,
                           title: initialSSID.isEmpty ? "Other network" : initialSSID,
                           detail: secured
                               ? "Enter the Wi-Fi password. It goes straight to your SensorDyme over Bluetooth, encrypted."
                               : "This network is open — no password needed.")

                    VStack(alignment: .leading, spacing: SD.Space.sm) {
                        if initialSSID.isEmpty {
                            VStack(alignment: .leading, spacing: SD.Space.xs) {
                                fieldLabel("Network name")
                                TextField("Exactly as it appears", text: $ssid)
                                    .textInputAutocapitalization(.never)
                                    .autocorrectionDisabled()
                                    .focused($focus, equals: .ssid)
                                    .submitLabel(.next)
                                    .onSubmit { focus = .password }
                                    .sdFieldSurface(focused: focus == .ssid)
                                    .accessibilityLabel("Network name")
                            }
                        }

                        if secured {
                            VStack(alignment: .leading, spacing: SD.Space.xs) {
                                fieldLabel("Password")
                                HStack(spacing: SD.Space.xs) {
                                    Group {
                                        if reveal {
                                            TextField("Wi-Fi password", text: $password)
                                        } else {
                                            SecureField("Wi-Fi password", text: $password)
                                        }
                                    }
                                    .textInputAutocapitalization(.never)
                                    .autocorrectionDisabled()
                                    .textContentType(.password)
                                    .focused($focus, equals: .password)
                                    .submitLabel(.go)
                                    .onSubmit(submit)
                                    .accessibilityIdentifier("setup.wifi.password")

                                    // Long random passwords typed on a phone: being able
                                    // to check what you typed saves a failed join.
                                    Button { reveal.toggle() } label: {
                                        Image(systemName: reveal ? "eye.slash" : "eye")
                                            .foregroundStyle(SD.Colors.textSecondary)
                                            .frame(minWidth: 44, minHeight: 44)
                                            .contentShape(Rectangle())
                                    }
                                    .buttonStyle(.plain)
                                    .accessibilityLabel(reveal ? "Hide password" : "Show password")
                                }
                                .padding(.vertical, -SD.Space.xs)
                                .sdFieldSurface(focused: focus == .password)
                                Text("Sent straight to your SensorDyme over Bluetooth. It isn't stored on this phone or sent anywhere else.")
                                    .font(SD.Typography.caption)
                                    .foregroundStyle(SD.Colors.textTertiary)
                                    .fixedSize(horizontal: false, vertical: true)
                                    .padding(.horizontal, SD.Space.xxs)
                            }
                        }
                    }

                    Button(action: submit) {
                        Text("Connect SensorDyme").frame(maxWidth: .infinity)
                    }
                    .buttonStyle(SDButtonStyle(kind: .primary))
                    .disabled(!canSubmit)
                    .accessibilityIdentifier("setup.wifi.send")
                }
                .padding(.horizontal, SD.Space.md)
                .padding(.top, SD.Space.sm)
                .padding(.bottom, SD.Space.xl)
            }
            .scrollDismissesKeyboard(.interactively)
            .orynScreen()
            .navigationTitle("Wi-Fi")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { password = ""; dismiss() }
                }
            }
            .task { focus = initialSSID.isEmpty ? .ssid : (secured ? .password : nil) }
        }
        .tint(SD.Colors.accent)
    }

    private func fieldLabel(_ text: String) -> some View {
        Text(text)
            .font(SD.Typography.label)
            .foregroundStyle(SD.Colors.textSecondary)
            .padding(.horizontal, SD.Space.xxs)
    }

    /// WPA keys are at least 8 characters: refusing a shorter one here beats a
    /// rejection thirty seconds later.
    private var canSubmit: Bool {
        guard !ssid.trimmingCharacters(in: .whitespaces).isEmpty else { return false }
        return secured ? password.count >= 8 : true
    }

    private func submit() {
        guard canSubmit else { return }
        onSubmit(networkName, password)
        password = ""
    }

    /// The SSID to send, exactly: spaces are legal at either end of an SSID.
    /// Only a typed name is cleaned, and only of line breaks a paste can bring.
    private var networkName: String {
        initialSSID.isEmpty ? ssid.trimmingCharacters(in: .newlines) : initialSSID
    }
}
