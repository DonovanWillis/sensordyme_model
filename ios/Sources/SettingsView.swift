import SwiftUI

/// Settings, in the order people come here for: who is signed in, how alerts
/// reach them, their devices, privacy, how the app looks, then the connection
/// to the server and the tools to fix it. Each row says what it is in a word
/// and a line; anything with more than that is one level down, so this page
/// reads as a short list of places rather than a manual.
///
/// Every control does what it says, at once or with an explicit Save that
/// says whether it is saved. Device information is shown only as the device
/// itself reported it (Live feed → Device health); nothing here is a
/// placeholder, and there are no switches for things the app does not do.
struct SettingsView: View {
    @State private var showSetup = false
    @EnvironmentObject private var state: AppState
    @State private var findMessage: String?
    @Environment(\.dynamicTypeSize) private var typeSize
    /// "Alert sound on this iPhone": on unless turned off (AlertNotifier reads it).
    @AppStorage(AlertSound.enabledKey) private var alertSound = true
    @State private var confirmSignOut = false

    var body: some View {
        NavigationStack {
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: SD.Space.xl) {
                        accountHeader
                        notificationsGroup
                        devicesGroup
                        privacyGroup
                        preferencesGroup
                        accessibilityGroup
                        connectionGroup
                        helpGroup
                        if state.isSignedIn && !state.isDemo {
                            signOutButton
                                .id("settings.end")
                        } else {
                            Color.clear.frame(height: 1).id("settings.end")
                        }
                    }
                    .dsPageColumn()
                }
                .task {
                    guard DebugLaunch.scrollToBottom else { return }
                    try? await Task.sleep(for: .seconds(1))
                    proxy.scrollTo("settings.end", anchor: .bottom)
                }
            }
            .orynScreen()
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.large)
            .sheet(isPresented: $showSetup) { SetupFlowView() }
            // DEBUG renders only (DebugLaunch.settingsPage); nil in Release.
            .navigationDestination(isPresented: Binding(get: { debugPage != nil }, set: { if !$0 { debugPage = nil } })) {
                switch debugPage {
                case "live": LiveFeedSettingsView()
                case "text": TextAlertsSettingsView()
                case "alerts": BackgroundAlertsSettingsView()
                case "doctor": DiagnosticsView()
                case "delete": AccountDeletionView()
                case "privacy": CameraPrivacySettingsView()
                case "accessibility": AccessibilitySettingsView()
                case "manual": ManualBackendView()
                default: EmptyView()
                }
            }
            .task {
                guard let page = DebugLaunch.settingsPage else { return }
                try? await Task.sleep(for: .seconds(1))
                debugPage = page
            }
        }
    }

    @State private var debugPage: String?

    // MARK: Account

    /// Who this is, first and largest: the account's initial in a soft
    /// circle, the address, and what kind of account it is. The demo says it
    /// is one, with the way out beside it.
    private var accountHeader: some View {
        VStack(alignment: .leading, spacing: 0) {
            // At accessibility sizes the avatar goes above the name: beside
            // it, it left the words a column a few letters wide.
            (typeSize.isAccessibilitySize
                ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.sm))
                : AnyLayout(HStackLayout(spacing: SD.Space.md))) {
                avatar
                VStack(alignment: .leading, spacing: 3) {
                    Text(accountTitle)
                        .font(SD.Typography.headline)
                        .foregroundStyle(SD.Colors.textPrimary)
                        .fixedSize(horizontal: false, vertical: true)
                    Text(accountSubtitle)
                        .font(SD.Typography.callout)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 0)
            }
            .padding(SD.Space.md)
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("settings.account")

            if state.isDemo {
                DSRowDivider(inset: SD.Space.md)
                Text("Everything you see is a simulated device, clearly labelled. Nothing is sent to a server.")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, SD.Space.md)
                    .padding(.top, SD.Space.sm)
                Button(role: .destructive) { state.signOut() } label: {
                    DSRow("Exit demo", symbol: "rectangle.portrait.and.arrow.right", tone: .danger,
                          accessory: .none, titleColor: SD.Colors.danger)
                }
                .buttonStyle(DSRowButtonStyle())
                .accessibilityIdentifier("settings.exitDemo")
            } else if state.isSignedIn {
                DSRowDivider(inset: SD.Space.md)
                // M8.4: deleting the account, one level down, where what is
                // and is not deleted is said before anything happens.
                NavigationLink {
                    AccountDeletionView()
                } label: {
                    DSRow("Delete account", symbol: "person.crop.circle.badge.xmark", tone: .danger,
                          subtitle: "See what's deleted before anything happens", titleColor: SD.Colors.danger)
                }
                .buttonStyle(DSRowButtonStyle())
                .accessibilityIdentifier("settings.deleteAccount")
            }
        }
        .background(DSCardBackground())
        .clipShape(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous))
        .sdElevation(0.8)
    }

    private var avatar: some View {
        ZStack {
            Circle().fill(state.isDemo ? SD.Colors.signal.opacity(0.12) : SD.Colors.accentMuted)
            if state.isDemo {
                OrynMark(height: 22, color: SD.Colors.signal)
            } else if let initial = state.accountEmail.first, state.isSignedIn {
                Text(String(initial).uppercased())
                    .sdScaledFont(22, relativeTo: .title2, weight: .semibold)
                    .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                    .foregroundStyle(SD.Colors.accent)
            } else {
                Image(systemName: "person.fill")
                    .sdScaledFont(22, relativeTo: .title2, weight: .medium)
                    .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                    .foregroundStyle(SD.Colors.accent)
            }
        }
        .frame(width: 56, height: 56)
        .accessibilityHidden(true)
    }

    private var accountTitle: String {
        if state.isDemo { return "Demo account" }
        if state.isSignedIn { return state.accountEmail }
        return "Not signed in"
    }

    private var accountSubtitle: String {
        if state.isDemo { return "Exploring ORYN EDGE with a simulated device" }
        if state.isSignedIn { return "Signed in to ORYN EDGE" }
        return "Sign in to see your devices and alerts"
    }

    private var signOutButton: some View {
        Button(role: .destructive) { confirmSignOut = true } label: {
            Text("Log out")
                .font(SD.Typography.body.weight(.semibold))
                .foregroundStyle(SD.Colors.danger)
                .frame(maxWidth: .infinity, minHeight: 52)
                .background(DSCardBackground(radius: SD.Radius.md))
                .contentShape(Rectangle())
        }
        .buttonStyle(SDPressStyle(scale: 0.98))
        .accessibilityIdentifier("settings.logout")
        .confirmationDialog("Log out of ORYN EDGE?", isPresented: $confirmSignOut, titleVisibility: .visible) {
            Button("Log out", role: .destructive) { state.signOut() }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Your devices keep monitoring and their own alerts keep sounding. This iPhone stops showing them until you sign in again.")
        }
    }

    // MARK: Notifications

    private var notificationsGroup: some View {
        DSGroup("Notifications",
                footer: "While the app is open, a new alert plays this iPhone's sound once. Silent Mode and Focus can mute it, and it can't play with the app closed or the phone locked. Your SensorDyme's own buzzer or speaker is the safety alert: it sounds whether or not a phone is connected, and each device's screen shows whether its alert outputs report ready.") {
            // AlertSound.swift: the iPhone's sound for a new alert. A
            // convenience the footer says is one; the device's own alert
            // output is the safety alert and never depends on this switch.
            DSToggleRow(title: "Alert sound on this iPhone", symbol: "speaker.wave.2.fill", tone: .accent,
                        subtitle: "While ORYN EDGE is open", isOn: $alertSound)
                .accessibilityIdentifier("settings.alertSound")
            DSRowDivider()
            NavigationLink {
                BackgroundAlertsSettingsView()
            } label: {
                DSRow("When the app is closed", symbol: "bell.badge.fill", tone: .danger,
                      subtitle: "Push alerts through the free ntfy app")
            }
            .buttonStyle(DSRowButtonStyle())
            .accessibilityIdentifier("settings.backgroundAlerts")
            DSRowDivider()
            NavigationLink {
                TextAlertsSettingsView()
            } label: {
                DSRow("Text messages", symbol: "message.fill", tone: .success,
                      subtitle: "A text on serious alerts")
            }
            .buttonStyle(DSRowButtonStyle())
            .accessibilityIdentifier("settings.textAlerts")
            DSRowDivider()
            Button { DSSystemSettings.openNotificationSettings() } label: {
                DSRow("iPhone notification settings", symbol: "app.badge.fill", tone: .neutral,
                      subtitle: "Banners, sounds and Focus for ORYN EDGE", accessory: .external)
            }
            .buttonStyle(DSRowButtonStyle())
            .accessibilityHint("Opens the Settings app")
            .accessibilityIdentifier("settings.systemNotifications")
        }
    }

    // MARK: Devices

    private var devicesGroup: some View {
        DSGroup("Devices") {
            // Same flow as the device list's Bluetooth button, not a second
            // one. Two provisioning screens means two state machines to keep
            // honest, and they drift.
            Button { showSetup = true } label: {
                DSRow("Set up a device over Bluetooth", symbol: "dot.radiowaves.left.and.right", tone: .accent,
                      subtitle: "A new SensorDyme, or one moved somewhere new")
            }
            .buttonStyle(DSRowButtonStyle())
            .accessibilityIdentifier("settings.bluetoothSetup")
            DSRowDivider()
            NavigationLink {
                LiveFeedSettingsView()
            } label: {
                DSRow("Live feed and device health", symbol: "video.fill", tone: .accent,
                      subtitle: "The picture on this Wi-Fi, and how the device reports itself")
            }
            .buttonStyle(DSRowButtonStyle())
            .accessibilityIdentifier("settings.liveFeed")
        }
    }

    // MARK: Privacy & security

    private var privacyGroup: some View {
        DSGroup("Privacy & security",
                footer: "Camera, Bluetooth, local network and notification permissions are in the Settings app.") {
            // M8.4 (owner Decision C): from the account, as the device reports it.
            if state.isSignedIn && !state.isDemo {
                NavigationLink {
                    CameraPrivacySettingsView()
                } label: {
                    DSRow("Camera while monitoring is stopped", symbol: "video.slash.fill", tone: .neutral,
                          subtitle: "Off by default: no picture while stopped")
                }
                .buttonStyle(DSRowButtonStyle())
                .accessibilityIdentifier("settings.cameraPrivacy")
                DSRowDivider()
            }
            Button { DSSystemSettings.openAppSettings() } label: {
                DSRow("App permissions", symbol: "hand.raised.fill", tone: .accent,
                      subtitle: "What ORYN EDGE is allowed to use", accessory: .external)
            }
            .buttonStyle(DSRowButtonStyle())
            .accessibilityHint("Opens ORYN EDGE's page in the Settings app")
            .accessibilityIdentifier("settings.permissions")
        }
    }

    // MARK: App preferences

    private var preferencesGroup: some View {
        DSGroup("Appearance", footer: "Light is ORYN EDGE's own look. Match iPhone follows the Light or Dark setting of this iPhone.") {
            DSAppearancePicker(selection: Binding(get: { state.appearance }, set: { state.appearance = $0 }))
                .padding(SD.Space.sm)
                .accessibilityElement(children: .contain)
                .accessibilityLabel("Appearance")
                .accessibilityIdentifier("settings.appearance")
        }
    }

    // MARK: Accessibility

    private var accessibilityGroup: some View {
        DSGroup("Accessibility") {
            NavigationLink {
                AccessibilitySettingsView()
            } label: {
                DSRow("Text size, motion and contrast", symbol: "accessibility", tone: .accent,
                      subtitle: "ORYN EDGE follows your iPhone's settings")
            }
            .buttonStyle(DSRowButtonStyle())
            .accessibilityIdentifier("settings.accessibility")
        }
    }

    // MARK: Connection & troubleshooting

    // Every "can't reach the backend" message in the app tells the user to
    // come here, so it must always be here.
    private var connectionGroup: some View {
        DSGroup("Connection & troubleshooting",
                footer: backendAddress == nil
                    ? "ORYN EDGE finds your server on the Wi-Fi by itself. The connection doctor tests every stage and points at the first one that fails."
                    : "Address \(backendSource). ORYN EDGE finds your server on the Wi-Fi by itself and reconnects when it moves. The connection doctor tests every stage and points at the first one that fails.") {
            statusRow
            DSRowDivider()
            Button {
                Task { await findBackend() }
            } label: {
                DSRow(state.isLocatingBackend ? "Looking for your server…" : "Find my server",
                      symbol: "antenna.radiowaves.left.and.right", tone: .accent,
                      subtitle: findMessage, accessory: .none, titleColor: SD.Colors.accent)
                    .overlay(alignment: .trailing) {
                        if state.isLocatingBackend {
                            ProgressView().controlSize(.small).padding(.trailing, SD.Space.md)
                        }
                    }
            }
            .buttonStyle(DSRowButtonStyle())
            .disabled(state.isLocatingBackend)
            .accessibilityIdentifier("settings.findServer")
            DSRowDivider()
            // The manual server address lives under Connection doctor →
            // Advanced (docs/PAIRING_BACKEND_BINDING.md §6.5): the app learns
            // its server from the device it pairs, and a typed address is a
            // diagnostics tool, not a setup step.
            NavigationLink {
                DiagnosticsView()
            } label: {
                DSRow("Connection doctor", symbol: "stethoscope", tone: .accent,
                      subtitle: "Test each step from this iPhone to your device")
            }
            .buttonStyle(DSRowButtonStyle())
            .accessibilityIdentifier("settings.connectionDoctor")
        }
    }

    /// The connection state as a word and a symbol, with the address in use
    /// under it: a failing address is the most useful thing to see when it is
    /// the wrong one.
    private var statusRow: some View {
        HStack(alignment: .center, spacing: SD.Space.sm) {
            DSIconTile(symbol: "server.rack", tone: statusTone)
            VStack(alignment: .leading, spacing: 2) {
                let layout = typeSize.isAccessibilitySize
                    ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.xxs))
                    : AnyLayout(HStackLayout(alignment: .firstTextBaseline, spacing: SD.Space.xs))
                layout {
                    Text("Server")
                        .font(SD.Typography.body)
                        .foregroundStyle(SD.Colors.textPrimary)
                    if !typeSize.isAccessibilitySize { Spacer(minLength: SD.Space.xs) }
                    backendStatusLabel
                        .font(SD.Typography.callout.weight(.medium))
                }
                if let backendAddress {
                    Text(backendAddress)
                        .font(SD.Typography.mono)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                }
            }
        }
        .padding(.horizontal, SD.Space.md)
        .padding(.vertical, SD.Space.sm)
        .frame(minHeight: 56)
        // A plain row, not LabeledContent: on iOS 26 a LabeledContent whose
        // value is a Label grew to several hundred points tall.
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("settings.serverStatus")
    }

    private var statusTone: DSTone {
        switch state.backendStatus {
        case .connected: .success
        case .unreachable: .warning
        default: .neutral
        }
    }

    /// The connection state, said in terms of what the app actually verified.
    ///
    /// "Connected" here means a server answered `/v1/health` and identified
    /// itself as the SensorDyme backend — not that a Bonjour record was seen.
    /// The two used to be reported as the same thing, which is how the app
    /// showed a connection to a server that had left the network.
    @ViewBuilder
    private var backendStatusLabel: some View {
        switch state.backendStatus {
        case .connected:
            Label("Connected", systemImage: "checkmark.circle.fill")
                .foregroundStyle(SD.Colors.success)
        case .searching:
            Label("Looking…", systemImage: "arrow.triangle.2.circlepath")
                .foregroundStyle(SD.Colors.textSecondary)
        case .reconnecting:
            Label("Reconnecting…", systemImage: "arrow.triangle.2.circlepath")
                .foregroundStyle(SD.Colors.textSecondary)
        case .unreachable:
            Label("Not connected", systemImage: "exclamationmark.triangle.fill")
                .foregroundStyle(SD.Colors.warning)
        case .unknown:
            Label("Not checked yet", systemImage: "minus.circle")
                .foregroundStyle(SD.Colors.textSecondary)
        }
    }

    // MARK: Help & support

    /// Only what really exists: the app's own version, for anyone helping.
    private var helpGroup: some View {
        DSGroup("Help & support",
                footer: "If something isn't working, start with the connection doctor above: it names the first step that fails and what to do about it.") {
            DSRow("Version", symbol: "info.circle.fill", tone: .neutral, value: Self.versionText, accessory: .none)
                .accessibilityIdentifier("settings.version")
        }
    }

    static var versionText: String {
        let info = Bundle.main.infoDictionary
        let version = info?["CFBundleShortVersionString"] as? String ?? "—"
        let build = info?["CFBundleVersion"] as? String
        return build.map { "\(version) (\($0))" } ?? version
    }

    // MARK: Server

    /// The address in force, or nil when there is nothing to show. Shown
    /// separately from the status so a failing address is still visible — it is
    /// the single most useful thing to see when it is the wrong one.
    private var backendAddress: String? {
        let address = state.effectiveBaseURL
        return address.isEmpty ? nil : address
    }

    /// Where the address in use came from, said plainly. The three sources
    /// behave differently — only one of them can be replaced by discovery — so
    /// which one is in play is the first thing worth knowing here.
    private var backendSource: String {
        if !state.configuredBaseURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return "from the address you entered"
        }
        if !AppState.productionBaseURL.isEmpty { return "built into this app" }
        return "found on this network"
    }

    /// Search the network on demand, and say what happened either way.
    ///
    /// Goes through AppState's resolver rather than browsing directly, so this
    /// button and the automatic reconnection cannot disagree about what is
    /// connected. It also clears the confirmed address first, which is the
    /// point of pressing it: the reason to look again is that what the app is
    /// using is wrong. The result goes to the discovery cache, never into the
    /// typed address (that conflation once stranded the app on an old IP).
    private func findBackend() async {
        findMessage = nil
        state.reconnect()
        let found = await state.resolveBackend()
        if let found {
            findMessage = "Found your server at \(found)."
        } else if case let .unreachable(reason) = state.backendStatus {
            findMessage = reason
        } else if case let .reconnecting(_, reason) = state.backendStatus {
            findMessage = reason
        } else {
            findMessage = "No SensorDyme server answered on this Wi-Fi. Check that it is running and that this phone is on the same network."
        }
    }
}

// MARK: - Accessibility

/// What the app is following right now, read from the iPhone's own settings:
/// nothing here is an app-level switch, because the app has none to offer —
/// it follows the system's. Changed in Settings → Accessibility.
struct AccessibilitySettingsView: View {
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.colorSchemeContrast) private var contrast
    @Environment(\.legibilityWeight) private var legibility

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: SD.Space.xl) {
                Text("ORYN EDGE follows the accessibility settings of this iPhone. Here is what it is using now.")
                    .font(SD.Typography.callout)
                    .foregroundStyle(SD.Colors.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, SD.Space.xxs)
                DSGroup("In use now") {
                    DSRow("Text size", symbol: "textformat.size", tone: .accent,
                          value: typeSize.isAccessibilitySize ? "Larger accessibility size" : sizeName, accessory: .none)
                    DSRowDivider()
                    DSRow("Bold text", symbol: "bold", tone: .accent,
                          value: legibility == .bold ? "On" : "Off", accessory: .none)
                    DSRowDivider()
                    DSRow("Reduce motion", symbol: "figure.walk.motion", tone: .accent,
                          subtitle: "Spatial transitions become simple fades",
                          value: reduceMotion ? "On" : "Off", accessory: .none)
                    DSRowDivider()
                    DSRow("Reduce transparency", symbol: "square.on.square", tone: .accent,
                          subtitle: "Floating controls become solid",
                          value: reduceTransparency ? "On" : "Off", accessory: .none)
                    DSRowDivider()
                    DSRow("Increase contrast", symbol: "circle.lefthalf.filled", tone: .accent,
                          subtitle: "Stronger text and outlines",
                          value: contrast == .increased ? "On" : "Off", accessory: .none)
                }
                DSGroup(footer: "iOS opens ORYN EDGE's page in Settings. Text size, Bold Text, Reduce Motion, Reduce Transparency and Increase Contrast are under Settings → Accessibility, for every app.") {
                    Button { DSSystemSettings.openAppSettings() } label: {
                        DSRow("Open Settings", symbol: "gear", tone: .neutral, accessory: .external)
                    }
                    .buttonStyle(DSRowButtonStyle())
                    .accessibilityIdentifier("settings.accessibility.open")
                }
            }
            .dsPageColumn()
            .padding(.top, SD.Space.sm)
        }
        .orynScreen()
        .navigationTitle("Accessibility")
        .navigationBarTitleDisplayMode(.inline)
    }

    private var sizeName: String {
        switch typeSize {
        case .xSmall, .small: "Small"
        case .medium: "Medium"
        case .large: "Default"
        case .xLarge, .xxLarge: "Large"
        case .xxxLarge: "Extra large"
        default: "Larger accessibility size"
        }
    }
}

// MARK: - Manual server address

/// The escape hatch: a typed server address.
///
/// Its own screen, and deliberately not the first thing offered. Automatic
/// discovery is what should normally be in play, and a typed address outranks
/// it — so this is the one control here that can leave the app pointed at a
/// server that has ceased to exist. That is exactly what happened when a LAN
/// address was baked into the build: it outranked discovery, the network it
/// named was gone, and there was no way to change it without a rebuild.
///
/// So the field exists (the alternative was error messages naming a screen with
/// nothing on it), it says plainly what it costs, and clearing it is one tap.
struct ManualBackendView: View {
    @EnvironmentObject private var state: AppState
    @State private var draft = ""
    @State private var message: String?
    @State private var checking = false
    @FocusState private var focused: Bool

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: SD.Space.xl) {
                DSNotice("For troubleshooting only. While an address is set here, ORYN EDGE uses it instead of finding your server on the network.",
                         symbol: "wrench.and.screwdriver.fill", tone: .warning)

                VStack(alignment: .leading, spacing: SD.Space.xs) {
                    Text("Server address")
                        .font(SD.Typography.headline)
                        .foregroundStyle(SD.Colors.textPrimary)
                        .padding(.horizontal, SD.Space.xxs)
                    TextField("http://192.168.1.50:8787", text: $draft)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .keyboardType(.URL)
                        .focused($focused)
                        .sdFieldSurface(focused: focused)
                        .accessibilityLabel("Server address")
                    Text("Include the scheme and port, e.g. http://192.168.1.50:8787. This is checked before it is saved — an address that doesn't answer is not saved.")
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.horizontal, SD.Space.xxs)
                }

                VStack(spacing: SD.Space.sm) {
                    Button {
                        focused = false
                        Task { await save() }
                    } label: {
                        if checking {
                            HStack(spacing: SD.Space.xs) {
                                ProgressView().tint(SD.Colors.textOnAccent)
                                Text("Checking…")
                            }
                        } else {
                            Text("Check and save")
                        }
                    }
                    .buttonStyle(SDButtonStyle(kind: .primary))
                    .disabled(draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || checking)

                    // Also offered when only an identity is pinned: a backend whose id
                    // was regenerated (a fresh checkout, cloud/.backend_id deleted) is
                    // otherwise refused for ever, and this was the only way out — but
                    // it used to appear only after typing an address first.
                    if !state.configuredBaseURL.isEmpty || !state.knownBackendID.isEmpty {
                        Button(state.configuredBaseURL.isEmpty
                               ? "Forget remembered server and search again"
                               : "Clear and go back to automatic", role: .destructive) {
                            draft = ""
                            message = "Cleared. ORYN EDGE will find your server on the network again."
                            state.useAutomaticBackend()
                        }
                        .buttonStyle(SDButtonStyle(kind: .destructive))
                    }
                }

                if let message {
                    DSNotice(message, symbol: "info.circle.fill", tone: .neutral)
                } else {
                    Text("Clear it to go back to finding the server on your network automatically.")
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.horizontal, SD.Space.xxs)
                }
            }
            .dsPageColumn()
            .padding(.top, SD.Space.sm)
        }
        .scrollDismissesKeyboard(.interactively)
        .orynScreen()
        .navigationTitle("Manual server address")
        .navigationBarTitleDisplayMode(.inline)
        .onAppear { draft = state.configuredBaseURL }
    }

    /// Verify before storing. Saving an address that does not answer is how a
    /// typo becomes "the app is broken" — and because a typed address outranks
    /// discovery, an unverified one silently disables the mechanism that works.
    private func save() async {
        let candidate = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        message = nil
        guard BackendResolution.productionDefault(fromInfoPlist: candidate) == candidate else {
            message = "That isn't a complete address. It needs to start with http:// or https:// and include a host."
            return
        }
        guard BackendResolution.isUsableFromPhone(candidate) else {
            message = "On a phone, localhost means the phone itself. Use your Mac's address on the network instead."
            return
        }
        guard BackendResolution.cleartextPermitted(candidate) else {
            message = BackendResolution.cleartextRefusal(host: BackendResolution.host(of: candidate) ?? "that server")
            return
        }
        checking = true
        defer { checking = false }
        guard let probe = await BackendLocator.probe(candidate) else {
            message = "Nothing answered as a SensorDyme server at that address. It was not saved."
            return
        }
        // Signed in, the session belongs to one server (§6.1): another one at
        // this address would never be sent the session, so saving it would
        // only take the app off the air.
        if let bound = state.sessionBackendID, !SessionBinding.mayCarryToken(bound: bound, reported: probe.id) {
            message = "That's a different SensorDyme server from the one you're signed in to. It was not saved."
            return
        }
        state.pinConfigured(candidate)
        message = "Saved. ORYN EDGE is using that address."
    }
}
