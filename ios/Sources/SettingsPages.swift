import SwiftUI

// MARK: - Live feed

/// The picture on this Wi-Fi: which device the app streams from, the token the
/// device requires, and the device's own health report. Everything shown here
/// is what the device (or the network search) actually answered.
struct LiveFeedSettingsView: View {
    @EnvironmentObject private var state: AppState
    @StateObject private var discovery = DeviceDiscovery()
    /// This iPhone's credential for the camera, found by checkHealth: its
    /// paired session (or, on an older install, a stored legacy token).
    @State private var credential = ""
    @State private var health: DeviceHealth?
    @State private var healthCheckedAt: Date?
    @State private var healthError: String?
    @State private var checkingHealth = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: SD.Space.xl) {
                wifiGroup
                healthGroup
                // M10, developer-only: shown ONLY when the device itself reports
                // diagnostics switched on (dashboard.developer_diagnostics) and this
                // phone is paired with it. A shipped device reports them off, so the
                // consumer never sees this group.
                if DiagnosticsAccess.available(reported: health?.diagnostics, token: credential) {
                    DSGroup("Developer",
                            footer: "What the device detects, the evidence behind its decisions and where each frame's time goes. Read from the device over this Wi-Fi by this paired iPhone; never sent anywhere else.") {
                        NavigationLink {
                            DeviceDiagnosticsView(baseURL: state.deviceLocalURL, token: credential)
                        } label: {
                            DSRow("Developer diagnostics", symbol: "ladybug.fill", tone: .neutral)
                        }
                        .buttonStyle(DSRowButtonStyle())
                        .accessibilityIdentifier("settings.developerDiagnostics")
                    }
                }
            }
            .dsPageColumn()
            .padding(.top, SD.Space.sm)
        }
        .orynScreen()
        .navigationTitle("Live feed")
        .navigationBarTitleDisplayMode(.inline)
        .onDisappear { discovery.stop() }
    }

    // MARK: This Wi-Fi

    private var wifiGroup: some View {
        DSGroup("This Wi-Fi",
                footer: "The device publishes itself on the Wi-Fi it is joined to, so the phone has to be on that same network. Tap a device found to stream from it.") {
            if !state.deviceLocalURL.isEmpty {
                HStack(spacing: SD.Space.sm) {
                    DSIconTile(symbol: "video.fill", tone: .success)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Streaming from")
                            .font(SD.Typography.body)
                            .foregroundStyle(SD.Colors.textPrimary)
                        Text(state.deviceLocalURL)
                            .font(SD.Typography.mono)
                            .foregroundStyle(SD.Colors.textTertiary)
                            .fixedSize(horizontal: false, vertical: true)
                            .textSelection(.enabled)
                    }
                    Spacer(minLength: 0)
                }
                .padding(.horizontal, SD.Space.md)
                .padding(.vertical, SD.Space.sm)
                .frame(minHeight: 56)
                .accessibilityElement(children: .combine)
                DSRowDivider()
            }
            Button {
                discovery.start()
            } label: {
                DSRow(discovery.isSearching ? "Looking for your device…" : "Find my device",
                      symbol: "video.badge.waveform", tone: .accent, accessory: .none, titleColor: SD.Colors.accent)
                    .overlay(alignment: .trailing) {
                        if discovery.isSearching {
                            ProgressView().controlSize(.small).padding(.trailing, SD.Space.md)
                        }
                    }
            }
            .buttonStyle(DSRowButtonStyle())
            .disabled(discovery.isSearching)
            .accessibilityIdentifier("settings.findDevice")
            ForEach(discovery.found) { device in
                DSRowDivider()
                Button {
                    state.deviceLocalURL = device.url
                    // The id too: the address alone left the stored id
                    // naming a different camera than the one streaming.
                    state.linkedDeviceID = device.id
                    discovery.stop()
                } label: {
                    HStack(spacing: SD.Space.sm) {
                        DSIconTile(symbol: "sensor.tag.radiowaves.forward.fill", tone: .neutral)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(device.name)
                                .font(SD.Typography.body)
                                .foregroundStyle(SD.Colors.textPrimary)
                            Text(device.url)
                                .font(SD.Typography.caption)
                                .foregroundStyle(SD.Colors.textTertiary)
                        }
                        Spacer(minLength: 0)
                        if state.deviceLocalURL == device.url {
                            Image(systemName: "checkmark.circle.fill")
                                .foregroundStyle(SD.Colors.accent)
                                .accessibilityLabel("In use")
                        }
                    }
                    .padding(.horizontal, SD.Space.md)
                    .padding(.vertical, SD.Space.sm)
                    .frame(minHeight: 56)
                    .contentShape(Rectangle())
                }
                .buttonStyle(DSRowButtonStyle())
                .accessibilityAddTraits(state.deviceLocalURL == device.url ? .isSelected : [])
            }
            if let problem = discovery.problem {
                DSNotice(problem, symbol: "exclamationmark.triangle.fill", tone: .warning)
                    .padding(SD.Space.sm)
            }
        }
    }

    // MARK: Device health

    private var healthFooter: String {
        if state.deviceLocalURL.isEmpty {
            return "Find your device on this Wi-Fi first: its health comes from the device itself."
        } else if let healthCheckedAt {
            return "As the device reported it at \(healthCheckedAt.formatted(date: .omitted, time: .shortened))."
        }
        return "Asks the device directly for its own health report."
    }

    private var healthGroup: some View {
        DSGroup("Device health", footer: healthFooter) {
            if let health {
                HStack(spacing: SD.Space.sm) {
                    DSIconTile(symbol: health.state == "ok" ? "checkmark.seal.fill" : "exclamationmark.triangle.fill",
                               tone: health.state == "ok" ? .success : .warning)
                    Text("Overall")
                        .font(SD.Typography.body)
                        .foregroundStyle(SD.Colors.textPrimary)
                    Spacer(minLength: SD.Space.xs)
                    Text(health.state == "ok" ? "Working" : health.state.capitalized)
                        .font(SD.Typography.callout.weight(.semibold))
                        .foregroundStyle(health.state == "ok" ? SD.Colors.success : SD.Colors.warning)
                }
                .padding(.horizontal, SD.Space.md)
                .padding(.vertical, SD.Space.sm)
                .frame(minHeight: 56)
                .accessibilityElement(children: .combine)
                if let id = health.deviceID {
                    DSRowDivider()
                    DSRow("Device", symbol: "number", tone: .neutral, value: id, accessory: .none)
                }
                DSRowDivider()
                DSRow("Up for", symbol: "clock.fill", tone: .neutral, value: Self.uptimeLabel(health.uptime_s), accessory: .none)
                ForEach(health.components.sorted(by: { $0.key < $1.key }), id: \.key) { name, component in
                    if component.state != "ok" || component.critical {
                        DSRowDivider()
                        DSRow(name, symbol: component.state == "ok" ? "checkmark.circle.fill" : "exclamationmark.circle.fill",
                              tone: component.state == "ok" ? .neutral : .warning,
                              subtitle: component.state == "ok" ? "Working" : component.detail, accessory: .none)
                    }
                }
                DSRowDivider()
            } else if let healthError {
                DSNotice(healthError, symbol: "exclamationmark.circle.fill", tone: .danger)
                    .padding(SD.Space.sm)
            }
            Button {
                Task { await checkHealth() }
            } label: {
                DSRow(checkingHealth ? "Asking the device…" : (health == nil ? "Check device health" : "Check again"),
                      symbol: "waveform.path.ecg", tone: .accent, accessory: .none,
                      titleColor: state.deviceLocalURL.isEmpty ? SD.Colors.textTertiary : SD.Colors.accent)
                    .overlay(alignment: .trailing) {
                        if checkingHealth {
                            ProgressView().controlSize(.small).padding(.trailing, SD.Space.md)
                        }
                    }
            }
            .buttonStyle(DSRowButtonStyle())
            .disabled(state.deviceLocalURL.isEmpty || checkingHealth)
            .accessibilityIdentifier("settings.checkHealth")
        }
    }

    private func checkHealth() async {
        checkingHealth = true
        defer { checkingHealth = false }
        do {
            credential = await LocalAccessCenter.shared.credential(baseURL: state.deviceLocalURL) ?? state.deviceToken
            health = try await DeviceHealth.fetch(baseURL: state.deviceLocalURL, token: credential)
            healthCheckedAt = Date()
            healthError = nil
        } catch {
            health = nil
            healthCheckedAt = nil
            healthError = error.localizedDescription
        }
    }

    static func uptimeLabel(_ seconds: Double) -> String {
        let total = Int(seconds)
        if total < 3600 { return "\(total / 60) min" }
        if total < 86400 { return "\(total / 3600) h \(total % 3600 / 60) min" }
        return "\(total / 86400) d \(total % 86400 / 3600) h"
    }
}

// MARK: - Alerts when the app is closed

struct BackgroundAlertsSettingsView: View {
    @State private var topic = ""

    var body: some View {
        ScrollView {
            BackgroundAlertsSection(topic: $topic)
                .dsPageColumn()
                .padding(.top, SD.Space.sm)
        }
        .orynScreen()
        .navigationTitle("When the app is closed")
        .navigationBarTitleDisplayMode(.inline)
        .onAppear {
            // The channel this phone saved last time, not a new one: an empty
            // field used to mean a fresh random channel on every visit,
            // silently replacing the one the person subscribed to.
            if topic.isEmpty { topic = Keychain.get(BackgroundAlertsSection.savedTopicKey) ?? "" }
        }
    }
}

// MARK: - Text messages

/// The account's text-message alerts: one number and one switch, saved
/// together (`POST /v1/account/phone`).
///
/// The switch used to be its own AppStorage toggle that looked live and did
/// nothing until "Save phone number", and a saved number could not be removed.
/// Now the form is a draft against what this phone last saved: Save is offered
/// only when it would change something the server accepts, the screen says
/// when there are unsaved changes, and a saved number can be removed.
struct TextAlertsSettingsView: View {
    @EnvironmentObject private var state: AppState
    /// What this phone last saved to the account (the server can't send it back).
    @AppStorage("alertPhone") private var savedPhone = ""
    @AppStorage("smsOnLoud") private var savedTextOnSerious = true
    @State private var phone = ""
    @State private var textOnSerious = true
    @State private var saving = false
    @State private var message: (text: String, ok: Bool)?
    @FocusState private var phoneFocused: Bool

    private var canSave: Bool {
        TextAlertsForm.canSave(phone: phone, textOnSerious: textOnSerious,
                               savedPhone: savedPhone, savedTextOnSerious: savedTextOnSerious)
    }

    private var dirty: Bool {
        TextAlertsForm.normalized(phone) != TextAlertsForm.normalized(savedPhone) || textOnSerious != savedTextOnSerious
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: SD.Space.xl) {
                DSHero(symbol: "message.fill", tone: .success, title: "Text messages",
                       detail: "On a serious alert (such as sustained eyes off the road or eyes closed while driving) the server texts this number, if SMS is set up on the server.")

                VStack(alignment: .leading, spacing: SD.Space.xs) {
                    Text("Phone number")
                        .font(SD.Typography.headline)
                        .foregroundStyle(SD.Colors.textPrimary)
                        .padding(.horizontal, SD.Space.xxs)
                    TextField("+1 555 123 4567", text: $phone)
                        .keyboardType(.phonePad)
                        .textContentType(.telephoneNumber)
                        .focused($phoneFocused)
                        .sdFieldSurface(focused: phoneFocused)
                        .accessibilityLabel("Phone number")
                        .accessibilityIdentifier("settings.phone")
                    if let problem = TextAlertsForm.problem(phone) {
                        Label(problem, systemImage: "exclamationmark.circle")
                            .font(SD.Typography.caption)
                            .foregroundStyle(SD.Colors.warning)
                            .fixedSize(horizontal: false, vertical: true)
                            .padding(.horizontal, SD.Space.xxs)
                    }
                }

                DSGroup(footer: "The number and the switch are saved together.") {
                    DSToggleRow(title: "Text me on serious alerts", symbol: "exclamationmark.bubble.fill", tone: .danger,
                                isOn: $textOnSerious)
                        .accessibilityIdentifier("settings.textOnSerious")
                }

                VStack(spacing: SD.Space.sm) {
                    Button {
                        phoneFocused = false
                        Task { await save(phone: TextAlertsForm.normalized(phone)) }
                    } label: {
                        if saving {
                            HStack(spacing: SD.Space.xs) {
                                ProgressView().tint(SD.Colors.textOnAccent)
                                Text("Saving…")
                            }
                        } else {
                            Text("Save")
                        }
                    }
                    .buttonStyle(SDButtonStyle(kind: .primary))
                    .disabled(saving || !canSave)
                    .accessibilityIdentifier("settings.savePhone")
                    if !savedPhone.isEmpty {
                        Button("Remove number", role: .destructive) {
                            Task { await save(phone: "") }
                        }
                        .buttonStyle(SDButtonStyle(kind: .tertiary))
                        .foregroundStyle(SD.Colors.danger)
                        .disabled(saving)
                        .accessibilityIdentifier("settings.removePhone")
                    }
                    statusLine
                }
            }
            .dsPageColumn()
            .padding(.top, SD.Space.sm)
        }
        .scrollDismissesKeyboard(.interactively)
        .orynScreen()
        .navigationTitle("Text messages")
        .navigationBarTitleDisplayMode(.inline)
        .onAppear {
            phone = savedPhone
            textOnSerious = savedTextOnSerious
        }
    }

    /// Where the number stands: saved, not saved yet, or why it failed.
    @ViewBuilder private var statusLine: some View {
        if let message, !dirty || !message.ok {
            DSNotice(message.text, symbol: message.ok ? "checkmark.circle.fill" : "exclamationmark.circle.fill",
                     tone: message.ok ? .accent : .danger)
        } else if dirty && !(phone.isEmpty && savedPhone.isEmpty) {
            DSNotice("Not saved yet.", symbol: "pencil.circle.fill", tone: .warning)
        } else if savedPhone.isEmpty {
            footnote("No number saved from this phone.")
        } else {
            // The server can't show saved settings back (no GET).
            footnote("Saved from this phone. The server can't send saved settings back, so another phone won't show them here.")
        }
    }

    private func footnote(_ text: String) -> some View {
        Text(text)
            .font(SD.Typography.caption)
            .foregroundStyle(SD.Colors.textTertiary)
            .multilineTextAlignment(.center)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity)
    }

    private func save(phone number: String) async {
        saving = true
        message = nil
        defer { saving = false }
        do {
            try await state.backend.setPhone(number, smsOnLoud: textOnSerious)
            savedPhone = number
            savedTextOnSerious = textOnSerious
            if number.isEmpty { phone = "" }
            message = state.isDemo
                ? ("Demo account: nothing was sent and no text messages will arrive.", true)
                : (number.isEmpty ? "Number removed from your account." : "Saved to your account.", true)
        } catch {
            message = (error.localizedDescription, false)
        }
    }
}
