import SwiftUI

/// Advanced, for one mode: its settings, when it alerts, its limitations,
/// what it needs on this device and how far it has been tested, with the
/// switch pinned to the bottom of the screen.
///
/// A mode is switched with one tap in the device screen's picker; this sheet
/// is for changing how it runs, never a step on the way to switching (audit
/// A1-7, A6-7). Everything here comes from the backend's catalog
/// (GET /v1/presets) and the device's own answer (GET /v1/devices/{id}/presets).
/// The switch goes through the device screen's one activation (ModeActivation,
/// `onActivate`), with only the settings that mean something; nothing reads
/// as applied until the device reports it.
struct PresetDetailView: View {
    @EnvironmentObject private var state: AppState
    @Environment(\.dismiss) private var dismiss

    let device: Device
    let preset: CatalogPreset
    /// Whether the catalog came from the server or is the app's built-in list.
    let catalogSource: PresetCatalog.Source
    /// What the device said about this preset, if the server has that endpoint.
    let deviceState: DevicePresetState?
    /// Why it can't be picked when the per-device endpoint is missing (from
    /// the device's role in `status`), else nil.
    let legacyUnavailableReason: String?
    /// The mode and variant the device screen says the device runs.
    let activeBase: String
    let activeVariant: String?
    /// This mode's row on the device screen (switching, failed, running...),
    /// kept current by the device screen's reloads.
    let rowState: ModeRowState
    /// The device screen's one activation (ModeActivation). nil when there
    /// was nothing to change.
    let onActivate: (ModeActivation.Request) async -> ModeActivation.Result?
    /// Reload the device screen after a change.
    let onApplied: () async -> Void

    @State private var values: [String: JSONValue] = [:]
    /// The form as it opened (the device's current settings), so only what
    /// the person changed counts as a change.
    @State private var initialValues: [String: JSONValue] = [:]
    @State private var sending = false
    @State private var errorMessage: String?
    /// What happened after the server accepted the change.
    @State private var outcome: Outcome?
    /// How far each related product capability has been validated
    /// (GET /v1/capability-tiers); nil until loaded or when unsupported.
    @State private var tiers: CapabilityTiersResponse?
    /// The capability lines arrive in sequence once the sheet is up.
    @State private var revealed = false
    @State private var activateTaps = 0
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private enum Outcome: Equatable {
        case waiting(String), confirmed(String, StatusTone), notMonitoring(String, StatusTone),
             refused(String), unconfirmed(String)
    }

    /// The node the device reports for this preset, when it runs one.
    private var node: MonitoringNode? { device.status?.perception?.node(preset.id) }

    /// Each capability this preset needs, judged from what the DEVICE reports.
    private var checks: [CapabilityCheck] {
        CapabilityChecks.make(required: preset.requiredCapabilities, optional: preset.optionalCapabilities,
                              status: device.status, online: device.isLive(), node: node)
    }

    private var availability: PresetAvailability {
        if deviceState != nil { return PresetAvailability.make(deviceState, roleTitle: device.status?.roleTitle) }
        if let legacyUnavailableReason { return PresetAvailability(blocksSelection: true, note: legacyUnavailableReason) }
        return .open
    }

    private var isActive: Bool {
        rowState.isSelected || (deviceState?.active ?? (activeBase == preset.id && device.customRules != .replacing))
    }

    /// The person changed something in the form.
    private var settingsChanged: Bool {
        settings.contains { setting in
            guard let now = values[setting.key] else { return false }
            return initialValues[setting.key].map { !PresetSettingsForm.same(now, $0) } ?? true
        }
    }

    private var validation: ValidationPresentation {
        ValidationPresentation.make(deviceState?.validationStatus ?? preset.validation.status)
    }

    /// The catalog's settings, narrowed to this device's `setting_limits` (QA D3).
    private var settings: [PresetSetting] {
        PresetSettingsForm.narrowed(preset.settings, limits: deviceState?.settingLimits ?? [:])
    }

    private var problems: [String: String] { PresetSettingsForm.problems(settings, values: values) }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: SD.Space.lg) {
                    VStack(alignment: .leading, spacing: SD.Space.md) {
                        header
                        notices
                        if isActive { monitoringLine }
                    }
                    if !settings.isEmpty { settingsCard }
                    if !preset.temporalPolicies.isEmpty { policiesCard }
                    if !preset.limitations.isEmpty { limitationsCard }
                    if !preset.requiredCapabilities.isEmpty || !preset.optionalCapabilities.isEmpty
                        || !preset.hardware.isEmpty {
                        requirementsCard
                    }
                    validationCard
                }
                .padding(.horizontal, SD.Space.md)
                .padding(.top, SD.Space.xs)
                .padding(.bottom, SD.Space.xl)
            }
            // The switch stays in reach however far the sections scroll.
            .safeAreaInset(edge: .bottom, spacing: 0) {
                actionSection
                    .padding(.horizontal, SD.Space.md)
                    .padding(.top, SD.Space.sm)
                    .padding(.bottom, SD.Space.sm)
                    .background(SD.Colors.background)
                    .overlay(alignment: .top) {
                        Rectangle().fill(SD.Colors.border).frame(height: 0.5).accessibilityHidden(true)
                    }
            }
            .orynScreen()
            .navigationTitle(preset.title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Done") { dismiss() } }
            }
        }
        .tint(SD.Colors.accent)
        .presentationBackground(SD.Colors.background)
        .onAppear {
            let start = PresetSettingsForm.initialValues(settings, current: deviceState?.settings ?? [:])
            values = start
            initialValues = start
        }
        // The device screen's row is the authority on how the switch ended:
        // a refusal or timeout from the backend ends the wait here too.
        .onChange(of: rowState) { _, new in
            guard case .waiting? = outcome else { return }
            if case .failed(let text) = new { outcome = .refused(text) }
        }
        .task { tiers = try? await state.backend.capabilityTiers() }
        // After the zoom has settled: lines that animate while the sheet is
        // still scaling read as scattered text (seen in the recording).
        .task {
            if !reduceMotion { try? await Task.sleep(for: .milliseconds(450)) }
            revealed = true
        }
        // Feedback follows the DEVICE: success only once it confirms, an error
        // when it (or the server) refuses. Never on "sent".
        .sensoryFeedback(trigger: outcome) { _, new in
            switch new {
            case .confirmed?: .success
            case .refused?, .notMonitoring?: .error
            default: nil
            }
        }
    }

    // MARK: Sections

    /// The mode's identity: its symbol, where it is used, its name and what it
    /// watches for, in the device's catalog's own words.
    private var header: some View {
        VStack(alignment: .leading, spacing: SD.Space.md) {
            HomeGlyph(symbol: Preset.icon(for: preset.id),
                      tint: isActive ? SD.Colors.accent : SD.Colors.textPrimary,
                      wash: isActive ? SD.Colors.accentMuted : SD.Colors.surfaceRaised,
                      size: 56, squircle: true)
            VStack(alignment: .leading, spacing: SD.Space.xxs) {
                Text(isActive ? "Running on \(device.name)" : (ModeEditorial.context(preset.id) ?? "Monitoring mode"))
                    .font(SD.Typography.label)
                    .foregroundStyle(isActive ? SD.Colors.accent : SD.Colors.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                Text(preset.title)
                    .sdScaledFont(30, relativeTo: .title, weight: .bold)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityAddTraits(.isHeader)
                if !preset.description.isEmpty {
                    Text(preset.description)
                        .font(SD.Typography.body)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .padding(.top, SD.Space.sm)
    }

    @ViewBuilder private var notices: some View {
        if case .builtIn(let reason) = catalogSource {
            notice(reason, icon: "info.circle", color: SD.Colors.textTertiary)
        }
        if let note = availability.note {
            notice(note, icon: availability.blocksSelection ? "nosign" : "wifi.slash",
                   color: availability.blocksSelection ? SD.Colors.textSecondary : SD.Colors.warning)
        }
    }

    private func notice(_ text: String, icon: String, color: Color) -> some View {
        Label(text, systemImage: icon)
            .font(SD.Typography.callout)
            .foregroundStyle(color)
            .fixedSize(horizontal: false, vertical: true)
    }

    /// A section: its title on open space, its lines on one white card.
    private func section<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: SD.Space.xs) {
            Text(title)
                .font(SD.Typography.headline)
                .foregroundStyle(SD.Colors.textPrimary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityAddTraits(.isHeader)
                .padding(.leading, SD.Space.xxs)
            HomeCard {
                VStack(alignment: .leading, spacing: SD.Space.sm) {
                    content()
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var validationCard: some View {
        section("How far this has been tested") {
            Label(validation.chip, systemImage: validation.isValidated ? "checkmark.seal" : "seal")
                .font(SD.Typography.label)
                .foregroundStyle(validation.isValidated ? SD.Colors.success : SD.Colors.warning)
            Text(validation.detail)
                .font(SD.Typography.callout)
                .foregroundStyle(SD.Colors.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
            ForEach(preset.validation.evidence, id: \.self) { line in
                Text("• \(line)")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            // What the device itself says about the node running this preset.
            if let node {
                line("On \(device.name)", NodePresentation.badge(node))
                    .accessibilityIdentifier("preset.node.validation")
            }
            // How far each capability it rests on has been checked, from the
            // model registry. Never "validated" short of production approval.
            ForEach(relatedTiers, id: \.capability) { entry in
                line(CapabilityHealth.title(entry.capability), CapabilityTierPresentation.make(entry).chip)
                    .accessibilityIdentifier("preset.tier.\(entry.capability)")
            }
        }
    }

    private var relatedTiers: [CapabilityTierEntry] {
        tiers?.entries(forKinds: preset.requiredCapabilities + preset.optionalCapabilities) ?? []
    }

    /// What the device is doing now with this mode, in one line: the device
    /// screen's card says it in full.
    private var monitoringLine: some View {
        let presentation = MonitoringStatusPresentation.make(status: device.status, online: device.isLive())
        let label = presentation?.label ?? "Status unknown"
        let kind = presentation?.phase.instrumentKind ?? .unknown
        return HStack(alignment: .center, spacing: SD.Space.sm) {
            HomeGlyph(symbol: InstrumentState.symbol(kind), tint: kind.tint, wash: kind.wash, size: 36)
            VStack(alignment: .leading, spacing: 2) {
                Text(label)
                    .font(SD.Typography.label)
                    .foregroundStyle(SD.Colors.textPrimary)
                if let detail = presentation?.detail, detail != label {
                    Text(detail)
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 0)
        }
        .padding(SD.Space.sm)
        .background(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous).fill(SD.Colors.surface))
        .overlay(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous)
            .strokeBorder(SD.Colors.border.opacity(0.7), lineWidth: 0.5))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(label)
        .accessibilityValue(presentation?.detail ?? "")
        .accessibilityIdentifier("preset.monitoring")
    }

    /// What it needs, each checked against what THIS device reports: working,
    /// not working (with the device's reason), or unknown. Never assumed. The
    /// lines arrive in sequence (instantly under Reduce Motion).
    private var requirementsCard: some View {
        section("What it needs on \(device.name)") {
            ForEach(Array(checks.enumerated()), id: \.element.id) { index, check in
                capabilityLine(check)
                    .opacity(revealed ? 1 : 0)
                    .animation(SD.Motion.resolved(
                                   SD.Motion.reveal.delay(SD.Motion.revealDelay(index, reduceMotion: false)),
                                   reduceMotion: reduceMotion),
                               value: revealed)
            }
            if !preset.hardware.isEmpty {
                line("Hardware", preset.hardware.joined(separator: ", "))
            }
            if let blocking = CapabilityChecks.blockingSummary(checks) {
                Text(blocking)
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.danger)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    /// One requirement, in the shared words (CapabilityCheck.line): "Working"
    /// only when the device uses it now, "Ready, not in use now" when it is
    /// idle (audit A1-9), and the device's reason when it is not working.
    private func capabilityLine(_ check: CapabilityCheck) -> some View {
        let line = check.line
        let shown: (color: Color, icon: String) = {
            switch check.verdict {
            case .available: return check.notInUse ? (SD.Colors.textSecondary, "circle.dashed")
                                                   : (SD.Colors.success, "checkmark.circle.fill")
            case .unavailable: return (SD.Colors.danger, "xmark.octagon.fill")
            case .unknown: return (SD.Colors.textTertiary, "questionmark.circle")
            case .starting: return (SD.Colors.warning, "hourglass")
            case .paused: return (SD.Colors.textSecondary, "pause.circle")
            }
        }()
        return HStack(alignment: .firstTextBaseline, spacing: SD.Space.sm) {
            Image(systemName: shown.icon)
                .font(SD.Typography.callout)
                .foregroundStyle(shown.color)
                .frame(width: 20)
            VStack(alignment: .leading, spacing: 1) {
                Text(check.title + (check.required ? "" : " (optional)"))
                    .font(SD.Typography.body)
                    .foregroundStyle(SD.Colors.textPrimary)
                Text(line.text)
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("preset.capability.\(check.name)")
    }

    private var policiesCard: some View {
        section("When it alerts") {
            ForEach(Array(preset.temporalPolicies.enumerated()), id: \.offset) { _, policy in
                let text = policy.description.isEmpty
                    ? policy.event.replacingOccurrences(of: "_", with: " ").capitalized
                    : policy.description
                line(text, policy.sustainS.map { "held for \(DurationText.short($0))" } ?? "")
            }
        }
    }

    private var limitationsCard: some View {
        section("Limitations") {
            ForEach(preset.limitations, id: \.self) { limitation in
                Text("• \(limitation)")
                    .font(SD.Typography.callout)
                    .foregroundStyle(SD.Colors.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func line(_ label: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(label)
                .font(SD.Typography.body)
                .foregroundStyle(SD.Colors.textPrimary)
            Spacer(minLength: SD.Space.xs)
            Text(value)
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textSecondary)
                .multilineTextAlignment(.trailing)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    // MARK: Settings, from the catalog's schema

    private var settingsCard: some View {
        section("Settings") {
            VStack(alignment: .leading, spacing: SD.Space.md) {
                ForEach(settings) { setting in
                    settingControl(setting)
                    if let problem = problems[setting.key] {
                        Text(problem)
                            .font(SD.Typography.caption)
                            .foregroundStyle(SD.Colors.danger)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func settingControl(_ setting: PresetSetting) -> some View {
        switch setting.kind {
        case .bool:
            Toggle(setting.title, isOn: Binding(
                get: { values[setting.key]?.boolValue ?? false },
                set: { values[setting.key] = .bool($0) }))
                .sdSwitchTint()
                .font(SD.Typography.body)
                .foregroundStyle(SD.Colors.textPrimary)
        case .number:
            let current = values[setting.key]?.doubleValue ?? setting.min ?? 0
            VStack(alignment: .leading, spacing: SD.Space.xxs) {
                HStack {
                    Text(setting.title)
                        .font(SD.Typography.body)
                        .foregroundStyle(SD.Colors.textPrimary)
                    Spacer()
                    Text(PresetSettingsForm.format(current, setting.unit))
                        .font(SD.Typography.caption.monospacedDigit())
                        .foregroundStyle(SD.Colors.textSecondary)
                }
                if let lower = setting.min, let upper = setting.max, upper > lower {
                    Slider(value: Binding(
                        get: { current },
                        set: { values[setting.key] = .number(PresetSettingsForm.normalized($0, for: setting)) }),
                           in: lower...upper)
                    .accessibilityLabel(setting.title)
                    .accessibilityValue(PresetSettingsForm.format(current, setting.unit))
                } else {
                    Stepper(value: Binding(
                        get: { current },
                        set: { values[setting.key] = .number(PresetSettingsForm.normalized($0, for: setting)) }),
                            step: setting.step ?? 1) { EmptyView() }
                    .accessibilityLabel(setting.title)
                    .accessibilityValue(PresetSettingsForm.format(current, setting.unit))
                }
            }
        case .choice:
            HStack {
                Text(setting.title)
                    .font(SD.Typography.body)
                    .foregroundStyle(SD.Colors.textPrimary)
                Spacer()
                Picker(setting.title, selection: Binding(
                    get: { values[setting.key]?.stringValue ?? "" },
                    set: { values[setting.key] = .string($0) })) {
                    ForEach(setting.options) { option in Text(option.title).tag(option.value) }
                }
                .pickerStyle(.menu)
            }
        case .unsupported(let type):
            line(setting.title, "Can't be changed in this version of the app (\(type.isEmpty ? "unknown type" : type))")
        }
    }

    // MARK: Activate

    /// What the pinned button does and says.
    private var actionTitle: String {
        if isActive { return settingsChanged ? "Save settings" : "Running on \(device.name)" }
        return "Switch to \(preset.title)"
    }

    private var runningUnchanged: Bool { isActive && !settingsChanged && !sending }

    private var actionDisabled: Bool {
        sending || availability.blocksSelection || !problems.isEmpty || (isActive && !settingsChanged)
            || rowState == .switching || rowState == .queuedOffline
    }

    @ViewBuilder
    private var actionSection: some View {
        VStack(alignment: .leading, spacing: SD.Space.xs) {
            if let errorMessage {
                Label(errorMessage, systemImage: "exclamationmark.circle.fill")
                    .font(SD.Typography.callout)
                    .foregroundStyle(SD.Colors.danger)
                    .fixedSize(horizontal: false, vertical: true)
            }
            switch outcome {
            case .waiting(let text):
                // Pending, said as pending: no tick until the device confirms.
                HStack(spacing: SD.Space.xs) {
                    ProgressView().controlSize(.small).tint(SD.Colors.textSecondary)
                    Text(text).font(SD.Typography.callout).foregroundStyle(SD.Colors.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("preset.outcome.waiting")
            case .confirmed(let text, let tone):
                Label(text, systemImage: tone == .ok ? "checkmark.circle.fill" : "exclamationmark.circle.fill")
                    .font(SD.Typography.callout)
                    .foregroundStyle(tone == .ok ? SD.Colors.success : SD.Colors.warning)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("preset.outcome.confirmed")
            case .notMonitoring(let text, let tone):
                Label(text, systemImage: "exclamationmark.triangle.fill")
                    .font(SD.Typography.callout)
                    .foregroundStyle(tone == .critical ? SD.Colors.danger : SD.Colors.warning)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("preset.outcome.notMonitoring")
            case .refused(let text):
                Label(text, systemImage: "nosign")
                    .font(SD.Typography.callout)
                    .foregroundStyle(SD.Colors.danger)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("preset.outcome.refused")
            case .unconfirmed(let text):
                Label(text, systemImage: "clock")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.warning)
                    .fixedSize(horizontal: false, vertical: true)
            case nil:
                EmptyView()
            }
            Button { activateTaps += 1; activate() } label: {
                if sending {
                    ProgressView().tint(SD.Colors.textOnAccent)
                } else if runningUnchanged {
                    Label(actionTitle, systemImage: "checkmark")
                } else {
                    Text(actionTitle)
                }
            }
            // The running mode with nothing to save is a state, not a dead
            // primary: an outlined key with a tick, not a dimmed bone slab.
            .buttonStyle(SDButtonStyle(kind: runningUnchanged ? .secondary : .primary))
            .disabled(actionDisabled)
            .sensoryFeedback(.impact(weight: .medium), trigger: activateTaps)
            .accessibilityIdentifier("preset.activate")
            if availability.blocksSelection {
                Text("This mode can't be selected on \(device.name).")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
            } else {
                Text("Nothing changes until \(device.name) confirms it.")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func activate() {
        sending = true
        errorMessage = nil
        outcome = nil
        // Only what means something (PresetSettingsForm.payload): an untouched
        // form on defaults sends no settings, so the switch can go straight to
        // the camera and the name stays short (audit A1-1).
        let payload = PresetSettingsForm.payload(settings, values: values, initial: initialValues)
        // Keep the variant the device runs when only settings change.
        let request = ModeActivation.Request(base: preset.id, variant: isActive ? activeVariant : nil,
                                             changedSettings: payload)
        let requestedAt = Date()
        Task {
            defer { sending = false }
            guard let result = await onActivate(request) else { return }
            switch result {
            case .confirmed(_, let message):
                // The camera's own answer over the local link.
                outcome = .confirmed("\(message) (direct, on this network)", .ok)
                initialValues = values
            case .awaitingDevice:
                outcome = .waiting("Sent. Waiting for \(device.name) to confirm…")
                await confirm(payload: payload, since: requestedAt)
            case .failed(let failure):
                if failure.failureKind == .transport, failure.reason == nil {
                    errorMessage = "Couldn't reach \(device.name) or the server. Nothing changed — try again."
                } else {
                    outcome = .refused(failure.reason ?? "Didn't switch — try again")
                }
            case .sessionExpired:
                break  // the device screen sends the person to sign in
            }
        }
    }

    /// Follow the DEVICE until it runs this preset (and these settings) and
    /// says whether it is monitoring, or refuses, for up to
    /// ModeSwitchState.switchTimeout. Running but failed is never "confirmed".
    private func confirm(payload: [String: JSONValue], since: Date) async {
        let deadline = Date().addingTimeInterval(ModeSwitchState.switchTimeout)
        while Date() < deadline {
            try? await Task.sleep(for: .seconds(2))
            // The device screen already ended it (refused, timed out).
            guard case .waiting? = outcome else { return }
            guard let fresh = try? await state.backend.devices().first(where: { $0.id == device.id }) else { continue }
            var settingsConfirmed = true
            if !payload.isEmpty {
                let mine = (try? await state.backend.devicePresets(deviceID: device.id))?.state(for: preset.id)
                settingsConfirmed = mine.map { PresetSettingsForm.confirmed(sent: payload, reported: $0.settings) } ?? false
            }
            let status = ActivationStatus.evaluate(
                base: preset.id, deviceName: device.name, title: preset.title, reportedPreset: fresh.activePreset,
                customReplacing: fresh.customRules == .replacing, status: fresh.status, online: fresh.isLive(),
                settingsConfirmed: settingsConfirmed, since: since)
            switch status.phase {
            case .waiting:
                outcome = .waiting(status.text)
                continue
            case .confirmed:
                outcome = .confirmed(status.text, status.tone)
                initialValues = values
            case .notMonitoring:
                outcome = .notMonitoring(status.text, status.tone)
            case .refused:
                outcome = .refused(status.text)
            }
            await onApplied()
            return
        }
        // No promise that it will apply: the backend may give up on it too.
        // The device screen's row says how it ends.
        outcome = .unconfirmed("\(device.name) hasn't confirmed yet. The device screen shows whether it switches.")
    }
}
