import SwiftUI

// MARK: - Delete account (M8.4)

/// Deleting the account: what is deleted, what is released, what is NOT
/// (docs/PRIVACY.md §5), the password again, and a destructive confirmation.
/// On success the phone forgets everything it kept for the account and signs out.
struct AccountDeletionView: View {
    @EnvironmentObject private var state: AppState
    @State private var password = ""
    @State private var deleting = false
    @State private var confirm = false
    @State private var problem: String?
    @FocusState private var passwordFocused: Bool

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: SD.Space.xl) {
                DSHero(symbol: "person.crop.circle.badge.xmark", tone: .danger, title: "Delete your account",
                       detail: "Here is exactly what happens, before anything does.")
                DSGroup("Deleted from the server") {
                    bullets(AccountDeletion.deleted, symbol: "trash.fill", tone: .danger)
                }
                DSGroup("Released") {
                    bullets(AccountDeletion.released, symbol: "arrow.uturn.left", tone: .accent)
                }
                DSGroup("Not deleted", footer: "To remove what a device keeps, reset it before you give it away.") {
                    bullets(AccountDeletion.notDeleted, symbol: "exclamationmark.triangle.fill", tone: .warning)
                }
                VStack(alignment: .leading, spacing: SD.Space.xs) {
                    Text("Confirm with your password")
                        .font(SD.Typography.headline)
                        .foregroundStyle(SD.Colors.textPrimary)
                        .padding(.horizontal, SD.Space.xxs)
                        .accessibilityAddTraits(.isHeader)
                    SecureField("Password", text: $password)
                        .textContentType(.password)
                        .focused($passwordFocused)
                        .sdFieldSurface(focused: passwordFocused)
                        .accessibilityIdentifier("settings.delete.password")
                    Text("Signed in as \(state.accountEmail).")
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .padding(.horizontal, SD.Space.xxs)
                    if let problem {
                        DSNotice(problem, symbol: "exclamationmark.circle.fill", tone: .danger)
                            .accessibilityIdentifier("settings.delete.problem")
                    }
                }
                Button(role: .destructive) {
                    passwordFocused = false
                    confirm = true
                } label: {
                    if deleting {
                        HStack(spacing: SD.Space.xs) {
                            ProgressView().tint(SD.Colors.danger)
                            Text("Deleting…")
                        }
                    } else {
                        Text("Delete account")
                    }
                }
                .buttonStyle(SDButtonStyle(kind: .destructive))
                .disabled(!AccountDeletion.canSubmit(password: password, deleting: deleting))
                .accessibilityIdentifier("settings.delete.submit")
            }
            .dsPageColumn()
            .padding(.top, SD.Space.sm)
        }
        .scrollDismissesKeyboard(.interactively)
        .orynScreen()
        .navigationTitle("Delete account")
        .navigationBarTitleDisplayMode(.inline)
        .confirmationDialog(AccountDeletion.confirmTitle, isPresented: $confirm, titleVisibility: .visible) {
            Button(AccountDeletion.confirmButton, role: .destructive) { Task { await delete() } }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text(AccountDeletion.confirmMessage)
        }
    }

    private func bullets(_ items: [String], symbol: String, tone: DSTone) -> some View {
        ForEach(Array(items.enumerated()), id: \.element) { index, item in
            if index > 0 { DSRowDivider(inset: SD.Space.md + 22 + SD.Space.sm) }
            HStack(alignment: .firstTextBaseline, spacing: SD.Space.sm) {
                Image(systemName: symbol)
                    .sdScaledFont(13, relativeTo: .footnote, weight: .semibold)
                    .foregroundStyle(tone.tint)
                    .frame(width: 22)
                    .accessibilityHidden(true)
                Text(item)
                    .font(SD.Typography.callout)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, SD.Space.md)
            .padding(.vertical, SD.Space.sm)
        }
    }

    private func delete() async {
        guard AccountDeletion.canSubmit(password: password, deleting: deleting) else { return }
        deleting = true
        problem = nil
        defer { deleting = false }
        do {
            let result = try await state.backend.deleteAccount(password: password)
            password = ""
            state.forgetDeletedAccount(notice: AccountDeletion.summary(
                devicesReleased: result.devicesReleased, eventsDeleted: result.eventsDeleted))
        } catch let error as APIError {
            problem = AccountDeletion.message(status: error.status, code: error.code, detail: error.message)
        } catch {
            problem = AccountDeletion.message(status: 0, code: nil, detail: error.localizedDescription)
        }
    }
}

// MARK: - Camera while monitoring is stopped (M8.4, owner Decision C)

/// Settings → Privacy & security → Camera while monitoring is stopped: the
/// account's devices, each with the switch their own report sets.
struct CameraPrivacySettingsView: View {
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: SD.Space.xl) {
                DSHero(symbol: "video.slash.fill", tone: .neutral, title: "Camera while stopped",
                       detail: "Whether a device's camera can still be watched from this app while its monitoring is stopped.")
                CameraModeSection()
            }
            .dsPageColumn()
            .padding(.top, SD.Space.sm)
        }
        .orynScreen()
        .navigationTitle("Camera privacy")
        .navigationBarTitleDisplayMode(.inline)
    }
}

/// The account's devices, each with its "Camera only while stopped" switch.
/// Read from the account (GET /v1/devices), so it is the device's own report.
struct CameraModeSection: View {
    @EnvironmentObject private var state: AppState
    @State private var devices: [Device] = []
    @State private var loadProblem: String?
    @State private var loaded = false

    var body: some View {
        DSGroup("Your devices",
                footer: "Off by default: while monitoring is stopped, the app shows no camera picture. Turned on, you can still watch the live camera then; nothing is monitored and no alerts are raised. The switch shows what the device reports.") {
            if !loaded {
                HStack(spacing: SD.Space.sm) {
                    ProgressView().controlSize(.small)
                    Text("Asking your devices…")
                        .font(SD.Typography.callout)
                        .foregroundStyle(SD.Colors.textSecondary)
                }
                .frame(maxWidth: .infinity, minHeight: 56, alignment: .leading)
                .padding(.horizontal, SD.Space.md)
                .accessibilityElement(children: .combine)
            } else if let loadProblem {
                VStack(alignment: .leading, spacing: SD.Space.sm) {
                    DSNotice(loadProblem, symbol: "exclamationmark.circle.fill", tone: .danger)
                    Button("Try again") { Task { await load() } }
                        .buttonStyle(SDButtonStyle(kind: .secondary, fullWidth: false))
                        .accessibilityIdentifier("cameraMode.retry")
                }
                .padding(SD.Space.sm)
            } else if devices.isEmpty {
                Text("No devices on this account.")
                    .font(SD.Typography.callout)
                    .foregroundStyle(SD.Colors.textSecondary)
                    .frame(maxWidth: .infinity, minHeight: 56, alignment: .leading)
                    .padding(.horizontal, SD.Space.md)
            }
            ForEach(Array(devices.enumerated()), id: \.element.id) { index, device in
                if index > 0 { DSRowDivider(inset: SD.Space.md) }
                CameraModeRow(device: device) { await load() }
                    .padding(.horizontal, SD.Space.md)
                    .padding(.vertical, SD.Space.sm)
            }
        }
        .task { await load() }
    }

    private func load() async {
        do {
            devices = try await state.backend.devices()
            loadProblem = nil
        } catch {
            loadProblem = error.localizedDescription
        }
        loaded = true
    }
}

/// One device's switch. It shows what the DEVICE reports (`status.camera_mode`),
/// never the request; turning it on is confirmed first, and the line under it
/// says when a change is on its way.
struct CameraModeRow: View {
    @EnvironmentObject private var state: AppState
    let device: Device
    /// Re-read the account's devices (the device's report) after a change.
    var reload: () async -> Void

    @State private var sending = false
    @State private var askToConfirm = false
    @State private var note: String?
    @State private var refusal: CameraModeControl.Refusal?

    private var presentation: CameraModePresentation { CameraModePresentation.resolve(device.status?.cameraMode) }

    var body: some View {
        VStack(alignment: .leading, spacing: SD.Space.xs) {
            if presentation.canChange && refusal?.disablesSwitch != true {
                Toggle(isOn: Binding(
                    get: { CameraModeControl.switchOn(presentation) },
                    set: { handle(CameraModeControl.toggled(to: $0, presentation: presentation, sending: sending)) }
                )) {
                    title
                }
                .disabled(!CameraModeControl.switchEnabled(presentation, sending: sending))
                .accessibilityIdentifier("settings.cameraMode.\(device.id)")
                .sdSwitchTint()
            } else {
                title
            }
            Label(presentation.title, systemImage: presentation.kind == .cameraOnly ? "video.fill" : "video.slash.fill")
                .font(SD.Typography.caption.weight(.semibold))
                .foregroundStyle(presentation.kind == .cameraOnly ? SD.Colors.warning : SD.Colors.textSecondary)
                .accessibilityIdentifier("settings.cameraMode.state")
            Text(note ?? presentation.detail)
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textTertiary)
                .fixedSize(horizontal: false, vertical: true)
            if let refusal {
                Label(refusal.message, systemImage: "exclamationmark.circle")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.danger)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("settings.cameraMode.problem")
            }
        }
        .confirmationDialog(CameraModeControl.confirmTitle, isPresented: $askToConfirm, titleVisibility: .visible) {
            Button(CameraModeControl.confirmButton) { handle(CameraModeControl.confirmedOn) }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text(CameraModeControl.confirmMessage)
        }
        .onChange(of: presentation) { _, now in
            // The device's report caught up with what was sent: drop the note.
            if !now.pending { note = nil }
        }
    }

    private var title: some View {
        HStack(spacing: SD.Space.sm) {
            DSIconTile(symbol: "video.fill", tone: .neutral)
            VStack(alignment: .leading, spacing: 2) {
                Text(device.name)
                    .font(SD.Typography.body)
                    .foregroundStyle(SD.Colors.textPrimary)
                Text("Camera only while stopped")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
            }
        }
    }

    private func handle(_ action: CameraModeControl.Action) {
        switch action {
        case .none:
            return
        case .askToConfirm:
            askToConfirm = true
        case .send(let cameraOnly, let confirm):
            sending = true
            refusal = nil
            Task {
                defer { sending = false }
                do {
                    try await state.backend.setCameraMode(deviceID: device.id, cameraOnly: cameraOnly, confirm: confirm)
                    note = CameraModeControl.sentNote(cameraOnly: cameraOnly)
                    await reload()
                    // The device answers on its next poll: look again a few times.
                    for _ in 0..<5 {
                        try? await Task.sleep(for: .seconds(3))
                        await reload()
                    }
                } catch let error as APIError {
                    refusal = CameraModeControl.refusal(status: error.status, code: error.code, message: error.message)
                } catch {
                    refusal = CameraModeControl.refusal(status: 0, code: nil, message: error.localizedDescription)
                }
            }
        }
    }
}
