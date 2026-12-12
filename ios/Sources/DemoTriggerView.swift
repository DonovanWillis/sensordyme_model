import SwiftUI

/// Rehearsable alerts: pick a scenario, watch the whole pipeline run.
///
/// A demo that depends on producing a real dangerous situation is not a demo —
/// nobody is going to fall over in front of an investor, and waiting for a
/// synthesised event to appear on its own turns a pitch into an awkward pause.
///
/// Each scenario emits an event type the detection code already produces, so
/// pressing one exercises the real path end to end: severity classification,
/// the notification on the lock screen, the explanation assembled from stored
/// facts. Nothing here is a parallel implementation built to look good.
///
/// Simulated events are labelled as simulated everywhere they surface. The
/// difference between a demo and a misrepresentation is whether the audience
/// can tell which is which.
struct DemoTriggerView: View {
    @EnvironmentObject private var state: AppState
    @Environment(\.dismiss) private var dismiss
    @StateObject private var notifier = AlertNotifier.shared
    let device: Device
    let onTriggered: () async -> Void

    @State private var firing: String?
    @State private var fired: String?
    @State private var errorMessage: String?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: SD.Space.xl) {
                    // M8.4: the event is simulated; only the app's handling of it is real.
                    DSHero(symbol: "bell.and.waves.left.and.right.fill", tone: .accent, title: "Rehearse an alert",
                           detail: "Each one creates a simulated event and sends it through the app's own alert handling: its severity, the notification and the timeline. No camera or device detects anything and no device buzzer sounds; the iPhone may play its alert sound, on a notification marked Simulated.")
                    if !notifier.authorized {
                        permissionCard
                    }
                    DSGroup("Scenarios") {
                        ForEach(Array(DemoScenario.allCases.enumerated()), id: \.element.id) { index, scenario in
                            if index > 0 { DSRowDivider(inset: SD.Space.md + 40 + SD.Space.sm) }
                            scenarioRow(scenario)
                        }
                    }
                    if let errorMessage {
                        DSNotice(errorMessage, symbol: "exclamationmark.circle.fill", tone: .danger)
                    }
                    footnote
                }
                .padding(.horizontal, SD.Space.md)
                .padding(.top, SD.Space.sm)
                .padding(.bottom, SD.Space.xl)
            }
            .orynScreen()
            .navigationTitle("Demo alerts")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Done") { dismiss() } }
                ToolbarItem(placement: .topBarTrailing) {
                    // Clears the 20 s alert cooldown, so the next rehearsal
                    // notifies at once. Said in full: "Reset" alone read as
                    // "delete the demo events".
                    Button("Reset cooldown") { notifier.resetAnnounced() }
                        .font(SD.Typography.caption)
                        .accessibilityHint("Lets the next rehearsal notify straight away")
                }
            }
            .task { await notifier.refreshAuthorization() }
        }
        .tint(SD.Colors.accent)
    }

    private var permissionCard: some View {
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            DSNotice("Alerts will still appear in the timeline, but nothing will reach your lock screen.",
                     title: "Notifications are off", symbol: "bell.slash.fill", tone: .warning)
            Button("Allow notifications") {
                Task { await notifier.requestPermission() }
            }
            .buttonStyle(SDButtonStyle(kind: .secondary))
        }
    }

    private func scenarioRow(_ scenario: DemoScenario) -> some View {
        Button { fire(scenario) } label: {
            HStack(spacing: SD.Space.sm) {
                DSIconTile(symbol: scenario.icon, tone: scenario.severity == "loud" ? .danger : .warning, size: 40)
                VStack(alignment: .leading, spacing: 2) {
                    Text(scenario.title)
                        .font(SD.Typography.body.weight(.semibold))
                        .foregroundStyle(SD.Colors.textPrimary)
                    Text(scenario.detail)
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .lineLimit(2)
                }
                Spacer(minLength: SD.Space.xxs)
                if firing == scenario.id {
                    ProgressView().controlSize(.small)
                } else if fired == scenario.id {
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundStyle(SD.Colors.accent)
                        .accessibilityLabel("Sent")
                } else {
                    Image(systemName: "play.circle.fill")
                        .sdScaledFont(22, relativeTo: .title3)
                        .foregroundStyle(SD.Colors.accent)
                        .accessibilityHidden(true)
                }
            }
            .padding(.horizontal, SD.Space.md)
            .padding(.vertical, SD.Space.sm)
            .frame(minHeight: 64)
            .contentShape(Rectangle())
        }
        .buttonStyle(DSRowButtonStyle())
        .disabled(firing != nil)
    }

    private var footnote: some View {
        Label(
            "Simulated events are labelled as simulated in the notification and the timeline.",
            systemImage: "info.circle"
        )
        .font(SD.Typography.caption)
        .foregroundStyle(SD.Colors.textTertiary)
        .fixedSize(horizontal: false, vertical: true)
        .padding(.horizontal, SD.Space.xxs)
    }

    private func fire(_ scenario: DemoScenario) {
        firing = scenario.id
        errorMessage = nil
        Task {
            defer { firing = nil }
            do {
                _ = try await state.backend.triggerDemoEvent(scenario)
                await onTriggered()
                fired = scenario.id
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }
}
