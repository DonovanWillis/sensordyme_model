import SwiftUI

/// What the device says about itself once setup is finished.
///
/// Every line comes from the device's own `/api/health`. Nothing is listed
/// because it is expected to be there: a tick beside "AI HAT+" that really
/// means "we shipped a Pi with one" is worth less than no tick at all, and it
/// is exactly the sort of claim that falls apart when someone asks a question
/// about it in a demo.
///
/// Components the device does not report are shown as unknown rather than
/// omitted or assumed good — "we didn't ask" and "it works" are different
/// answers.
struct DeviceReadinessCard: View {
    @EnvironmentObject private var state: AppState
    let baseURL: String?

    @State private var health: DeviceHealth?
    @State private var failure: String?
    @State private var loading = true

    var body: some View {
        HomeCard {
            VStack(alignment: .leading, spacing: SD.Space.sm) {
                HStack(spacing: SD.Space.sm) {
                    HomeGlyph(symbol: "video", tint: SD.Colors.textPrimary, wash: SD.Colors.surfaceRaised,
                              size: 40, squircle: true)
                    Text("Your SensorDyme")
                        .font(SD.Typography.headline)
                        .foregroundStyle(SD.Colors.textPrimary)
                        .accessibilityAddTraits(.isHeader)
                }

                if loading {
                    HStack(spacing: SD.Space.xs) {
                        ProgressView().controlSize(.small)
                        Text("Checking…")
                            .font(SD.Typography.callout)
                            .foregroundStyle(SD.Colors.textSecondary)
                    }
                    .accessibilityElement(children: .combine)
                } else if let failure {
                    // Reached over Wi-Fi a moment ago, so this is worth saying
                    // plainly rather than dressing up as a hardware fault.
                    Label(failure, systemImage: "exclamationmark.circle")
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.warning)
                        .fixedSize(horizontal: false, vertical: true)
                } else if let health {
                    let rows = rows(from: health)
                    VStack(alignment: .leading, spacing: 0) {
                        ForEach(rows, id: \.name) { row in
                            HomeRow(icon: row.healthy ? "checkmark" : "exclamationmark",
                                    tint: row.healthy ? SD.Colors.success : SD.Colors.warning,
                                    wash: row.healthy ? SD.Colors.successMuted : SD.Colors.warningMuted,
                                    title: row.name, detail: row.detail.isEmpty ? nil : row.detail) {
                                EmptyView()
                            }
                            .accessibilityElement(children: .combine)
                            .accessibilityValue(row.healthy ? "Working" : "Needs attention")
                            if row.name != rows.last?.name { OrynRowDivider(inset: 32 + SD.Space.sm) }
                        }
                    }
                }
            }
        }
        .task { await load() }
    }

    private struct Row {
        let name: String
        let detail: String
        let healthy: Bool
    }

    /// Present the device's own component names in words a person recognises.
    private func rows(from health: DeviceHealth) -> [Row] {
        let labels = [
            "camera": "Camera",
            "inference": "Detection",
            "accelerator": "AI HAT+",
            "wifi": "Wi-Fi",
            "dashboard": "Live feed",
            "provisioning": "Bluetooth",
            "cloud_uplink": "Cloud link",
            "thermal": "Temperature",
        ]
        return health.components
            .sorted { $0.key < $1.key }
            .map { key, component in
                Row(name: labels[key] ?? key.replacingOccurrences(of: "_", with: " ").capitalized,
                    detail: component.detail,
                    healthy: component.state.lowercased() == "ok")
            }
    }

    private func load() async {
        defer { loading = false }
        guard let baseURL, !baseURL.isEmpty else {
            failure = "No address for this device yet."
            return
        }
        do {
            // Through DeviceHealth.fetch, with this iPhone's paired session (or an
            // older install's legacy token). The dashboard
            // fails closed on a network bind (core/dashboard.py `_authorized`),
            // so the token-less request this used to make got a 401 on every
            // real device and the card said "it may still be starting up" after
            // every successful setup.
            let credential = await LocalAccessCenter.shared.credential(baseURL: baseURL) ?? state.deviceToken
            health = try await DeviceHealth.fetch(baseURL: baseURL, token: credential, timeout: 6)
        } catch let error as APIError where error.status == 401 || error.status == 403 {
            failure = error.message
        } catch {
            failure = "Couldn't read the device's status just now — it may still be starting up."
        }
    }
}
