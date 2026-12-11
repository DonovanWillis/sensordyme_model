import Charts
import SwiftUI

// MARK: - Reports: an activity estimate, alerts per hour, breakdown by type — computed
// on the phone from the loaded history. Not a validated safety measure, and labelled
// as an estimate everywhere it appears (screen and shared text).

struct DeviceReport {
    let safetyScore: Int
    let totalAlerts: Int
    let loudAlerts: Int
    let hourly: [(hour: Date, count: Int)]
    let byType: [(type: String, count: Int)]

    static func compute(from events: [EventItem]) -> DeviceReport {
        // An experimental observation (M8.4) is never counted as an alert.
        let alerts = events.filter { !$0.isExperimental && ($0.severity == "loud" || $0.severity == "soft") }
        let loud = alerts.filter { $0.severity == "loud" }.count

        var hourBuckets: [Date: Int] = [:]
        let calendar = Calendar.current
        for event in alerts {
            guard let date = event.date else { continue }
            let bucket = calendar.date(bySettingHour: calendar.component(.hour, from: date),
                                       minute: 0, second: 0, of: date) ?? date
            hourBuckets[bucket, default: 0] += 1
        }

        var typeCounts: [String: Int] = [:]
        for event in alerts {
            typeCounts[event.type, default: 0] += 1
        }

        // Demo-grade arithmetic, not a model: start at 100, loud alerts cost
        // 6, soft cost 2. Shown only as an estimate.
        let soft = alerts.count - loud
        let score = max(0, 100 - loud * 6 - soft * 2)

        return DeviceReport(
            safetyScore: score,
            totalAlerts: alerts.count,
            loudAlerts: loud,
            hourly: hourBuckets.sorted { $0.key < $1.key }.map { ($0.key, $0.value) },
            byType: typeCounts.sorted { $0.value > $1.value }.prefix(6).map { ($0.key, $0.value) }
        )
    }
}

struct ReportsView: View {
    @EnvironmentObject private var state: AppState
    let device: Device
    @State private var report: DeviceReport?
    /// Why the history couldn't be loaded. Was `try?`: a failure left the
    /// spinner up for ever.
    @State private var loadError: String?
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: SD.Space.xl) {
                if let report, report.totalAlerts == 0 {
                    // A score of 100 over nothing would read as "safe": with no
                    // alerts there is nothing to score, and the screen says so.
                    SDEmptyState(
                        icon: "chart.bar",
                        title: "No alerts to report yet",
                        message: "When \(device.name) records alerts, this report counts them by hour and by type."
                    )
                    .accessibilityIdentifier("report.empty")
                } else if let report {
                    scoreCard(report)
                    hourlyCard(report)
                    typeCard(report)
                } else if let loadError {
                    SDErrorState(title: "Couldn't build the report", message: loadError) { await load() }
                } else {
                    SDLoadingState(message: "Building the report…")
                }
            }
            .padding(.horizontal, SD.Space.md)
            .padding(.top, SD.Space.md)
            .padding(.bottom, SD.Space.xl)
            .sdAnimation(SD.Motion.standard, value: report?.totalAlerts)
        }
        .orynScreen()
        .navigationTitle("Report")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            if let report, report.totalAlerts > 0 {
                ShareLink(item: shareText(report)) {
                    Image(systemName: "square.and.arrow.up")
                }
                .accessibilityLabel("Share report")
            }
        }
        .task { await load() }
    }

    private func load() async {
        do {
            let events = try await state.backend.events(deviceID: device.id, limit: 1000)
            report = DeviceReport.compute(from: events)
            loadError = nil
        } catch let error as APIError where error.isAuthFailure {
            state.expireSession(error.message)
        } catch {
            loadError = error.localizedDescription
        }
    }

    private func shareText(_ report: DeviceReport) -> String {
        let top = report.byType.prefix(3).map { "\($0.type) ×\($0.count)" }.joined(separator: ", ")
        return """
        SensorDyme report — \(device.name)
        Activity score (estimate, not a validated safety measure): \(report.safetyScore)/100
        \(report.totalAlerts) alerts (\(report.loudAlerts) serious)\(top.isEmpty ? "" : "\nMost frequent: \(top)")
        """
    }

    private func scoreCard(_ report: DeviceReport) -> some View {
        // Side by side at ordinary sizes; stacked at accessibility sizes, where
        // a 110 pt ring beside the text left it a few characters a line.
        let layout = dynamicTypeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.md))
            : AnyLayout(HStackLayout(alignment: .center, spacing: SD.Space.lg))
        return layout {
            ZStack {
                Circle().stroke(SD.Colors.surfaceRaised, lineWidth: 8)
                Circle()
                    .trim(from: 0, to: Double(report.safetyScore) / 100)
                    .stroke(SD.Colors.accent, style: StrokeStyle(lineWidth: 8, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                Text("\(report.safetyScore)")
                    .sdScaledFont(32, relativeTo: .largeTitle, weight: .semibold)
                    .monospacedDigit()
                    .foregroundStyle(SD.Colors.textPrimary)
            }
            .frame(width: 104, height: 104)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Activity score \(report.safetyScore) out of 100, an estimate")

            VStack(alignment: .leading, spacing: SD.Space.xxs) {
                (dynamicTypeSize.isAccessibilitySize
                    ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.xxs))
                    : AnyLayout(HStackLayout(spacing: SD.Space.xs))) {
                    Text("Activity score")
                        .font(SD.Typography.headline)
                        .foregroundStyle(SD.Colors.textPrimary)
                        .accessibilityAddTraits(.isHeader)
                    SDTag("Estimate")
                }
                Text("\(report.totalAlerts) alerts in the loaded history — \(report.loudAlerts) serious.")
                    .font(SD.Typography.callout)
                    .foregroundStyle(SD.Colors.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                Text("Worked out on this phone from alert counts. Not a validated measure of safety.")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func hourlyCard(_ report: DeviceReport) -> some View {
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            SDSectionHeader(title: "Alerts by hour")
            SDCard {
                if report.hourly.isEmpty {
                    Text("These alerts carry no time, so they can't be placed by hour.")
                        .font(SD.Typography.callout)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                } else {
                    Chart(report.hourly, id: \.hour) { item in
                        BarMark(
                            x: .value("Hour", item.hour, unit: .hour),
                            y: .value("Alerts", item.count)
                        )
                        .foregroundStyle(SD.Colors.accent)
                        .cornerRadius(3)
                    }
                    .chartXAxis {
                        AxisMarks { _ in
                            AxisGridLine().foregroundStyle(SD.Colors.border)
                            AxisValueLabel().foregroundStyle(SD.Colors.textTertiary)
                        }
                    }
                    .chartYAxis {
                        AxisMarks { _ in
                            AxisGridLine().foregroundStyle(SD.Colors.border)
                            AxisValueLabel().foregroundStyle(SD.Colors.textTertiary)
                        }
                    }
                    .frame(height: 160)
                }
            }
        }
    }

    /// What happened, most frequent first, as ranked bars with the count
    /// written beside each: one neutral colour, because colour on this app
    /// means a state, and a legend of six hues meant nothing.
    private func typeCard(_ report: DeviceReport) -> some View {
        let most = max(report.byType.first?.count ?? 1, 1)
        return VStack(alignment: .leading, spacing: SD.Space.sm) {
            SDSectionHeader(title: "What happened")
            SDCard {
                VStack(alignment: .leading, spacing: SD.Space.md) {
                    ForEach(report.byType, id: \.type) { item in
                        VStack(alignment: .leading, spacing: SD.Space.xxs + 2) {
                            HStack(alignment: .firstTextBaseline) {
                                Text(Self.typeTitle(item.type))
                                    .font(SD.Typography.label)
                                    .foregroundStyle(SD.Colors.textPrimary)
                                    .fixedSize(horizontal: false, vertical: true)
                                Spacer(minLength: SD.Space.xs)
                                Text("\(item.count)")
                                    .font(SD.Typography.caption2Mono)
                                    .foregroundStyle(SD.Colors.textSecondary)
                            }
                            GeometryReader { proxy in
                                ZStack(alignment: .leading) {
                                    Capsule().fill(SD.Colors.surfaceRaised)
                                    Capsule().fill(SD.Colors.accent)
                                        .frame(width: max(4, proxy.size.width * CGFloat(item.count) / CGFloat(most)))
                                }
                            }
                            .frame(height: 4)
                            .accessibilityHidden(true)
                        }
                        .accessibilityElement(children: .combine)
                    }
                }
            }
        }
    }

    /// "phone_use" -> "Phone use" (EventItem.title's rule).
    static func typeTitle(_ type: String) -> String {
        let words = type.replacingOccurrences(of: "_", with: " ").replacingOccurrences(of: ":", with: " in ")
        return words.prefix(1).uppercased() + words.dropFirst()
    }
}
