import Charts
import SwiftUI

// MARK: - Reports: alerts over the last week, when in the day they happen, what they
// were, and an activity estimate — computed on the phone from the loaded history.
// Not a validated safety measure, and labelled as an estimate everywhere it appears
// (screen and shared text).

struct DeviceReport {
    struct Day: Identifiable {
        let day: Date
        let serious: Int
        let other: Int
        var total: Int { serious + other }
        var id: Date { day }
    }

    let safetyScore: Int
    let totalAlerts: Int
    let loudAlerts: Int
    /// The last seven days, oldest first, ending today.
    let daily: [Day]
    /// Alerts by hour of the day (24, midnight first), across the history.
    let hourOfDay: [Int]
    let byType: [(type: String, count: Int)]
    /// The oldest alert's time in the loaded history.
    let since: Date?

    var today: Int { daily.last?.total ?? 0 }
    var yesterday: Int { daily.dropLast().last?.total ?? 0 }

    /// The busiest hour of the day, when there is one.
    var peakHour: Int? {
        guard let most = hourOfDay.max(), most > 0 else { return nil }
        return hourOfDay.firstIndex(of: most)
    }

    static func compute(from events: [EventItem], now: Date = .now) -> DeviceReport {
        // An experimental observation (M8.4) is never counted as an alert.
        let alerts = events.filter { !$0.isExperimental && ($0.severity == "loud" || $0.severity == "soft") }
        let loud = alerts.filter { $0.severity == "loud" }.count
        let calendar = Calendar.current

        let today = calendar.startOfDay(for: now)
        let days = (0..<7).compactMap { calendar.date(byAdding: .day, value: $0 - 6, to: today) }
        var serious: [Date: Int] = [:]
        var other: [Date: Int] = [:]
        var hours = Array(repeating: 0, count: 24)
        for event in alerts {
            guard let date = event.date else { continue }
            let day = calendar.startOfDay(for: date)
            if event.severity == "loud" { serious[day, default: 0] += 1 } else { other[day, default: 0] += 1 }
            hours[calendar.component(.hour, from: date)] += 1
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
            daily: days.map { Day(day: $0, serious: serious[$0] ?? 0, other: other[$0] ?? 0) },
            hourOfDay: hours,
            byType: typeCounts.sorted { $0.value > $1.value }.prefix(6).map { ($0.key, $0.value) },
            since: alerts.compactMap(\.date).min()
        )
    }

    /// "12 fewer than yesterday", "3 more than yesterday", "Same as yesterday".
    var trend: (text: String, symbol: String) {
        let change = today - yesterday
        if change == 0 { return ("Same as yesterday", "equal") }
        let n = abs(change)
        return change < 0
            ? ("\(n) fewer than yesterday", "arrow.down.right")
            : ("\(n) more than yesterday", "arrow.up.right")
    }

    /// "6 PM – 7 PM".
    static func hourRange(_ hour: Int) -> String {
        let calendar = Calendar.current
        let start = calendar.date(bySettingHour: hour, minute: 0, second: 0, of: .now) ?? .now
        let end = start.addingTimeInterval(3600)
        return "\(start.formatted(.dateTime.hour())) – \(end.formatted(.dateTime.hour()))"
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
            VStack(alignment: .leading, spacing: SD.Space.lg) {
                if let report, report.totalAlerts == 0 {
                    // A score of 100 over nothing would read as "safe": with no
                    // alerts there is nothing to score, and the screen says so.
                    SDEmptyState(
                        icon: "chart.bar",
                        title: "No alerts to report yet",
                        message: "When \(device.name) records alerts, this report counts them by day, by hour and by type."
                    )
                    .background(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous).fill(SD.Colors.surface))
                    .accessibilityIdentifier("report.empty")
                } else if let report {
                    summaryCard(report)
                    weekCard(report)
                    hourCard(report)
                    typeCard(report)
                    scoreCard(report)
                } else if let loadError {
                    SDErrorState(title: "Couldn't build the report", message: loadError) { await load() }
                } else {
                    SDLoadingState(message: "Building the report…")
                }
            }
            .padding(.horizontal, SD.Space.md)
            .padding(.top, SD.Space.sm)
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
                .accessibilityIdentifier("report.share")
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
        let top = report.byType.prefix(3).map { "\(Self.typeTitle($0.type)) ×\($0.count)" }.joined(separator: ", ")
        let peak = report.peakHour.map { "\nBusiest time of day: \(DeviceReport.hourRange($0))" } ?? ""
        return """
        SensorDyme report — \(device.name)
        \(report.totalAlerts) alerts (\(report.loudAlerts) serious) in the loaded history
        Today: \(report.today) (\(report.trend.text.lowercased()))\(peak)\(top.isEmpty ? "" : "\nMost frequent: \(top)")
        Activity score (estimate, not a validated safety measure): \(report.safetyScore)/100
        """
    }

    // MARK: Summary

    private func summaryCard(_ report: DeviceReport) -> some View {
        SDCard(padding: SD.Space.md + 4) {
            VStack(alignment: .leading, spacing: SD.Space.sm) {
                SDEyebrow(report.since.map { "Since \($0.formatted(.dateTime.day().month(.abbreviated)))" }
                          ?? "Loaded history")
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(report.totalAlerts) \(report.totalAlerts == 1 ? "alert" : "alerts")")
                        .sdScaledFont(34, relativeTo: .largeTitle, weight: .semibold)
                        .monospacedDigit()
                        .foregroundStyle(SD.Colors.textPrimary)
                        .fixedSize(horizontal: false, vertical: true)
                    Text("\(report.loudAlerts) serious · \(report.totalAlerts - report.loudAlerts) warnings")
                        .font(SD.Typography.callout)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("report.total")

                Rectangle().fill(SD.Colors.border).frame(height: 0.5).accessibilityHidden(true)

                let trend = report.trend
                let layout = dynamicTypeSize.isAccessibilitySize
                    ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.sm))
                    : AnyLayout(HStackLayout(alignment: .top, spacing: SD.Space.md))
                layout {
                    stat(title: "Today", value: "\(report.today)", detail: trend.text, symbol: trend.symbol)
                    if let peak = report.peakHour {
                        stat(title: "Busiest time", value: DeviceReport.hourRange(peak),
                             detail: "\(report.hourOfDay[peak]) alerts in that hour", symbol: "clock")
                    }
                }
            }
        }
    }

    private func stat(title: String, value: String, detail: String, symbol: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textTertiary)
            Text(value)
                .font(SD.Typography.headline.monospacedDigit())
                .foregroundStyle(SD.Colors.textPrimary)
                .fixedSize(horizontal: false, vertical: true)
            Label(detail, systemImage: symbol)
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }

    // MARK: Charts

    private var chartHeight: CGFloat { dynamicTypeSize.isAccessibilitySize ? 220 : 160 }

    /// Serious alerts in the alert colour, warnings in the quiet accent: two
    /// colours that each mean something, with the legend in words.
    private func weekCard(_ report: DeviceReport) -> some View {
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            SDSectionHeader(title: "Last 7 days")
            SDCard(padding: SD.Space.md) {
                VStack(alignment: .leading, spacing: SD.Space.sm) {
                    Chart {
                        ForEach(report.daily) { day in
                            BarMark(x: .value("Day", day.day, unit: .day), y: .value("Alerts", day.serious))
                                .foregroundStyle(by: .value("Kind", "Serious"))
                                .cornerRadius(3)
                            BarMark(x: .value("Day", day.day, unit: .day), y: .value("Alerts", day.other))
                                .foregroundStyle(by: .value("Kind", "Warnings"))
                                .cornerRadius(3)
                        }
                    }
                    .chartForegroundStyleScale(["Serious": SD.Colors.danger, "Warnings": SD.Colors.accent.opacity(0.45)])
                    .chartLegend(.hidden)
                    .chartXAxis {
                        AxisMarks(values: .stride(by: .day)) { value in
                            AxisValueLabel {
                                if let date = value.as(Date.self) {
                                    Text(Calendar.current.isDateInToday(date) ? "Today"
                                         : date.formatted(.dateTime.weekday(dynamicTypeSize.isAccessibilitySize
                                                                            ? .narrow : .abbreviated)))
                                }
                            }
                            .foregroundStyle(SD.Colors.textTertiary)
                        }
                    }
                    .chartYAxis {
                        AxisMarks(position: .trailing, values: .automatic(desiredCount: 3)) { _ in
                            AxisGridLine().foregroundStyle(SD.Colors.border)
                            AxisValueLabel().foregroundStyle(SD.Colors.textTertiary)
                        }
                    }
                    .frame(height: chartHeight)
                    .accessibilityElement(children: .ignore)
                    .accessibilityLabel("Alerts per day, last 7 days")
                    .accessibilityValue(report.daily.map {
                        "\($0.day.formatted(.dateTime.weekday(.wide))): \($0.total)"
                    }.joined(separator: ", "))
                    .accessibilityIdentifier("report.week")
                    HStack(spacing: SD.Space.md) {
                        legend(SD.Colors.danger, "Serious")
                        legend(SD.Colors.accent.opacity(0.45), "Warnings")
                    }
                    .accessibilityHidden(true)
                }
            }
        }
    }

    private func hourCard(_ report: DeviceReport) -> some View {
        let hours = report.hourOfDay.enumerated().map { (hour: $0.offset, count: $0.element) }
        return VStack(alignment: .leading, spacing: SD.Space.sm) {
            SDSectionHeader(title: "Time of day")
            SDCard(padding: SD.Space.md) {
                VStack(alignment: .leading, spacing: SD.Space.sm) {
                    if let peak = report.peakHour {
                        Text("Most alerts happen between \(DeviceReport.hourRange(peak)).")
                            .font(SD.Typography.callout)
                            .foregroundStyle(SD.Colors.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Chart(hours, id: \.hour) { item in
                        BarMark(x: .value("Hour", String(item.hour)), y: .value("Alerts", item.count), width: .ratio(0.7))
                            .foregroundStyle(item.hour == report.peakHour ? SD.Colors.accent
                                             : SD.Colors.accent.opacity(0.4))
                            .cornerRadius(2)
                    }
                    .chartXAxis {
                        // A category axis offers every hour; four are labelled.
                        AxisMarks { value in
                            if let hour = value.as(String.self).flatMap(Int.init), hour % 6 == 0 {
                                AxisValueLabel(centered: false, anchor: .topLeading) {
                                    Text(["12 AM", "6 AM", "12 PM", "6 PM"][hour / 6])
                                        .fixedSize()
                                }
                                .foregroundStyle(SD.Colors.textTertiary)
                            }
                        }
                    }
                    .chartYAxis {
                        AxisMarks(position: .trailing, values: .automatic(desiredCount: 3)) { _ in
                            AxisGridLine().foregroundStyle(SD.Colors.border)
                            AxisValueLabel().foregroundStyle(SD.Colors.textTertiary)
                        }
                    }
                    .frame(height: chartHeight)
                    .accessibilityElement(children: .ignore)
                    .accessibilityLabel("Alerts by hour of the day")
                    .accessibilityValue(report.peakHour.map { "Busiest: \(DeviceReport.hourRange($0))" } ?? "")
                    .accessibilityIdentifier("report.hours")
                }
            }
        }
    }

    private func legend(_ color: Color, _ text: String) -> some View {
        HStack(spacing: 6) {
            RoundedRectangle(cornerRadius: 2).fill(color).frame(width: 10, height: 10)
            Text(text)
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textTertiary)
        }
    }

    // MARK: What happened

    /// What happened, most frequent first: the kind's tile, its name, its
    /// count and share. One neutral colour for the bars, because colour on
    /// this app means a state, and a legend of six hues meant nothing.
    private func typeCard(_ report: DeviceReport) -> some View {
        let most = max(report.byType.first?.count ?? 1, 1)
        return VStack(alignment: .leading, spacing: SD.Space.sm) {
            SDSectionHeader(title: "What happened")
            SDCard(padding: SD.Space.md) {
                VStack(alignment: .leading, spacing: SD.Space.md) {
                    ForEach(report.byType, id: \.type) { item in
                        HStack(alignment: .center, spacing: SD.Space.sm) {
                            if !dynamicTypeSize.isAccessibilitySize {
                                Image(systemName: EventWords.symbol(type: item.type))
                                    .sdScaledFont(15, relativeTo: .body, weight: .semibold)
                                    .dynamicTypeSize(...DynamicTypeSize.large)
                                    .foregroundStyle(SD.Colors.textSecondary)
                                    .frame(width: 36, height: 36)
                                    .background(RoundedRectangle(cornerRadius: SD.Radius.md, style: .continuous)
                                        .fill(SD.Colors.surfaceRaised))
                                    .accessibilityHidden(true)
                            }
                            VStack(alignment: .leading, spacing: SD.Space.xxs + 2) {
                                // The name over its numbers at accessibility
                                // sizes, where beside them it broke mid-word.
                                (dynamicTypeSize.isAccessibilitySize
                                    ? AnyLayout(VStackLayout(alignment: .leading, spacing: 2))
                                    : AnyLayout(HStackLayout(alignment: .firstTextBaseline))) {
                                    Text(Self.typeTitle(item.type))
                                        .font(SD.Typography.label)
                                        .foregroundStyle(SD.Colors.textPrimary)
                                        .fixedSize(horizontal: false, vertical: true)
                                    if !dynamicTypeSize.isAccessibilitySize { Spacer(minLength: SD.Space.xs) }
                                    HStack(alignment: .firstTextBaseline, spacing: SD.Space.xs) {
                                        Text("\(item.count)")
                                            .font(SD.Typography.label.monospacedDigit())
                                            .foregroundStyle(SD.Colors.textPrimary)
                                        Text("\(Int((Double(item.count) / Double(max(report.totalAlerts, 1)) * 100).rounded()))%")
                                            .font(SD.Typography.caption.monospacedDigit())
                                            .foregroundStyle(SD.Colors.textTertiary)
                                    }
                                }
                                GeometryReader { proxy in
                                    ZStack(alignment: .leading) {
                                        Capsule().fill(SD.Colors.surfaceRaised)
                                        Capsule().fill(SD.Colors.accent)
                                            .frame(width: max(4, proxy.size.width * CGFloat(item.count) / CGFloat(most)))
                                    }
                                }
                                .frame(height: 6)
                                .accessibilityHidden(true)
                            }
                        }
                        .accessibilityElement(children: .combine)
                    }
                }
            }
        }
    }

    // MARK: The estimate

    private func scoreCard(_ report: DeviceReport) -> some View {
        // Side by side at ordinary sizes; stacked at accessibility sizes, where
        // a ring beside the text left it a few characters a line.
        let layout = dynamicTypeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.md))
            : AnyLayout(HStackLayout(alignment: .center, spacing: SD.Space.md))
        return VStack(alignment: .leading, spacing: SD.Space.sm) {
            SDSectionHeader(title: "Activity score")
            SDCard(padding: SD.Space.md) {
                layout {
                    ZStack {
                        Circle().stroke(SD.Colors.surfaceRaised, lineWidth: 6)
                        Circle()
                            .trim(from: 0, to: Double(report.safetyScore) / 100)
                            .stroke(SD.Colors.accent, style: StrokeStyle(lineWidth: 6, lineCap: .round))
                            .rotationEffect(.degrees(-90))
                        Text("\(report.safetyScore)")
                            .sdScaledFont(22, relativeTo: .title2, weight: .semibold)
                            .monospacedDigit()
                            .foregroundStyle(SD.Colors.textPrimary)
                            .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                    }
                    .frame(width: 72, height: 72)
                    .accessibilityElement(children: .ignore)
                    .accessibilityLabel("Activity score \(report.safetyScore) out of 100, an estimate")

                    VStack(alignment: .leading, spacing: SD.Space.xxs) {
                        HStack(spacing: SD.Space.xs) {
                            Text("Out of 100")
                                .font(SD.Typography.headline)
                                .foregroundStyle(SD.Colors.textPrimary)
                            SDTag("Estimate")
                        }
                        Text("Worked out on this phone from alert counts. Not a validated measure of safety.")
                            .font(SD.Typography.caption)
                            .foregroundStyle(SD.Colors.textTertiary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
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
