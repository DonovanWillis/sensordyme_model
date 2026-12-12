import SwiftUI

/// What Jupiter saw around an alert, including everything that never notified.
///
/// The phone interrupts once. This is the rest of the story: the warnings and
/// lower-severity detections either side of the alert, which were recorded all
/// along and had nowhere to be seen. Answering "why did it decide that" needs
/// the run-up, not the single frame that crossed the threshold.
///
/// Nothing here is generated. Every row is an event the device actually
/// reported; if there is no surrounding context, it says so rather than
/// inventing a plausible-looking sequence.
struct SurroundingDetections: View {
    let alert: EventItem
    let all: [EventItem]

    @State private var expanded = false

    /// How far either side of the alert counts as "around" it.
    ///
    /// Wide enough to catch the build-up — a fall has a run-up of a few seconds
    /// and an aftermath of rather longer — without sweeping in an unrelated
    /// incident from earlier in the evening.
    private let windowBefore: TimeInterval = 30
    private let windowAfter: TimeInterval = 60

    var body: some View {
        SDCard(padding: SD.Space.md) {
            SDDisclosure(title: "What else was detected", subtitle: summary,
                         identifier: "eventDetail.surrounding", expanded: $expanded) {
                VStack(alignment: .leading, spacing: 0) {
                    if nearby.isEmpty {
                        Text("Nothing else was recorded around this time.")
                            .font(SD.Typography.callout)
                            .foregroundStyle(SD.Colors.textTertiary)
                    } else {
                        ForEach(Array(nearby.enumerated()), id: \.element.id) { index, item in
                            row(for: item, isLast: index == nearby.count - 1)
                        }
                        Text("Only the highlighted alert sent a notification. "
                             + "The rest were recorded but not interrupted for.")
                            .font(SD.Typography.caption)
                            .foregroundStyle(SD.Colors.textTertiary)
                            .fixedSize(horizontal: false, vertical: true)
                            .padding(.top, SD.Space.sm)
                    }
                }
            }
        }
    }

    /// A small spine: the time, a marker in the event's importance colour, and
    /// the title; the alert itself in weight.
    private func row(for item: EventItem, isLast: Bool) -> some View {
        let isTheAlert = item.id == alert.id
        let importance = EventImportance(item)
        return HStack(alignment: .top, spacing: SD.Space.sm) {
            Text(item.date.map(Self.clock.string(from:)) ?? "—")
                .font(SD.Typography.caption.monospacedDigit())
                .foregroundStyle(SD.Colors.textTertiary)
                .fixedSize()
            VStack(spacing: 0) {
                Circle()
                    .fill(importance == .routine || importance == .experimental
                          ? SD.Colors.textTertiary : importance.tint)
                    .frame(width: isTheAlert ? 10 : 7, height: isTheAlert ? 10 : 7)
                    .frame(width: 12, height: 16)
                if !isLast {
                    Rectangle().fill(SD.Colors.border).frame(width: 1).frame(maxHeight: .infinity)
                }
            }
            .accessibilityHidden(true)
            Text(item.title)
                .font(isTheAlert ? SD.Typography.label.weight(.semibold) : SD.Typography.callout)
                .foregroundStyle(isTheAlert ? SD.Colors.textPrimary : SD.Colors.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.bottom, isLast ? 0 : SD.Space.sm)
            Spacer(minLength: 0)
        }
        .accessibilityElement(children: .combine)
    }

    /// Events either side of the alert, oldest first.
    private var nearby: [EventItem] {
        guard let anchor = alert.date else { return [] }
        return all
            .filter { item in
                guard let date = item.date else { return false }
                let delta = date.timeIntervalSince(anchor)
                return delta >= -windowBefore && delta <= windowAfter
            }
            .sorted { ($0.date ?? .distantPast) < ($1.date ?? .distantPast) }
    }

    private var summary: String {
        let count = nearby.count
        guard count > 1 else { return "Nothing else in the minute around it" }
        let others = count - 1
        return others == 1
            ? "1 other detection around this time"
            : "\(others) other detections around this time"
    }

    private static let clock: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        return f
    }()
}
