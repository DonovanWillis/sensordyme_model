import SwiftUI

// MARK: - Activity
//
// Events as a calm, chronological list: a tile whose symbol says what kind of
// event it was and whose colour says how much it mattered, the title, one
// plain sentence, and the time. An alert stands apart by its tile, its weight
// and the word "Alert" -- never by turning the list red or moving. The
// device's raw signal line is evidence, kept for the detail sheet.

/// One event row. In Activity a tap opens the event; on the device screen's
/// short list it opens the details in place (the device's signals, the alert
/// output) with the way to "Why this happened".
struct TimelineRow: View {
    let event: EventItem
    var isLast = false
    var expanded = false
    /// Relative time ("6 min ago") for a short recent list; clock time when the
    /// list is grouped by day.
    var relativeTime = false
    /// `event.row` in Activity; the device screen's short list uses its own,
    /// so a query for the history's rows never finds the screen underneath.
    var identifier = "event.row"
    /// M12: a line for a row read from the camera itself ("Not yet backed up").
    var note: String? = nil
    /// Draw the separator under the row (not under the last).
    var separator = true
    var onToggle: () -> Void
    var onExplain: () -> Void

    private var importance: EventImportance { EventImportance(event) }
    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button(action: onToggle) { header }
                .buttonStyle(SDUndimmedButtonStyle())
                // The tile's colour and the word are the severity; say it. The
                // plain sentence stands in for the device's raw signal line.
                .accessibilityLabel(EventAccessibility.label(
                    title: event.title, severity: event.isExperimental ? "experimental" : event.severity,
                    signals: EventWords.summary(event),
                    when: event.date.map { Self.spokenAge.localizedString(for: $0, relativeTo: .now) }))
                .accessibilityValue(event.isSimulated ? "Simulated" : "")
                .accessibilityHint(expanded ? "Hides the details" : "Shows the details")
                .accessibilityAddTraits(expanded ? .isSelected : [])
                .accessibilityIdentifier(identifier)
            if expanded {
                details
                    .padding(.leading, typeSize.isAccessibilitySize ? 0 : 40 + SD.Space.sm)
                    .padding(.bottom, SD.Space.sm)
            }
            if !isLast && separator {
                Rectangle()
                    .fill(SD.Colors.border)
                    .frame(height: 0.5)
                    .padding(.leading, typeSize.isAccessibilitySize ? 0 : 40 + SD.Space.sm)
                    .accessibilityHidden(true)
            }
        }
    }

    private var header: some View {
        // At accessibility sizes the tile sits above the words, so the title
        // keeps the full width (beside it, "Drowsiness" broke mid-word).
        let layout = typeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.xs))
            : AnyLayout(HStackLayout(alignment: .top, spacing: SD.Space.sm))
        return layout {
            EventIconTile(event: event, size: 40)
            VStack(alignment: .leading, spacing: 3) {
                if typeSize.isAccessibilitySize {
                    titleText
                } else {
                    HStack(alignment: .firstTextBaseline, spacing: SD.Space.xs) {
                        titleText
                        Spacer(minLength: SD.Space.xs)
                        timeText
                    }
                }
                Text(EventWords.summary(event))
                    .font(SD.Typography.callout)
                    .foregroundStyle(SD.Colors.textSecondary)
                    .multilineTextAlignment(.leading)
                    .fixedSize(horizontal: false, vertical: true)
                if typeSize.isAccessibilitySize {
                    metaLine
                } else if hasTags {
                    HStack(spacing: SD.Space.xs) { tags }
                }
                if let note {
                    Label(note, systemImage: "externaldrive")
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("event.sync")
                }
            }
        }
        .padding(.vertical, SD.Space.sm)
        .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
        .contentShape(Rectangle())
    }

    /// At accessibility sizes: "7:21 PM · Alert · Simulated" as one line of
    /// text that wraps between words, rather than a line per word.
    private var metaLine: some View {
        var parts: [Text] = []
        if let date = event.date {
            parts.append(Text(relativeTime
                              ? date.formatted(.relative(presentation: .numeric, unitsStyle: .abbreviated))
                              : date.formatted(date: .omitted, time: .shortened)))
        }
        if let word = importance.word {
            parts.append(Text(word).fontWeight(.semibold)
                .foregroundColor(importance == .experimental ? SD.Colors.textSecondary : importance.tint))
        }
        if event.isConfigured && importance != .rule { parts.append(Text("Your rule")) }
        if event.isSimulated { parts.append(Text("Simulated")) }
        let line = parts.enumerated().reduce(Text("")) { joined, item in
            item.offset == 0 ? item.element : joined + Text(" · ") + item.element
        }
        return line
            .font(SD.Typography.caption)
            .foregroundStyle(SD.Colors.textTertiary)
            .fixedSize(horizontal: false, vertical: true)
    }

    private var titleText: some View {
        Text(event.title)
            .font(importance.isAlert ? SD.Typography.headline : SD.Typography.body.weight(.medium))
            .foregroundStyle(SD.Colors.textPrimary)
            .multilineTextAlignment(.leading)
            .fixedSize(horizontal: false, vertical: true)
    }

    @ViewBuilder private var timeText: some View {
        if let date = event.date {
            Group {
                if relativeTime {
                    Text(date, format: .relative(presentation: .numeric, unitsStyle: .abbreviated))
                } else {
                    Text(date, format: .dateTime.hour().minute())
                }
            }
            .font(SD.Typography.caption.monospacedDigit())
            .foregroundStyle(SD.Colors.textTertiary)
            .lineLimit(1)
            .fixedSize()
        }
    }

    private var hasTags: Bool { importance.word != nil || event.isSimulated }

    /// The importance word (never on routine activity) and, on the row
    /// itself, real vs rehearsal (M8.3): a simulated or demo event must never
    /// pass for a real detection.
    @ViewBuilder private var tags: some View {
        if let word = importance.word {
            Text(word)
                .font(SD.Typography.caption.weight(.semibold))
                .foregroundStyle(importance == .experimental ? SD.Colors.textSecondary : importance.tint)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier(event.isExperimental ? "event.experimental" : "event.severity")
        }
        if event.isConfigured && importance != .rule {
            Text("Your rule")
                .font(SD.Typography.caption.weight(.medium))
                .foregroundStyle(SD.Colors.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        if event.isSimulated {
            Text("Simulated")
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textTertiary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("event.simulated")
        }
    }

    /// Only what the backend recorded: the device's words, the alert output it
    /// reported (M8.3, never inferred from the event existing), how sure it
    /// was when it recorded that, and the model when known.
    private var details: some View {
        VStack(alignment: .leading, spacing: SD.Space.xs) {
            if let signals = event.signals, !signals.isEmpty {
                fact("Device's words", SignalWords.plain(signals))
            }
            if let date = event.date {
                fact(event.timeIsArrival ? "Received" : "When", date.formatted(date: .abbreviated, time: .standard))
            }
            if let delay = event.deliveryDelay {
                fact("Reached the app", "\(Self.duration(delay)) later")
            }
            if event.deviceClockError != nil {
                fact("Device clock", "was wrong; time shown is from the server")
            }
            if event.isExperimental {
                // M8.4: recorded to learn from, never an alert.
                fact("Kind", "Experimental observation (not an alert)")
                    .accessibilityIdentifier("event.alertEvidence")
            } else if event.severityStatus != .online || event.alert != nil {
                if event.alert?.decision != nil {
                    fact("Alert requested", EventEvidence(event).alertRequested)
                }
                fact("Device alert", event.alertEvidence.short)
                    .accessibilityIdentifier("event.alertEvidence")
            }
            if let confidence = event.confidence {
                fact("How sure", ConfidenceWords.text(confidence))
            }
            if let model = event.model?.summary {
                fact("Produced by", model)
            }
            Button(action: onExplain) {
                Label("Why this happened", systemImage: "text.magnifyingglass")
                    .font(SD.Typography.label.weight(.semibold))
                    .foregroundStyle(SD.Colors.accent)
                    .frame(minHeight: 44)
                    .contentShape(Rectangle())
            }
            .buttonStyle(SDPressStyle())
            .accessibilityIdentifier("event.explain")
        }
        .padding(SD.Space.sm)
        .background(RoundedRectangle(cornerRadius: SD.Radius.md, style: .continuous).fill(SD.Colors.surfaceRaised))
        .transition(.opacity)
    }

    private func fact(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textTertiary)
            Text(value)
                .font(SD.Typography.caption.weight(.medium))
                .foregroundStyle(SD.Colors.textPrimary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }

    /// "3 min", "2 h", "4 d": how late an event arrived.
    static func duration(_ seconds: TimeInterval) -> String {
        let formatter = DateComponentsFormatter()
        formatter.unitsStyle = .abbreviated
        formatter.maximumUnitCount = 1
        return formatter.string(from: seconds) ?? "\(Int(seconds)) s"
    }

    static let spokenAge: RelativeDateTimeFormatter = {
        let formatter = RelativeDateTimeFormatter()
        formatter.unitsStyle = .full
        return formatter
    }()
}

/// Events grouped under day headings ("Today", "Yesterday", "Mon 9 Dec"),
/// newest first, each day one white inset group. A row opens its event.
struct ActivityTimeline: View {
    let events: [EventItem]
    /// M12: per `EventItem.id`, the line for rows that came from the camera only.
    var notes: [String: String] = [:]
    var onExplain: (EventItem) -> Void

    private var days: [(key: Date, label: String, events: [EventItem])] {
        let calendar = Calendar.current
        var order: [Date] = []
        var grouped: [Date: [EventItem]] = [:]
        for event in events {
            let day = event.date.map { calendar.startOfDay(for: $0) } ?? .distantPast
            if grouped[day] == nil { order.append(day) }
            grouped[day, default: []].append(event)
        }
        return order.map { day in
            let label: String
            if day == .distantPast { label = "Undated" }
            else if calendar.isDateInToday(day) { label = "Today" }
            else if calendar.isDateInYesterday(day) { label = "Yesterday" }
            else { label = day.formatted(.dateTime.weekday(.wide).day().month(.wide)) }
            return (day, label, grouped[day] ?? [])
        }
    }

    var body: some View {
        LazyVStack(alignment: .leading, spacing: 0) {
            ForEach(days, id: \.key) { day in
                Section {
                    ForEach(Array(day.events.enumerated()), id: \.element.id) { index, event in
                        let isFirst = index == 0
                        let isLast = index == day.events.count - 1
                        TimelineRow(event: event, isLast: isLast, note: notes[event.id],
                                    onToggle: { onExplain(event) }, onExplain: { onExplain(event) })
                            .padding(.horizontal, SD.Space.md)
                            .background(SDGroupedRowBackground(isFirst: isFirst, isLast: isLast))
                    }
                } header: {
                    ViewThatFits(in: .horizontal) {
                        HStack(alignment: .firstTextBaseline) { dayTitle(day.label); Spacer(); daySummary(day.events) }
                        VStack(alignment: .leading, spacing: 2) { dayTitle(day.label); daySummary(day.events) }
                    }
                    .padding(.top, SD.Space.lg)
                    .padding(.bottom, SD.Space.sm)
                    .padding(.horizontal, SD.Space.xxs)
                    .accessibilityElement(children: .combine)
                    .accessibilityAddTraits(.isHeader)
                }
            }
        }
    }

    private func dayTitle(_ label: String) -> some View {
        Text(label)
            .font(SD.Typography.title)
            .foregroundStyle(SD.Colors.textPrimary)
            .fixedSize(horizontal: false, vertical: true)
    }

    private func daySummary(_ events: [EventItem]) -> some View {
        Text(Self.summary(events))
            .font(SD.Typography.caption.monospacedDigit())
            .foregroundStyle(SD.Colors.textTertiary)
            .fixedSize(horizontal: false, vertical: true)
    }

    /// Counted, not scored: how many events, and how many alerted.
    static func summary(_ events: [EventItem]) -> String {
        let alerts = events.filter { EventImportance($0).isAlert }.count
        let total = "\(events.count) \(events.count == 1 ? "event" : "events")"
        return alerts == 0 ? total : "\(total) · \(alerts) \(alerts == 1 ? "alert" : "alerts")"
    }
}
