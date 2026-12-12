import SwiftUI

/// Why this alert fired — the answer, not a log line.
///
/// An alert someone cannot interrogate is one they will eventually mute. The
/// content comes from the server, assembled from the stored event and the rule
/// that fired, so nothing here is written by the app or invented by a model.
///
/// Critical events are explained in the device's own plain words rather than a
/// model's rephrasing. That is a deliberate limit set on the backend: given the
/// facts of a real fall, a small model merged "rapid drop" and "detector
/// confidence" into a sentence that was simply untrue. A blunt correct
/// explanation beats a fluent wrong one when someone is on the floor.
///
/// Composition: what happened, in plain words, first (the tile, the title, the
/// time, one summary card); then why you got it; then what else was recorded
/// around it; and the record's technical evidence (the device's raw words,
/// the model, how the time was established, what the record lacks) behind one
/// disclosure. The device's confidence is said once, in words.
struct EventDetailView: View {
    @EnvironmentObject private var state: AppState
    @Environment(\.dismiss) private var dismiss
    let device: Device
    let event: EventItem
    /// Everything else the device reported, so the alert can be shown in
    /// context. Passed in rather than re-fetched: the caller already has it.
    var allEvents: [EventItem] = []

    @State private var explanation: AlertExplanation?
    @State private var loading = true
    @State private var errorMessage: String?
    @State private var showTechnical = false
    @Environment(\.dynamicTypeSize) private var typeSize

    private var importance: EventImportance { EventImportance(event) }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: SD.Space.lg) {
                    header
                    summaryCard
                    whySection
                    // The detections around the alert, including the ones that
                    // never notified. One interruption, the whole story.
                    if !allEvents.isEmpty {
                        SurroundingDetections(alert: event, all: allEvents)
                    }
                    technicalSection
                }
                .padding(.horizontal, SD.Space.md)
                .padding(.top, SD.Space.xs)
                .padding(.bottom, SD.Space.xl)
                .sdAnimation(SD.Motion.standard, value: loading)
            }
            .orynScreen()
            // "Alert" only for what alerted, or was asked for (M8.4): a plain
            // detection or an experimental observation is an event.
            .navigationTitle(event.isCritical || event.isConfigured ? "Alert" : "Event")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Done") { dismiss() }
                }
            }
            .task { await load() }
        }
        .tint(SD.Colors.accent)
    }

    // MARK: Header

    private var header: some View {
        let layout = typeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.sm))
            : AnyLayout(HStackLayout(alignment: .center, spacing: SD.Space.md))
        return VStack(alignment: .leading, spacing: SD.Space.sm) {
            layout {
                EventIconTile(event: event, size: 56)
                VStack(alignment: .leading, spacing: 4) {
                    if let word = importance.word {
                        HStack(spacing: 6) {
                            Circle().fill(importance.tint).frame(width: 7, height: 7)
                                .accessibilityHidden(true)
                            Text(word)
                                .font(SD.Typography.caption.weight(.semibold))
                                .foregroundStyle(importance == .experimental ? SD.Colors.textSecondary
                                                 : importance.tint)
                        }
                        .accessibilityElement(children: .combine)
                    }
                    Text(explanation?.headline ?? event.title)
                        .sdScaledFont(28, relativeTo: .title, weight: .semibold)
                        .foregroundStyle(SD.Colors.textPrimary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityAddTraits(.isHeader)
                }
            }
            Text(EventWords.summary(event))
                .font(SD.Typography.body)
                .foregroundStyle(SD.Colors.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
            (typeSize.isAccessibilitySize
                ? AnyLayout(VStackLayout(alignment: .leading, spacing: 2))
                : AnyLayout(HStackLayout(spacing: SD.Space.xs))) {
                if let date = event.date {
                    Text(EventWords.when(date))
                        .accessibilityLabel(date.formatted(date: .complete, time: .shortened))
                    if !typeSize.isAccessibilitySize { Text("·").accessibilityHidden(true) }
                }
                Text(device.name)
            }
            .font(SD.Typography.callout)
            .foregroundStyle(SD.Colors.textTertiary)
            .fixedSize(horizontal: false, vertical: true)
            if event.isSimulated {
                Label("Simulated event, not from a real camera", systemImage: "testtube.2")
                    .font(SD.Typography.caption.weight(.semibold))
                    .foregroundStyle(SD.Colors.textSecondary)
                    .padding(.horizontal, SD.Space.sm)
                    .padding(.vertical, 6)
                    .background(Capsule().fill(SD.Colors.surfaceRaised))
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("eventDetail.simulated")
            }
        }
        .padding(.top, SD.Space.xs)
    }

    // MARK: What happened

    /// One card of plain facts: what the camera saw, how sure the device was
    /// (once), how long it lasted, and what the device's own alert did.
    private var summaryCard: some View {
        let evidence = EventEvidence(event)
        let observations = explanation.map { ExplanationFacts.observations($0.facts) } ?? []
        return SDCard(padding: SD.Space.md) {
            VStack(alignment: .leading, spacing: 0) {
                // An experimental signal's "observations" are its own scores:
                // they stay with the technical details.
                if !event.isExperimental {
                    SDFactRow(symbol: "eye", label: "What the camera saw",
                              value: observations.isEmpty
                                ? (evidence.observed.map { $0.prefix(1).uppercased() + $0.dropFirst() }
                                   ?? "Nothing more than the event itself")
                                : observations.map(\.text).joined(separator: "\n"))
                    divider
                }
                if let confidence = event.confidence {
                    SDFactRow(symbol: "gauge.with.dots.needle.67percent", label: "How sure the device was",
                              value: ConfidenceWords.text(confidence))
                        .accessibilityIdentifier("eventDetail.confidence")
                    divider
                }
                if let lasted = evidence.lasted {
                    SDFactRow(symbol: "timer", label: "How long it lasted", value: lasted)
                    divider
                }
                alertOutputRow(evidence)
            }
        }
    }

    private var divider: some View {
        Rectangle().fill(SD.Colors.border).frame(height: 0.5)
            .padding(.leading, typeSize.isAccessibilitySize ? 0 : 24 + SD.Space.sm)
            .accessibilityHidden(true)
    }

    /// Detection and warning are different facts. This says what the DEVICE
    /// reported about its own alert output -- "Alert sounded on the device"
    /// only when it reported a real output played. Never inferred from the
    /// event having been stored.
    @ViewBuilder private func alertOutputRow(_ evidence: EventEvidence) -> some View {
        if event.isExperimental {
            // M8.4: an experimental signal is recorded to evaluate it, never
            // to warn anyone, and it is no evidence of what anyone was doing.
            SDFactRow(symbol: "flask", label: "On the device", value: "Experimental observation (not an alert)",
                      detail: "An unvalidated signal the device records so it can be evaluated. It never sounds "
                        + "or notifies, and it isn't evidence of what anyone in view was doing.")
                .accessibilityIdentifier("eventDetail.alertEvidence")
        } else {
            let output = event.alertEvidence
            SDFactRow(symbol: output.confirmedSound ? "speaker.wave.2.fill" : "speaker.slash",
                      label: "On the device", value: output.headline, detail: output.detail,
                      tint: output.confirmedSound ? SD.Colors.success : SD.Colors.textSecondary)
                .accessibilityIdentifier("eventDetail.alertEvidence")
        }
    }

    // MARK: Why

    @ViewBuilder private var whySection: some View {
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            // "You got this" only for what alerted or was asked for (M8.4).
            SDSectionHeader(title: event.isCritical || event.isConfigured ? "Why you got this"
                            : "Why this was recorded")
            if loading {
                HStack(spacing: SD.Space.sm) {
                    ProgressView().tint(SD.Colors.textSecondary)
                    Text("Working out what happened…")
                        .font(SD.Typography.callout)
                        .foregroundStyle(SD.Colors.textTertiary)
                }
                .padding(.vertical, SD.Space.xs)
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("state.loading")
            } else if let explanation {
                VStack(alignment: .leading, spacing: SD.Space.sm) {
                    Text(whyText(explanation))
                        .font(SD.Typography.body)
                        .foregroundStyle(SD.Colors.textPrimary)
                        .fixedSize(horizontal: false, vertical: true)
                    // Said out loud rather than hidden: the user should know
                    // whether a sentence was written by the device or smoothed
                    // by a model.
                    Label(explanation.wasRephrased ? "Summarised by Jupiter from the facts below"
                          : "Reported directly by the device",
                          systemImage: explanation.wasRephrased ? "sparkles" : "checkmark.seal")
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .accessibilityElement(children: .combine)
            } else if let errorMessage {
                SDErrorState(title: "Couldn't explain this event", message: errorMessage,
                             retry: { await load() })
                    .background(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous)
                        .fill(SD.Colors.surface))
            }
        }
    }

    /// The reason, in one or two sentences. A model's rephrasing is shown as
    /// it was written (and labelled). The device's own explanation repeats the
    /// observations and the confidence already on the card above, so the
    /// reason here is the rule that fired, or what the device's alert policy
    /// decided.
    private func whyText(_ explanation: AlertExplanation) -> String {
        if explanation.wasRephrased { return explanation.narrative }
        if !explanation.rule.isEmpty { return explanation.rule }
        if event.isExperimental { return "The device records this signal to evaluate it. It never alerts." }
        switch event.alert?.decision {
        case "alerted": return "The device's alert policy raised an alert for this."
        case "merged": return "This joined an alert already under way for the same episode."
        case "suppressed": return "The device recorded this without alerting: its alert policy held it back."
        default:
            return event.isCritical
                ? "\(event.title) is always treated as urgent."
                : "The device recorded this as part of what it watches for."
        }
    }

    // MARK: Technical evidence (M8.4), behind a disclosure

    /// What this event's record supports, from its own fields (EventEvidence):
    /// the device's own words, its conclusion, whether an alert was asked for,
    /// the model, how the time was established, and what is missing.
    private var technicalSection: some View {
        let evidence = EventEvidence(event)
        return SDCard(padding: SD.Space.md) {
            SDDisclosure(title: "Technical details",
                         subtitle: "The device's own record of this event",
                         identifier: "eventDetail.technical", expanded: $showTechnical) {
                VStack(alignment: .leading, spacing: SD.Space.sm) {
                    recordRow("The device's words", event.signals.flatMap { $0.isEmpty ? nil : $0 } ?? "Not recorded")
                    recordRow("Device's conclusion", "\(evidence.inferred) (\(event.type))")
                    recordRow("Alert requested", evidence.alertRequested)
                    if let detectedBy = evidence.detectedBy {
                        recordRow("Detected by", detectedBy)
                    } else if let model = explanation.flatMap({ ExplanationFacts.technical($0.facts).first }) {
                        recordRow("Detected by", model.detail)
                    }
                    if let date = event.date {
                        recordRow(event.timeIsArrival ? "Received" : "Happened",
                                  date.formatted(date: .abbreviated, time: .standard))
                    }
                    if let note = timeNote {
                        Text(note)
                            .font(SD.Typography.caption)
                            .foregroundStyle(SD.Colors.textTertiary)
                            .fixedSize(horizontal: false, vertical: true)
                            .accessibilityIdentifier("eventDetail.timeNote")
                    }
                    if !evidence.gaps.isEmpty {
                        VStack(alignment: .leading, spacing: 4) {
                            ForEach(evidence.gaps, id: \.self) { gap in
                                Label(gap, systemImage: "info.circle")
                                    .font(SD.Typography.caption)
                                    .foregroundStyle(SD.Colors.textTertiary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        .accessibilityElement(children: .combine)
                        .accessibilityIdentifier("eventDetail.gaps")
                    }
                }
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("eventDetail.record")
            }
        }
    }

    /// A label over its value: at every text size the value has the full width.
    private func recordRow(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textTertiary)
            Text(value)
                .font(SD.Typography.callout)
                .foregroundStyle(SD.Colors.textPrimary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }

    /// How the time shown was established, when that is not simply "the device said so".
    private var timeNote: String? {
        var notes: [String] = []
        if event.timeIsArrival {
            notes.append("The device's clock couldn't be trusted, so the time shown is when the server received this.")
        } else if let error = event.deviceClockError {
            let off = TimelineRow.duration(abs(error))
            notes.append("The device's clock was \(off) \(error > 0 ? "fast" : "slow"); the time shown is from the server.")
        }
        if let delay = event.deliveryDelay, let received = event.receivedDate {
            notes.append("Reached the server \(TimelineRow.duration(delay)) after it happened, at "
                         + received.formatted(date: .omitted, time: .shortened) + ".")
        }
        return notes.isEmpty ? nil : notes.joined(separator: " ")
    }

    private func load() async {
        guard let eventID = event.eventID else {
            // An older backend omits the row id, so this event cannot be
            // addressed. Say that rather than spin forever.
            errorMessage = "This device's backend doesn't support alert explanations yet. Update it to ask why an alert fired."
            loading = false
            return
        }
        do {
            explanation = try await state.backend.explain(deviceID: device.id, eventID: eventID)
            errorMessage = nil
        } catch let error as APIError where error.isAuthFailure {
            state.expireSession(error.message)
        } catch {
            errorMessage = error.localizedDescription
        }
        loading = false
    }
}

// MARK: - Today at a glance

/// The day at a glance: how much happened, how much of it mattered, and when.
///
/// Positioned by hour rather than listed, because the shape of a day — a quiet
/// morning, three events in ten minutes at 2pm — is information a list throws
/// away. A tap on an hour opens its newest event.
struct EventTimeline: View {
    let events: [EventItem]
    var onSelect: (EventItem) -> Void

    /// Only today's events. A timeline spanning days compresses to meaningless.
    private var todays: [EventItem] {
        events.filter { $0.date.map(Calendar.current.isDateInToday) ?? false }
    }

    private func hour(_ event: EventItem) -> Int? {
        event.date.map { Calendar.current.component(.hour, from: $0) }
    }

    var body: some View {
        let today = todays
        let alerts = today.filter { EventImportance($0).isAlert }
        var counts = Array(repeating: 0, count: 24)
        var alertCounts = Array(repeating: 0, count: 24)
        for event in today { if let h = hour(event) { counts[h] += 1 } }
        for event in alerts { if let h = hour(event) { alertCounts[h] += 1 } }

        return SDCard(padding: SD.Space.md) {
            VStack(alignment: .leading, spacing: SD.Space.md) {
                VStack(alignment: .leading, spacing: 4) {
                    SDEyebrow("Today")
                    Text(headline(today: today.count, alerts: alerts.count))
                        .font(SD.Typography.title)
                        .foregroundStyle(SD.Colors.textPrimary)
                        .fixedSize(horizontal: false, vertical: true)
                    if let latest = today.first?.date ?? events.first?.date {
                        Text(Calendar.current.isDateInToday(latest)
                             ? "Latest at \(latest.formatted(date: .omitted, time: .shortened))"
                             : "Latest: \(EventWords.when(latest))")
                            .font(SD.Typography.callout)
                            .foregroundStyle(SD.Colors.textSecondary)
                    }
                }
                .accessibilityElement(children: .combine)

                if !today.isEmpty {
                    HourActivityStrip(counts: counts, alerts: alertCounts) { hour in
                        if let newest = today.first(where: { self.hour($0) == hour }) { onSelect(newest) }
                    }
                    .accessibilityElement(children: .ignore)
                    .accessibilityLabel(spoken(counts: counts, alerts: alertCounts))
                    .accessibilityAction(named: "Open the latest event") {
                        if let newest = today.first { onSelect(newest) }
                    }
                    .accessibilityIdentifier("history.today")
                    HStack(spacing: SD.Space.md) {
                        legend(SD.Colors.accent.opacity(0.35), "Activity")
                        legend(SD.Colors.danger, "Alerts")
                    }
                    .accessibilityHidden(true)
                }
            }
        }
    }

    private func headline(today: Int, alerts: Int) -> String {
        if today == 0 { return "All quiet today" }
        if alerts == 0 { return "\(today) \(today == 1 ? "event" : "events"), no alerts" }
        return "\(alerts) \(alerts == 1 ? "alert" : "alerts") · \(today) \(today == 1 ? "event" : "events")"
    }

    private func legend(_ color: Color, _ text: String) -> some View {
        HStack(spacing: 6) {
            RoundedRectangle(cornerRadius: 2).fill(color).frame(width: 10, height: 10)
            Text(text)
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textTertiary)
        }
    }

    private func spoken(counts: [Int], alerts: [Int]) -> String {
        guard let busiest = counts.indices.max(by: { counts[$0] < counts[$1] }), counts[busiest] > 0 else {
            return "No events today"
        }
        let when = Calendar.current.date(bySettingHour: busiest, minute: 0, second: 0, of: .now)?
            .formatted(date: .omitted, time: .shortened) ?? "\(busiest):00"
        return "Activity by hour today. Busiest hour from \(when): \(counts[busiest]) events, "
            + "\(alerts[busiest]) alerts."
    }
}
