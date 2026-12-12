import SwiftUI
import UIKit

// MARK: - Media and activity components (camera, events, reports)
//
// The shared pieces of the camera, activity, event and report screens, built
// only from the design-system tokens in Theme.swift. Everything here is
// presentation: how an event's kind, importance and confidence are SHOWN. The
// truth (severity, alert evidence, what the device reported) stays in
// EventModel.swift / Models.swift and is never second-guessed.

// MARK: Event kind

/// What an event is about, for its icon and the history's filters. Derived
/// from the event's own `type` (the part before any ":zone" suffix), so a new
/// type the app has never heard of still lands somewhere ("Other").
enum EventCategory: String, CaseIterable, Identifiable, Hashable {
    case people, falls, motion, driving, baby, device, other

    var id: String { rawValue }

    init(type: String) {
        let base = (type.split(separator: ":").first.map(String.init) ?? type).lowercased()
        func has(_ words: String...) -> Bool { words.contains { base.contains($0) } }
        if has("fall", "on_floor") {
            self = .falls
        } else if has("distraction", "eyes_", "phone", "drows", "attention", "elevated_risk", "face_not",
                      "head_", "hand", "seatbelt", "yawn", "gaze") {
            self = .driving
        } else if has("cry", "baby", "infant", "face_down", "sound", "noise") {
            self = .baby
        } else if has("person", "people", "presence", "occupan", "zone", "intru", "loiter", "linger",
                      "unattended", "visitor", "someone", "stranger", "dwell") {
            self = .people
        } else if has("motion", "movement", "moving", "inactiv", "still", "wander", "activity") {
            self = .motion
        } else if has("preset", "mode", "device", "camera", "detector", "offline", "online", "restart",
                      "update", "battery", "storage") {
            self = .device
        } else {
            self = .other
        }
    }

    /// The filter's title.
    var title: String {
        switch self {
        case .people: "People"
        case .falls: "Falls"
        case .motion: "Motion"
        case .driving: "Driving"
        case .baby: "Baby"
        case .device: "Device"
        case .other: "Other"
        }
    }

    /// The categories the history always offers, whether or not the loaded
    /// history has any yet; the others appear only when it does.
    static let core: [EventCategory] = [.people, .falls, .motion]

    var symbol: String {
        switch self {
        case .people: "person.fill"
        case .falls: "figure.fall"
        case .motion: "figure.walk.motion"
        case .driving: "steeringwheel"
        case .baby: "figure.child"
        case .device: "gearshape.fill"
        case .other: "viewfinder"
        }
    }

    /// "No falls" for an empty filter.
    var emptyTitle: String {
        switch self {
        case .people: "No one seen"
        case .falls: "No falls"
        case .motion: "No motion"
        case .driving: "No driving events"
        case .baby: "No baby events"
        case .device: "No device changes"
        case .other: "Nothing else"
        }
    }
}

/// How important one event is, as the history SHOWS it. Built from the same
/// tests the notification layer uses (`isCritical`, `isConfigured`,
/// `severityStatus`, `isExperimental`), so a row can never look more or less
/// alarming than the alert it was.
enum EventImportance: Equatable {
    case alert, warning, rule, routine, experimental

    init(_ event: EventItem) {
        if event.isExperimental { self = .experimental }
        else if event.isCritical { self = .alert }
        else if event.isConfigured { self = .rule }
        else if event.severityStatus == .warning { self = .warning }
        else { self = .routine }
    }

    /// The word beside the time. Routine activity carries none: most of a
    /// day is routine, and a word on every row is noise.
    var word: String? {
        switch self {
        case .alert: "Alert"
        case .warning: "Warning"
        case .rule: "Your rule"
        case .experimental: "Experimental"
        case .routine: nil
        }
    }

    var tint: Color {
        switch self {
        case .alert: SD.Colors.danger
        case .warning: SD.Colors.warning
        case .rule: SD.Colors.accent
        case .routine, .experimental: SD.Colors.textSecondary
        }
    }

    var wash: Color {
        switch self {
        case .alert: SD.Colors.dangerMuted
        case .warning: SD.Colors.warningMuted
        case .rule: SD.Colors.accentMuted
        case .routine, .experimental: SD.Colors.surfaceRaised
        }
    }

    /// Counts in the history's "Alerts" filter and the day's alert count.
    var isAlert: Bool { self == .alert || self == .rule }
}

/// Plain words for an event, for the row and the detail's header. The
/// device's raw signal line ("risk_score 0.46 + phone_visible") is technical
/// evidence and stays behind the detail's disclosure; this is what a person
/// reads first.
enum EventWords {
    static func symbol(_ event: EventItem) -> String {
        event.isExperimental ? "flask" : symbol(type: event.type)
    }

    static func symbol(type: String) -> String {
        let base = (type.split(separator: ":").first.map(String.init) ?? type).lowercased()
        switch base {
        case "drowsiness": return "moon.zzz.fill"
        case "phone_use": return "iphone"
        case "distraction", "eyes_down", "eyes_up": return "eye.fill"
        case "attention_lost", "face_not_visible": return "person.crop.circle.badge.questionmark"
        case "person_entered": return "figure.walk.arrival"
        case "person_exited": return "figure.walk.departure"
        case "crying": return "waveform"
        default: break
        }
        if base.hasPrefix("zone") || base == "safe_zone_exit" { return "square.dashed.inset.filled" }
        return EventCategory(type: type).symbol
    }

    /// One sentence about what happened, in plain words.
    static func summary(_ event: EventItem) -> String {
        if event.isExperimental {
            return "An experimental signal, recorded to evaluate it. Never an alert."
        }
        // A configured rule's signals are the rule's own description: a
        // sentence the owner wrote (or approved), not a token line.
        if event.isConfigured, let words = event.signals?.trimmingCharacters(in: .whitespaces), !words.isEmpty {
            return words.prefix(1).uppercased() + words.dropFirst()
        }
        if let meaning = event.meaning { return meaning }
        let parts = event.type.split(separator: ":", maxSplits: 1).map(String.init)
        let base = (parts.first ?? event.type).lowercased()
        let area = parts.count > 1 ? parts[1].replacingOccurrences(of: "_", with: " ") : nil
        switch base {
        case "person_entered": return "Someone came into view"
        case "person_exited": return "Someone left the view"
        case "person_absent": return "No one was in view"
        case "person_lingering", "zone_dwell": return area.map { "Someone stayed in the \($0) area" }
            ?? "Someone stayed in view for a while"
        case "zone_violation", "zone_entered", "zone_occupied": return area.map { "Someone entered the \($0) area" }
            ?? "Someone entered a watched area"
        case "safe_zone_exit", "zone_exited": return area.map { "Someone left the \($0) area" }
            ?? "Someone left a safe area"
        case "preset_changed": return "The monitoring mode changed"
        case "crying": return "The camera heard crying"
        default: break
        }
        switch EventCategory(type: event.type) {
        case .falls: return "A possible fall was seen"
        case .people: return "Someone was seen by the camera"
        case .motion: return "Movement was seen"
        case .driving: return "The driver needed attention"
        case .baby: return "Something changed near the baby"
        case .device: return "A change on the device"
        case .other: return "The camera recorded an event"
        }
    }

    /// "Today, 6:50 PM", "Yesterday, 9:12 AM", "Mon 9 Dec, 9:12 AM".
    static func when(_ date: Date, now: Date = .now) -> String {
        let calendar = Calendar.current
        let time = date.formatted(date: .omitted, time: .shortened)
        if calendar.isDateInToday(date) { return "Today, \(time)" }
        if calendar.isDateInYesterday(date) { return "Yesterday, \(time)" }
        let day = date.formatted(.dateTime.weekday(.abbreviated).day().month(.abbreviated))
        return "\(day), \(time)"
    }
}

/// The device's recorded confidence in plain words, shown ONCE per event
/// (it was shown three times: 0.74, "74%", "Confidence — 74%"). It is how
/// sure the device was that the condition held -- for a measured condition
/// not a detector's score (jupiter/explain.py) -- so the words say "sure",
/// never "accuracy".
enum ConfidenceWords {
    static func phrase(_ confidence: Double) -> String {
        switch confidence {
        case 0.85...: "Very sure"
        case 0.65..<0.85: "Fairly sure"
        case 0.45..<0.65: "Somewhat sure"
        default: "Not very sure"
        }
    }

    static func percent(_ confidence: Double) -> String {
        "\(Int((min(max(confidence, 0), 1) * 100).rounded()))%"
    }

    /// "Very sure · 95%".
    static func text(_ confidence: Double) -> String { "\(phrase(confidence)) · \(percent(confidence))" }
}

/// Splits the server's explanation facts (jupiter/explain.py facts_from_event)
/// into what the camera saw (shown) and the record's own numbers (behind the
/// disclosure). Confidence and duration are shown elsewhere on the sheet, once.
enum ExplanationFacts {
    static let technicalLabels: Set<String> = ["Confidence", "Model", "Experimental observation", "Held for"]

    static func observations(_ facts: [ExplanationFact]) -> [ExplanationFact] {
        facts.filter { !technicalLabels.contains($0.label) && !$0.label.lowercased().contains("score") }
    }

    static func technical(_ facts: [ExplanationFact]) -> [ExplanationFact] {
        facts.filter { $0.label == "Model" }
    }
}

// MARK: - Event icon tile

/// The event's picture. The backend never receives frames (privacy by
/// design), so there is no photo to show: a tile with the kind's symbol,
/// coloured by importance, instead of an invented thumbnail.
struct EventIconTile: View {
    let event: EventItem
    var size: CGFloat = 40

    var body: some View {
        let importance = EventImportance(event)
        let shape = RoundedRectangle(cornerRadius: size * 0.3, style: .continuous)
        Image(systemName: EventWords.symbol(event))
            .sdScaledFont(size * 0.42, relativeTo: .body, weight: .semibold)
            // The glyph sits in a fixed tile: past Large it would overflow it.
            .dynamicTypeSize(...DynamicTypeSize.large)
            .foregroundStyle(importance == .routine || importance == .experimental
                             ? SD.Colors.textSecondary : importance.tint)
            .frame(width: size, height: size)
            .background(shape.fill(importance.wash))
            .overlay {
                if importance == .experimental {
                    shape.strokeBorder(SD.Colors.borderStrong, style: StrokeStyle(lineWidth: 1, dash: [3, 3]))
                }
            }
            .accessibilityHidden(true)
    }
}

// MARK: - Filter chip

/// One option of a horizontal filter: a quiet capsule, accent-filled when
/// chosen. 44 pt to touch.
struct SDFilterChip: View {
    let title: String
    var symbol: String?
    var count: Int?
    let selected: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                if let symbol {
                    Image(systemName: symbol)
                        .sdScaledFont(12, relativeTo: .caption, weight: .semibold)
                        .accessibilityHidden(true)
                }
                Text(title)
                    .font(SD.Typography.label.weight(.semibold))
                    .fixedSize()
                if let count {
                    Text("\(count)")
                        .font(SD.Typography.caption.monospacedDigit().weight(.semibold))
                        .foregroundStyle(selected ? SD.Colors.textOnAccent.opacity(0.85) : SD.Colors.textTertiary)
                        .fixedSize()
                }
            }
            .foregroundStyle(selected ? SD.Colors.textOnAccent : SD.Colors.textPrimary)
            .padding(.horizontal, SD.Space.md - 2)
            .padding(.vertical, SD.Space.xs)
            .background(Capsule().fill(selected ? SD.Colors.accent : SD.Colors.surface))
            .overlay(Capsule().strokeBorder(selected ? Color.clear : SD.Colors.border, lineWidth: 1))
            .frame(minHeight: 44)
            .contentShape(Capsule())
        }
        .buttonStyle(SDPressStyle(scale: 0.96))
        .accessibilityLabel(count.map { "\(title), \($0)" } ?? title)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

// MARK: - A day's activity across 24 hours

/// The shape of a day: one column per hour, its height the number of events
/// that hour, the alert share drawn in the alert colour on top of it. One
/// control: a tap opens the newest event of the hour under the finger.
struct HourActivityStrip: View {
    /// 24 counts, midnight first.
    let counts: [Int]
    /// 24 alert counts (a subset of `counts`).
    let alerts: [Int]
    var height: CGFloat = 56
    var onSelectHour: ((Int) -> Void)?

    var body: some View {
        let most = max(counts.max() ?? 0, 1)
        VStack(spacing: SD.Space.xs) {
            GeometryReader { proxy in
                let slot = proxy.size.width / 24
                HStack(alignment: .bottom, spacing: 0) {
                    ForEach(0..<24, id: \.self) { hour in
                        let total = counts[safe: hour] ?? 0
                        let alert = min(alerts[safe: hour] ?? 0, total)
                        let h = total == 0 ? 3 : max(6, proxy.size.height * CGFloat(total) / CGFloat(most))
                        VStack(spacing: 0) {
                            Spacer(minLength: 0)
                            ZStack(alignment: .bottom) {
                                RoundedRectangle(cornerRadius: 2, style: .continuous)
                                    .fill(total == 0 ? SD.Colors.border : SD.Colors.accent.opacity(0.35))
                                    .frame(height: h)
                                if alert > 0 {
                                    RoundedRectangle(cornerRadius: 2, style: .continuous)
                                        .fill(SD.Colors.danger)
                                        .frame(height: max(4, h * CGFloat(alert) / CGFloat(max(total, 1))))
                                }
                            }
                        }
                        .padding(.horizontal, max(1, slot * 0.18))
                        .frame(width: slot)
                    }
                }
                .contentShape(Rectangle())
                .onTapGesture { location in
                    guard let onSelectHour, slot > 0 else { return }
                    onSelectHour(min(23, max(0, Int(location.x / slot))))
                }
            }
            .frame(height: height)
            HStack {
                ForEach(Array(["12 AM", "6 AM", "12 PM", "6 PM", ""].enumerated()), id: \.offset) { index, label in
                    Text(label)
                        .font(SD.Typography.caption2Mono)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .lineLimit(1)
                    if index < 4 { Spacer(minLength: 0) }
                }
            }
            // A scale, not reading text (the strip speaks its own summary):
            // capped, so four labels always fit across the card.
            .dynamicTypeSize(...DynamicTypeSize.large)
            .accessibilityHidden(true)
        }
    }
}

extension Array {
    subscript(safe index: Int) -> Element? { indices.contains(index) ? self[index] : nil }
}

// MARK: - Grouped list rows

/// The background of one row in an inset-grouped list: white, with the
/// group's outer corners rounded. Per row, so a long day stays lazy.
struct SDGroupedRowBackground: View {
    let isFirst: Bool
    let isLast: Bool

    var body: some View {
        UnevenRoundedRectangle(
            topLeadingRadius: isFirst ? SD.Radius.lg : 0, bottomLeadingRadius: isLast ? SD.Radius.lg : 0,
            bottomTrailingRadius: isLast ? SD.Radius.lg : 0, topTrailingRadius: isFirst ? SD.Radius.lg : 0,
            style: .continuous)
            .fill(SD.Colors.surface)
    }
}

/// A label over a value with a leading symbol: one fact in a summary card.
struct SDFactRow: View {
    let symbol: String
    let label: String
    let value: String
    var detail: String?
    var tint: Color = SD.Colors.textSecondary
    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        HStack(alignment: .top, spacing: SD.Space.sm) {
            // The words take the full width at accessibility sizes.
            if !typeSize.isAccessibilitySize {
                Image(systemName: symbol)
                    .sdScaledFont(15, relativeTo: .body, weight: .medium)
                    .foregroundStyle(tint)
                    .frame(width: 24, alignment: .center)
                    .padding(.top, 2)
                    .accessibilityHidden(true)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(label)
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
                Text(value)
                    .font(SD.Typography.body)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                if let detail {
                    Text(detail)
                        .font(SD.Typography.callout)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 0)
        }
        .padding(.vertical, SD.Space.xs)
        .accessibilityElement(children: .combine)
    }
}

/// A section that folds open: a 44 pt header row with a chevron, the content
/// under it. Technical evidence lives behind one of these.
struct SDDisclosure<Content: View>: View {
    let title: String
    var subtitle: String?
    var identifier: String?
    @Binding var expanded: Bool
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                sdWithAnimation(SD.Motion.standard) { expanded.toggle() }
            } label: {
                HStack(spacing: SD.Space.sm) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(title)
                            .font(SD.Typography.label.weight(.semibold))
                            .foregroundStyle(SD.Colors.textPrimary)
                            .fixedSize(horizontal: false, vertical: true)
                        if let subtitle {
                            Text(subtitle)
                                .font(SD.Typography.caption)
                                .foregroundStyle(SD.Colors.textTertiary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    Spacer(minLength: SD.Space.xs)
                    Image(systemName: "chevron.down")
                        .sdScaledFont(13, relativeTo: .footnote, weight: .semibold)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .rotationEffect(.degrees(expanded ? 180 : 0))
                        .accessibilityHidden(true)
                }
                .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(SDUndimmedButtonStyle())
            .accessibilityValue(expanded ? "Expanded" : "Collapsed")
            .accessibilityHint(expanded ? "Hides the details" : "Shows the details")
            .accessibilityIdentifier(identifier ?? "")
            if expanded {
                content
                    .padding(.top, SD.Space.xs)
                    .transition(.opacity)
            }
        }
    }
}

// MARK: - Camera controls

/// A round control under the full-screen camera, with its word beneath it,
/// like the controls of the Camera app: 56 pt glass, 44 pt and more to touch.
struct MediaControlButton: View {
    let symbol: String
    let title: String
    var selected = false
    var identifier: String
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            VStack(spacing: 6) {
                Image(systemName: symbol)
                    .sdScaledFont(19, relativeTo: .body, weight: .semibold)
                    .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                    .foregroundStyle(selected ? SD.Colors.textOnAccent : SD.Colors.textPrimary)
                    .frame(width: 56, height: 56)
                    .background(Circle().fill(selected ? SD.Colors.accent : Color.clear))
                    .sdFloatingSurface(Circle(), shadow: false)
                Text(title)
                    .font(SD.Typography.caption.weight(.semibold))
                    .foregroundStyle(SD.Colors.textPrimary)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
                    .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
            }
            .frame(minWidth: 72)
            .contentShape(Rectangle())
        }
        .buttonStyle(SDPressStyle(scale: 0.94))
        .accessibilityLabel(title)
        .accessibilityAddTraits(selected ? .isSelected : [])
        .accessibilityIdentifier(identifier)
    }
}

/// The share sheet for a snapshot. The system sheet, minus "Save Image":
/// adding to Photos needs a photo-library permission this app does not ask
/// for, so the snapshot is shared (Messages, Mail, AirDrop, Files) instead.
struct SnapshotShareSheet: UIViewControllerRepresentable {
    let image: UIImage
    let caption: String

    func makeUIViewController(context: Context) -> UIActivityViewController {
        let controller = UIActivityViewController(activityItems: [image, caption], applicationActivities: nil)
        controller.excludedActivityTypes = [.saveToCameraRoll, .assignToContact]
        return controller
    }

    func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}

/// One frame taken from the camera on screen, to share.
struct CameraSnapshot: Identifiable {
    let id = UUID()
    let image: UIImage
    /// The camera's name, and when the frame was taken.
    let title: String
    let taken: Date
    /// The words shared with the picture.
    let caption: String
    /// The frame came from the demo's simulated scene, not a camera.
    let simulated: Bool
}
