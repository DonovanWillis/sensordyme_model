import SwiftUI
import UIKit

// MARK: - Account, onboarding and assistant components
//
// The shared pieces of the account-side screens (Settings and its pages, Shop,
// sign-in, device setup, Ask Jupiter), built only from the SD tokens in
// Theme.swift so they follow Light, Dark and Increase Contrast with the rest
// of the app. Nothing here holds state about a device or an account: these
// views only draw what their screen hands them.
//
// The language is the same everywhere it appears: a white card on the warm
// page for a group of related things, a small tinted tile for a row's symbol,
// sentence-case headings, one blue action per screen, and status said in a
// word as well as a colour.

// MARK: Tone

/// What a tile, notice or hero means. Colour is never the only carrier: every
/// use also has a word and a symbol.
enum DSTone {
    case accent, neutral, success, warning, danger, brand

    var tint: Color {
        switch self {
        case .accent: SD.Colors.accent
        case .neutral: SD.Colors.textSecondary
        case .success: SD.Colors.success
        case .warning: SD.Colors.warning
        case .danger: SD.Colors.danger
        case .brand: SD.Colors.signal
        }
    }

    var wash: Color {
        switch self {
        case .accent: SD.Colors.accentMuted
        case .neutral: SD.Colors.surfaceRaised
        case .success: SD.Colors.successMuted
        case .warning: SD.Colors.warningMuted
        case .danger: SD.Colors.dangerMuted
        case .brand: SD.Colors.signal.opacity(0.12)
        }
    }
}

// MARK: Icon tile

/// A row's symbol on a small tinted tile, Settings-style but quiet: a wash of
/// the tone, the symbol in the tone. Decorative (the row's title says it).
struct DSIconTile: View {
    let symbol: String
    var tone: DSTone = .accent
    var size: CGFloat = 30

    var body: some View {
        Image(systemName: symbol)
            .sdScaledFont(size * 0.47, relativeTo: .subheadline, weight: .semibold)
            // Drawn in a fixed tile: past XXXL the glyph would overflow it.
            .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
            .foregroundStyle(tone.tint)
            .frame(width: size, height: size)
            .background(
                RoundedRectangle(cornerRadius: size * 0.28, style: .continuous)
                    .fill(tone.wash)
            )
            .accessibilityHidden(true)
    }
}

// MARK: Grouped card

/// Related rows on one white card, with an optional heading above and a short
/// note below. The page is open space; the card is the group.
struct DSGroup<Content: View>: View {
    var title: String?
    var footer: String?
    @ViewBuilder var content: Content

    init(_ title: String? = nil, footer: String? = nil, @ViewBuilder content: () -> Content) {
        self.title = title
        self.footer = footer
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: SD.Space.xs) {
            if let title {
                Text(title)
                    .font(SD.Typography.headline)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, SD.Space.xxs)
                    .accessibilityAddTraits(.isHeader)
            }
            VStack(alignment: .leading, spacing: 0) {
                content
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .clipShape(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous))
            .background(DSCardBackground(lift: 0.8))
            if let footer {
                Text(footer)
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, SD.Space.xxs)
                    .padding(.top, 2)
            }
        }
    }
}

/// The white card itself: surface, hairline and, with `lift`, its shadow.
/// The shadow belongs to the shape only: `sdElevation` on a whole card also
/// shadows every glyph in it, a grey halo that lowered the measured contrast
/// of its text (seen in the accessibility audit). No lift for a card inside a
/// card, so it does not lift twice.
struct DSCardBackground: View {
    var radius: CGFloat = SD.Radius.lg
    var lift: CGFloat = 0

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        if lift > 0 {
            card(shape).sdElevation(lift)
        } else {
            card(shape)
        }
    }

    private func card(_ shape: RoundedRectangle) -> some View {
        shape
            .fill(SD.Colors.surface)
            .overlay(shape.strokeBorder(SD.Colors.border.opacity(0.8), lineWidth: 0.5))
    }
}

extension View {
    /// Content on a white card with the standard padding, hairline and lift.
    func dsCard(padding: CGFloat = SD.Space.md, radius: CGFloat = SD.Radius.lg) -> some View {
        self
            .padding(padding)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(DSCardBackground(radius: radius, lift: 0.8))
    }
}

// MARK: Rows

/// One row in a DSGroup: tile, title, an optional line under it, an optional
/// value at the trailing edge, and what tapping does (chevron: opens a page;
/// external: leaves the app).
struct DSRow: View {
    enum Accessory { case none, chevron, external }

    let symbol: String?
    var tone: DSTone = .accent
    let title: String
    var subtitle: String?
    var value: String?
    var accessory: Accessory = .chevron
    var titleColor: Color = SD.Colors.textPrimary

    init(_ title: String, symbol: String? = nil, tone: DSTone = .accent, subtitle: String? = nil,
         value: String? = nil, accessory: Accessory = .chevron, titleColor: Color = SD.Colors.textPrimary) {
        self.title = title
        self.symbol = symbol
        self.tone = tone
        self.subtitle = subtitle
        self.value = value
        self.accessory = accessory
        self.titleColor = titleColor
    }

    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        HStack(alignment: .center, spacing: SD.Space.sm) {
            if let symbol { DSIconTile(symbol: symbol, tone: tone) }
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(SD.Typography.body)
                    .foregroundStyle(titleColor)
                    .fixedSize(horizontal: false, vertical: true)
                if let subtitle {
                    Text(subtitle)
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                // At accessibility sizes the value goes under the title: beside
                // it, both were squeezed to a word a line.
                if let value, typeSize.isAccessibilitySize {
                    Text(value)
                        .font(SD.Typography.callout)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .multilineTextAlignment(.leading)
            Spacer(minLength: SD.Space.xs)
            if let value, !typeSize.isAccessibilitySize {
                Text(value)
                    .font(SD.Typography.callout)
                    .foregroundStyle(SD.Colors.textSecondary)
                    .multilineTextAlignment(.trailing)
            }
            switch accessory {
            case .none: EmptyView()
            case .chevron:
                Image(systemName: "chevron.right")
                    .sdScaledFont(13, relativeTo: .footnote, weight: .semibold)
                    .foregroundStyle(SD.Colors.textDisabled)
                    .accessibilityHidden(true)
            case .external:
                Image(systemName: "arrow.up.right")
                    .sdScaledFont(12, relativeTo: .footnote, weight: .semibold)
                    .foregroundStyle(SD.Colors.textDisabled)
                    .accessibilityHidden(true)
            }
        }
        .padding(.horizontal, SD.Space.md)
        .padding(.vertical, SD.Space.sm)
        .frame(maxWidth: .infinity, minHeight: 56, alignment: .leading)
        .contentShape(Rectangle())
        .accessibilityElement(children: .combine)
    }
}

/// A row that is itself the control: the whole row is the target and it
/// highlights at once on press.
struct DSRowButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .background(configuration.isPressed ? SD.Colors.surfaceRaised : Color.clear)
            .contentShape(Rectangle())
            .sdAnimation(configuration.isPressed ? nil : SD.Motion.feedback, value: configuration.isPressed)
    }
}

/// A switch row: tile, title, line under it, the switch.
struct DSToggleRow: View {
    let title: String
    var symbol: String?
    var tone: DSTone = .accent
    var subtitle: String?
    @Binding var isOn: Bool

    var body: some View {
        Toggle(isOn: $isOn) {
            HStack(spacing: SD.Space.sm) {
                if let symbol { DSIconTile(symbol: symbol, tone: tone) }
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(SD.Typography.body)
                        .foregroundStyle(SD.Colors.textPrimary)
                        .fixedSize(horizontal: false, vertical: true)
                    if let subtitle {
                        Text(subtitle)
                            .font(SD.Typography.caption)
                            .foregroundStyle(SD.Colors.textTertiary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        }
        .sdSwitchTint()
        .padding(.horizontal, SD.Space.md)
        .padding(.vertical, SD.Space.sm)
        .frame(minHeight: 56)
    }
}

/// The hairline between rows, starting after the tile.
struct DSRowDivider: View {
    var inset: CGFloat = SD.Space.md + 30 + SD.Space.sm

    var body: some View {
        Rectangle()
            .fill(SD.Colors.border)
            .frame(height: 0.5)
            .padding(.leading, inset)
            .accessibilityHidden(true)
    }
}

// MARK: Notices

/// A short message on a tinted wash: what happened or what to know, in words,
/// with its symbol. One treatment for info, success, warning and error.
struct DSNotice: View {
    var tone: DSTone = .accent
    var symbol: String
    var title: String?
    var message: String

    init(_ message: String, title: String? = nil, symbol: String = "info.circle.fill", tone: DSTone = .accent) {
        self.message = message
        self.title = title
        self.symbol = symbol
        self.tone = tone
    }

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: SD.Space.sm) {
            Image(systemName: symbol)
                .sdScaledFont(15, relativeTo: .callout, weight: .semibold)
                .foregroundStyle(tone.tint)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                if let title {
                    Text(title)
                        .font(SD.Typography.label.weight(.semibold))
                        .foregroundStyle(tone == .neutral || tone == .accent ? SD.Colors.textPrimary : tone.tint)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Text(message)
                    .font(SD.Typography.callout)
                    .foregroundStyle(title == nil && tone != .accent && tone != .neutral ? tone.tint : SD.Colors.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(SD.Space.sm + 2)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: SD.Radius.md, style: .continuous)
                .fill(tone.wash)
        )
        .accessibilityElement(children: .combine)
    }
}

// MARK: Hero

/// The top of a step or page: the state as a symbol in a soft circle, a
/// title and one or two lines of why. Calm: no motion except the spinner of a
/// step that is really in flight.
struct DSHero: View {
    let symbol: String
    var tone: DSTone = .accent
    let title: String
    var detail: String?
    var working = false
    var alignment: HorizontalAlignment = .leading
    var titleIdentifier: String?

    var body: some View {
        VStack(alignment: alignment, spacing: SD.Space.md) {
            ZStack {
                Circle()
                    .fill(tone.wash)
                    .frame(width: 64, height: 64)
                Image(systemName: symbol)
                    .sdScaledFont(26, relativeTo: .title2, weight: .medium)
                    .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                    .foregroundStyle(tone.tint)
                if working {
                    Circle()
                        .strokeBorder(tone.tint.opacity(0.18), lineWidth: 2)
                        .frame(width: 64, height: 64)
                }
            }
            .accessibilityHidden(true)
            VStack(alignment: alignment, spacing: SD.Space.xs) {
                titleText
                if let detail {
                    Text(detail)
                        .font(SD.Typography.body)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .multilineTextAlignment(alignment == .center ? .center : .leading)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: alignment == .center ? .center : .leading)
    }

    @ViewBuilder private var titleText: some View {
        let text = Text(title)
            .sdScaledFont(26, relativeTo: .title, weight: .semibold)
            .foregroundStyle(SD.Colors.textPrimary)
            .multilineTextAlignment(alignment == .center ? .center : .leading)
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityAddTraits(.isHeader)
        if let titleIdentifier {
            text.accessibilityIdentifier(titleIdentifier)
        } else {
            text
        }
    }
}

// MARK: Setup progress

/// Where setup is, at a glance: one segment per step, filled as the device
/// reports each one, with the step in words. From the same `SetupStep` list
/// as the checklist, so the two can never disagree; nothing moves on a timer.
struct DSStepTrack: View {
    let steps: [SetupStep]

    private var currentIndex: Int? {
        steps.firstIndex { $0.status == .active || $0.status == .failed }
    }

    private var allDone: Bool { !steps.isEmpty && steps.allSatisfy { $0.status == .done } }

    private var caption: String {
        if allDone { return "All steps done" }
        guard let index = currentIndex else {
            let done = steps.filter { $0.status == .done }.count
            return "Step \(min(done + 1, steps.count)) of \(steps.count)"
        }
        return "Step \(index + 1) of \(steps.count)"
    }

    private var currentTitle: String? {
        if allDone { return nil }
        if let index = currentIndex { return steps[index].title }
        return steps.first { $0.status == .pending }?.title
    }

    var body: some View {
        VStack(alignment: .leading, spacing: SD.Space.xs) {
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .firstTextBaseline) {
                    captionText
                    Spacer(minLength: SD.Space.sm)
                    titleText
                }
                VStack(alignment: .leading, spacing: 2) {
                    captionText
                    titleText
                }
            }
            HStack(spacing: 4) {
                ForEach(steps) { step in
                    Capsule()
                        .fill(fill(step.status))
                        .frame(height: 4)
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel([caption, currentTitle].compactMap { $0 }.joined(separator: ", "))
        .accessibilityIdentifier("setup.track")
    }

    private var captionText: some View {
        Text(caption)
            .font(SD.Typography.caption.weight(.semibold).monospacedDigit())
            .foregroundStyle(SD.Colors.textTertiary)
    }

    @ViewBuilder private var titleText: some View {
        if let currentTitle {
            Text(currentTitle)
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func fill(_ status: SetupStep.Status) -> Color {
        switch status {
        case .done: SD.Colors.accent
        case .active: SD.Colors.accent.opacity(0.45)
        case .failed: SD.Colors.danger
        case .pending: SD.Colors.borderStrong
        }
    }
}

/// The full checklist: each step on a spine, with what the device reported
/// under the one that is happening. Blue ticks, not green: each tick is a step
/// the device reported, and green is kept for "the device is working".
struct DSSetupChecklist: View {
    let steps: [SetupStep]

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(Array(steps.enumerated()), id: \.element.id) { index, step in
                row(step, isLast: index == steps.count - 1)
            }
        }
        .sdAnimation(SD.Motion.standard, value: steps)
    }

    private func row(_ step: SetupStep, isLast: Bool) -> some View {
        HStack(alignment: .top, spacing: SD.Space.sm) {
            VStack(spacing: 0) {
                marker(step.status)
                    .frame(width: 22, height: 22)
                if !isLast {
                    Rectangle()
                        .fill(step.status == .done ? SD.Colors.accent.opacity(0.35) : SD.Colors.border)
                        .frame(width: 1.5)
                        .frame(minHeight: 12, maxHeight: .infinity)
                }
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(step.title)
                    .font(step.status == .active ? SD.Typography.label.weight(.semibold) : SD.Typography.callout)
                    .foregroundStyle(colour(step.status))
                    .fixedSize(horizontal: false, vertical: true)
                if let detail = step.detail, step.status != .pending {
                    Text(detail)
                        .font(SD.Typography.caption)
                        .foregroundStyle(step.status == .failed ? SD.Colors.danger : SD.Colors.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(.top, 1)
            .padding(.bottom, isLast ? 0 : SD.Space.sm)
            Spacer(minLength: 0)
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel("\(step.title), \(step.status.spokenDescription)")
    }

    @ViewBuilder private func marker(_ status: SetupStep.Status) -> some View {
        switch status {
        case .done:
            Image(systemName: "checkmark")
                .sdScaledFont(10, relativeTo: .caption, weight: .bold)
                .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                .foregroundStyle(SD.Colors.textOnAccent)
                .frame(width: 20, height: 20)
                .background(Circle().fill(SD.Colors.accent))
        case .active:
            ProgressView().controlSize(.small).tint(SD.Colors.accent)
        case .pending:
            Circle()
                .strokeBorder(SD.Colors.borderStrong, lineWidth: 1.5)
                .frame(width: 14, height: 14)
        case .failed:
            Image(systemName: "exclamationmark")
                .sdScaledFont(10, relativeTo: .caption, weight: .bold)
                .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                .foregroundStyle(SD.Colors.textOnAccent)
                .frame(width: 20, height: 20)
                .background(Circle().fill(SD.Colors.danger))
        }
    }

    private func colour(_ status: SetupStep.Status) -> Color {
        switch status {
        case .done: SD.Colors.textSecondary
        case .active: SD.Colors.textPrimary
        case .pending: SD.Colors.textTertiary
        case .failed: SD.Colors.danger
        }
    }
}

// MARK: Option cards

/// A choice presented as a card: tile, title, one line, chevron. For the few
/// places a person picks a way forward (sign-in's alternatives, setup's first
/// step), so they read as options and not as a wall of outlined buttons.
struct DSOptionCard: View {
    let symbol: String
    var tone: DSTone = .accent
    let title: String
    var subtitle: String?
    var badge: String?

    var body: some View {
        HStack(spacing: SD.Space.md) {
            DSIconTile(symbol: symbol, tone: tone, size: 44)
            VStack(alignment: .leading, spacing: 3) {
                if let badge {
                    Text(badge)
                        .font(SD.Typography.caption.weight(.semibold))
                        .foregroundStyle(SD.Colors.accent)
                }
                Text(title)
                    .font(SD.Typography.headline)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                if let subtitle {
                    // Callout, not caption: these choices are read, not skimmed,
                    // and 12 pt grey over the card measured below the
                    // accessibility audit's contrast threshold on sign-in.
                    Text(subtitle)
                        .font(SD.Typography.callout)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .multilineTextAlignment(.leading)
            Spacer(minLength: 0)
            Image(systemName: "chevron.right")
                .sdScaledFont(13, relativeTo: .footnote, weight: .semibold)
                .foregroundStyle(SD.Colors.textDisabled)
                .accessibilityHidden(true)
        }
        .dsCard()
        .contentShape(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous))
        .accessibilityElement(children: .combine)
    }
}

// MARK: Appearance

/// Light, Dark or Match iPhone as three tiles, each with its symbol; the
/// chosen one is outlined in blue and said as selected.
struct DSAppearancePicker: View {
    @Binding var selection: SD.Appearance
    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        let layout = typeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(spacing: SD.Space.xs))
            : AnyLayout(HStackLayout(spacing: SD.Space.xs))
        layout {
            ForEach(SD.Appearance.allCases) { option in
                Button {
                    sdWithAnimation(SD.Motion.standard) { selection = option }
                } label: {
                    VStack(spacing: SD.Space.xs) {
                        Image(systemName: option.icon)
                            .sdScaledFont(18, relativeTo: .title3, weight: .medium)
                            .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                            .foregroundStyle(selection == option ? SD.Colors.accent : SD.Colors.textSecondary)
                            .frame(height: 24)
                        Text(option.title)
                            .font(SD.Typography.caption.weight(.semibold))
                            .foregroundStyle(selection == option ? SD.Colors.textPrimary : SD.Colors.textSecondary)
                            .multilineTextAlignment(.center)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .frame(maxWidth: .infinity, minHeight: 72)
                    .padding(.vertical, SD.Space.xs)
                    .background(
                        RoundedRectangle(cornerRadius: SD.Radius.md, style: .continuous)
                            .fill(selection == option ? SD.Colors.accentMuted : SD.Colors.surfaceRaised)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: SD.Radius.md, style: .continuous)
                            .strokeBorder(selection == option ? SD.Colors.accent : Color.clear, lineWidth: 1.5)
                    )
                    .contentShape(RoundedRectangle(cornerRadius: SD.Radius.md, style: .continuous))
                }
                .buttonStyle(SDPressStyle(scale: 0.97))
                .accessibilityLabel(option.title)
                .accessibilityAddTraits(selection == option ? .isSelected : [])
                .accessibilityIdentifier("settings.appearance.\(option.rawValue)")
            }
        }
    }
}

// MARK: Quantity

/// − n + on a capsule, each key 44 pt to touch. VoiceOver gets a real
/// adjustable stepper.
struct DSQuantityStepper: View {
    @Binding var value: Int
    var range: ClosedRange<Int>
    var label = "Quantity"

    var body: some View {
        HStack(spacing: 0) {
            key("minus", enabled: value > range.lowerBound) { value -= 1 }
            Text("\(value)")
                .font(SD.Typography.headline.monospacedDigit())
                .foregroundStyle(SD.Colors.textPrimary)
                .frame(minWidth: 32)
                .contentTransition(.numericText())
            key("plus", enabled: value < range.upperBound) { value += 1 }
        }
        .background(Capsule().fill(SD.Colors.surfaceRaised))
        .sdAnimation(SD.Motion.feedback, value: value)
        .accessibilityRepresentation {
            Stepper(label, value: $value, in: range)
        }
        .accessibilityValue("\(value)")
    }

    private func key(_ symbol: String, enabled: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: symbol)
                .sdScaledFont(14, relativeTo: .subheadline, weight: .semibold)
                .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                .foregroundStyle(enabled ? SD.Colors.textPrimary : SD.Colors.textDisabled)
                .frame(width: 44, height: 44)
                .contentShape(Rectangle())
        }
        .buttonStyle(SDPressStyle(scale: 0.9))
        .disabled(!enabled)
        .accessibilityLabel(symbol == "plus" ? "More" : "Fewer")
    }
}

// MARK: Assistant

/// Jupiter's avatar: the ORYN mark on a soft signal wash. The brand moment on
/// the assistant screens, and nowhere else.
struct DSJupiterAvatar: View {
    var size: CGFloat = 32

    var body: some View {
        OrynMark(height: size * 0.46, color: SD.Colors.signal)
            .frame(width: size, height: size)
            .background(Circle().fill(SD.Colors.signal.opacity(0.12)))
            .accessibilityHidden(true)
    }
}

/// A message in the conversation. The person's words on blue at the trailing
/// edge; Jupiter's on a white card at the leading edge, beside its avatar.
struct DSBubble<Content: View>: View {
    enum Role { case person, jupiter, problem }

    let role: Role
    @ViewBuilder var content: Content

    var body: some View {
        HStack(alignment: .top, spacing: SD.Space.xs) {
            if role == .person { Spacer(minLength: SD.Space.xxl) }
            if role != .person { DSJupiterAvatar(size: 28).padding(.top, 2) }
            content
                .padding(.horizontal, SD.Space.md)
                .padding(.vertical, SD.Space.sm)
                .background(background)
                .foregroundStyle(role == .person ? SD.Colors.textOnAccent : SD.Colors.textPrimary)
            if role != .person { Spacer(minLength: 0) }
        }
        .frame(maxWidth: .infinity, alignment: role == .person ? .trailing : .leading)
    }

    @ViewBuilder private var background: some View {
        let shape = UnevenRoundedRectangle(
            topLeadingRadius: role == .person ? SD.Radius.lg : 6,
            bottomLeadingRadius: SD.Radius.lg,
            bottomTrailingRadius: role == .person ? 6 : SD.Radius.lg,
            topTrailingRadius: SD.Radius.lg,
            style: .continuous
        )
        switch role {
        case .person:
            shape.fill(SD.Colors.accent)
        case .jupiter:
            shape.fill(SD.Colors.surface)
                .overlay(shape.strokeBorder(SD.Colors.border.opacity(0.8), lineWidth: 0.5))
                .sdElevation(0.6)
        case .problem:
            shape.fill(SD.Colors.dangerMuted)
        }
    }
}

/// The conversation's input, pinned above the keyboard: a growing field and a
/// round send key. Purely an input; what a request does is the screen's.
struct DSComposer: View {
    @Binding var text: String
    var placeholder = "Ask Jupiter"
    var busy = false
    var focus: FocusState<Bool>.Binding
    var onSubmit: () -> Void

    private var canSubmit: Bool { !busy && JupiterPrompt.canSubmit(text) }

    var body: some View {
        VStack(alignment: .trailing, spacing: SD.Space.xxs) {
            HStack(alignment: .bottom, spacing: SD.Space.xs) {
                TextField("", text: $text, prompt: orynPrompt(placeholder), axis: .vertical)
                    .lineLimit(1...5)
                    .font(SD.Typography.body)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .tint(SD.Colors.accent)
                    .focused(focus)
                    .submitLabel(.send)
                    .onSubmit(submit)
                    .padding(.vertical, SD.Space.sm)
                    .padding(.leading, SD.Space.md)
                    .accessibilityLabel(placeholder)
                    .accessibilityIdentifier("jupiter.input")
                Group {
                    if busy {
                        ProgressView()
                            .controlSize(.small)
                            .tint(SD.Colors.textSecondary)
                            .frame(width: 44, height: 44)
                            .accessibilityLabel("Jupiter is working")
                    } else {
                        Button(action: submit) {
                            Image(systemName: "arrow.up")
                                .sdScaledFont(15, relativeTo: .subheadline, weight: .bold)
                                .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                                .foregroundStyle(canSubmit ? SD.Colors.textOnAccent : SD.Colors.textDisabled)
                                .frame(width: 34, height: 34)
                                .background(Circle().fill(canSubmit ? SD.Colors.accent : SD.Colors.surfaceRaised))
                                // 34 pt as drawn; 44 pt to touch.
                                .frame(width: 44, height: 44)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(SDPressStyle(scale: 0.9))
                        .disabled(!canSubmit)
                        .accessibilityLabel("Send to Jupiter")
                        .accessibilityIdentifier("jupiter.send")
                    }
                }
                .padding(.trailing, 3)
                .padding(.bottom, 2)
                .sdAnimation(SD.Motion.quick, value: canSubmit)
            }
            .background(
                RoundedRectangle(cornerRadius: 24, style: .continuous)
                    .fill(SD.Colors.surface)
                    .sdElevation(0.6)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 24, style: .continuous)
                    .strokeBorder(focus.wrappedValue ? SD.Colors.borderFocus : SD.Colors.borderStrong, lineWidth: 1)
            )
            .sdAnimation(SD.Motion.gentle, value: focus.wrappedValue)

            if JupiterPrompt.showsCount(text) {
                Text("\(JupiterPrompt.length(text)) / \(JupiterPrompt.maxLength)")
                    .font(SD.Typography.mono)
                    .foregroundStyle(JupiterPrompt.isOverLimit(text) ? SD.Colors.danger : SD.Colors.textTertiary)
                    .padding(.trailing, SD.Space.sm)
            }
        }
    }

    private func submit() {
        guard canSubmit else { return }
        onSubmit()
    }
}

// MARK: Page

extension View {
    /// A scrolling page's standard column: gutter, top and bottom breathing room.
    func dsPageColumn() -> some View {
        self
            .padding(.horizontal, SD.Space.md)
            .padding(.top, SD.Space.xs)
            .padding(.bottom, SD.Space.xxl)
            .frame(maxWidth: 640)
            .frame(maxWidth: .infinity)
    }
}

/// Opens this app's page in the iPhone's Settings (permissions, notifications).
/// The only link into Settings iOS gives an app.
enum DSSystemSettings {
    static func openAppSettings() {
        if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
    }

    static func openNotificationSettings() {
        if let url = URL(string: UIApplication.openNotificationSettingsURLString) { UIApplication.shared.open(url) }
    }
}
