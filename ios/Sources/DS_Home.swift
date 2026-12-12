import SwiftUI

// MARK: - Home components
//
// The pieces the device list and the device home are composed from: a
// sentence-case section title, a card of rows, an action tile, a glyph in a
// soft status wash. All of them are built only from the SD tokens
// (Theme.swift), so they follow the light and dark themes, Increase Contrast
// and Dynamic Type with the rest of the app.

/// The white card the home screens are built from: `SDCard`'s look (surface,
/// hairline, soft lift), with the shadow cast by the card's shape alone.
/// `.shadow` on a whole view shadows every layer in it, so on `SDCard` each
/// line of text carried its own soft halo on the white, which the contrast
/// audit measured as failing (and which read as blurred type).
struct HomeCard<Content: View>: View {
    var padding: CGFloat = SD.Space.md
    @ViewBuilder var content: Content

    var body: some View {
        content
            .padding(padding)
            .frame(maxWidth: .infinity, alignment: .leading)
            .homeCardSurface()
    }
}

extension View {
    /// The card's surface behind this view: white, hairline, the shadow on
    /// the shape only (see `HomeCard`).
    func homeCardSurface(radius: CGFloat = SD.Radius.lg, lift: CGFloat = 1) -> some View {
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        return background {
            shape.fill(SD.Colors.surface)
                .sdElevation(lift)
        }
        .overlay(shape.strokeBorder(SD.Colors.border.opacity(0.7), lineWidth: 0.5))
    }
}

/// A section's title on open space, in sentence case (Apple Home's register
/// rather than a mono eyebrow), with an optional trailing action in the accent.
struct HomeSectionHeader: View {
    let title: String
    var subtitle: String? = nil
    var actionTitle: String? = nil
    var actionIdentifier: String? = nil
    var action: (() -> Void)? = nil

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: SD.Space.sm) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(SD.Typography.readout)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityAddTraits(.isHeader)
                if let subtitle {
                    Text(subtitle)
                        .font(.subheadline)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: SD.Space.xs)
            if let actionTitle, let action {
                Button(actionTitle, action: action)
                    .font(SD.Typography.label.weight(.semibold))
                    .foregroundStyle(SD.Colors.accent)
                    .frame(minWidth: 44, minHeight: 44, alignment: .trailing)
                    .contentShape(Rectangle())
                    .accessibilityIdentifier(actionIdentifier ?? "")
            }
        }
    }
}

/// A symbol in a soft, round wash: the one way a status or a row's subject is
/// marked on the home screens. The wash is the status's muted colour, so a
/// glyph never needs a border.
struct HomeGlyph: View {
    let symbol: String
    var tint: Color = SD.Colors.accent
    var wash: Color = SD.Colors.accentMuted
    var size: CGFloat = 40
    var squircle = false

    @ScaledMetric(relativeTo: .body) private var scale: CGFloat = 1

    var body: some View {
        // Capped like the symbol (XXXL is about 1.35x): past it the circle holds.
        let side = size * min(scale, 1.4)
        Image(systemName: symbol)
            .sdScaledFont(size * 0.42, relativeTo: .body, weight: .semibold)
            .symbolRenderingMode(.monochrome)
            .foregroundStyle(tint)
            .frame(width: side, height: side)
            .background {
                if squircle {
                    RoundedRectangle(cornerRadius: SD.Radius.md, style: .continuous).fill(wash)
                } else {
                    Circle().fill(wash)
                }
            }
            // Grows with the reader's text size up to XXXL, then holds: the
            // words beside it carry the larger sizes.
            .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
            .accessibilityHidden(true)
    }
}

/// A quick action on the device home: a glyph over a short word, on a white
/// card. A row of these replaces the old grey instrument keys.
struct HomeActionTile: View {
    let icon: String
    let title: String
    var tint: Color = SD.Colors.accent
    var wash: Color = SD.Colors.accentMuted
    /// A small marker in the corner: something here wants attention.
    var attention = false

    var body: some View {
        VStack(spacing: SD.Space.xs) {
            // No wash behind the glyph on a tile: the accessibility audit
            // measured the tile against the pale circle, not the card, and
            // reported every key as failing contrast.
            HomeGlyph(symbol: icon, tint: tint, wash: .clear, size: 40)
                .overlay(alignment: .topTrailing) {
                    if attention {
                        Circle()
                            .fill(SD.Colors.danger)
                            .frame(width: 10, height: 10)
                            .overlay(Circle().strokeBorder(SD.Colors.surface, lineWidth: 2))
                            .offset(x: 2, y: -2)
                    }
                }
            Text(title)
                .font(SD.Typography.caption.weight(.semibold))
                .foregroundStyle(SD.Colors.textPrimary)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.vertical, SD.Space.sm)
        .padding(.horizontal, SD.Space.xxs)
        .frame(maxWidth: .infinity, minHeight: 88)
        .homeCardSurface(lift: 0.6)
        .contentShape(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous))
    }
}

/// A row in a card of rows: a glyph, a title with an optional line under it,
/// and a trailing value or chevron. The whole row is the target.
struct HomeRow<Trailing: View>: View {
    let icon: String
    var tint: Color = SD.Colors.textSecondary
    var wash: Color = SD.Colors.surfaceRaised
    let title: String
    var detail: String? = nil
    var detailColor: Color = SD.Colors.textSecondary
    @ViewBuilder var trailing: Trailing

    var body: some View {
        HStack(alignment: .center, spacing: SD.Space.sm) {
            HomeGlyph(symbol: icon, tint: tint, wash: wash, size: 32, squircle: true)
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(SD.Typography.body)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .multilineTextAlignment(.leading)
                    .fixedSize(horizontal: false, vertical: true)
                if let detail {
                    Text(detail)
                        .font(SD.Typography.caption)
                        .foregroundStyle(detailColor)
                        .multilineTextAlignment(.leading)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: SD.Space.xs)
            trailing
        }
        .padding(.vertical, SD.Space.sm)
        .frame(minHeight: 52)
        .contentShape(Rectangle())
    }
}

extension HomeRow where Trailing == HomeChevron {
    init(icon: String, tint: Color = SD.Colors.textSecondary, wash: Color = SD.Colors.surfaceRaised,
         title: String, detail: String? = nil, detailColor: Color = SD.Colors.textSecondary) {
        self.init(icon: icon, tint: tint, wash: wash, title: title, detail: detail,
                  detailColor: detailColor) { HomeChevron() }
    }
}

/// The disclosure chevron at the end of a row that opens something.
struct HomeChevron: View {
    var body: some View {
        Image(systemName: "chevron.right")
            .sdScaledFont(13, relativeTo: .footnote, weight: .semibold)
            .foregroundStyle(SD.Colors.textTertiary)
            .accessibilityHidden(true)
    }
}

/// A white card holding rows separated by inset hairlines. Rows bring their
/// own vertical padding; the card brings the horizontal.
struct HomeRowsCard<Content: View>: View {
    @ViewBuilder var content: Content

    var body: some View {
        HomeCard(padding: 0) {
            VStack(alignment: .leading, spacing: 0) {
                content
            }
            .padding(.horizontal, SD.Space.md)
            .padding(.vertical, SD.Space.xxs)
        }
    }
}

/// A label and a value on one line (stacked when they don't fit), for the
/// facts about a device. The value can be selected and copied.
struct HomeFactRow: View {
    let label: String
    let value: String
    var mono = false

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .firstTextBaseline, spacing: SD.Space.sm) {
                labelText
                Spacer(minLength: SD.Space.xs)
                valueText.multilineTextAlignment(.trailing)
            }
            VStack(alignment: .leading, spacing: 2) {
                labelText
                valueText
            }
        }
        .padding(.vertical, SD.Space.xs + 2)
        .accessibilityElement(children: .combine)
    }

    private var labelText: some View {
        Text(label)
            .font(SD.Typography.callout)
            .foregroundStyle(SD.Colors.textSecondary)
            .fixedSize(horizontal: false, vertical: true)
    }

    private var valueText: some View {
        Text(value)
            .font(mono ? SD.Typography.callout.monospaced() : SD.Typography.callout)
            .foregroundStyle(SD.Colors.textPrimary)
            .fixedSize(horizontal: false, vertical: true)
            .textSelection(.enabled)
    }
}

extension InstrumentState.Kind {
    /// The soft wash behind the status glyph, paired with `tint`.
    var wash: Color {
        switch self {
        case .ready: SD.Colors.successMuted
        case .alert, .failed: SD.Colors.dangerMuted
        case .starting, .degraded, .stale: SD.Colors.warningMuted
        case .stopped, .offline, .unknown, .connecting: SD.Colors.surfaceRaised
        }
    }
}

/// The device list with nothing on it: what to do next, and the two ways to
/// bring a camera in. The words keep `state.empty`, so an empty account is
/// recognisable to the journeys as it was.
struct HomeWelcomeCard: View {
    var onAdd: () -> Void
    var onBluetooth: () -> Void

    var body: some View {
        HomeCard(padding: SD.Space.lg) {
            VStack(spacing: SD.Space.md) {
                HomeGlyph(symbol: "video.badge.plus", size: 64)
                    .padding(.top, SD.Space.xs)
                VStack(spacing: SD.Space.xs) {
                    Text("No devices yet")
                        .font(SD.Typography.title)
                        .foregroundStyle(SD.Colors.textPrimary)
                        .multilineTextAlignment(.center)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityAddTraits(.isHeader)
                    Text("Add your SensorDyme with the claim code printed on the card in the box, or connect one over Bluetooth to put it on your Wi-Fi.")
                        .font(SD.Typography.callout)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .multilineTextAlignment(.center)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("state.empty")
                VStack(spacing: SD.Space.xs) {
                    Button(action: onAdd) {
                        Label("Add device", systemImage: "plus")
                    }
                    .buttonStyle(SDButtonStyle(kind: .primary))
                    Button(action: onBluetooth) {
                        Label("Set up over Bluetooth", systemImage: "dot.radiowaves.left.and.right")
                            .foregroundStyle(SD.Colors.accent)
                    }
                    .buttonStyle(SDButtonStyle(kind: .tertiary))
                }
                .padding(.top, SD.Space.xs)
            }
            .frame(maxWidth: .infinity)
        }
    }
}
