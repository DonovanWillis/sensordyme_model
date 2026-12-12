import SwiftUI

// MARK: - Shop: request more devices, track requests.
//
// There is no payment in the app. Placing an order records an ORDER REQUEST on
// the server (POST /v1/orders); nothing is charged and nothing ships until
// someone follows up. The screen says exactly that, next to the button and in
// the order summary, so the storefront never reads as a checkout.

struct ShopView: View {
    @EnvironmentObject private var state: AppState
    @State private var quantity = 1
    @State private var address = ""
    @State private var placing = false
    @State private var placedOrderID: Int?
    @State private var orderHistory: [Order] = []
    /// Placing an order failed. Kept apart from `loadError`: a failed history
    /// refresh must not read as "your order failed".
    @State private var errorMessage: String?
    @State private var loadError: String?
    @State private var hasLoaded = false
    /// The same race as DeviceDetailView/DevicesView: `.task` (on appear),
    /// `.refreshable` (pull-to-refresh), and a successful placeOrder() all
    /// call reloadOrders() independently, with no guarantee their network
    /// responses land in the order they were sent. See LatestRequestGuard's
    /// own docs — found by an explicit sweep of the codebase for this exact
    /// pattern after fixing it on the two screens where it was first reported.
    @State private var reloadGuard = LatestRequestGuard()
    @FocusState private var addressFocused: Bool
    @Environment(\.dynamicTypeSize) private var typeSize

    private let unitPrice = 199

    private var addressReady: Bool {
        address.trimmingCharacters(in: .whitespaces).count >= 10
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: SD.Space.xl) {
                    if state.isDemo { demoNotice }
                    hero
                    highlights
                    orderSection
                    historySection
                }
                .dsPageColumn()
                .sdAnimation(SD.Motion.standard, value: placedOrderID)
                .sdAnimation(SD.Motion.standard, value: errorMessage)
                .sdAnimation(SD.Motion.standard, value: orderHistory.map(\.id))
            }
            .scrollDismissesKeyboard(.interactively)
            .orynScreen()
            .navigationTitle("Shop")
            .task { await reloadOrders() }
            .refreshable { await reloadOrders() }
        }
    }

    // MARK: Product

    /// The product on its own white card: a drawn representation of the unit
    /// (never a photo the app doesn't have), its name, what it does, the price
    /// and how many.
    private var hero: some View {
        VStack(alignment: .leading, spacing: 0) {
            ProductArt()
                .frame(height: 200)
                .frame(maxWidth: .infinity)
                .clipShape(UnevenRoundedRectangle(topLeadingRadius: SD.Radius.lg, topTrailingRadius: SD.Radius.lg,
                                                  style: .continuous))

            VStack(alignment: .leading, spacing: SD.Space.md) {
                VStack(alignment: .leading, spacing: SD.Space.xxs) {
                    Text("ORYN EDGE")
                        .font(SD.Typography.caption.weight(.semibold))
                        .foregroundStyle(SD.Colors.accent)
                    Text("SensorDyme Unit")
                        .sdScaledFont(26, relativeTo: .title, weight: .semibold)
                        .foregroundStyle(SD.Colors.textPrimary)
                        .accessibilityAddTraits(.isHeader)
                    // Not "every mode": a unit's role (how it is mounted) rules some out (M8.4).
                    Text("A camera with on-device AI and IR night vision, set up from your iPhone over Bluetooth.")
                        .font(SD.Typography.callout)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }

                // Price and quantity side by side; stacked when the text size
                // leaves no room (the fixed-size stepper pushed off the screen).
                ViewThatFits(in: .horizontal) {
                    HStack(alignment: .center) {
                        price
                        Spacer(minLength: SD.Space.md)
                        DSQuantityStepper(value: $quantity, range: 1...25)
                    }
                    VStack(alignment: .leading, spacing: SD.Space.sm) {
                        price
                        DSQuantityStepper(value: $quantity, range: 1...25)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .padding(SD.Space.md)
        }
        .background(DSCardBackground())
        .sdElevation(0.8)
    }

    private var price: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("$\(unitPrice)")
                .sdScaledFont(28, relativeTo: .title, weight: .semibold)
                .monospacedDigit()
                .foregroundStyle(SD.Colors.textPrimary)
            Text("per unit")
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textTertiary)
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel("$\(unitPrice) per unit")
    }

    /// What the unit is, in three facts the app can stand behind.
    private var highlights: some View {
        let items: [(String, String, String)] = [
            ("moon.stars.fill", "IR night vision", "Sees in the dark"),
            ("cpu.fill", "On-device AI", "Detection runs on the unit"),
            ("dot.radiowaves.left.and.right", "Bluetooth setup", "From this iPhone"),
        ]
        let layout = typeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.xs))
            : AnyLayout(HStackLayout(alignment: .top, spacing: SD.Space.xs))
        return layout {
            ForEach(items, id: \.1) { symbol, title, detail in
                VStack(alignment: .leading, spacing: SD.Space.xs) {
                    DSIconTile(symbol: symbol, tone: .accent, size: 32)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(title)
                            .font(SD.Typography.caption.weight(.semibold))
                            .foregroundStyle(SD.Colors.textPrimary)
                            .fixedSize(horizontal: false, vertical: true)
                        Text(detail)
                            .font(SD.Typography.caption)
                            .foregroundStyle(SD.Colors.textTertiary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .dsCard(padding: SD.Space.sm, radius: SD.Radius.md)
                .accessibilityElement(children: .combine)
            }
        }
    }

    // MARK: Order

    private var orderSection: some View {
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            Text("Request your units")
                .font(SD.Typography.headline)
                .foregroundStyle(SD.Colors.textPrimary)
                .padding(.horizontal, SD.Space.xxs)
                .accessibilityAddTraits(.isHeader)

            VStack(alignment: .leading, spacing: SD.Space.md) {
                VStack(alignment: .leading, spacing: SD.Space.xs) {
                    Text("Ship to")
                        .font(SD.Typography.label)
                        .foregroundStyle(SD.Colors.textSecondary)
                    TextField("Full shipping address", text: $address, axis: .vertical)
                        .lineLimit(2...4)
                        .textContentType(.fullStreetAddress)
                        .focused($addressFocused)
                        .sdFieldSurface(focused: addressFocused)
                        .accessibilityLabel("Shipping address")
                }

                VStack(spacing: SD.Space.xs) {
                    summaryLine("SensorDyme Unit × \(quantity)", "$\(unitPrice * quantity)")
                    summaryLine("Payment", "Arranged with you later")
                    Rectangle().fill(SD.Colors.border).frame(height: 0.5)
                        .accessibilityHidden(true)
                    HStack(alignment: .firstTextBaseline) {
                        Text("Estimated total")
                            .font(SD.Typography.headline)
                            .foregroundStyle(SD.Colors.textPrimary)
                        Spacer(minLength: SD.Space.xs)
                        Text("$\(unitPrice * quantity)")
                            .font(SD.Typography.headline.monospacedDigit())
                            .foregroundStyle(SD.Colors.textPrimary)
                            .contentTransition(.numericText())
                    }
                    .accessibilityElement(children: .combine)
                }

                Button {
                    addressFocused = false
                    placeOrder()
                } label: {
                    if placing {
                        HStack(spacing: SD.Space.xs) {
                            ProgressView().tint(SD.Colors.textOnAccent)
                            Text("Sending request…")
                        }
                    } else {
                        Text("Send order request")
                    }
                }
                .buttonStyle(SDButtonStyle())
                .disabled(placing || !addressReady)
                .sensoryFeedback(.impact(weight: .light), trigger: placing) { _, new in new }
                .accessibilityHint(addressReady ? "Sends a request for \(quantity) unit\(quantity > 1 ? "s" : ""). Nothing is charged." : "Add the full shipping address first")
                .accessibilityIdentifier("shop.order")

                // A disabled button says why it is disabled.
                Label(addressReady || placing
                      ? "You won't be charged here. We'll contact you to confirm the order and arrange payment before anything ships."
                      : "Add the full shipping address to send a request. You won't be charged here; we'll contact you to confirm the order and arrange payment before anything ships.",
                      systemImage: "lock.shield")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .dsCard()

            if let placedOrderID {
                // Blue, not green: green means a device confirmed something.
                DSNotice(state.isDemo
                         ? "Recorded on this iPhone only — not sent anywhere."
                         : "Not yet confirmed or charged. We'll contact you about it.",
                         title: state.isDemo ? "Demo request #\(placedOrderID) recorded" : "Request #\(placedOrderID) received",
                         symbol: "checkmark.circle.fill", tone: .accent)
                    .transition(.opacity)
                    .accessibilityIdentifier("shop.placed")
            }
            if let errorMessage {
                DSNotice(errorMessage, title: "The request wasn't sent", symbol: "exclamationmark.triangle.fill", tone: .danger)
                    .transition(.opacity)
                    .accessibilityIdentifier("shop.error")
            }
        }
    }

    private func summaryLine(_ label: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(label)
                .font(SD.Typography.callout)
                .foregroundStyle(SD.Colors.textSecondary)
            Spacer(minLength: SD.Space.xs)
            Text(value)
                .font(SD.Typography.callout.monospacedDigit())
                .foregroundStyle(SD.Colors.textSecondary)
                .multilineTextAlignment(.trailing)
        }
        .accessibilityElement(children: .combine)
    }

    /// The demo account's orders live in memory on this iPhone: the screen
    /// says so before anyone types an address.
    private var demoNotice: some View {
        DSNotice("Order requests stay on this iPhone and are never sent.", title: "Demo account",
                 symbol: "info.circle.fill", tone: .accent)
            .accessibilityIdentifier("shop.demo")
    }

    // MARK: History

    /// Order history in all its states: loading (first fetch), failed with
    /// nothing to show, the list (with a banner if a refresh failed), or none.
    private var historySection: some View {
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            Text("Your order requests")
                .font(SD.Typography.headline)
                .foregroundStyle(SD.Colors.textPrimary)
                .padding(.horizontal, SD.Space.xxs)
                .accessibilityAddTraits(.isHeader)
            if !orderHistory.isEmpty {
                if let loadError {
                    ConnectionBanner(message: loadError, title: "Order requests may be out of date") { await reloadOrders() }
                }
                ordersList
            } else if !hasLoaded && loadError == nil {
                SDLoadingState(message: "Loading your order requests…")
                    .dsCard()
            } else if let loadError {
                SDErrorState(title: "Couldn't load your order requests", message: loadError) { await reloadOrders() }
                    .dsCard()
            } else {
                HStack(spacing: SD.Space.md) {
                    DSIconTile(symbol: "shippingbox", tone: .neutral, size: 44)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("No order requests yet")
                            .font(SD.Typography.label.weight(.semibold))
                            .foregroundStyle(SD.Colors.textPrimary)
                        Text("A request you send appears here with its status.")
                            .font(SD.Typography.caption)
                            .foregroundStyle(SD.Colors.textTertiary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 0)
                }
                .dsCard()
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("shop.history.empty")
            }
        }
    }

    private var ordersList: some View {
        VStack(spacing: 0) {
            ForEach(Array(orderHistory.enumerated()), id: \.element.id) { index, order in
                if index > 0 { DSRowDivider(inset: SD.Space.md + 36 + SD.Space.sm) }
                orderRow(order)
            }
        }
        .background(DSCardBackground())
        .sdElevation(0.8)
    }

    private func orderRow(_ order: Order) -> some View {
        // Side by side normally; stacked at accessibility sizes, where the tag
        // beside a wrapping title left it a word a line.
        let layout = typeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.xs))
            : AnyLayout(HStackLayout(alignment: .center, spacing: SD.Space.sm))
        return layout {
            DSIconTile(symbol: "shippingbox.fill", tone: .accent, size: 36)
            VStack(alignment: .leading, spacing: 2) {
                Text("Order #\(order.id) · \(order.quantity) unit\(order.quantity > 1 ? "s" : "")")
                    .font(SD.Typography.label.weight(.semibold))
                    .foregroundStyle(SD.Colors.textPrimary)
                Text(order.address)
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .lineLimit(typeSize.isAccessibilitySize ? nil : 1)
            }
            if !typeSize.isAccessibilitySize { Spacer(minLength: SD.Space.xs) }
            SDTag(Self.statusLabel(order.status))
        }
        .padding(.horizontal, SD.Space.md)
        .padding(.vertical, SD.Space.sm)
        .frame(maxWidth: .infinity, minHeight: 64, alignment: .leading)
        .accessibilityElement(children: .combine)
    }

    /// "placed" is the server's word for a request nobody has acted on yet.
    static func statusLabel(_ status: String) -> String {
        status == "placed" ? "Requested" : status.replacingOccurrences(of: "_", with: " ").capitalized
    }

    private func placeOrder() {
        placing = true
        errorMessage = nil
        Task {
            defer { placing = false }
            do {
                placedOrderID = try await state.backend.placeOrder(
                    quantity: quantity, address: address.trimmingCharacters(in: .whitespaces)
                )
                await reloadOrders()
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    private func reloadOrders() async {
        // A transient failure here (`try?` … `?? []`) used to overwrite
        // orderHistory with an empty list unconditionally — a real order
        // history replaced by "no orders" on a one-off network blip, instead
        // of leaving the stale-but-correct data on screen the way
        // DevicesView/DeviceDetailView's own reload() already does for
        // exactly this reason.
        let token = reloadGuard.begin()
        do {
            let fetched = try await state.backend.orders()
            guard reloadGuard.isLatest(token) else { return }
            orderHistory = fetched
            loadError = nil
            hasLoaded = true
        } catch {
            guard reloadGuard.isLatest(token) else { return }
            loadError = error.localizedDescription
            hasLoaded = true
        }
    }
}

/// The unit, drawn: a soft blue stage, the camera body as a rounded block
/// with its lens, and the ORYN mark on it. A representation, said as one to
/// VoiceOver; never presented as a photograph.
private struct ProductArt: View {
    var body: some View {
        ZStack {
            LinearGradient(colors: [SD.Colors.accentMuted, SD.Colors.surface],
                           startPoint: .top, endPoint: .bottom)
            // The unit's shadow on the stage.
            Ellipse()
                .fill(SD.Colors.shadow.opacity(3))
                .frame(width: 150, height: 14)
                .blur(radius: 8)
                .offset(y: 70)
            // The body.
            RoundedRectangle(cornerRadius: 28, style: .continuous)
                .fill(SD.Colors.surface)
                .overlay(
                    RoundedRectangle(cornerRadius: 28, style: .continuous)
                        .strokeBorder(SD.Colors.borderStrong, lineWidth: 1)
                )
                .frame(width: 170, height: 118)
                .shadow(color: SD.Colors.shadow.opacity(1.6), radius: 18, y: 10)
            // The lens.
            Circle()
                .fill(SD.Colors.canvas)
                .frame(width: 58, height: 58)
                .overlay(Circle().strokeBorder(SD.Colors.borderStrong, lineWidth: 5))
                .overlay(
                    Circle()
                        .fill(SD.Colors.accent.opacity(0.55))
                        .frame(width: 14, height: 14)
                        .offset(x: -8, y: -8)
                        .blur(radius: 3)
                )
                .offset(x: -22)
            // The status light and the mark.
            VStack(spacing: 8) {
                Circle().fill(SD.Colors.accent).frame(width: 7, height: 7)
                OrynMark(height: 16, color: SD.Colors.textTertiary)
            }
            .offset(x: 44)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Illustration of the SensorDyme Unit")
    }
}
