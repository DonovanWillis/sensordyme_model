import SwiftUI

// MARK: - Shop: request more devices, track requests.
//
// There is no payment in the app. Placing an order records an ORDER REQUEST on
// the server (POST /v1/orders); nothing is charged and nothing ships until
// someone follows up. The screen says exactly that.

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
                    product
                    orderForm
                    historySection
                }
                .padding(.horizontal, SD.Space.md)
                .padding(.top, SD.Space.xs)
                .padding(.bottom, SD.Space.xl)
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

    /// The unit on the same camera-shaped tile the device list uses (a
    /// representation, never a product photo the app doesn't have), then its
    /// name, what it does and the price on open space.
    private var product: some View {
        VStack(alignment: .leading, spacing: SD.Space.md) {
            ZStack {
                SD.Colors.canvas
                CameraGrid().stroke(SD.Colors.border, lineWidth: 1)
                OrynMark(height: 48)
                    .accessibilityHidden(true)
            }
            .frame(height: 168)
            .clipShape(RoundedRectangle(cornerRadius: SD.Radius.camera, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: SD.Radius.camera, style: .continuous)
                    .strokeBorder(SD.Colors.plateEdge, lineWidth: 1)
            )

            VStack(alignment: .leading, spacing: SD.Space.xxs) {
                Text("SensorDyme Unit")
                    .font(SD.Typography.title)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .accessibilityAddTraits(.isHeader)
                // Not "every mode": a unit's role (how it is mounted) rules some out (M8.4).
                Text("IR night vision · on-device AI")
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
                    quantityStepper
                }
                VStack(alignment: .leading, spacing: SD.Space.sm) {
                    price
                    quantityStepper
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    private var price: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("$\(unitPrice)")
                .font(SD.Typography.metric.weight(.semibold))
                .foregroundStyle(SD.Colors.textPrimary)
            Text("Per unit · no payment in the app")
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textTertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
    }

    private var quantityStepper: some View {
        Stepper(value: $quantity, in: 1...25) {
            Text("Qty \(quantity)")
                .font(SD.Typography.label)
                .monospacedDigit()
                .foregroundStyle(SD.Colors.textPrimary)
        }
        .fixedSize()
        .accessibilityLabel("Quantity")
        .accessibilityValue("\(quantity)")
    }

    // MARK: Order

    private var orderForm: some View {
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            SDSectionHeader(title: "Ship to")
            TextField("Full shipping address", text: $address, axis: .vertical)
                .lineLimit(2...4)
                .textContentType(.fullStreetAddress)
                .focused($addressFocused)
                .sdFieldSurface(focused: addressFocused)

            Button {
                addressFocused = false
                placeOrder()
            } label: {
                if placing {
                    ProgressView().tint(SD.Colors.textOnAccent)
                } else {
                    Text("Send order request · est. $\(unitPrice * quantity)")
                        .monospacedDigit()
                }
            }
            .buttonStyle(SDButtonStyle())
            .disabled(placing || !addressReady)
            .sensoryFeedback(.impact(weight: .light), trigger: placing) { _, new in new }
            .padding(.top, SD.Space.xxs)

            // A disabled button says why it is disabled.
            Text(addressReady || placing
                 ? "This sends an order request. You won't be charged here; we'll contact you to confirm the order and arrange payment before anything ships."
                 : "Add the full shipping address to send a request. You won't be charged here; we'll contact you to confirm the order and arrange payment before anything ships.")
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textTertiary)
                .fixedSize(horizontal: false, vertical: true)

            if let placedOrderID {
                // Bone, not green: green means a device confirmed something.
                Label(state.isDemo
                      ? "Demo request #\(placedOrderID) recorded on this iPhone — not sent anywhere"
                      : "Request #\(placedOrderID) received — not yet confirmed or charged",
                      systemImage: "checkmark.circle")
                    .font(SD.Typography.label)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(SD.Space.sm)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(
                        RoundedRectangle(cornerRadius: SD.Radius.md, style: .continuous)
                            .fill(SD.Colors.surfaceRaised)
                    )
                    .transition(.opacity)
            }
            if let errorMessage {
                Label(errorMessage, systemImage: "exclamationmark.triangle")
                    .font(SD.Typography.callout)
                    .foregroundStyle(SD.Colors.danger)
                    .fixedSize(horizontal: false, vertical: true)
                    .transition(.opacity)
            }
        }
    }

    /// The demo account's orders live in memory on this iPhone: the screen
    /// says so before anyone types an address.
    private var demoNotice: some View {
        Label("Demo account: order requests stay on this iPhone and are never sent.",
              systemImage: "info.circle")
            .font(SD.Typography.callout)
            .foregroundStyle(SD.Colors.textSecondary)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
            .accessibilityIdentifier("shop.demo")
    }

    // MARK: History

    /// Order history in all its states: loading (first fetch), failed with
    /// nothing to show, the list (with a banner if a refresh failed), or none.
    private var historySection: some View {
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            SDSectionHeader(title: "Your order requests")
            if !orderHistory.isEmpty {
                if let loadError {
                    ConnectionBanner(message: loadError, title: "Order requests may be out of date") { await reloadOrders() }
                }
                ordersList
            } else if !hasLoaded && loadError == nil {
                SDLoadingState(message: "Loading your order requests…")
            } else if let loadError {
                SDErrorState(title: "Couldn't load your order requests", message: loadError) { await reloadOrders() }
            } else {
                Text("No order requests yet. A request you send appears here with its status.")
                    .font(SD.Typography.callout)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .accessibilityIdentifier("shop.history.empty")
            }
        }
    }

    private var ordersList: some View {
        VStack(spacing: 0) {
            ForEach(Array(orderHistory.enumerated()), id: \.element.id) { index, order in
                if index > 0 {
                    Rectangle().fill(SD.Colors.border).frame(height: 1)
                        .padding(.leading, SD.Space.md)
                }
                orderRow(order)
            }
        }
        .background(
            RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous)
                .fill(SD.Colors.surface)
        )
    }

    private func orderRow(_ order: Order) -> some View {
        // Side by side normally; stacked at accessibility sizes, where the tag
        // beside a wrapping title left it a word a line.
        let layout = typeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.xs))
            : AnyLayout(HStackLayout(alignment: .center, spacing: SD.Space.sm))
        return layout {
            VStack(alignment: .leading, spacing: 2) {
                Text("Order #\(order.id) · \(order.quantity) unit\(order.quantity > 1 ? "s" : "")")
                    .font(SD.Typography.label)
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
        .frame(maxWidth: .infinity, alignment: .leading)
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
