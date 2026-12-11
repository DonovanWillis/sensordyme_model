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

    private let unitPrice = 199

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    if state.isDemo { demoNotice }
                    productCard
                    orderForm
                    historySection
                }
                .padding()
            }
            .orynScreen()
            .navigationTitle("Shop")
            .task { await reloadOrders() }
            .refreshable { await reloadOrders() }
        }
    }

    private var productCard: some View {
        VStack(spacing: 14) {
            ZStack {
                RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous).fill(SD.Colors.canvas)
                RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous).strokeBorder(SD.Colors.borderStrong, lineWidth: 1)
                CameraGrid().stroke(SD.Colors.border, lineWidth: 1)
                    .clipShape(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous))
                VStack(spacing: 10) {
                    OrynMark(height: 54)
                    Text("SensorDyme Unit")
                        .font(SD.Typography.title)
                        .foregroundStyle(SD.Colors.textPrimary)
                    // Not "every mode": a unit's role (how it is mounted) rules some out (M8.4).
                    Text("IR night vision · on-device AI")
                        .sdEyebrowFont()
                        .tracking(1)
                        .multilineTextAlignment(.center)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .padding(.horizontal, SD.Space.md)
                }
                .padding(.vertical, 30)
            }
            // Price and quantity side by side; stacked when the text size
            // leaves no room (the fixed-size stepper pushed off the card).
            ViewThatFits(in: .horizontal) {
                HStack {
                    price
                    Spacer()
                    quantityStepper
                }
                VStack(alignment: .leading, spacing: SD.Space.sm) {
                    price
                    quantityStepper
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .brandCard()
    }

    private var price: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("$\(unitPrice)").font(.title2.weight(.heavy))
            Text("No payment in the app").font(.caption).foregroundStyle(SD.Colors.textSecondary)
        }
    }

    private var quantityStepper: some View {
        Stepper(value: $quantity, in: 1...25) {
            Text("Qty \(quantity)").font(.headline).monospacedDigit()
        }
        .fixedSize()
        .accessibilityLabel("Quantity")
        .accessibilityValue("\(quantity)")
    }

    private var orderForm: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Ship to").font(.headline)
            TextField("Full shipping address", text: $address, axis: .vertical)
                .lineLimit(2...4)
                .padding(12)
                .background(RoundedRectangle(cornerRadius: SD.Radius.md, style: .continuous).fill(SD.Colors.field))
                .overlay(RoundedRectangle(cornerRadius: SD.Radius.md, style: .continuous).strokeBorder(SD.Colors.borderStrong))

            Button {
                placeOrder()
            } label: {
                if placing {
                    ProgressView().tint(SD.Colors.textOnAccent)
                } else {
                    Text("Send order request · est. $\(unitPrice * quantity)")
                }
            }
            .buttonStyle(BrandButtonStyle())
            .disabled(placing || address.trimmingCharacters(in: .whitespaces).count < 10)

            Text("This sends an order request. You won't be charged here; we'll contact you to confirm the order and arrange payment before anything ships.")
                .font(.caption)
                .foregroundStyle(SD.Colors.textTertiary)
                .fixedSize(horizontal: false, vertical: true)

            if let placedOrderID {
                Label(state.isDemo
                      ? "Demo request #\(placedOrderID) recorded on this iPhone — not sent anywhere"
                      : "Request #\(placedOrderID) received — not yet confirmed or charged",
                      systemImage: "checkmark.circle")
                    .font(.subheadline.bold())
                    .foregroundStyle(SD.Colors.success)
            }
            if let errorMessage {
                Text(errorMessage).font(.callout).foregroundStyle(SD.Colors.danger)
            }
        }
        .brandCard()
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

    /// Order history in all its states: loading (first fetch), failed with
    /// nothing to show, the list (with a banner if a refresh failed), or none.
    @ViewBuilder private var historySection: some View {
        if !orderHistory.isEmpty {
            if let loadError {
                ConnectionBanner(message: loadError, title: "Order requests may be out of date") { await reloadOrders() }
            }
            ordersCard
        } else if !hasLoaded && loadError == nil {
            SDLoadingState(message: "Loading your order requests…")
        } else if let loadError {
            SDErrorState(title: "Couldn't load your order requests", message: loadError) { await reloadOrders() }
        } else {
            Text("No order requests yet.")
                .font(SD.Typography.callout)
                .foregroundStyle(SD.Colors.textTertiary)
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityIdentifier("shop.history.empty")
        }
    }

    private var ordersCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Your order requests").font(.headline)
            ForEach(orderHistory) { order in
                HStack {
                    Image(systemName: "shippingbox.fill").foregroundStyle(SD.Colors.accent)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Order #\(order.id) — \(order.quantity) unit\(order.quantity > 1 ? "s" : "")")
                            .font(.subheadline.bold())
                        Text(order.address).font(.caption).foregroundStyle(SD.Colors.textSecondary).lineLimit(1)
                    }
                    Spacer()
                    Text(Self.statusLabel(order.status))
                        .font(.caption.bold())
                        .padding(.horizontal, 10).padding(.vertical, 5)
                        .background(Capsule().fill(.thinMaterial))
                }
                .padding(.vertical, 4)
            }
        }
        .brandCard()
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
