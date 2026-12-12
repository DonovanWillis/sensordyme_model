import Combine
import SwiftUI

/// The home screen: every device, its state at a glance, and one tap to the
/// things people actually came to do.
///
/// Deliberately shows only what the backend can substantiate — online state,
/// active mode, last contact. Camera / AI-accelerator / Wi-Fi tiles are absent
/// rather than optimistic: the device does not report that health upstream yet,
/// and a green "AI running" light that is really just "the row exists in the
/// database" is the kind of thing that falls apart in a live demo.
struct DevicesView: View {
    @EnvironmentObject private var state: AppState
    /// A card zooms into its device's home (Continuity.swift).
    @Namespace private var zoomNS
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var devices: [Device] = []
    @State private var errorMessage: String?
    /// The banner's headline for `errorMessage` when the server answered with
    /// something unusable (ServerReply); nil = it couldn't be reached.
    @State private var errorTitle: String?
    /// Advanced by the refresh timer whether or not a reload runs, so a reply
    /// that stops being refreshed stops claiming ONLINE (ConnectionTruth).
    @State private var now = Date()
    @Environment(\.dynamicTypeSize) private var typeSize
    @State private var showClaim = false
    @State private var showSetup = false
    @State private var hasLoaded = false
    @StateObject private var link = DeviceLink()
    @StateObject private var notifier = AlertNotifier.shared
    /// M12: cameras paired with this iPhone, reachable directly on this network.
    @ObservedObject private var local = LocalAccessCenter.shared

    /// Paired cameras the account list does not show: every one of them on a
    /// cold launch with the server down (C1), and any paired over Bluetooth
    /// that isn't on the account.
    private var localOnly: [TrustedDevice] {
        if state.isDemo { return [] }
        // With the server answering, wait for its list: a camera that IS on
        // the account must not flash up here first as "not on your account".
        if serverConnected && !hasLoaded { return [] }
        return TrustedDevices.unlisted(local.devices, accountHardwareIDs: devices.map(\.hardwareId))
    }

    private var serverConnected: Bool {
        if case .connected = state.backendStatus { return true }
        return false
    }

    private var localCaption: String? {
        if errorMessage != nil || !serverConnected {
            return "Your account server can't be reached. These cameras are paired with this iPhone and open directly on this network."
        }
        return "Not on your account: no backup or remote notifications for these."
    }

    /// Where each camera answered last (the linked camera's address), as a hint
    /// for the direct connection.
    private var localHints: [String: String] {
        guard !state.deviceLocalURL.isEmpty else { return [:] }
        if let index = FeedLink.linkedDeviceIndex(hardwareIDs: devices.map(\.hardwareId), linkedID: state.linkedDeviceID),
           let id = devices[index].hardwareId {
            return [id.uppercased(): state.deviceLocalURL]
        }
        if !state.linkedDeviceID.isEmpty { return [state.linkedDeviceID.uppercased(): state.deviceLocalURL] }
        if local.devices.count == 1, let only = local.devices.first { return [only.hardwareID.uppercased(): state.deviceLocalURL] }
        return [:]
    }
    /// The device a tapped notification belongs to, so the alert can be opened
    /// from anywhere in the app rather than only from the device screen.
    @State private var notificationTarget: Device?
    /// Why a tapped notification could not be opened, said rather than silent.
    @State private var alertOpenProblem: String?
    @StateObject private var refreshing = ProgressTracker()
    /// Same problem as DeviceDetailView's own copy of this: three independent
    /// triggers (appear, a 10s timer, pull-to-refresh) can all have a
    /// reload() in flight at once, with no guarantee their responses arrive
    /// in the order they were sent — without this, a slow, stale fetch can
    /// complete after a fresh one and silently overwrite it. See
    /// LatestRequestGuard's own docs.
    @State private var reloadGuard = LatestRequestGuard()

    private let refreshTimer = Timer.publish(every: 10, on: .main, in: .common).autoconnect()
    @State private var timedReloadInFlight = false

    /// Debug-only: the device a launch argument asked to open (see DebugLaunch).
    @State private var launchTarget: Device?

    /// Counted with the same rule as each card's pill (ConnectionTruth), so the
    /// summary can't say "1 online" above a card that says Stale or Unknown.
    private var onlineCount: Int {
        devices.filter { $0.isLive(now: now, lastRefreshFailed: errorMessage != nil) }.count
    }

    var body: some View {
        NavigationStack {
            routed
            // The home screen draws its own header (brand, actions, title) so
            // the ORYN lockup is never squeezed into a toolbar slot. Pushed
            // screens keep the standard navigation bar.
            .navigationTitle("Your Devices")
            .toolbar(.hidden, for: .navigationBar)
            .sheet(isPresented: $showClaim) { SetupWizardView { await reload() } }
            .sheet(isPresented: $showSetup) {
                SetupFlowView()
                    .onDisappear { Task { await link.ensureConnection() } }
            }
            .refreshable { await reload() }
            .task {
                await reload()
                if DebugLaunch.openDevice, launchTarget == nil { launchTarget = devices.first }
                switch DebugLaunch.openSetup {
                case "wizard"?: showClaim = true
                case "bluetooth"?: showSetup = true
                default: break
                }
                // Re-resolve the device's address on launch and whenever the
                // network changes, so a move never requires typing an IP.
                link.start()
                await link.ensureConnection()
                // M12: an older install that pasted the device token pairs
                // this iPhone with it once, and then no longer needs it.
                if !state.isDemo, !state.deviceToken.isEmpty, !state.deviceLocalURL.isEmpty,
                   await local.migrateLegacyToken(url: state.deviceLocalURL, token: state.deviceToken,
                                                  owner: state.accountEmail) {
                    state.deviceToken = ""
                }
                if !state.isDemo {
                    let hints = localHints
                    Task { await local.refreshAll(every: 0, hints: hints) }
                }
            }
            .onReceive(refreshTimer) { tick in
                now = tick
                if !state.isDemo { Task { await local.refreshAll(hints: localHints) } }
                // Same rule as DeviceDetailView: one timed reload at a time, and
                // none into a backend AppState is already retrying on its own.
                guard !timedReloadInFlight, state.periodicRefreshMayRun else { return }
                timedReloadInFlight = true
                Task {
                    await reload()
                    timedReloadInFlight = false
                }
            }
        }
        .tint(SD.Colors.accent)
    }

    /// The list with its destinations and notification routing.
    private var routed: some View {
            list
            .orynScreen()
            // Said once; gone after the person moves on, not pinned to the home screen.
            .onDisappear { alertOpenProblem = nil }
            // Pushed by id, not by the Device value: the value changes on every
            // 10 s refresh (receivedAt, telemetry), and a pushed screen keyed by
            // a value the list no longer holds was popped back to the list
            // (journey 26, after stale telemetry turned fresh).
            .navigationDestination(for: DeviceRoute.self) { route in
                if let device = devices.first(where: { $0.id == route.id }) ?? route.opened {
                    DeviceDetailView(device: device)
                        .sdZoomDestination(.device(device.id), in: zoomNS, enabled: !reduceMotion)
                }
            }
            .navigationDestination(item: $launchTarget) { DeviceDetailView(device: $0) }
            .navigationDestination(for: LocalDeviceRoute.self) { LocalDeviceView(hardwareID: $0.hardwareID) }
            // A tapped notification opens its device, which then consumes
            // pendingEventID and shows the alert. Without this the id was set
            // and nothing was listening unless that screen was already open —
            // so the tap appeared to do nothing.
            .navigationDestination(item: $notificationTarget) { DeviceDetailView(device: $0) }
            // A cold launch from a tapped notification races this against
            // `.task { await reload() }`: pendingEventID can already be set
            // before `devices` has ever been fetched. Falling back straight to
            // `devices.first` — the old behaviour — evaluates to nil on an
            // empty array, and since .onChange only fires on pendingEventID
            // actually CHANGING (not on `devices` populating a moment later),
            // that was a permanent miss: notificationTarget stayed nil forever,
            // no navigation, no error, the tap silently did nothing. The empty
            // case now waits for the reload already in flight and retries once.
            // `initial: true`: a cold launch FROM a tapped notification can have
            // AlertNotifier already holding a non-nil pendingEventID by the
            // moment this view's body first runs and this modifier attaches —
            // onChange only fires on the value actually CHANGING afterward,
            // never for whatever it already was, so without this the tap that
            // launched the app was silently ignored. Same root cause as
            // DeviceDetailView's own onChange just below in the navigation
            // stack; see its comment for the in-app (not cold-launch) case.
            // Never another device as a fallback (NotificationRouting): that
            // screen ignored the alert, so the tap opened the wrong camera and
            // showed nothing.
            .onChange(of: notifier.pendingEventID, initial: true) { _, id in
                guard id != nil, notificationTarget == nil else { return }
                if devices.isEmpty {
                    Task {
                        await reload()
                        routeNotification()
                    }
                } else {
                    routeNotification()
                }
            }
    }

    private var list: some View {
            ScrollView {
                LazyVStack(alignment: .leading, spacing: SD.Space.md) {
                    header
                        .padding(.bottom, SD.Space.xs)

                    // Shown whether or not devices are loaded: a failed refresh
                    // leaves stale cards on screen that look perfectly current.
                    if let errorMessage {
                        ConnectionBanner(message: errorMessage, title: errorTitle) { await reload() }
                    }
                    if let alertOpenProblem {
                        ConnectionBanner(message: alertOpenProblem, title: "Couldn't open that alert")
                    }

                    // The backend's view of the same device, so the banner can
                    // tell "switched off" from "not on this Wi-Fi" instead of
                    // blaming the network for both.
                    DeviceLinkBanner(
                        link: link,
                        backendDevice: linkedBackendDevice,
                        backendReachable: errorMessage == nil,
                        accountHasDevices: !devices.isEmpty
                    )

                    ForEach(devices) { device in
                        NavigationLink(value: DeviceRoute(device)) {
                            DeviceCard(device: device, zoomNS: zoomNS, zoomEnabled: !reduceMotion,
                                       lastRefreshFailed: errorMessage != nil, now: now)
                        }
                        .buttonStyle(SDPressStyle(scale: 0.985))
                        .accessibilityIdentifier("device.card")
                        .accessibilityHint("Opens the live view and controls")
                    }

                    if !localOnly.isEmpty {
                        LocalDevicesSection(devices: localOnly, caption: localCaption, now: now)
                            .padding(.top, SD.Space.xs)
                    }

                    if devices.isEmpty && localOnly.isEmpty {
                        emptyOrLoading
                    } else if !devices.isEmpty {
                        addAnother
                    }
                }
                .padding(.horizontal, SD.Space.md)
                .padding(.bottom, SD.Space.xl)
            }
    }

    /// The end of the list: one quiet way to add another camera, where a
    /// person looks for it after the last card.
    private var addAnother: some View {
        Button { showClaim = true } label: {
            HStack(spacing: SD.Space.sm) {
                // A glyph that follows every text size (the shared HomeGlyph
                // holds at XXXL, and this row is read as one element: the
                // audit reported the whole row as partly unscaled).
                Image(systemName: "plus")
                    .font(SD.Typography.body.weight(.semibold))
                    .foregroundStyle(SD.Colors.accent)
                    .padding(SD.Space.xs)
                    .background(Circle().fill(SD.Colors.accentMuted))
                    .accessibilityHidden(true)
                Text("Add a device")
                    .font(SD.Typography.body.weight(.medium))
                    .foregroundStyle(SD.Colors.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, SD.Space.md)
            .frame(minHeight: 60)
            .homeCardSurface(lift: 0.5)
            .contentShape(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous))
        }
        .buttonStyle(SDPressStyle(scale: 0.985))
        .accessibilityIdentifier("devices.addAnother")
        .padding(.top, SD.Space.xxs)
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: SD.Space.md) {
            HStack(spacing: SD.Space.xs) {
                OrynNavBrand()
                Spacer()
                // Beside the actions so a background refresh is visible
                // without occupying a row of its own. Working and failed only:
                // a green tick every 10 s said "the list refreshed" in the
                // colour that means "your device is fine".
                SDProgress(phase: refreshing.phase == .done ? .idle : refreshing.phase)
                headerButton("dot.radiowaves.left.and.right", label: "Connect over Bluetooth", id: "devices.bluetooth") {
                    showSetup = true
                }
                headerButton("plus", label: "Add device", id: "devices.add") { showClaim = true }
            }
            .padding(.top, SD.Space.xs)

            VStack(alignment: .leading, spacing: SD.Space.xxs) {
                Text("Your Devices")
                    .sdScaledFont(34, relativeTo: .largeTitle, weight: .bold)
                    .kerning(-0.6)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityAddTraits(.isHeader)
                    .accessibilityIdentifier("devices.title")
                if !devices.isEmpty {
                    fleetSummary
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func headerButton(_ icon: String, label: String, id: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: icon)
                .sdScaledFont(15, relativeTo: .subheadline, weight: .semibold)
                // Drawn in a fixed frame: past XXXL the glyph would overflow it.
                .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                .foregroundStyle(SD.Colors.accent)
                .frame(width: 38, height: 38)
                .background(Circle().fill(SD.Colors.surface).sdElevation(0.5))
                .overlay(Circle().strokeBorder(SD.Colors.border.opacity(0.7), lineWidth: 0.5))
                // The circle stays 38 pt as designed; the target is the 44 pt minimum.
                .frame(width: 44, height: 44)
                .contentShape(Rectangle())
        }
        .buttonStyle(SDPressStyle(scale: 0.92))
        .accessibilityLabel(label)
        .accessibilityIdentifier(id)
    }

    /// One line under the title: how many devices, how many are up. Counted
    /// from the same `online` flag the cards show, so the two always agree.
    private var fleetSummary: some View {
        // Side by side normally; stacked at accessibility text sizes, where the
        // one-line row clipped both labels (audit).
        let layout = typeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.xxs))
            : AnyLayout(HStackLayout(spacing: SD.Space.xs))
        return layout {
            HStack(spacing: 6) {
                Circle()
                    .fill(onlineCount > 0 ? SD.Colors.success : SD.Colors.offline)
                    .frame(width: 7, height: 7)
                Text("\(onlineCount) online")
                    .foregroundStyle(onlineCount > 0 ? SD.Colors.textPrimary : SD.Colors.textSecondary)
            }
            if !typeSize.isAccessibilitySize {
                Circle().fill(SD.Colors.textTertiary).frame(width: 3, height: 3).accessibilityHidden(true)
            }
            Text("\(devices.count) \(devices.count == 1 ? "device" : "devices")")
                .foregroundStyle(SD.Colors.textSecondary)
            if !typeSize.isAccessibilitySize { Spacer() }
        }
        .font(SD.Typography.callout.weight(.medium).monospacedDigit())
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }

    /// The backend's record of the camera this phone links, for the banner.
    ///
    /// Was `devices.first`, which on a two-device account described the OTHER
    /// device: "hasn't reported in 3 days… switched off" about a camera that was
    /// running, using its neighbour's last_seen. Nil when it is ambiguous,
    /// which the banner says plainly rather than guessing.
    private var linkedBackendDevice: Device? {
        FeedLink.linkedDeviceIndex(
            hardwareIDs: devices.map(\.hardwareId), linkedID: state.linkedDeviceID
        ).map { devices[$0] }
    }

    /// Distinguishes "still loading" from "genuinely nothing here" — showing an
    /// empty state during the first fetch reads as "you have no devices", which
    /// is alarming when you do.
    @ViewBuilder private var emptyOrLoading: some View {
        if !hasLoaded && errorMessage == nil {
            HomeCard {
                SDLoadingState(message: "Looking for your devices…")
            }
        } else if errorMessage == nil {
            HomeWelcomeCard(onAdd: { showClaim = true }, onBluetooth: { showSetup = true })
        } else if !hasLoaded {
            // The first fetch failed: the banner above says why and retries.
            // Without this the page under it was blank, which reads as "no
            // devices" rather than "not loaded yet".
            HomeCard {
                SDEmptyState(
                    icon: "icloud.slash",
                    title: "Your devices aren't loaded",
                    message: "They'll appear here as soon as the server answers. Use Try again above, or pull down to refresh."
                )
            }
        }
    }

    private func routeNotification() {
        guard notifier.pendingEventID != nil else { return }
        if devices.isEmpty, errorMessage != nil {
            alertOpenProblem = "Your devices couldn't be loaded, so that alert can't be opened yet. "
                + "Try again once the server is back."
            notifier.pendingEventID = nil
            return
        }
        let route = NotificationRouting.route(pendingDeviceID: notifier.pendingDeviceID, deviceIDs: devices.map(\.id))
        if case .open(let id) = route, let match = devices.first(where: { $0.id == id }) {
            alertOpenProblem = nil
            notificationTarget = match
        } else {
            alertOpenProblem = NotificationRouting.message(route)
            notifier.pendingEventID = nil
        }
    }

    private func reload() async {
        let token = reloadGuard.begin()
        refreshing.begin()
        do {
            let fetched = try await state.backend.devices()
            guard reloadGuard.isLatest(token) else { return }
            devices = fetched
            state.recordAccountDevices(fetched)
            errorMessage = nil
            errorTitle = nil
            now = Date()
            refreshing.succeed()
            // A Pi that finished booting after the app opened: the backend
            // sees it online while the local link gave up at "can't find it".
            // One throttled re-look closes that without a relaunch.
            await link.retryWhileBackendSeesDevice(anyDeviceOnline: fetched.contains { $0.online })
            // M12 (LOCAL_ACCESS.md §4.2): register this iPhone's key for each
            // camera the account reports a local identity for, once; the
            // camera then answers this phone directly on its network.
            // In the background: the list never waits on a camera search.
            if !state.isDemo {
                let api = state.api, owner = state.accountEmail, hints = localHints
                Task {
                    await local.enrollViaAccount(devices: fetched, api: api, owner: owner)
                    await local.refreshAll(hints: hints)
                }
            }
        } catch let error as APIError where error.isAuthFailure {
            guard reloadGuard.isLatest(token) else { return }
            refreshing.fail()
            state.expireSession(error.message)
        } catch {
            guard reloadGuard.isLatest(token) else { return }
            refreshing.fail()
            errorMessage = error.localizedDescription
            errorTitle = (error as? APIError)?.title
        }
        if reloadGuard.isLatest(token) { hasLoaded = true }
    }
}

// MARK: - Device card

struct DeviceCard: View {
    let device: Device
    var zoomNS: Namespace.ID? = nil
    var zoomEnabled = true
    /// The latest refresh failed: `online` is from an older reply, so the card
    /// says Unknown instead of a stale ONLINE (ConnectionTruth).
    var lastRefreshFailed = false
    /// The list's clock, so an old reply or old telemetry is judged against now.
    var now = Date()

    private var presence: ConnectionTruth.Presence {
        device.presence(now: now, lastRefreshFailed: lastRefreshFailed)
    }

    private var status: SDStatus { SDStatus(presence) }
    private var live: Bool { presence.isOnline }

    /// "Offline" alone leaves people wondering whether it just happened or has
    /// been down all week, which is the first thing anyone wants to know.
    ///
    /// Checks what custom rules are doing (`device.customRules`: the device's
    /// reported mode, else `monitoring.active`), same as DeviceDetailView one tap
    /// away — Models.swift's own doc comment on `CustomMonitoring` names the
    /// exact bug this guards against: showing the base mode as selected while
    /// a custom configuration is what the device is really doing, so someone
    /// who asked it to count people is told from the home screen that it's
    /// watching for driver distraction. That was fixed on the device screen;
    /// this card had the identical unconditional read of `activePreset` and
    /// wasn't.
    ///
    /// Online, the mode is prefixed with the device's monitoring state whenever
    /// it is not simply watching ("Stopped · Driver Safety", "Not monitoring ·
    /// ..."), from the backend's status contract (DeviceStatus.swift). The card
    /// used to read like a healthy device whatever the device reported.
    ///
    /// Stale or offline, the line says how old the last report is instead
    /// (ConnectionTruth.cardLine): a mode named under old telemetry reads as
    /// what the device is doing now.
    private var subtitle: String {
        if let line = ConnectionTruth.cardLine(presence) { return line }
        // Rules running alongside the mode (an additive role) leave the
        // mode in charge, so the mode is what is named.
        let modeTitle = device.customRules == .replacing
            ? (device.monitoring?.title ?? "AI Custom Monitoring")
            : Preset.title(for: device.activePreset)
        return MonitoringStatusPresentation.cardSubtitle(
            modeTitle: modeTitle, presentation: device.monitoringPresentation(live: live))
    }

    /// The mode glyph shown in the preview tile — what the camera is doing,
    /// not a generic camera icon.
    private var modeIcon: String {
        if device.customRules == .replacing { return "sparkles" }
        let base = Preset.split(device.activePreset).base
        return Preset.catalog.first(where: { $0.name == base })?.icon ?? "video"
    }

    /// The tile sits 4 pt inside the card, so its corners stay concentric with
    /// the card's.
    private static let tileRadius = SD.Radius.lg - SD.Space.xxs

    var body: some View {
        HomeCard(padding: SD.Space.xxs) {
            VStack(alignment: .leading, spacing: 0) {
                Group {
                    if let zoomNS {
                        preview.sdZoomSource(.device(device.id), in: zoomNS, cornerRadius: Self.tileRadius,
                                             enabled: zoomEnabled)
                    } else {
                        preview
                    }
                }
                HStack(alignment: .center, spacing: SD.Space.sm) {
                    VStack(alignment: .leading, spacing: 3) {
                        // Wraps instead of truncating: at the largest text sizes a
                        // one- or two-line limit cut the name off (audit: clipped).
                        Text(device.name)
                            .font(SD.Typography.headline)
                            .foregroundStyle(SD.Colors.textPrimary)
                            .multilineTextAlignment(.leading)
                            .fixedSize(horizontal: false, vertical: true)
                        Text(subtitle)
                            .font(SD.Typography.callout)
                            .foregroundStyle(SD.Colors.textSecondary)
                            .multilineTextAlignment(.leading)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: SD.Space.xs)
                    Image(systemName: "chevron.right")
                        .sdScaledFont(13, relativeTo: .footnote, weight: .semibold)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .frame(width: 30, height: 30)
                        .background(Circle().fill(SD.Colors.surfaceRaised))
                        .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                        .accessibilityHidden(true)
                }
                .padding(.horizontal, SD.Space.sm)
                .padding(.top, SD.Space.sm)
                .padding(.bottom, SD.Space.sm - SD.Space.xxs)
            }
        }
        .contentShape(Rectangle())
        .accessibilityElement(children: .combine)
        .accessibilityLabel("\(device.name), \(ConnectionTruth.spoken(presence)), \(subtitle)")
    }

    /// A camera-shaped tile standing in for a thumbnail. The backend holds no
    /// frames (privacy by design — frames never leave the LAN), so this is a
    /// representation, not a picture: never a fake snapshot.
    private var preview: some View {
        let shape = RoundedRectangle(cornerRadius: Self.tileRadius, style: .continuous)
        return ZStack {
            SD.Colors.canvas
            RadialGradient(colors: [SD.Colors.textPrimary.opacity(live ? 0.08 : 0.03), .clear],
                           center: .center, startRadius: 4, endRadius: 260)
            Image(systemName: modeIcon)
                .sdScaledFont(34, relativeTo: .largeTitle, weight: .thin)
                .foregroundStyle(live ? SD.Colors.textSecondary : SD.Colors.textTertiary)
                .accessibilityHidden(true)
            SDStatusPill(status: status, text: ConnectionTruth.label(presence))
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                .padding(SD.Space.sm)
        }
        // The tile is video's ground in both themes, so what sits on it takes
        // the dark values of the tokens (bone on ink), as over footage.
        .environment(\.colorScheme, .dark)
        // A floor, not a fixed height: the pill grows with Dynamic Type.
        .frame(minHeight: 188)
        .clipShape(shape)
        .overlay(shape.strokeBorder(SD.Colors.plateEdge, lineWidth: 1))
    }
}

/// A device screen in the navigation path: equal by id only, so the path entry
/// stays the same while the device's reported values change underneath it.
/// Carries the device as it was when opened, for a moment the list is empty.
struct DeviceRoute: Hashable {
    let id: Int
    let opened: Device?

    init(_ device: Device) {
        id = device.id
        opened = device
    }

    static func == (lhs: DeviceRoute, rhs: DeviceRoute) -> Bool { lhs.id == rhs.id }
    func hash(into hasher: inout Hasher) { hasher.combine(id) }
}

/// A faint rule-of-thirds grid — a viewfinder, so a
/// device tile reads as a camera without pretending to be footage.
struct CameraGrid: Shape {
    func path(in rect: CGRect) -> Path {
        var path = Path()
        for fraction in [1.0 / 3, 2.0 / 3] {
            path.move(to: CGPoint(x: rect.width * fraction, y: 0))
            path.addLine(to: CGPoint(x: rect.width * fraction, y: rect.height))
            path.move(to: CGPoint(x: 0, y: rect.height * fraction))
            path.addLine(to: CGPoint(x: rect.width, y: rect.height * fraction))
        }
        return path
    }
}
