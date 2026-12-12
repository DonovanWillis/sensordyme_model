import Combine
import SwiftUI

/// The screen a SensorDyme owner actually lives in: the camera, what it's
/// watching for, and what it has seen. Technical detail belongs in Device
/// Health, not here — nobody buying a baby monitor should meet the word "YOLO".
struct DeviceDetailView: View {
    @EnvironmentObject private var state: AppState
    @State var device: Device
    @State private var events: [EventItem] = []
    /// The mode switch this app instance most recently asked for and is still
    /// waiting to see confirmed — reconciled against the server's own
    /// `desiredPreset` on every reload (see `syncPendingSwitch`), so it never
    /// drifts from what's actually outstanding.
    @State private var pendingSwitch: ModeSwitchState.PendingSwitch?
    /// A switch that failed — either the request itself failed, or it never
    /// confirmed before ModeSwitchState.switchTimeout. Cleared the moment the
    /// user retries that same mode; sticky until then, so "tap to try again"
    /// has something to mean.
    @State private var failedSwitch: ModeSwitchState.PendingSwitch?
    /// A switch the camera confirmed over the local link, until the cloud
    /// reports the same mode (ModeSwitchState.effectiveActiveBase): without
    /// it the row fell back to the old mode right after "Switched" (A1-6).
    @State private var localConfirmation: ModeSwitchState.LocalConfirmation?
    /// The backend's record of the last mode request (preset_command, from
    /// GET /v1/devices/{id}/presets). Kept across a failed fetch so a blip
    /// never hands control back to a stale desired_preset (A1-2, BE-2).
    @State private var presetCommand: PresetCommand?
    /// Says each mode-switch transition to VoiceOver once (A6-8).
    @State private var announcer = ModeSwitchAnnouncer()
    /// Three independent triggers call reload() — on appear, a 4s timer, and
    /// pull-to-refresh — with no guarantee their network responses arrive in
    /// the order they were sent. Without this, a slow, stale response can
    /// complete after a fresh one and silently overwrite it: a mode switch
    /// that already confirmed could revert to "switching", or a just-fetched
    /// alert could vanish again. See LatestRequestGuard's own docs.
    @State private var reloadGuard = LatestRequestGuard()
    /// The same problem, for rapid mode-switch taps: an older tap's outcome
    /// (success or failure) must never land after a newer tap has already
    /// taken over the UI.
    @State private var setModeGuard = LatestRequestGuard()
    @State private var errorMessage: String?
    /// The banner's headline when the server answered with something unusable
    /// (ServerReply); nil = it couldn't be reached.
    @State private var errorTitle: String?
    /// A tapped notification whose alert couldn't be found. Its own banner: it
    /// used to go into `errorMessage`, which headed it "Can't reach the server"
    /// and turned the presence pill to Unknown for a server that was fine.
    @State private var alertOpenProblem: String?
    /// Advanced by the refresh timer whether or not a reload runs, so a reply
    /// that stops being refreshed stops claiming ONLINE (ConnectionTruth).
    @State private var now = Date()
    @Environment(\.dynamicTypeSize) private var typeSize
    @State private var showZones = false
    @State private var selectedEvent: EventItem?
    @State private var showDemoTrigger = false
    @StateObject private var notifier = AlertNotifier.shared
    @State private var showRename = false
    @State private var newName = ""
    @State private var hasLoaded = false
    /// Continuity: the camera, the modes and the Jupiter dock zoom into what
    /// they open (Continuity.swift).
    @Namespace private var zoomNS
    /// The device's live stream, shared by the inline and full-screen camera.
    /// `@State`, not `@StateObject`: held, never observed, so frames redraw the
    /// camera alone and never this screen.
    @State private var feedSession = LiveFeedSession()
    @State private var showCamera = false
    /// M13: what the AI saw, drawn over the picture. Off: the clean picture is
    /// the ordinary view, and it is not remembered between visits.
    @State private var aiView = false
    @State private var showPresentation = false
    /// Device health opens itself when there is something to see (the device
    /// isn't reporting, or a component isn't working) and stays folded to one
    /// line while everything works. A tap overrides either way.
    @State private var healthOverride: Bool?
    @State private var expandedEventID: String?
    /// Counts transitions INTO ready, for one quiet acknowledgement.
    @State private var readyAck = 0
    @State private var protectionTaps = 0
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// The open Ask Jupiter screen and the request it starts with (sent straight
    /// away when non-empty). One value, so the sheet is built with the request it
    /// was opened for: a separate request string read only inside
    /// `.sheet(isPresented:)` could be captured stale, opening the screen with an
    /// empty prompt that never got an answer (XCUITest journey 10).
    @State private var jupiterSheet: JupiterSheet?
    /// Where the page is, for the Ask Jupiter dock only. Held, never read
    /// here, so scrolling does not re-evaluate this screen.
    @State private var dockModel = JupiterDockModel()
    @State private var showHistory = false
    @State private var showReport = false
    /// The Connection doctor (Settings → Server), one tap from the device.
    @State private var showDoctor = false
    @State private var renameError: String?

    // Preset library (PresetLibrary.swift). The catalog is the server's when it
    // publishes one, else the built-in list, labelled.
    @State private var catalog: PresetCatalog?
    @State private var devicePresets: DevicePresets?
    /// This server has no per-device presets endpoint; availability then
    /// comes from `status.allowed_presets` as before.
    @State private var devicePresetsMissing = false
    /// This server has no catalog endpoint; the built-in list is shown, labelled.
    @State private var catalogMissing = false
    @State private var presetSheet: CatalogPreset?

    // Custom rules (DeviceRules.swift).
    @State private var rulesLoad: CustomRulesCard.Load = .loading
    @State private var rulesBusy: Set<String> = []
    @State private var ruleToggleError: String?

    // Companion monitoring nodes (PerceptionStatus.swift): what was asked, and
    // when; the toggle shows the device's report, never the tap.
    @State private var nodeRequest: (id: String, wanted: Bool, at: Date)?
    @State private var nodeError: String?

    // Stop / resume (ProtectionControl.swift).
    @State private var protectionRequest: ProtectionRequest?
    @State private var protectionSending = false
    @State private var protectionError: String?
    /// The device's software or this server can't stop/resume; said instead
    /// of offering a control that cannot work.
    @State private var protectionUnsupported: String?
    /// What the device confirmed, shown for a while after it converged.
    @State private var protectionNotice: (text: String, at: Date, confirmed: Bool)?
    @State private var confirmStop = false

    private let refreshTimer = Timer.publish(every: 4, on: .main, in: .common).autoconnect()
    @State private var timedReloadInFlight = false

    /// A loud or configured alert in the last minute: drives the status readout,
    /// its sentence, and the alert shown in presentation. Never a red border.
    ///
    /// Matches what the notification layer decides, so the screen and the phone
    /// never disagree about the same moment. Testing severity alone excluded
    /// configured rules — which default to "warning" -> "soft" — so someone who
    /// said "alert me when you see a bottle" got a notification about it and a
    /// perfectly calm screen.
    private var alertActive: Bool {
        let latest = events.first { $0.isCritical || $0.isConfigured }
        guard let latest, let date = latest.date else { return false }
        return Date().timeIntervalSince(date) < 60
    }

    var body: some View {
        ScrollViewReader { proxy in
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                banners

                // Which device, and whether it is there: the first thing read.
                identityHeader
                    .padding(.top, SD.Space.xs)

                // The camera is the centrepiece: the largest thing on the page.
                CameraViewport(device: device, instrument: instrument, session: feedSession,
                               aiView: $aiView) { openCamera() }
                    .sdZoomSource(.camera, in: zoomNS, cornerRadius: SD.Radius.camera, enabled: zoomEnabled)
                    .sdElevation(0.8)
                    .padding(.top, SD.Space.md)

                // Is it protecting, what it is watching for, and Stop/Resume.
                instrumentPanel
                    .padding(.top, SD.Space.md)

                // Where you go from a device: what it saw, where, the report.
                actionKeys
                    .padding(.top, SD.Space.md)

                recentActivity
                    .id("activity")
                    .padding(.top, SD.Space.xl)

                // M13: what driver monitoring is doing, from the live analysis
                // when this iPhone shows the camera, else from the history.
                if showsDriverPanel {
                    DriverMonitoringPanel(model: feedSession.reader.overlayModel, monitoring: instrument,
                                          hasLiveFeed: hasLiveFeed, lastEvent: lastDriverEvent)
                        .padding(.top, SD.Space.md)
                }

                // One tap switches mode; the slider key holds each mode's settings.
                modeLibrary
                    .id("modes")
                    .padding(.top, SD.Space.xl)

                CustomRulesCard(
                    load: rulesLoad, deviceLive: deviceLive, busy: rulesBusy, toggleError: ruleToggleError,
                    onToggle: { rule, enabled in toggleRule(rule, enabled: enabled) },
                    onAskJupiter: { jupiterSheet = JupiterSheet(prompt: "") })
                    .padding(.top, SD.Space.xl)

                // Last on purpose: the device itself, its connection, and the
                // health detail for someone who went looking for it.
                deviceSection
                    .id("health")
                    .padding(.top, SD.Space.xl)
            }
            .padding(.horizontal, SD.Space.md)
            .padding(.bottom, SD.Space.xl)
        }
        // The page's position, to the dock alone (it steps aside while the
        // page is read; JupiterDockBehavior).
        .modifier(JupiterDockScrollTracking(model: dockModel))
        .task {
            if DebugLaunch.scrollToBottom {
                try? await Task.sleep(for: .seconds(1))
                sdWithAnimation(SD.Motion.standard) { proxy.scrollTo("health", anchor: .bottom) }
            } else if let target = DebugLaunch.scrollTarget {
                try? await Task.sleep(for: .seconds(1))
                sdWithAnimation(SD.Motion.standard) { proxy.scrollTo(target, anchor: .top) }
            }
        }
        }
        .scrollDismissesKeyboard(.interactively)
        // Ask Jupiter floats above the tab bar and rises with the keyboard.
        // As the bottom safe-area inset, so the page always ends above it.
        .safeAreaInset(edge: .bottom, spacing: 0) {
            JupiterDock(
                deviceName: device.name,
                model: dockModel,
                zoomNamespace: zoomNS,
                zoomEnabled: zoomEnabled,
                onSubmit: { jupiterSheet = JupiterSheet(prompt: $0) },
                onOpenFull: { jupiterSheet = JupiterSheet(prompt: "") })
                .padding(.horizontal, SD.Space.md)
                .padding(.top, SD.Space.xs)
                .padding(.bottom, SD.Space.xs)
                // Content fades out before it meets the dock and the tab bar,
                // rather than showing half-lines between two floating surfaces.
                .background(alignment: .bottom) {
                    LinearGradient(stops: [.init(color: SD.Colors.background.opacity(0), location: 0),
                                           .init(color: SD.Colors.background.opacity(0.92), location: 0.45),
                                           .init(color: SD.Colors.background, location: 1)],
                                   startPoint: .top, endPoint: .bottom)
                        .padding(.top, -SD.Space.lg)
                        .ignoresSafeArea(edges: .bottom)
                        .allowsHitTesting(false)
                        .accessibilityHidden(true)
                }
        }
        .orynScreen()
        .navigationTitle(device.name)
        .navigationBarTitleDisplayMode(.inline)
        .modifier(HidesNavigationTitle())
        .navigationDestination(isPresented: $showHistory) {
            EventHistoryView(device: device, initialEvents: events)
        }
        .navigationDestination(isPresented: $showReport) {
            ReportsView(device: device)
        }
        .navigationDestination(isPresented: $showDoctor) {
            DiagnosticsView()
        }
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Menu {
                    Button {
                        newName = device.name
                        showRename = true
                    } label: {
                        Label("Rename device", systemImage: "pencil")
                    }
                    Button {
                        showZones = true
                    } label: {
                        Label("Detection areas", systemImage: "square.dashed")
                    }
                    if state.isDemo {
                        Button {
                            showDemoTrigger = true
                        } label: {
                            Label("Run a demo alert", systemImage: "play.circle")
                        }
                    }
                } label: {
                    Image(systemName: "ellipsis")
                        .sdScaledFont(15, relativeTo: .subheadline, weight: .semibold)
                        .foregroundStyle(SD.Colors.textPrimary)
                        .frame(width: 44, height: 44)  // the minimum touch target
                        .contentShape(Rectangle())
                }
                .accessibilityLabel("Device options")
            }
        }
        .alert("Rename device", isPresented: $showRename) {
            TextField("Name", text: $newName)
            Button("Save") {
                Task {
                    // Was `try?`: a refused or failed rename closed the alert
                    // and left the old name with no word of why.
                    do {
                        try await state.backend.renameDevice(deviceID: device.id, name: newName)
                        renameError = nil
                    } catch let error as APIError where error.isAuthFailure {
                        state.expireSession(error.message)
                    } catch {
                        renameError = "Couldn't rename the device: \(error.localizedDescription)"
                    }
                    await reload()
                }
            }
            Button("Cancel", role: .cancel) {}
        }
        .alert("Rename failed", isPresented: Binding(get: { renameError != nil }, set: { if !$0 { renameError = nil } })) {
            Button("OK", role: .cancel) { renameError = nil }
        } message: {
            Text(renameError ?? "")
        }
        .confirmationDialog(ProtectionControl.stopConfirmationTitle, isPresented: $confirmStop, titleVisibility: .visible) {
            Button("Stop monitoring", role: .destructive) { sendProtection(.stop) }
            Button("Keep monitoring", role: .cancel) {}
        } message: {
            Text(ProtectionControl.stopConfirmationMessage)
        }
        .sheet(item: $presetSheet) { preset in
            PresetDetailView(
                device: device, preset: preset,
                catalogSource: catalog?.source ?? .builtIn(reason: PresetCatalog.builtInBecauseUnreachable),
                deviceState: devicePresets?.state(for: preset.id),
                legacyUnavailableReason: devicePresets == nil
                    ? MonitoringStatusPresentation.presetUnavailableReason(preset.id, status: device.status)
                    : nil,
                activeBase: activeBase,
                activeVariant: activeVariant,
                rowState: rowState(preset),
                onActivate: { await runActivation($0) }
            ) { await reload() }
            .sdZoomDestination(.mode(preset.id), in: zoomNS, enabled: zoomEnabled)
        }
        .sheet(item: $jupiterSheet) { sheet in
            AIConfigureView(device: device, initialPrompt: sheet.prompt) { await reload() }
                .sdZoomDestination(.jupiter, in: zoomNS, enabled: zoomEnabled)
        }
        .fullScreenCover(isPresented: $showCamera) {
            LiveCameraView(device: device, instrument: instrument,
                           presence: ConnectionTruth.label(presence), session: feedSession, aiView: $aiView)
                .sdZoomDestination(.camera, in: zoomNS, enabled: zoomEnabled)
        }
        // M13: presentation mode. Built from this screen's own state on every
        // update (the 4 s poll, a mode confirmed), so it can never disagree
        // with the device screen underneath it.
        .fullScreenCover(isPresented: $showPresentation) {
            PresentationModeView(content: presentationSource, session: feedSession, onSwitch: { setMode($0) })
        }
        .sheet(isPresented: $showZones) {
            ZoneEditorView(device: device)
        }
        .sheet(item: $selectedEvent) { event in
            EventDetailView(device: device, event: event, allEvents: events)
        }
        .sheet(isPresented: $showDemoTrigger) {
            DemoTriggerView(device: device) { await reload() }
        }
        // Acknowledged only when the DEVICE confirms a stop or resume.
        // Not for a stop/resume the device cancelled or answered differently
        // (M8.3 failed / mismatch): those settle too, and are no success.
        .sensoryFeedback(.success, trigger: protectionNotice?.at) { _, new in
            new != nil && protectionNotice?.confirmed == true
        }
        .onChange(of: instrument.kind) { old, new in
            // One quiet acknowledgement when monitoring becomes ready again —
            // never on first load, never for anything short of ready.
            if new == .ready, old != .ready, old != .connecting, !reduceMotion { readyAck += 1 }
        }
        // A tapped notification opens its alert, which is the last beat of the
        // demo: buzz, tap, "here is why".
        // A notification can be tapped before this screen has ever loaded the
        // event it's about — AlertWatcher polls independently, every 15s,
        // from wherever the user happens to be in the app, so its fetch
        // routinely gets there before this view's own events array does.
        // Looking up `id` in whatever's currently loaded and giving up on a
        // miss meant tapping the notification did nothing at all: no sheet,
        // no error, no retry — the exact same "silently does nothing" shape
        // as the mode-switching bugs elsewhere in this screen. One reload
        // and a second look covers the ordinary case; if it's still not
        // found the event is outside the 200-item window this screen loads,
        // which is worth noting rather than swallowing silently.
        // `initial: true`: this view can be pushed FRESH by a notification tap
        // (DevicesView's own handler navigates here via .navigationDestination
        // after matching the device), which means pendingEventID is already
        // non-nil the moment this onChange modifier first attaches — and
        // onChange only fires on a value actually CHANGING after that point,
        // never for the value it already holds. Without `initial: true` this
        // closure silently never ran for that id: no sheet, no error, no
        // notifier.pendingEventID reset — the exact "last beat of the demo"
        // this comment above already worried about, just from one screen
        // earlier than where the retry logic was looking.
        .onChange(of: notifier.pendingEventID, initial: true) { _, id in
            guard let id else { return }
            // Only this device's alerts. With device X open, a tap on an alert
            // for device Y used to be consumed here: X searched its own events,
            // failed, showed "Couldn't open that alert" and cleared the id —
            // racing the screen DevicesView was pushing for Y.
            if let target = notifier.pendingDeviceID, target != device.id { return }
            alertOpenProblem = nil
            if let match = events.first(where: { $0.eventID == id }) {
                selectedEvent = match
                notifier.pendingEventID = nil
                return
            }
            Task {
                await reload()
                if let match = events.first(where: { $0.eventID == id }) {
                    selectedEvent = match
                } else {
                    alertOpenProblem = "It may be older than the alerts this screen loads. Open Activity to find it."
                }
                notifier.pendingEventID = nil
            }
        }
        .task {
            await notifier.refreshAuthorization()
            if !notifier.authorized { await notifier.requestPermission() }
        }
        .refreshable { await reload() }
        .task {
            await reload()
            if DebugLaunch.openJupiter {
                // After the push settles: a sheet presented mid-transition is dropped.
                try? await Task.sleep(for: .seconds(1.5))
                jupiterSheet = JupiterSheet(prompt: DebugLaunch.jupiterPrompt ?? "")
            } else if DebugLaunch.openHistory {
                try? await Task.sleep(for: .seconds(1.5))  // after the push settles, as above
                showHistory = true
            } else if DebugLaunch.openReport {
                try? await Task.sleep(for: .seconds(1.5))
                showReport = true
            } else if DebugLaunch.openZones {
                try? await Task.sleep(for: .seconds(1.5))
                showZones = true
            } else if let which = DebugLaunch.openEvent {
                try? await Task.sleep(for: .seconds(1.5))
                selectedEvent = which == "experimental" ? events.first(where: \.isExperimental) : events.first
            } else if DebugLaunch.openPresentation {
                try? await Task.sleep(for: .seconds(1.5))
                openPresentation()
            } else if DebugLaunch.openCamera || DebugLaunch.openMode != nil {
                // A beat on the device screen first, so a recording shows the
                // zoom out of its source.
                try? await Task.sleep(for: .seconds(1.5))
                if DebugLaunch.openCamera {
                    openCamera()
                } else if let id = DebugLaunch.openMode, let preset = libraryCatalog.preset(id) {
                    presetSheet = preset
                }
            }
        }
        .onReceive(refreshTimer) { tick in
            now = tick
            // A switch that outlives its window turns into "Didn't switch" on
            // this tick: said once, even when no reload runs.
            announceModeStates()
            // One timed reload at a time. Each is two sequential requests; on a
            // link slower than the 4s tick every reload was superseded by the
            // next before it landed, so LatestRequestGuard discarded them all
            // and the screen never updated while requests piled up.
            guard !timedReloadInFlight, state.periodicRefreshMayRun else { return }
            timedReloadInFlight = true
            Task {
                await reload()
                timedReloadInFlight = false
            }
        }
    }

    // MARK: Banners

    /// Above the camera, not below the fold: this view polls every 4s and keeps
    /// showing the last frame and event list when a refresh fails.
    @ViewBuilder private var banners: some View {
        let notReporting = hasLoaded ? ConnectionTruth.notReportingMessage(presence) : nil
        if errorMessage != nil || notReporting != nil || alertOpenProblem != nil {
            VStack(spacing: SD.Space.sm) {
                if let errorMessage {
                    ConnectionBanner(message: errorMessage, title: errorTitle) { await reload() }
                } else if let message = notReporting {
                    // The server answers but the device's telemetry is not live:
                    // everything below is the last thing it said, and changes
                    // wait for it.
                    ConnectionBanner(
                        message: message,
                        title: isNotRefreshed
                            ? "This screen isn't up to date"
                            : "\(device.name) isn't reporting"
                    ) { await reload() }
                }
                if let alertOpenProblem {
                    ConnectionBanner(message: alertOpenProblem, title: "Couldn't open that alert")
                }
            }
            .padding(.top, SD.Space.xs)
            .padding(.bottom, SD.Space.xs)
            .transition(.opacity)
        }
    }

    // MARK: Status

    /// Presence, monitoring state and a recent alert, as one readout.
    private var instrument: InstrumentState {
        InstrumentState.make(presence: presence, monitoring: monitoringPresentation,
                             alertActive: alertActive, loaded: hasLoaded)
    }

    /// iOS 18 zoom transitions, unless the reader asked for less motion.
    private var zoomEnabled: Bool { !reduceMotion }

    // MARK: M13 live analysis and presentation

    /// This iPhone shows the camera's live picture (and so its analysis).
    private var hasLiveFeed: Bool {
        if case .live = CameraSource(state: state, device: device).kind { return true }
        return false
    }

    /// The driver panel belongs to Driver Safety (the Distracted Driving
    /// product), whenever the device runs it and Jupiter's rules haven't
    /// replaced it.
    private var showsDriverPanel: Bool { activeBase == "driver_safety" && !customReplacesModes }

    /// The newest driver event the history holds (not an experimental note).
    private var lastDriverEvent: EventItem? { DriverEvents.newest(events) }

    /// Presentation mode, from this screen's own state (PresentationSource.swift).
    private var presentationSource: PresentationSource {
        let source = CameraSource(state: state, device: device)
        let picture: PresentationSource.Picture
        switch source.kind {
        case .demo: picture = .demo
        case .live(let url): picture = .live(url)
        case .none: picture = .none
        }
        var notes: [String: String] = [:]
        for event in events { if let key = event.eventKey, !key.isEmpty { notes[key] = "In this device's activity" } }
        return PresentationSource(
            deviceName: device.name, hardwareID: device.hardwareId, managedLocally: false,
            activePreset: device.activePreset, picture: picture, instrument: instrument,
            presence: ConnectionTruth.label(presence), modeTitle: modeLine,
            rule: customMonitoringActive
                ? device.monitoring.map { .running(title: $0.title, summary: $0.summary,
                                                   replacesModes: customReplacesModes) } ?? .none
                : .none,
            options: presentationOptions,
            pending: pendingSwitch?.targetBase,
            failure: failedSwitch.map { $0.reason ?? "Didn't switch — \(device.name) didn't confirm" },
            latestAlert: alertActive ? events.first { $0.isCritical || $0.isConfigured } : nil,
            lastDriverEvent: lastDriverEvent,
            historyNotes: notes)
    }

    /// The modes presentation mode offers, selected from what the device reports.
    private var presentationOptions: [PresentationModeOption] {
        PresentationModeOptions.make(catalog: libraryCatalog, activePreset: device.activePreset,
                                     customReplacesModes: customReplacesModes,
                                     isAvailable: { unavailableReason($0) == nil })
    }

    private func openPresentation() {
        var transaction = Transaction()
        transaction.disablesAnimations = reduceMotion
        withTransaction(transaction) { showPresentation = true }
    }

    private func openCamera() {
        // Under Reduce Motion the camera appears at once rather than sliding
        // up: a spatial transition becomes an instant change.
        var transaction = Transaction()
        transaction.disablesAnimations = reduceMotion
        withTransaction(transaction) { showCamera = true }
    }

    private func readoutTint(_ kind: InstrumentState.Kind) -> Color { kind.tint }

    /// The sentence under the readout: the device's own words for its state.
    private var readoutDetail: String? {
        if alertActive, let latest = events.first(where: { $0.isCritical || $0.isConfigured }) {
            return "\(latest.title) — in the last minute. Open Activity for why."
        }
        if instrument.kind == .connecting { return "Connecting to \(device.name)…" }
        return monitoringPresentation?.detail
    }

    /// The mode the device is running, as the line above the name says it.
    private var modeLine: String {
        // Rules running ALONGSIDE the mode leave the mode in charge, so the
        // mode is what this line names.
        customReplacesModes ? (device.monitoring?.title ?? "AI Custom Monitoring") : presetTitle(device.activePreset)
    }

    /// The status word and its symbol: one element whose label is the word
    /// (what VoiceOver and the journeys read) and whose value is the device's
    /// sentence.
    private func readout(_ state: InstrumentState) -> some View {
        // The glyph above the words at accessibility sizes, so the word keeps
        // the card's full width.
        (typeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.sm))
            : AnyLayout(HStackLayout(alignment: .center, spacing: SD.Space.sm))) {
            Image(systemName: state.symbol)
                .sdScaledFont(22, relativeTo: .title3, weight: .semibold)
                .foregroundStyle(readoutTint(state.kind))
                .contentTransition(.symbolEffect(.replace))
                .symbolEffect(.bounce, value: readyAck)
                .frame(width: 52, height: 52)
                .background(Circle().fill(state.kind.wash))
                .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
            VStack(alignment: .leading, spacing: 2) {
                Text(state.word)
                    .sdScaledFont(24, relativeTo: .title2, weight: .bold)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .contentTransition(.opacity)
                    .fixedSize(horizontal: false, vertical: true)
                if let sentence = readoutDetail {
                    Text(sentence)
                        .font(SD.Typography.callout)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 0)
        }
        // One element: the word is its label (what VoiceOver and the journeys
        // read), the device's sentence its value.
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(state.word)
        .accessibilityValue(readoutDetail ?? "")
        .accessibilityIdentifier("detail.monitoring")
    }

    /// Which device this is and whether it is there, above the camera: the
    /// name at the size of a page title, the presence pill and when it last
    /// reported.
    private var identityHeader: some View {
        VStack(alignment: .leading, spacing: SD.Space.xs) {
            Text(device.name)
                .sdScaledFont(30, relativeTo: .largeTitle, weight: .bold)
                .kerning(-0.4)
                .foregroundStyle(SD.Colors.textPrimary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityAddTraits(.isHeader)
            (typeSize.isAccessibilitySize
                ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.xs))
                : AnyLayout(HStackLayout(spacing: SD.Space.xs))) {
                SDStatusPill(status: presenceStatus, text: ConnectionTruth.label(presence))
                    .accessibilityLabel(ConnectionTruth.spoken(presence))
                    .accessibilityIdentifier("detail.online")
                if let seen = lastReportLine {
                    Text(seen)
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    /// "Updated just now" while it reports; nothing before the first answer.
    private var lastReportLine: String? {
        guard hasLoaded, let seen = device.lastSeen else { return nil }
        return "Updated " + Self.ago(Date(timeIntervalSince1970: seen), now: now).lowercased()
    }

    /// The status card: is it protecting (the readout), what it is watching
    /// for — the mode and variant the DEVICE reports — the alert outputs, and
    /// Stop/Resume. The one place that says what is monitoring now (audit
    /// A6-5: it used to be said in five).
    private var instrumentPanel: some View {
        activeMonitoringCard(accessible: typeSize.isAccessibilitySize)
            .animation(SD.Motion.resolved(SD.Motion.status, reduceMotion: reduceMotion), value: instrument.kind)
    }

    /// The running mode's title and variant, as the device reports them.
    private var activeHeading: String {
        if customReplacesModes { return device.monitoring?.title ?? "AI Custom Monitoring" }
        guard !activeBase.isEmpty else { return "No mode reported yet" }
        let variant = activeVariant.flatMap { id in libraryCatalog.preset(activeBase)?.variants.first { $0.id == id }?.title }
        return InstrumentState.modeHeading(title: presetTitle(activeBase), variantTitle: variant)
    }

    /// The running mode's phase word (Running, Selected, not confirmed
    /// monitoring, ...), from the same state machine as its row.
    private var activePhase: ModeSwitchState.Phase? {
        guard !customReplacesModes, let preset = libraryCatalog.preset(activeBase) else { return nil }
        let phase = ModeSwitchState.phase(rowState(preset), pending: pendingSwitch, failure: failedSwitch)
        return phase == .idle ? nil : phase
    }

    private func activeMonitoringCard(accessible: Bool) -> some View {
        let state = instrument
        return VStack(alignment: .leading, spacing: SD.Space.sm) {
            // The answer to "is it protecting?", large, first.
            readout(state)

            Rectangle()
                .fill(SD.Colors.border)
                .frame(height: 1)
                .padding(.vertical, SD.Space.xxs)
                .accessibilityHidden(true)

            // What it is watching for, and the control that pauses it. Side by
            // side when both fit on one line; stacked otherwise and always at
            // accessibility sizes.
            if accessible {
                VStack(alignment: .leading, spacing: SD.Space.sm) {
                    activeModeLine
                    protectionControl
                }
            } else {
                ViewThatFits(in: .horizontal) {
                    HStack(alignment: .center, spacing: SD.Space.sm) {
                        activeModeLine
                        Spacer(minLength: SD.Space.xs)
                        protectionControl.fixedSize()
                    }
                    VStack(alignment: .leading, spacing: SD.Space.sm) {
                        activeModeLine
                        protectionControl
                    }
                }
            }

            switchProgressLine

            // The device's own alert outputs, checked live (A6-9).
            if let output = AlertOutputPresentation.make(status: device.status, online: deviceLive) {
                Label(output.text, systemImage: output.tone == .critical ? "speaker.slash" : "speaker.wave.2")
                    .font(SD.Typography.caption)
                    .foregroundStyle(output.tone == .critical ? SD.Colors.danger
                                     : output.tone == .caution ? SD.Colors.warning : SD.Colors.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .accessibilityIdentifier("detail.alertOutput")
            }

            // A component the modes rely on isn't working: said up here, in
            // the device's words, not only in Device health below.
            if let impaired = PerceptionPresentation.degradedSummary(device.status?.perception, live: deviceLive) {
                Label(impaired, systemImage: "exclamationmark.triangle")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.warning)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .accessibilityIdentifier("perception.degraded")
            }

            // How far the running mode has been tested: said once, here.
            if !customReplacesModes, let preset = libraryCatalog.preset(activeBase), let validation = validation(preset) {
                Label(validation.chip, systemImage: validation.isValidated ? "checkmark.seal" : "seal")
                    .font(SD.Typography.caption.weight(.medium))
                    .foregroundStyle(validation.isValidated ? SD.Colors.success : SD.Colors.warning)
                    .fixedSize(horizontal: false, vertical: true)
            }

            if let note = protectionNote {
                Text(note.text)
                    .font(SD.Typography.caption)
                    .foregroundStyle(note.color)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            if state.showsProgress {
                ConnectingHairline()
                    .transition(.opacity)
            }
        }
        .padding(SD.Space.md)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous)
                .fill(SD.Colors.surface)
        )
        .overlay(
            RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous)
                .strokeBorder(SD.Colors.border.opacity(0.7), lineWidth: 0.5)
        )
        .sdElevation()
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("detail.activeCard")
    }

    /// The running mode, with its glyph: "Watching for · Driver Safety · Standard".
    private var activeModeLine: some View {
        HStack(alignment: .center, spacing: SD.Space.sm) {
            HomeGlyph(symbol: customMonitoringActive ? "sparkles" : Preset.icon(for: activeBase),
                      tint: SD.Colors.accent, wash: SD.Colors.accentMuted, size: 36, squircle: true)
            VStack(alignment: .leading, spacing: 1) {
                Text("Watching for")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textSecondary)
                Text(activeHeading)
                    .font(SD.Typography.headline)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                if let phase = activePhase {
                    Text(phase.word)
                        .font(SD.Typography.caption.weight(.medium))
                        .foregroundStyle(SD.Colors.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Monitoring now: \(activeHeading)" + (activePhase.map { ", \($0.word)" } ?? ""))
        .accessibilityIdentifier("detail.activeMode")
    }

    /// A switch to ANOTHER mode in flight or just failed, said on the card
    /// too: the picker below may be scrolled away. Retry re-sends it.
    @ViewBuilder private var switchProgressLine: some View {
        if let failed = failedSwitch {
            HStack(alignment: .firstTextBaseline, spacing: SD.Space.xs) {
                Label("Didn't switch to \(presetTitle(failed.targetBase)) — \(failed.reason ?? "\(device.name) didn't confirm")",
                      systemImage: "exclamationmark.triangle.fill")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.warning)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: SD.Space.xs)
                Button("Retry") {
                    Task { await runActivation(.init(base: failed.targetBase)) }
                }
                .font(SD.Typography.caption.weight(.semibold))
                .foregroundStyle(SD.Colors.textPrimary)
                .frame(minHeight: 44)
                .contentShape(Rectangle())
                .accessibilityLabel("Retry switching to \(presetTitle(failed.targetBase))")
                .accessibilityIdentifier("detail.switchRetry")
            }
            .accessibilityIdentifier("detail.switchFailed")
        } else if let pending = pendingSwitch, pending.targetBase != activeBase || customReplacesModes {
            HStack(spacing: SD.Space.xs) {
                if deviceLive { ProgressView().controlSize(.small).tint(SD.Colors.textSecondary) }
                Text(deviceLive
                     ? "Switching to \(presetTitle(pending.targetBase)) — waiting for \(device.name) to confirm"
                     : "\(presetTitle(pending.targetBase)) will start when \(device.name) reconnects")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("detail.switching")
        }
    }

    /// ONLINE only with fresh telemetry in a reply from a refresh that
    /// succeeded and is current (ConnectionTruth). Everything on this screen
    /// that says "live" reads this, so no two parts of it can disagree.
    private var presence: ConnectionTruth.Presence {
        device.presence(now: now, lastRefreshFailed: errorMessage != nil)
    }

    private var isNotRefreshed: Bool {
        if case .unknown(.notRefreshed) = presence { return true }
        return false
    }

    private var presenceStatus: SDStatus { SDStatus(presence) }

    /// The monitoring state, from `status` — "Status unknown" whenever the
    /// telemetry is not live, so "All clear" can't stand on an old reply.
    private var monitoringPresentation: MonitoringStatusPresentation? {
        device.monitoringPresentation(live: deviceLive)
    }

    /// Device health, folded to one line until someone opens it: the status
    /// readout above already says whether it is monitoring, so the component
    /// detail is for whoever goes looking.
    /// The device itself: which unit it is, the things you manage about it,
    /// and its health detail, folded until someone opens it.
    private var deviceSection: some View {
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            HomeSectionHeader(title: "Device")
            aboutDevice
            manageCard
            healthSection
        }
    }

    /// Things you do about the device rather than with it. Only actions that
    /// exist: there is no restart or remove endpoint, so neither is offered.
    private var manageCard: some View {
        HomeRowsCard {
            Button { showZones = true } label: {
                HomeRow(icon: "square.dashed", tint: SD.Colors.accent, wash: SD.Colors.accentMuted,
                        title: "Detection areas", detail: "Where rules apply in the picture")
            }
            .buttonStyle(SDUndimmedButtonStyle())
            OrynRowDivider(inset: 32 + SD.Space.sm)
            Button { showDoctor = true } label: {
                HomeRow(icon: "stethoscope", tint: SD.Colors.accent, wash: SD.Colors.accentMuted,
                        title: "Connection help", detail: "Check each step from this iPhone to the camera")
            }
            .buttonStyle(SDUndimmedButtonStyle())
            .accessibilityIdentifier("detail.connectionHelp")
            if state.isDemo {
                OrynRowDivider(inset: 32 + SD.Space.sm)
                Button { showDemoTrigger = true } label: {
                    HomeRow(icon: "play.circle", tint: SD.Colors.accent, wash: SD.Colors.accentMuted,
                            title: "Run a demo alert", detail: "Simulated: see an alert end to end")
                }
                .buttonStyle(SDUndimmedButtonStyle())
            }
        }
    }

    private var healthSection: some View {
        SDCard(padding: 0) {
            VStack(alignment: .leading, spacing: 0) {
                Button {
                    withAnimation(SD.Motion.resolved(SD.Motion.spatial, reduceMotion: reduceMotion)) {
                        healthOverride = !showHealth
                    }
                } label: {
                    HStack(alignment: .center, spacing: SD.Space.sm) {
                        HomeGlyph(symbol: "heart.text.square", tint: healthTint, wash: healthWash, size: 32, squircle: true)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Device health")
                                .font(SD.Typography.body)
                                .foregroundStyle(SD.Colors.textPrimary)
                            Text(healthSummary)
                                .font(SD.Typography.caption)
                                .foregroundStyle(SD.Colors.textSecondary)
                                .multilineTextAlignment(.leading)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: SD.Space.xs)
                        Image(systemName: "chevron.down")
                            .sdScaledFont(13, relativeTo: .footnote, weight: .semibold)
                            .foregroundStyle(SD.Colors.textTertiary)
                            .rotationEffect(.degrees(showHealth ? 180 : 0))
                    }
                    .padding(.vertical, SD.Space.sm)
                    .frame(minHeight: 52)
                    .contentShape(Rectangle())
                }
                .buttonStyle(SDUndimmedButtonStyle())
                .accessibilityLabel("Device health")
                .accessibilityValue(healthSummary)
                .accessibilityHint(showHealth ? "Hides the details" : "Shows camera, AI, network and detection capabilities")
                .accessibilityAddTraits(.isHeader)
                .accessibilityIdentifier("detail.health")

                if showHealth {
                    Rectangle().fill(SD.Colors.border).frame(height: 1)
                        .accessibilityHidden(true)
                    healthCard
                        .padding(.vertical, SD.Space.sm)
                        .transition(.opacity)
                }
            }
            .padding(.horizontal, SD.Space.md)
            .padding(.vertical, SD.Space.xxs)
        }
    }

    /// The health glyph's colours: green only for "reporting, every part working".
    private var healthTint: Color {
        guard deviceLive, device.health != nil else { return SD.Colors.textSecondary }
        return healthNeedsAttention ? SD.Colors.warning : SD.Colors.success
    }

    private var healthWash: Color {
        guard deviceLive, device.health != nil else { return SD.Colors.surfaceRaised }
        return healthNeedsAttention ? SD.Colors.warningMuted : SD.Colors.successMuted
    }

    /// Open by itself when the device isn't reporting or a part says it is
    /// failing or degraded. A part that merely can't say (an "unknown" AI
    /// accelerator on a unit without one) is counted in the summary line but
    /// does not unfold the technical list over the page.
    private var showHealth: Bool { healthOverride ?? healthOpensItself }

    private var healthOpensItself: Bool {
        guard deviceLive, let health = device.health else { return true }
        let parts = [health.camera, health.accelerator, monitoringComponent(health), health.network].compactMap { $0 }
        if parts.contains(where: { $0.isKnown && $0.state != "ok" }) { return true }
        return PerceptionPresentation.degradedSummary(device.status?.perception, live: deviceLive) != nil
    }

    /// Anything short of "reporting, and every component working".
    private var healthNeedsAttention: Bool {
        guard deviceLive, let health = device.health else { return true }
        let parts = [health.camera, health.accelerator, monitoringComponent(health), health.network].compactMap { $0 }
        if parts.contains(where: { $0.state != "ok" }) { return true }
        return PerceptionPresentation.degradedSummary(device.status?.perception, live: deviceLive) != nil
    }

    /// One line from what the device reported this cycle: how many of its
    /// components say they are working. Counted, never estimated.
    private var healthSummary: String {
        guard deviceLive else { return "Appears while the device is reporting." }
        guard let health = device.health else { return "This device isn't reporting its health yet." }
        let parts = [health.camera, health.accelerator, monitoringComponent(health), health.network].compactMap { $0 }
        guard !parts.isEmpty else { return "No components reported." }
        let notOK = parts.filter { $0.state != "ok" }.count
        return notOK == 0
            ? "Everything is working"
            : "\(notOK) of \(parts.count) parts need a look"
    }

    // MARK: Health
    //
    // Every row here is something the Pi observed and sent up this cycle. When
    // the device stops reporting the backend withholds the whole report, so
    // these disappear rather than freezing on their last happy values.

    @ViewBuilder private var healthCard: some View {
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            if let health = device.health, deviceLive {
                healthRow("Camera", systemImage: "camera", health.camera, metric: "fps", suffix: " fps")
                OrynRowDivider(inset: 22 + SD.Space.sm)
                healthRow("AI", systemImage: "cpu", health.accelerator)
                OrynRowDivider(inset: 22 + SD.Space.sm)
                // Stopped on purpose: the pause glyph, not a caution dot.
                healthRow("Monitoring", systemImage: "eye", monitoringComponent(health),
                          paused: monitoringPresentation?.phase == .stopped)
                OrynRowDivider(inset: 22 + SD.Space.sm)
                healthRow("Network", systemImage: "wifi", health.network)
            } else {
                // Online but silent about itself: an older device build that
                // predates health reporting. Offline: the backend withholds a
                // stale report. Either way, say so instead of leaving a gap.
                HStack(alignment: .top, spacing: SD.Space.sm) {
                    Image(systemName: "info.circle")
                        .foregroundStyle(SD.Colors.textTertiary)
                    Text(deviceLive
                         ? "This device isn't reporting its status yet. Update it to see camera and AI health here."
                         : "Health appears here while the device is reporting.")
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            capabilitiesCard
        }
    }

    /// Which unit this is, as the server knows it (M8.4): the device's
    /// identity card — its name, what it is set up for, which physical unit,
    /// its connection and when it last reported. Only stored fields; a field
    /// the device has not sent says so. (No firmware version: the account
    /// server does not report one.)
    private var aboutDevice: some View {
        SDCard {
            VStack(alignment: .leading, spacing: SD.Space.sm) {
                // Stacked at accessibility sizes, where three columns broke
                // the name and "Rename" mid-word.
                (typeSize.isAccessibilitySize
                    ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.sm))
                    : AnyLayout(HStackLayout(alignment: .center, spacing: SD.Space.sm))) {
                    HomeGlyph(symbol: "video", tint: SD.Colors.textPrimary, wash: SD.Colors.surfaceRaised,
                              size: 48, squircle: true)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(device.name)
                            .font(SD.Typography.headline)
                            .foregroundStyle(SD.Colors.textPrimary)
                            .fixedSize(horizontal: false, vertical: true)
                        Text("SensorDyme camera")
                            .font(SD.Typography.caption)
                            .foregroundStyle(SD.Colors.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    if !typeSize.isAccessibilitySize { Spacer(minLength: SD.Space.xs) }
                    Button {
                        newName = device.name
                        showRename = true
                    } label: {
                        Text("Rename")
                            .font(SD.Typography.label.weight(.semibold))
                            .foregroundStyle(SD.Colors.accent)
                            .padding(.horizontal, SD.Space.sm)
                            .frame(minHeight: 34)
                            .background(Capsule().fill(SD.Colors.accentMuted))
                            .frame(minHeight: 44)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(SDPressStyle(scale: 0.95))
                    .accessibilityLabel("Rename device")
                    .accessibilityIdentifier("detail.rename")
                }
                VStack(alignment: .leading, spacing: 0) {
                    HomeFactRow(label: "Connection", value: ConnectionTruth.label(presence))
                    OrynRowDivider(inset: 0)
                    HomeFactRow(label: "Set up for", value: device.status?.roleTitle ?? "Not reported yet")
                    OrynRowDivider(inset: 0)
                    HomeFactRow(label: "Last report", value: device.lastSeen.map {
                        Self.ago(Date(timeIntervalSince1970: $0), now: now)
                    } ?? "Never")
                    OrynRowDivider(inset: 0)
                    HomeFactRow(label: "Device ID", value: device.hardwareId ?? "Not reported yet",
                                mono: device.hardwareId != nil)
                }
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("detail.about")
            }
        }
    }

    /// What the device can detect right now, from `status.capabilities`:
    /// available, starting, or impaired with the device's reason, plus how far
    /// each has been evaluated when the backend says. Empty, with a sentence,
    /// whenever the device isn't reporting: an old list is never shown green.
    @ViewBuilder private var capabilitiesCard: some View {
        let health = CapabilityHealth.rows(status: device.status, online: deviceLive)
        SDEyebrow("Detection capabilities")
            .accessibilityAddTraits(.isHeader)
            .padding(.top, SD.Space.md)
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            if let notice = health.notice {
                HStack(alignment: .top, spacing: SD.Space.sm) {
                    Image(systemName: "questionmark.circle")
                        .foregroundStyle(SD.Colors.textTertiary)
                    Text(notice)
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            // The shared perception engine's components, as the device
            // reports them: one model run feeds every mode that needs it.
            let components = PerceptionPresentation.componentRows(status: device.status, live: deviceLive)
            ForEach(components) { row in
                healthRow(row.title, systemImage: "cpu",
                          HealthComponent(state: row.tone.healthState, detail: row.detail, metrics: nil))
                    .accessibilityIdentifier("perception.\(row.name)")
                OrynRowDivider(inset: 22 + SD.Space.sm)
            }
            ForEach(Array(health.rows.enumerated()), id: \.element.id) { index, row in
                healthRow(row.title, systemImage: capabilityIcon(row.state),
                          HealthComponent(state: row.tone.healthState, detail: row.detail, metrics: nil))
                if index < health.rows.count - 1 {
                    OrynRowDivider(inset: 22 + SD.Space.sm)
                }
            }
            if !health.rows.isEmpty {
                Text("“Producing results” means the capability is running, not that its results are accurate.")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func capabilityIcon(_ state: CapabilityHealthRow.State) -> String {
        switch state {
        case .available: "waveform.path.ecg"
        case .starting: "hourglass"
        case .paused: "pause.circle"
        case .impaired: "exclamationmark.triangle"
        }
    }

    /// The "Monitoring" row: the device's monitoring state (DeviceStatus), in
    /// the health card's own row format. It used to show the inference loop's
    /// health, which reads "ok" on a device that is stopped, or failed because
    /// the face model is gone. The inference component remains the fallback
    /// for a backend that predates the status contract.
    private func monitoringComponent(_ health: DeviceHealthReport) -> HealthComponent? {
        guard let presentation = monitoringPresentation else { return health.inference }
        return HealthComponent(state: presentation.tone.healthState, detail: presentation.detail, metrics: nil)
    }

    @ViewBuilder
    private func healthRow(
        _ title: String,
        systemImage: String,
        _ component: HealthComponent?,
        metric: String? = nil,
        suffix: String = "",
        paused: Bool = false
    ) -> some View {
        if let component {
            HStack(spacing: SD.Space.sm) {
                Image(systemName: systemImage)
                    .sdScaledFont(14, relativeTo: .subheadline)
                    .frame(width: 22)
                    .foregroundStyle(SD.Colors.textTertiary)
                VStack(alignment: .leading, spacing: 1) {
                    Text(title)
                        .font(SD.Typography.body)
                        .foregroundStyle(SD.Colors.textPrimary)
                    // The device's own sentence — "running on the Hailo-8
                    // accelerator", "no new frame for 12.3s" — rather than a
                    // word the app invented on its behalf.
                    Text(component.detail)
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .lineLimit(2)
                }
                Spacer(minLength: SD.Space.xxs)
                if let metric, let value = component.metric(metric) {
                    Text(value + suffix)
                        .font(SD.Typography.caption.monospacedDigit())
                        .foregroundStyle(SD.Colors.textSecondary)
                }
                if paused || component.detail == CapabilityHealth.pausedDetail {
                    // Stopped on purpose (M8.2): paused, not unknown and not a fault.
                    Image(systemName: "pause.circle")
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textTertiary)
                } else if component.isKnown {
                    Circle().fill(component.status.tint).frame(width: 7, height: 7)
                } else {
                    Image(systemName: "questionmark.circle")
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textTertiary)
                }
            }
            .padding(.vertical, 2)
            .accessibilityElement(children: .combine)
            .accessibilityLabel("\(title): \(component.detail)")
        }
    }

    // MARK: Actions
    //
    // Ask Jupiter is the floating dock (JupiterDock): the same flow underneath.
    // The request goes to `/v1/ai/configure`, comes back as a draft, and nothing
    // changes on the device until the person reviews it and taps Activate in
    // AIConfigureView.

    /// The places you go FROM a device, as keys on one row: what it has seen,
    /// where rules apply, and the report. A row of three, stacked at
    /// accessibility sizes.
    private var actionKeys: some View {
        let accessible = typeSize.isAccessibilitySize
        let layout = accessible
            ? AnyLayout(VStackLayout(spacing: SD.Space.xs))
            : AnyLayout(HStackLayout(spacing: SD.Space.xs))
        return layout {
            Button { alertOpenProblem = nil; showHistory = true } label: {
                actionKey(icon: "clock.arrow.circlepath", title: "Activity", attention: alertActive)
            }
            .buttonStyle(SDPressStyle())
            .accessibilityLabel(alertActive ? "Activity, alert in the last minute" : "Activity")
            .accessibilityValue(historyDetail)
            .accessibilityIdentifier("detail.history")

            Button { showZones = true } label: {
                actionKey(icon: "square.dashed", title: "Areas")
            }
            .buttonStyle(SDPressStyle())
            .accessibilityLabel("Detection areas")
            .accessibilityHint("Draw where rules apply")
            .accessibilityIdentifier("detail.zones")

            Button { showReport = true } label: {
                actionKey(icon: "chart.bar", title: "Report")
            }
            .buttonStyle(SDPressStyle())
            .accessibilityLabel("Report")
            .accessibilityHint("Estimates from recent events")

            // M13: the camera full screen with what the AI sees, for showing it.
            Button { openPresentation() } label: {
                actionKey(icon: "play.rectangle", title: "Present")
            }
            .buttonStyle(SDPressStyle())
            .accessibilityLabel("Presentation mode")
            .accessibilityHint("Full screen: the camera, what the AI sees, and the mode switch")
            .accessibilityIdentifier("detail.present")
        }
    }

    /// A key in the row: a tile normally, a full-width row at accessibility
    /// sizes, where four tiles side by side would cut their words.
    @ViewBuilder
    private func actionKey(icon: String, title: String, attention: Bool = false) -> some View {
        if typeSize.isAccessibilitySize {
            HomeRow(icon: icon, tint: SD.Colors.accent, wash: SD.Colors.accentMuted, title: title)
                .padding(.horizontal, SD.Space.md)
                .background(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous).fill(SD.Colors.surface))
        } else {
            HomeActionTile(icon: icon, title: title, attention: attention)
        }
    }

    /// The three latest events on the timeline spine; all of them one tap away.
    private var recentActivity: some View {
        let recent = Array(events.prefix(3))
        return VStack(alignment: .leading, spacing: SD.Space.sm) {
            HomeSectionHeader(title: "Recent activity",
                              actionTitle: events.isEmpty ? nil : "See all",
                              action: { alertOpenProblem = nil; showHistory = true })
            if recent.isEmpty {
                SDCard {
                    if hasLoaded {
                        HStack(alignment: .center, spacing: SD.Space.sm) {
                            HomeGlyph(symbol: "checkmark", tint: SD.Colors.success, wash: SD.Colors.successMuted,
                                      size: 36)
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Nothing to report yet")
                                    .font(SD.Typography.body.weight(.medium))
                                    .foregroundStyle(SD.Colors.textPrimary)
                                Text("Events appear here as soon as \(device.name) sees something worth telling you about.")
                                    .font(SD.Typography.caption)
                                    .foregroundStyle(SD.Colors.textSecondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        .accessibilityElement(children: .combine)
                    } else {
                        SDLoadingState(message: "Loading activity…")
                            .padding(.vertical, -SD.Space.md)
                    }
                }
            } else {
                SDCard(padding: SD.Space.md) {
                    VStack(alignment: .leading, spacing: 0) {
                        ForEach(Array(recent.enumerated()), id: \.element.id) { index, event in
                            TimelineRow(event: event, isLast: index == recent.count - 1,
                                        expanded: expandedEventID == event.id, relativeTime: true,
                                        identifier: "detail.activity.row",
                                        onToggle: { expandedEventID = expandedEventID == event.id ? nil : event.id },
                                        onExplain: { selectedEvent = event })
                        }
                    }
                    .animation(SD.Motion.resolved(SD.Motion.standard, reduceMotion: reduceMotion), value: expandedEventID)
                }
            }
        }
    }

    /// One honest line about the history: the latest event, or that there is none.
    private var historyDetail: String {
        if !hasLoaded && events.isEmpty { return "Loading…" }
        guard let latest = events.first else { return "Nothing to report yet" }
        let title = latest.type.replacingOccurrences(of: "_", with: " ").capitalized
        if let date = latest.date {
            return "\(title) · \(Self.ago(date, now: .now))"
        }
        return title
    }

    private static let relative: RelativeDateTimeFormatter = {
        let formatter = RelativeDateTimeFormatter()
        formatter.unitsStyle = .short
        return formatter
    }()

    /// How long ago, never in the future. `now` advances on the 4 s tick, so
    /// a report that landed since the last tick read "in 0 sec.".
    static func ago(_ date: Date, now: Date) -> String {
        now.timeIntervalSince(date) < 5 ? "Just now" : relative.localizedString(for: date, relativeTo: now)
    }

    // MARK: Mode

    /// Whether custom rules run on the device at all (replacing the mode, or
    /// beside it on an additive role). From the mode the device reports.
    private var customMonitoringActive: Bool { device.customRules != .none }

    /// Whether custom rules have REPLACED the base mode (AI Custom). False on an
    /// additive role, where they run alongside the mode and the mode stays on.
    private var customReplacesModes: Bool { device.customRules == .replacing }

    /// The mode the device runs: the cloud's report, unless the camera itself
    /// confirmed another over the local link moments ago. Never a tap.
    private var activeBase: String {
        ModeSwitchState.effectiveActiveBase(cloud: Preset.split(device.activePreset).base,
                                            local: localConfirmation, now: now)
    }

    /// What the running mode's row says when the device is NOT monitoring
    /// (failed or stopped); nil when it is (or when there is no status).
    private var notMonitoringReason: String? {
        guard let presentation = monitoringPresentation else { return nil }
        switch presentation.phase {
        case .failed: return presentation.detail
        case .stopped: return "Stopped — nothing is monitored until it's resumed"
        default: return nil
        }
    }
    /// The status can't be confirmed (stale health, unknown): the row the
    /// device runs must not read green (M8.1 frozen-health finding).
    private var unconfirmedReason: String? {
        guard let presentation = monitoringPresentation, presentation.phase == .unknown else { return nil }
        return "Status unknown — \(presentation.detail)"
    }
    /// The running variant, from the same report as `activeBase` (none known
    /// while a local confirmation stands in for the cloud's report).
    private var activeVariant: String? {
        let reported = Preset.split(device.activePreset)
        return reported.base == activeBase ? reported.variant : nil
    }

    /// The compact picker: the running mode first, then the modes this device
    /// can run, then the ones its role rules out (quieter, each still opening
    /// Advanced to read why). One tap on a row switches to it with the
    /// catalog's defaults; nothing reads as running until the device says so.
    private var modeLibrary: some View {
        let presets = libraryCatalog.presets
        let running = presets.filter { !customReplacesModes && $0.id == activeBase }
        let rest = presets.filter { customReplacesModes || $0.id != activeBase }
        let available = running + rest.filter { unavailableReason($0.id) == nil }
        let unavailable = rest.filter { unavailableReason($0.id) != nil }
        return VStack(alignment: .leading, spacing: SD.Space.sm) {
            HomeSectionHeader(title: "Monitoring modes",
                              subtitle: "Tap a mode to switch with its standard settings. The slider key has each mode's settings.")

            // What is ACTUALLY running, when it is not one of the presets
            // below. The device reports this itself, so it cannot disagree
            // with what the device is doing.
            if customMonitoringActive, let custom = device.monitoring {
                VStack(alignment: .leading, spacing: SD.Space.xs) {
                    HStack(alignment: .top, spacing: SD.Space.sm) {
                        OrynMark(height: 16, color: SD.Colors.signal)
                            .frame(width: 28, height: 22)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(custom.title)
                                .font(SD.Typography.headline)
                                .foregroundStyle(SD.Colors.textPrimary)
                            Text(customReplacesModes
                                 ? "Set by Jupiter · replaces the modes below"
                                 : "Set by Jupiter · runs alongside the mode below")
                                .font(SD.Typography.caption)
                                .foregroundStyle(SD.Colors.textSecondary)
                            Text(custom.summary)
                                .font(SD.Typography.callout)
                                .foregroundStyle(SD.Colors.textSecondary)
                                .fixedSize(horizontal: false, vertical: true)
                                .padding(.top, SD.Space.xxs)
                            // Alongside a mode, picking the mode again leaves the
                            // rules on (measured against the backend: rules_active
                            // stays 1); their own switches under Custom rules are
                            // what turn them off.
                            Text(customReplacesModes
                                 ? "Pick a mode below to go back to standard monitoring."
                                 : "Turn these rules off with their switches under Custom rules.")
                                .font(SD.Typography.caption)
                                .foregroundStyle(SD.Colors.textTertiary)
                                .fixedSize(horizontal: false, vertical: true)
                                .padding(.top, SD.Space.xxs)
                        }
                        Spacer(minLength: 0)
                    }
                }
                .padding(SD.Space.md)
                .background(
                    RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous)
                        .fill(SD.Colors.surface)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous)
                        .strokeBorder(SD.Colors.border.opacity(0.7), lineWidth: 0.5)
                )
                .sdElevation()
            }

            // The device refused the latest rules (all or nothing) and kept
            // what it was running. They are not shown as running anywhere.
            if let notice = MonitoringStatusPresentation.rejectedRulesNotice(device.status) {
                Label(notice, systemImage: "exclamationmark.triangle")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.danger)
                    .fixedSize(horizontal: false, vertical: true)
            }

            // The built-in list says so: it knows names, not what this
            // device can run or how far anything has been validated.
            if case .builtIn(let reason) = libraryCatalog.source {
                Label(reason, systemImage: "info.circle")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            if !available.isEmpty {
                HomeRowsCard {
                    ForEach(available) { preset in
                        modeRow(preset)
                        if preset.id != available.last?.id { OrynRowDivider(inset: Self.modeGlyphSide + SD.Space.sm) }
                    }
                }
            }

            if !unavailable.isEmpty {
                VStack(alignment: .leading, spacing: SD.Space.xs) {
                    Text("Not available on this device")
                        .font(SD.Typography.label)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityAddTraits(.isHeader)
                        .padding(.top, SD.Space.xs)
                        .padding(.leading, SD.Space.xxs)
                    HomeRowsCard {
                        ForEach(unavailable) { preset in
                            modeRow(preset)
                            if preset.id != unavailable.last?.id {
                                OrynRowDivider(inset: Self.modeGlyphSide + SD.Space.sm)
                            }
                        }
                    }
                }
            }

            nodesSection
                .id("nodes")
                .padding(.top, SD.Space.xs)
        }
    }

    /// The side of a mode row's glyph tile; the row's dividers and the
    /// variant chips start after it.
    private static let modeGlyphSide: CGFloat = 32

    // MARK: Monitoring nodes

    private var perceptionReport: PerceptionReport? { deviceLive ? device.status?.perception : nil }

    /// What the device reports running on its shared perception engine (the
    /// mode, companion nodes, custom rules), and the occupancy companion's
    /// switch. Only shown when the device reports nodes at all.
    @ViewBuilder private var nodesSection: some View {
        if let report = perceptionReport {
            VStack(alignment: .leading, spacing: SD.Space.xs) {
                Text(report.simulated == true ? "Running on this device · simulated" : "Running on this device")
                    .font(SD.Typography.label)
                    .foregroundStyle(SD.Colors.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityAddTraits(.isHeader)
                    .padding(.leading, SD.Space.xxs)
                SDCard {
                    VStack(alignment: .leading, spacing: SD.Space.sm) {
                        ForEach(report.nodes.filter { $0.isRunning || $0.state == "failed" }) { node in
                            nodeRow(node)
                            OrynRowDivider(inset: 0)
                        }
                        occupancyToggle(report)
                    }
                }
            }
            // Its own element, so the id names the section without replacing the
            // rows' and the switch's own ids (journey 24 found no switch).
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("nodes.section")
        }
    }

    private func nodeRow(_ node: MonitoringNode) -> some View {
        let shown = NodePresentation.make(node)
        return HStack(alignment: .firstTextBaseline, spacing: SD.Space.sm) {
            Circle().fill(shown.tone.sdStatus.tint).frame(width: 7, height: 7)
            VStack(alignment: .leading, spacing: 1) {
                Text(shown.title)
                    .font(SD.Typography.body)
                    .foregroundStyle(SD.Colors.textPrimary)
                Text(shown.stateText)
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                if let experimental = NodePresentation.experimentalNote(node) {
                    Text(experimental)
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.warning)
                        .fixedSize(horizontal: false, vertical: true)
                }
                // How far it is validated, as the device reports it: said once,
                // quietly, under the name (the mode library's treatment).
                Label(shown.badge, systemImage: "seal")
                    .font(SD.Typography.caption.weight(.medium))
                    .foregroundStyle(SD.Colors.warning)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 2)
            }
            Spacer(minLength: 0)
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel("\(shown.title): \(shown.stateText). \(shown.badge)"
            + (NodePresentation.experimentalNote(node).map { ". \($0)" } ?? ""))
        .accessibilityIdentifier("node.\(node.id)")
    }

    /// The occupancy companion runs beside the mode on the same detections
    /// (no extra model). The switch shows what the device reports.
    @ViewBuilder private func occupancyToggle(_ report: PerceptionReport) -> some View {
        let reported = CompanionNodeToggle.isOn("people_counter", report: report, live: deviceLive) ?? false
        let pending = nodeRequest.map { $0.id == "people_counter"
            && !CompanionNodeToggle.confirmed("people_counter", wanted: $0.wanted, report: report, live: deviceLive)
            && Date().timeIntervalSince($0.at) < ModeSwitchState.switchTimeout } ?? false
        VStack(alignment: .leading, spacing: SD.Space.xxs) {
            Toggle(isOn: Binding(get: { pending ? (nodeRequest?.wanted ?? reported) : reported },
                                 set: { setNode("people_counter", enabled: $0) })) {
                VStack(alignment: .leading, spacing: 1) {
                    Text("Also count people")
                        .font(SD.Typography.body)
                        .foregroundStyle(SD.Colors.textPrimary)
                    // How far it is validated comes from the device's report when it
                    // is running (it said "Experimental" here while the device called
                    // it "Not yet validated · simulated tests"); never "validated".
                    Text(pending ? "Waiting for \(device.name) to confirm…"
                         : "Occupancy, from the same detections. "
                            + (report.node("people_counter").map { NodePresentation.badge($0) + "." }
                               ?? "Not yet validated."))
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .sdSwitchTint()
            .disabled(pending || !deviceLive)
            .accessibilityIdentifier("node.toggle.people_counter")
            if let message = nodeError ?? DeviceRefusal.forNode("people_counter", status: device.status,
                                                                since: nodeRequest?.at) {
                Text(message)
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.danger)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("node.error.people_counter")
            }
        }
    }

    private func setNode(_ id: String, enabled: Bool) {
        nodeError = nil
        nodeRequest = (id, enabled, Date())
        Task {
            do {
                try await state.backend.setNode(deviceID: device.id, node: id, enabled: enabled)
                await reload()
            } catch let error as APIError where error.isAuthFailure {
                state.expireSession(error.message)
            } catch let error as APIError {
                nodeRequest = nil
                nodeError = error.endpointMissing ? ServerSupport.notSupported
                    : RefusalText.message(code: error.code, reason: error.message, fallback: error.message)
            } catch {
                nodeRequest = nil
                nodeError = error.localizedDescription
            }
        }
    }

    /// The single source of truth for a mode row's state — see
    /// ModeSwitchState.swift for why "active"/"switching" alone weren't
    /// enough: no distinct failure state, no offline state, no timeout.
    /// `now: .now` is what lets a stuck switch age past switchTimeout and
    /// flip to failed on the app's own 4s refresh cycle, with no separate
    /// timer needed.
    /// Only custom rules that REPLACE the modes stop a mode row reading active;
    /// rules running alongside (an additive role) leave the mode running.
    private func rowState(_ preset: CatalogPreset) -> ModeRowState {
        ModeSwitchState.state(
            for: preset.id, activeBase: activeBase, customMonitoringActive: customReplacesModes,
            pending: pendingSwitch, deviceOnline: deviceLive, failure: failedSwitch, now: .now,
            unavailable: unavailableReason(preset.id), notMonitoring: notMonitoringReason,
            unconfirmed: unconfirmedReason
        )
    }

    private func validation(_ preset: CatalogPreset) -> ValidationPresentation? {
        libraryCatalog.isBuiltIn ? nil
            : ValidationPresentation.make(devicePresets?.state(for: preset.id)?.validationStatus ?? preset.validation.status)
    }

    private func modeRow(_ preset: CatalogPreset) -> some View {
        let state = rowState(preset)
        return VStack(alignment: .leading, spacing: SD.Space.xs) {
            HStack(alignment: .center, spacing: SD.Space.xxs) {
                modeRowButton(preset, state: state)
                advancedButton(preset)
            }
            // Tuning variants, shown only for the mode currently running.
            if state.isSelected && !preset.variants.isEmpty {
                variantChips(preset)
            }
        }
    }

    /// What one tap on a row does, by its state: switch (with the catalog's
    /// defaults, no settings), retry a failed switch, or open Advanced for a
    /// mode that already runs or that this device can't run (to read why).
    private enum RowTap { case activate, advanced, none }

    private func rowTap(_ state: ModeRowState) -> RowTap {
        switch state {
        case .inactive, .failed: .activate
        case .active, .activeNotMonitoring, .activeUnconfirmed, .unavailable: .advanced
        case .switching, .queuedOffline: .none
        }
    }

    private func modeRowButton(_ preset: CatalogPreset, state: ModeRowState) -> some View {
        let tap = rowTap(state)
        return Button {
            switch tap {
            case .activate: Task { await runActivation(.init(base: preset.id)) }
            case .advanced: presetSheet = preset
            case .none: break
            }
        } label: {
            HStack(alignment: .center, spacing: SD.Space.sm) {
                // The zoom into the mode's detail grows from its glyph: a zoom source
                // draws a soft system shadow, which on the whole row read as a grey
                // slab on the white card.
                modeGlyph(preset.id, active: state.isSelected, unavailable: state.isUnavailable)
                    .sdZoomSource(.mode(preset.id), in: zoomNS, cornerRadius: SD.Radius.sm, enabled: zoomEnabled)
                modeRowText(preset, state: state)
                Spacer(minLength: SD.Space.xxs)
                modeStateGlyph(state)
            }
            .padding(.vertical, SD.Space.sm)
            .contentShape(Rectangle())
        }
        .buttonStyle(SDUndimmedButtonStyle())
        // Switching or queued: the row is waiting for the device, and a tap
        // would do nothing. Disabled (not dimmed: the row's own glyph says
        // why), so VoiceOver does not offer it as a button that acts.
        .disabled(tap == .none)
        .sensoryFeedback(.impact(weight: .light), trigger: pendingSwitch?.targetBase == preset.id) { _, new in new }
        // The row's state was a checkmark or spinner alone: said here too.
        .accessibilityValue(state.spokenValue)
        .accessibilityHint({
            switch tap {
            case .activate:
                if case .failed = state { return "Tries the switch again" }
                return "Switches to this mode with its standard settings"
            case .advanced: return state.isUnavailable ? "Opens why it isn't available here" : "Opens its advanced settings"
            case .none: return "Waiting for the device to answer"
            }
        }())
        .accessibilityAddTraits(state.isSelected ? .isSelected : [])
        .accessibilityIdentifier("preset.row.\(preset.id)")
    }

    private func modeRowText(_ preset: CatalogPreset, state: ModeRowState) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            // Unavailable reads quieter than the others, at a contrast that can
            // still be read (textDisabled is 3.9:1).
            Text(preset.title)
                .font(SD.Typography.body)
                .foregroundStyle(state.isUnavailable ? SD.Colors.textTertiary : SD.Colors.textPrimary)
                .fixedSize(horizontal: false, vertical: true)
            modeRowDetail(preset, state: state)
        }
    }

    /// The line under a mode's name: its state when that is the news, else what
    /// it watches for.
    @ViewBuilder
    private func modeRowDetail(_ preset: CatalogPreset, state: ModeRowState) -> some View {
        switch state {
        case .failed(let message):
            detailLine(message, SD.Colors.danger)
        case .unavailable(let reason):
            // textSecondary: the reason is the point of the row, and
            // textTertiary at caption size failed the audit's contrast.
            detailLine(reason, SD.Colors.textSecondary)
        case .queuedOffline:
            detailLine("Device offline — will apply when it reconnects", SD.Colors.warning)
        case .activeNotMonitoring(let message):
            detailLine(message, SD.Colors.danger)
        case .activeUnconfirmed(let message):
            detailLine(message, SD.Colors.warning)
        case .switching:
            detailLine("Switching — waiting for \(device.name) to confirm", SD.Colors.textSecondary)
        case .active:
            detailLine("Running on \(device.name)", SD.Colors.textSecondary)
        case .inactive:
            if !preset.description.isEmpty {
                Text(preset.description)
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .multilineTextAlignment(.leading)
                    .lineLimit(2)
            }
        }
    }

    private func detailLine(_ text: String, _ color: Color) -> some View {
        Text(text)
            .font(SD.Typography.caption)
            .foregroundStyle(color)
            .multilineTextAlignment(.leading)
            .fixedSize(horizontal: false, vertical: true)
    }

    /// Advanced: settings, when it alerts, limitations, what it needs and how
    /// far it has been tested. Never in the way of a switch, always reachable,
    /// also for a mode that can't be picked here. (The old info button opened
    /// the same sheet as the row; the row now switches.)
    private func advancedButton(_ preset: CatalogPreset) -> some View {
        Button { presetSheet = preset } label: {
            Image(systemName: "slider.horizontal.3")
                .sdScaledFont(15, relativeTo: .subheadline)
                .foregroundStyle(SD.Colors.textSecondary)
                .frame(width: 44, height: 44)  // the minimum touch target
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("\(preset.title) advanced settings")
        .accessibilityHint("Settings, when it alerts, limitations, what it needs")
        // The id the UI journeys open the sheet with (07, 23).
        .accessibilityIdentifier("preset.info.\(preset.id)")
    }

    /// The running mode's tuning variants. Selected from what the device
    /// reports, never from the tap.
    private func variantChips(_ preset: CatalogPreset) -> some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: SD.Space.xs) {
                ForEach(preset.variants) { variant in
                    variantChip(preset, variant)
                }
            }
            .padding(.leading, Self.modeGlyphSide + SD.Space.sm + SD.Space.md)
            .padding(.trailing, SD.Space.md)
            .padding(.bottom, SD.Space.xs)
        }
        // Scrolls edge to edge of the card, so a chip slides under its rim
        // rather than being cut at the text margin.
        .padding(.horizontal, -SD.Space.md)
    }

    private func variantChip(_ preset: CatalogPreset, _ variant: PresetVariantInfo) -> some View {
        let selected = (activeVariant ?? preset.variants.first?.id) == variant.id
        return Button {
            guard !selected else { return }
            Task { await runActivation(.init(base: preset.id, variant: variant.id)) }
        } label: {
            Text(variant.title)
                .font(SD.Typography.caption.weight(.semibold))
                .foregroundStyle(selected ? SD.Colors.textOnAccent : SD.Colors.textSecondary)
                .padding(.horizontal, SD.Space.sm + 2)
                .frame(minHeight: 34)
                .background(Capsule().fill(selected ? SD.Colors.accent : SD.Colors.surfaceRaised))
                .frame(minHeight: 44)
                .contentShape(Rectangle())
        }
        .buttonStyle(SDPressStyle(scale: 0.95))
        // Selection was shown by colour only.
        .accessibilityAddTraits(selected ? .isSelected : [])
        .accessibilityLabel("\(preset.title): \(variant.title)")
        .accessibilityIdentifier("preset.variant.\(variant.id)")
    }

    /// The mode's symbol on its tile: the accent wash when it runs, quiet otherwise.
    private func modeGlyph(_ id: String, active: Bool, unavailable: Bool) -> some View {
        let color = active ? SD.Colors.accent : (unavailable ? SD.Colors.textTertiary : SD.Colors.textSecondary)
        return Image(systemName: Preset.icon(for: id))
            .sdScaledFont(14, relativeTo: .subheadline, weight: .semibold)
            .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
            .foregroundStyle(color)
            .frame(width: Self.modeGlyphSide, height: Self.modeGlyphSide)
            .background(
                RoundedRectangle(cornerRadius: SD.Radius.sm, style: .continuous)
                    .fill(active ? SD.Colors.accentMuted : SD.Colors.surfaceRaised)
            )
            .accessibilityHidden(true)
    }

    /// The row's state as a symbol (its words are in the row and its value).
    @ViewBuilder
    private func modeStateGlyph(_ rowState: ModeRowState) -> some View {
        switch rowState {
        case .active:
            Image(systemName: "checkmark.circle.fill")
                .foregroundStyle(SD.Colors.success)
        case .switching:
            ProgressView().controlSize(.small).tint(SD.Colors.textSecondary)
        case .queuedOffline:
            Image(systemName: "wifi.slash")
                .foregroundStyle(SD.Colors.warning)
        case .failed:
            // Inline Retry: the row's tap sends it again.
            HStack(spacing: 4) {
                Image(systemName: "arrow.clockwise")
                Text("Retry")
            }
            .font(SD.Typography.caption.weight(.semibold))
            .foregroundStyle(SD.Colors.textPrimary)
            .padding(.horizontal, SD.Space.sm)
            .frame(minHeight: 30)
            .background(Capsule().fill(SD.Colors.surfaceRaised))
        case .activeNotMonitoring:
            // Selected, not protecting: never the green check.
            Image(systemName: "exclamationmark.circle.fill")
                .foregroundStyle(SD.Colors.danger)
        case .activeUnconfirmed:
            // Selected, but not confirmed: neither green nor a failure.
            Image(systemName: "questionmark.circle.fill")
                .foregroundStyle(SD.Colors.warning)
        case .inactive, .unavailable:
            EmptyView()
        }
    }

    // MARK: Preset library

    /// The server's catalog once loaded; until then (and when it has none) the
    /// built-in list, labelled as such.
    private var libraryCatalog: PresetCatalog {
        catalog ?? Preset.builtInCatalog(reason: PresetCatalog.builtInBecauseUnreachable)
    }

    private func presetTitle(_ name: String?) -> String {
        catalog?.title(for: name) ?? Preset.title(for: name)
    }

    /// Why a preset can't be picked here: the device's own answer when the
    /// server has GET /v1/devices/{id}/presets, else the role in `status`.
    private func unavailableReason(_ id: String) -> String? {
        if let devicePresets {
            let availability = PresetAvailability.make(devicePresets.state(for: id), roleTitle: device.status?.roleTitle)
            return availability.blocksSelection ? (availability.note ?? "Not available on this device") : nil
        }
        return MonitoringStatusPresentation.presetUnavailableReason(id, status: device.status)
    }

    private func loadPresetLibrary() async {
        if catalog == nil || (catalog?.isBuiltIn == true && !catalogMissing) {
            do {
                catalog = try await state.backend.presetCatalog()
            } catch let error as APIError where error.endpointMissing {
                catalogMissing = true
                catalog = Preset.builtInCatalog(reason: PresetCatalog.builtInBecauseOldServer)
            } catch {
                if catalog == nil { catalog = Preset.builtInCatalog(reason: PresetCatalog.builtInBecauseUnreachable) }
            }
        }
        guard !devicePresetsMissing else { return }
        do {
            let fetched = try await state.backend.devicePresets(deviceID: device.id)
            devicePresets = fetched
            presetCommand = fetched.presetCommand
        } catch let error as APIError where error.endpointMissing {
            devicePresetsMissing = true
            devicePresets = nil
            presetCommand = nil
        } catch {
            // Not kept: an old "available" must not outlive the answer. The
            // role in `status` stands in until the next load succeeds.
            devicePresets = nil
        }
    }

    // MARK: Custom rules

    /// Online and reporting. Nothing is shown as running otherwise.
    private var deviceLive: Bool { presence.isOnline }

    private func loadRules() async {
        if rulesLoad == .unsupported { return }
        do {
            rulesLoad = .loaded(try await state.backend.deviceRules(deviceID: device.id))
        } catch let error as APIError where error.endpointMissing {
            rulesLoad = .unsupported
        } catch {
            if case .loaded = rulesLoad { return }  // keep the list; the banner says the server is unreachable
            rulesLoad = .failed(error.localizedDescription)
        }
    }

    /// PATCH the rule, then re-read the list: the toggle shows what the
    /// server answered, never an optimistic flip.
    private func toggleRule(_ rule: DeviceRule, enabled: Bool) {
        rulesBusy.insert(rule.id)
        ruleToggleError = nil
        Task {
            defer { rulesBusy.remove(rule.id) }
            do {
                try await state.backend.setRuleEnabled(deviceID: device.id, ruleID: rule.id, enabled: enabled)
            } catch let error as APIError where error.isAuthFailure {
                state.expireSession(error.message)
                return
            } catch let error as APIError {
                ruleToggleError = RuleToggleError.message(code: error.code, detail: error.message,
                                                          endpointMissing: error.endpointMissing)
            } catch {
                ruleToggleError = error.localizedDescription
            }
            await loadRules()
        }
    }

    // MARK: Stop / resume

    private var protectionReport: ProtectionReport {
        ProtectionReport(status: device.status, live: deviceLive)
    }

    /// The control the device's state calls for, beside the readout: Stop
    /// while it monitors, Resume (the primary action) once it has stopped.
    /// Never "Stopped" before the device says so: what is in flight is said
    /// under the readout (`protectionNote`) until the device confirms.
    @ViewBuilder private var protectionControl: some View {
        let report = protectionReport
        let phase = ProtectionControl.phase(protectionRequest, report: report, now: .now)
        let action = protectionRequest?.action ?? ProtectionControl.offeredAction(report)
        let pending: Bool = { if case .pending = phase { return true }; return false }()
        let busy = protectionSending || pending
        let disabled = busy || protectionUnsupported != nil || device.status == nil
        let resume = action == .resume
        let title = busy ? "\(action.progressive)…" : action.verb
        let detail: String = {
            switch phase {
            case .pending: return "Waiting for \(device.name) to confirm"
            case .overdue: return "Not confirmed yet — tap to send again"
            case .confirmed(let text), .failed(let text), .mismatch(let text): return text
            case .idle: break
            }
            if let notice = protectionNotice, Date().timeIntervalSince(notice.at) < 20 { return notice.text }
            if device.status == nil { return "Not supported by this server" }
            switch ProtectionControl.isStopped(report) {
            case true?: return "Stopped — nothing is being watched"
            case false?: return "Pause all monitoring and alerts"
            case nil: return "Status unknown — the device isn't reporting"
            }
        }()

        Button {
            protectionTaps += 1
            if action == .stop { confirmStop = true } else { sendProtection(.resume) }
        } label: {
            HStack(spacing: 6) {
                if busy {
                    ProgressView().controlSize(.small)
                        .tint(resume ? SD.Colors.textOnAccent : SD.Colors.textPrimary)
                } else {
                    Image(systemName: resume ? "play.fill" : "pause.fill")
                        .sdScaledFont(11, relativeTo: .caption, weight: .bold)
                }
                Text(title)
                    .font(SD.Typography.label.weight(.semibold))
                    .fixedSize(horizontal: false, vertical: true)
            }
            .foregroundStyle(resume ? SD.Colors.textOnAccent : SD.Colors.textPrimary)
            .padding(.horizontal, SD.Space.md)
            .frame(minHeight: 44)
            .background(Capsule().fill(resume ? SD.Colors.accent : SD.Colors.surfaceRaised))
            .contentShape(Capsule())
            .opacity(disabled ? 0.45 : 1)
        }
        .buttonStyle(SDPressStyle(scale: 0.96))
        .disabled(disabled)
        .sensoryFeedback(.impact(weight: .light), trigger: protectionTaps)
        .accessibilityLabel("\(title), \(detail)")
        .accessibilityIdentifier("detail.protection")
    }

    /// What a stop or resume is doing, or why it can't be offered: said under
    /// the readout, in the device's terms.
    private var protectionNote: (text: String, color: Color)? {
        let report = protectionReport
        let phase = ProtectionControl.phase(protectionRequest, report: report, now: .now)
        if let protectionUnsupported { return (protectionUnsupported, SD.Colors.textTertiary) }
        if let protectionError { return (protectionError, SD.Colors.danger) }
        switch phase {
        case .pending(let text): return (text, SD.Colors.textSecondary)
        case .overdue(let text): return (text, SD.Colors.warning)
        case .confirmed(let text): return (text, SD.Colors.textSecondary)
        case .failed(let text), .mismatch(let text): return (text, SD.Colors.warning)
        case .idle: break
        }
        if let notice = protectionNotice, Date().timeIntervalSince(notice.at) < 20 {
            return (notice.text, notice.confirmed ? SD.Colors.textSecondary : SD.Colors.warning)
        }
        if device.status == nil {
            return ("This server doesn't report monitoring state, so a stop or resume couldn't be confirmed.",
                    SD.Colors.textTertiary)
        }
        return nil
    }

    private func sendProtection(_ action: ProtectionAction) {
        protectionSending = true
        protectionError = nil
        protectionNotice = nil
        // M12 (LOCAL_ACCESS.md): the camera answers this iPhone directly on
        // this network, so the request goes to it signed, not round the
        // account server. Confirmed only from the camera's own /api/state; the
        // account learns of it from the camera's next report.
        if !state.isDemo, let hardwareID = device.hardwareId, LocalAccessCenter.shared.isReady(hardwareID) {
            Task {
                defer { protectionSending = false }
                switch await LocalAccessCenter.shared.setProtection(hardwareID, stop: action == .stop) {
                case .success(let outcome):
                    protectionNotice = ("\(outcome.text) (direct, on this network)", Date(), outcome.isConfirmed)
                case .failure(let error):
                    protectionError = error.message
                }
                await reload()
            }
            return
        }
        Task {
            defer { protectionSending = false }
            do {
                // `confirm` is true only for a stop, and only after the dialog.
                let command = try await state.backend.setProtection(
                    deviceID: device.id, action: action, confirm: action == .stop)
                protectionRequest = ProtectionRequest(action: action, commandID: command.commandID, requestedAt: Date())
                await reload()
            } catch let error as APIError where error.isAuthFailure {
                state.expireSession(error.message)
            } catch let error as APIError {
                let message = ProtectionControl.refusal(code: error.code, detail: error.message,
                                                        endpointMissing: error.endpointMissing)
                if error.code == "firmware_unsupported" || error.endpointMissing {
                    protectionUnsupported = message
                } else {
                    protectionError = message
                }
            } catch {
                protectionError = error.localizedDescription
            }
        }
    }

    /// Once the device applied the request, say so for a while and stop
    /// tracking it: a later stop or resume from elsewhere must not be read
    /// against this one.
    private func settleProtection() {
        // Any final outcome (M8.3: confirmed, failed, mismatch) ends the wait.
        guard let request = protectionRequest,
              case let phase = ProtectionControl.phase(request, report: protectionReport, now: Date()),
              phase.isFinal, let text = phase.text
        else { return }
        protectionRequest = nil
        let confirmed: Bool = { if case .confirmed = phase { return true }; return false }()
        protectionNotice = (text, Date(), confirmed)
    }

    // Recent activity moved to EventHistoryView (Manage → Event history). The
    // events are still loaded here: they drive `alertActive`, the
    // notification-tap → alert sheet, and the history row's summary.

    /// Presentation's switch ("base" or "base:variant"): the same activation
    /// as every other surface.
    private func setMode(_ name: String) {
        let parsed = Preset.split(name)
        Task { await runActivation(.init(base: parsed.base, variant: parsed.variant)) }
    }

    /// The one way this screen switches mode (ModeActivation): the picker,
    /// variant chips, Retry, presentation and the Advanced sheet all come
    /// here. The transport is chosen once (the camera directly when it answers
    /// this iPhone, else the cloud); "Switching" shows before any round trip;
    /// the row reads running only once the DEVICE reports it. nil when the tap
    /// would change nothing.
    @discardableResult
    private func runActivation(_ input: ModeActivation.Request) async -> ModeActivation.Result? {
        // Only refuse a tap that would change nothing. A second tap re-targets
        // (the server is last-write-wins), and tapping the mode that preceded
        // AI Custom is real work (it ends custom monitoring), so it is sent.
        let alreadyRunning = input.name == device.activePreset
            || (input.variant == nil && localConfirmation?.base == input.base && activeBase == input.base)
        guard !(input.changedSettings.isEmpty && !customMonitoringActive && alreadyRunning) else { return nil }

        var request = input
        if request.knownCloudCommandID == nil, let command = presetCommand, command.isPending {
            request.knownCloudCommandID = command.id
        }
        // A new tap supersedes any earlier failure: the old one no longer
        // describes what the person is doing.
        failedSwitch = nil
        let token = setModeGuard.begin()
        let transport = LiveModeActivationTransport(state: state, deviceID: device.id, hardwareID: device.hardwareId)
        let result = await ModeActivation.activate(request, via: transport, onUpdate: { update in
            guard setModeGuard.isLatest(token) else { return }
            switch update {
            case .started(let pending):
                pendingSwitch = pending
            case .finished(let result):
                if case .confirmed(let confirmation, _) = result { localConfirmation = confirmation }
                if case .sessionExpired(let message) = result { state.expireSession(message) }
                let applied = ModeActivation.apply(result)
                pendingSwitch = applied.pending
                failedSwitch = applied.failure
            }
            announceModeStates()
        })
        if setModeGuard.isLatest(token) { await reload() }
        return result
    }

    /// One VoiceOver sentence per mode-switch transition (ModeSwitchAnnouncer):
    /// "Switching to X", "X is running", "X didn't switch. <why>". The first
    /// state seen for a mode is only remembered.
    private func announceModeStates() {
        for preset in libraryCatalog.presets {
            let phase = ModeSwitchState.phase(rowState(preset), pending: pendingSwitch, failure: failedSwitch)
            if let sentence = announcer.announcement(mode: preset.id, title: preset.title, phase: phase) {
                AccessibilityNotification.Announcement(sentence).post()
            }
        }
    }

    private func reload() async {
        let token = reloadGuard.begin()
        // Captured before either network call — this is what lets
        // syncPendingSwitch tell "a tap that happened while I was already in
        // flight" apart from "a tap that happened before I even started",
        // which is the only distinction that matters for not clobbering it.
        let reloadStartedAt = Date()
        do {
            let all = try await state.backend.devices()
            guard reloadGuard.isLatest(token) else { return }
            guard let fresh = all.first(where: { $0.id == device.id }) else {
                // Removed from the account (or moved to another): it used to keep
                // the last reading on screen, ONLINE, polling for ever in silence.
                errorTitle = "\(device.name) is no longer on this account"
                errorMessage = "The server no longer lists this device for your account. Go back to Your Devices."
                hasLoaded = true
                return
            }
            device = fresh
            now = Date()
            settleProtection()
            // The library, the device's availability and the mode request's
            // lifecycle (preset_command). Each says "not supported by this
            // server" on its own when the endpoint is missing, and none of
            // them fails the screen. Before the switch is reconciled: the
            // lifecycle, not desired_preset, says whether it is still going.
            await loadPresetLibrary()
            guard reloadGuard.isLatest(token) else { return }
            reconcileSwitch(from: fresh, reloadStartedAt: reloadStartedAt)
            announceModeStates()
            let fetchedEvents = try await state.backend.events(deviceID: device.id, limit: 200)
            guard reloadGuard.isLatest(token) else { return }
            // Merged like Activity (M8.3 EventFeed): one copy per event, a
            // newer alert report never replaced by a stale poll, newest first.
            events = EventFeed.merge(events, fetchedEvents)
            await loadRules()
            // The notifier dedupes by event id, so calling this on every poll
            // announces each alert exactly once.
            // AlertWatcher owns notifications now, from the app root, so it
            // works on every screen. Announcing here as well duplicated the
            // work on the one screen that was already the busiest.
            errorMessage = nil
            errorTitle = nil
        } catch let error as APIError where error.isAuthFailure {
            guard reloadGuard.isLatest(token) else { return }
            state.expireSession(error.message)
        } catch {
            guard reloadGuard.isLatest(token) else { return }
            errorMessage = error.localizedDescription
            errorTitle = (error as? APIError)?.title
        }
        if reloadGuard.isLatest(token) { hasLoaded = true }
    }

    /// Reconcile the tracked switch with the server's own record of it
    /// (ModeSwitchState.reconcile): the backend's preset_command when it has
    /// one, else desired_preset as before. A request the backend says is over
    /// never re-arms "Switching" (A1-2, BE-2); a switch made over the local
    /// link is settled by the camera's answer, never by a cloud snapshot
    /// (A1-6); a tap made after this reload began is left alone.
    private func reconcileSwitch(from fresh: Device, reloadStartedAt: Date) {
        let refusal = pendingSwitch.flatMap {
            DeviceRefusal.forPreset($0.targetBase, status: fresh.status, since: $0.requestedAt)
        }
        let reconciled = ModeSwitchState.reconcile(
            pending: pendingSwitch, failure: failedSwitch, desiredPreset: fresh.desiredPreset,
            command: presetCommand, deviceRefusal: refusal, reloadStartedAt: reloadStartedAt, now: Date())
        pendingSwitch = reconciled.pending
        failedSwitch = reconciled.failure
        // The cloud has caught up with the camera (or the hold ran out).
        if let local = localConfirmation,
           Preset.split(fresh.activePreset).base == local.base
            || Date().timeIntervalSince(local.at) > ModeSwitchState.localConfirmationHold {
            localConfirmation = nil
        }
    }
}

/// An Ask Jupiter screen to present, with the request it opens with.
private struct JupiterSheet: Identifiable {
    let id = UUID()
    let prompt: String
}
