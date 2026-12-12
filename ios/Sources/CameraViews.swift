import SwiftUI

// MARK: - The camera on the device screen
//
// The centrepiece of the device home: the real picture when the phone can
// reach the device on the LAN (MJPEG, one shared stream), the demo feed in demo
// mode, and otherwise a placeholder that says plainly why there is no picture.
// Never a fake snapshot: the backend holds no frames (privacy by design).

extension StatusTone {
    /// The design-system colour for a tone.
    var tint: Color {
        switch self {
        case .ok: SD.Colors.success
        case .caution: SD.Colors.warning
        case .critical: SD.Colors.danger
        case .neutral: SD.Colors.textTertiary
        }
    }
}

extension InstrumentState.Kind {
    /// The readout symbol's colour, wherever monitoring state is shown. By
    /// kind, not tone alone: a deliberate stop is not a warning, it is simply
    /// off (steel, with the pause symbol). Failed and degraded keep theirs.
    var tint: Color {
        switch self {
        case .ready: SD.Colors.success
        case .alert, .failed: SD.Colors.danger
        case .starting, .degraded, .stale: SD.Colors.warning
        case .stopped: SD.Colors.textSecondary
        case .offline, .unknown, .connecting: SD.Colors.textTertiary
        }
    }
}

extension MonitoringStatusPresentation.Phase {
    /// The instrument's kind for a live device in this phase (symbols and
    /// tints shared with the device screen's readout).
    var instrumentKind: InstrumentState.Kind {
        switch self {
        case .ready: .ready
        case .starting: .starting
        case .degraded: .degraded
        case .stopped: .stopped
        case .failed: .failed
        case .unknown: .unknown
        }
    }
}

/// Whether this phone can show a device's live picture, and from where. The
/// same rule FeedCard has always used (FeedLink), in one place.
struct CameraSource {
    enum Kind { case demo, live(URL), none }
    let kind: Kind

    @MainActor
    init(state: AppState, device: Device) {
        if state.isDemo {
            kind = .demo
        } else if !state.deviceLocalURL.isEmpty, let url = URL(string: state.deviceLocalURL),
                  FeedLink.showsLiveFeed(deviceHardwareID: device.hardwareId,
                                         linkedID: state.linkedDeviceID,
                                         accountDeviceCount: state.accountDeviceCount) {
            kind = .live(url)
        } else {
            kind = .none
        }
    }

    var hasPicture: Bool {
        if case .none = kind { return false }
        return true
    }
}

/// The inline camera: picture, a frame whose tone follows the device's state,
/// and the controls floating over it.
struct CameraViewport: View {
    @EnvironmentObject private var state: AppState
    let device: Device
    let instrument: InstrumentState
    let session: LiveFeedSession
    /// M13: draw what the AI saw over the picture. The clean picture is the default.
    @Binding var aiView: Bool
    var onExpand: () -> Void

    private var source: CameraSource { CameraSource(state: state, device: device) }

    /// The frame is quiet unless the device itself is in trouble: a failure in
    /// danger, a degradation in amber. An alert never changes it: a detection
    /// reaches the person as a notification, a sound and an Activity entry,
    /// not as a red border around the live picture. Ready is not outlined in
    /// green: the readout below says it, and a green box reads as "safe".
    private var frameColor: Color {
        switch instrument.kind {
        case .failed: SD.Colors.danger
        case .degraded: SD.Colors.warning.opacity(0.7)
        default: SD.Colors.plateEdge
        }
    }

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: SD.Radius.camera, style: .continuous)
        ZStack {
            switch source.kind {
            case .demo:
                SimulatedFeedView(preset: device.activePreset ?? "driver_safety", alert: instrument.kind == .alert)
                    .aspectRatio(4 / 3, contentMode: .fit)
                    // Chips over footage: capped, never truncated (M8.4 AX audit).
                    .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                    .accessibilityShowsLargeContentViewer()
            case .live(let url):
                MJPEGView(url: url, session: session, hardwareID: device.hardwareId, aiView: aiView)
                CameraOffCover(reader: session.reader)
            case .none:
                CameraPlaceholder(interrupted: instrument.isInterrupted)
            }
        }
        .frame(maxWidth: .infinity)
        .clipShape(shape)
        .overlay(shape.strokeBorder(frameColor, lineWidth: 1))
        .overlay(alignment: .topLeading) {
            if case .live = source.kind {
                VStack(alignment: .leading, spacing: 6) {
                    MJPEGLiveIndicator(reader: session.reader, monitoringStopped: instrument.kind == .stopped)
                        .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                        .accessibilityShowsLargeContentViewer()
                    if aiView {
                        AIViewChrome(model: session.reader.overlayModel, compact: true)
                            .transition(.opacity)
                    }
                }
                .padding(SD.Space.sm)
            }
        }
        .overlay(alignment: .topTrailing) {
            if case .live = source.kind {
                SimulatedBadgeIfNeeded(model: session.reader.overlayModel)
                    .padding(SD.Space.sm)
            }
        }
        .overlay(alignment: .bottomLeading) {
            if case .live = source.kind {
                AIViewToggle(isOn: $aiView)
                    .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                    .accessibilityShowsLargeContentViewer()
                    .padding(SD.Space.xxs)
                    .padding(.leading, SD.Space.xxs)
            }
        }
        .overlay(alignment: .bottomTrailing) {
            if source.hasPicture {
                Button(action: onExpand) {
                    Image(systemName: "arrow.up.left.and.arrow.down.right")
                        .sdScaledFont(13, relativeTo: .footnote, weight: .semibold)
                        // Drawn in a fixed frame: past XXXL the glyph would overflow it.
                        .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                        .foregroundStyle(SD.Colors.textPrimary)
                        .frame(width: 36, height: 36)
                        .background(Circle().fill(SD.Colors.plate))
                        .overlay(Circle().strokeBorder(SD.Colors.plateEdge, lineWidth: 1))
                        .frame(width: 44, height: 44)
                        .contentShape(Rectangle())
                }
                .buttonStyle(SDPressStyle(scale: 0.92))
                .padding(SD.Space.xxs)
                .accessibilityLabel("Full screen camera")
                .accessibilityIdentifier("camera.expand")
            }
        }
        // Everything here is drawn over the black canvas, in both themes.
        .environment(\.colorScheme, .dark)
        .sdAnimation(SD.Motion.status, value: instrument.kind)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("camera.viewport")
    }
}

/// Why there is no picture, in the camera's own shape: a viewfinder, the
/// reason, and nothing pretending to be footage. Dimmed while the device isn't
/// reporting, so the screen visibly stops looking live.
struct CameraPlaceholder: View {
    var interrupted = false

    var body: some View {
        // No longer "set the device address in Settings": nobody types an
        // address any more; the device is found over Bonjour, and the only
        // thing a person can do about an empty address is get the device
        // powered on and onto this Wi-Fi.
        ViewportMessage(symbol: interrupted ? "video.slash" : "video",
                        full: CameraTextPolicy.placeholder, short: CameraTextPolicy.placeholderShort,
                        cornerOpacity: interrupted ? 0.12 : 0.22)
    }
}

/// The words inside the camera's frame, sized to stay inside it (M8.4 AX
/// audit: at AX5 the long sentence ran past the viewport and under the tab
/// bar). At an accessibility size the short wording is used; what remains may
/// scale to `CameraTextPolicy.minimumScale` and is bounded to `maxLines`.
struct ViewportMessage: View {
    let symbol: String
    let full: CameraTextPolicy.Copy
    let short: CameraTextPolicy.Copy
    var cornerOpacity: Double = 0.12
    /// The viewfinder marks. Off under the live-indicator chips (camera off
    /// while stopped), whose top-left chip sat on the top-left mark.
    var showsCorners = true

    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        let copy = CameraTextPolicy.copy(full, short: short, accessibilitySize: typeSize.isAccessibilitySize)
        ZStack {
            // Flat canvas: a vignette behind the words made the audit measure
            // them against a gradient and fail them.
            SD.Colors.canvas
            if showsCorners {
                ViewfinderCorners()
                    .stroke(SD.Colors.textPrimary.opacity(cornerOpacity),
                            style: StrokeStyle(lineWidth: 1.5, lineCap: .round))
                    .padding(SD.Space.md)
            }
            VStack(spacing: SD.Space.xs) {
                Image(systemName: symbol)
                    .sdScaledFont(24, relativeTo: .title2, weight: .light)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .padding(.bottom, SD.Space.xxs)
                    .accessibilityHidden(true)
                Text(copy.headline)
                    .font(SD.Typography.headline)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .multilineTextAlignment(.center)
                    .lineLimit(2)
                    .minimumScaleFactor(CameraTextPolicy.minimumScale)
                Text(copy.detail)
                    .font(SD.Typography.callout)
                    .multilineTextAlignment(.center)
                    .foregroundStyle(SD.Colors.textSecondary)
                    .lineLimit(CameraTextPolicy.maxLines)
                    .minimumScaleFactor(CameraTextPolicy.minimumScale)
            }
            .padding(.horizontal, SD.Space.xl)
            .padding(.vertical, SD.Space.lg)
            // VoiceOver reads the FULL wording whatever the visible size.
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("\(full.headline). \(full.detail)")
        }
        // The camera's proportions at the default size, taller when the
        // reader's text needs it -- bounded by the line limits above.
        .frame(minHeight: 216)
        // On the black canvas in both themes.
        .environment(\.colorScheme, .dark)
    }
}

/// M8.4 (owner Decision C): while monitoring is stopped the device sends no
/// picture unless the owner turned camera-only on. When the device says so
/// (`FeedLiveness.cameraOffWhileStopped`), this covers the picture area
/// completely -- the last frame from before the stop is not left on screen,
/// faded or otherwise -- and says why, in the camera's own shape. Observes
/// the liveness model only (it changes on transitions, not per frame).
struct CameraOffCover: View {
    @ObservedObject private var model: FeedLivenessModel

    init(reader: MJPEGReader) {
        _model = ObservedObject(wrappedValue: reader.livenessModel)
    }

    var body: some View {
        if model.liveness.hidesLastPicture {
            // No viewfinder marks: the "Camera off · Monitoring stopped" chips
            // sit along the top edge, and one sat on the top-left mark (M8.4).
            ViewportMessage(symbol: "video.slash", full: CameraTextPolicy.cameraOff,
                            short: CameraTextPolicy.cameraOffShort, showsCorners: false)
                .accessibilityIdentifier("camera.offWhileStopped")
                .transition(.opacity)
        }
    }
}

/// Four corner marks, like a viewfinder: a camera without pretending to be one.
struct ViewfinderCorners: Shape {
    var length: CGFloat = 18

    func path(in rect: CGRect) -> Path {
        var path = Path()
        let l = min(length, rect.width / 4, rect.height / 4)
        // top-left
        path.move(to: CGPoint(x: rect.minX, y: rect.minY + l))
        path.addLine(to: CGPoint(x: rect.minX, y: rect.minY))
        path.addLine(to: CGPoint(x: rect.minX + l, y: rect.minY))
        // top-right
        path.move(to: CGPoint(x: rect.maxX - l, y: rect.minY))
        path.addLine(to: CGPoint(x: rect.maxX, y: rect.minY))
        path.addLine(to: CGPoint(x: rect.maxX, y: rect.minY + l))
        // bottom-right
        path.move(to: CGPoint(x: rect.maxX, y: rect.maxY - l))
        path.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY))
        path.addLine(to: CGPoint(x: rect.maxX - l, y: rect.maxY))
        // bottom-left
        path.move(to: CGPoint(x: rect.minX + l, y: rect.maxY))
        path.addLine(to: CGPoint(x: rect.minX, y: rect.maxY))
        path.addLine(to: CGPoint(x: rect.minX, y: rect.maxY - l))
        return path
    }
}

// MARK: - Full screen

/// The camera, full screen and immersive, like the Camera app: the picture
/// edge to edge on black, a close control and the live state along the top,
/// and the camera's controls along the bottom -- the AI view, a snapshot of
/// the frame on screen, and the detection areas. The same stream as the
/// inline preview (no second connection). Drag down or use the close button
/// (or the VoiceOver escape gesture) to go back.
struct LiveCameraView: View {
    @EnvironmentObject private var state: AppState
    @Environment(\.dismiss) private var dismiss
    let device: Device
    let instrument: InstrumentState
    /// The presence word ("Online", "Stale" ...), as the device screen shows it.
    let presence: String
    let session: LiveFeedSession
    /// M13: the same AI view switch as the inline camera.
    @Binding var aiView: Bool

    @State private var drag: CGFloat = 0
    @State private var snapshot: CameraSnapshot?
    @State private var flash = false
    @State private var shutterTaps = 0
    @State private var showAreas = false
    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        let source = CameraSource(state: state, device: device)
        ZStack {
            SD.Colors.canvas.ignoresSafeArea()
            Group {
                switch source.kind {
                case .demo:
                    SimulatedFeedView(preset: device.activePreset ?? "driver_safety",
                                      alert: instrument.kind == .alert, showsBadge: false)
                        .aspectRatio(4 / 3, contentMode: .fit)
                        .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                        .accessibilityShowsLargeContentViewer()
                case .live(let url):
                    ZStack {
                        MJPEGView(url: url, session: session, hardwareID: device.hardwareId, aiView: aiView)
                        CameraOffCover(reader: session.reader)
                    }
                case .none:
                    CameraPlaceholder(interrupted: true)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .offset(y: max(0, drag))
            // The shutter's acknowledgement: one quick white blink, none under
            // Reduce Motion (the haptic still says it).
            SD.Colors.textPrimary
                .opacity(flash ? 0.7 : 0)
                .ignoresSafeArea()
                .allowsHitTesting(false)
                .accessibilityHidden(true)
        }
        .overlay(alignment: .top) { topBar(source) }
        .overlay(alignment: .bottom) { bottomPanel(source) }
        .gesture(
            DragGesture(minimumDistance: 12)
                .onChanged { drag = $0.translation.height }
                .onEnded { value in
                    if value.translation.height > 120 { dismiss() } else {
                        sdWithAnimation(SD.Motion.standard) { drag = 0 }
                    }
                }
        )
        .sensoryFeedback(.impact(weight: .light), trigger: shutterTaps)
        .sheet(item: $snapshot) { SnapshotSheet(snapshot: $0) }
        .sheet(isPresented: $showAreas) {
            // The existing area editor, in the app's own appearance.
            ZoneEditorView(device: device)
                .preferredColorScheme(state.appearance.colorScheme)
        }
        .preferredColorScheme(.dark)
        .accessibilityAction(.escape) { dismiss() }
        #if DEBUG
        // `-orynSnapshot` (with -orynOpenCamera): take a snapshot once the
        // picture has had a moment, for screenshots of the snapshot sheet.
        .task {
            guard ProcessInfo.processInfo.arguments.contains("-orynSnapshot") else { return }
            try? await Task.sleep(for: .seconds(2))
            takeSnapshot(source)
        }
        #endif
    }

    // MARK: Top: close, live state, the AI's words

    private func topBar(_ source: CameraSource) -> some View {
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            HStack(alignment: .center, spacing: SD.Space.sm) {
                Button { dismiss() } label: {
                    Image(systemName: "xmark")
                        .sdScaledFont(15, relativeTo: .subheadline, weight: .semibold)
                        // Drawn in a fixed frame: past XXXL the glyph would overflow it.
                        .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                        .foregroundStyle(SD.Colors.textPrimary)
                        .frame(width: 44, height: 44)
                        .sdFloatingSurface(Circle(), shadow: false)
                        .contentShape(Rectangle())
                }
                .buttonStyle(SDPressStyle(scale: 0.92))
                .accessibilityLabel("Close full screen camera")
                .accessibilityIdentifier("camera.close")
                Spacer(minLength: SD.Space.xs)
                Group {
                    switch source.kind {
                    case .live:
                        HStack(spacing: 6) {
                            SimulatedBadgeIfNeeded(model: session.reader.overlayModel)
                            MJPEGLiveIndicator(reader: session.reader, monitoringStopped: instrument.kind == .stopped)
                        }
                    case .demo:
                        FeedStatusBadge(text: "Simulated", dot: SD.Colors.warning)
                            .accessibilityLabel("Simulated demo picture, not from a camera")
                    case .none:
                        FeedStatusBadge(text: "No picture")
                    }
                }
                .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                .accessibilityShowsLargeContentViewer()
            }
            if case .live = source.kind, aiView {
                AIViewChrome(model: session.reader.overlayModel)
                    .transition(.opacity)
            }
        }
        .padding(.horizontal, SD.Space.md)
        .padding(.top, SD.Space.xs)
    }

    // MARK: Bottom: the device, its state, the controls

    /// "All clear · Online" on one line; at AX sizes the presence word goes on
    /// its own line under the readout -- joined with " · " it broke mid-word
    /// ("On-/line", M8.4 AX audit, camera_ax5.png).
    @ViewBuilder private var statusLine: some View {
        let readout = HStack(alignment: .firstTextBaseline, spacing: SD.Space.xs) {
            // Drawn over the live picture: an alert is amber here, never red.
            Image(systemName: instrument.symbol)
                .foregroundStyle(instrument.kind == .alert ? SD.Colors.warning : instrument.kind.tint)
                .accessibilityHidden(true)
            Text(instrument.word)
                .foregroundStyle(SD.Colors.textPrimary)
                .fixedSize(horizontal: false, vertical: true)
        }
        if CameraTextPolicy.stacksStatusLine(accessibilitySize: typeSize.isAccessibilitySize) {
            VStack(alignment: .leading, spacing: SD.Space.xxs) {
                readout
                Text(presence)
                    .foregroundStyle(SD.Colors.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        } else {
            HStack(spacing: SD.Space.xs) {
                readout
                Text("·").foregroundStyle(SD.Colors.textTertiary).accessibilityHidden(true)
                Text(presence)
                    .foregroundStyle(SD.Colors.textSecondary)
            }
        }
    }

    private func bottomPanel(_ source: CameraSource) -> some View {
        VStack(alignment: .leading, spacing: SD.Space.md) {
            VStack(alignment: .leading, spacing: SD.Space.xxs) {
                Text(device.name)
                    .font(SD.Typography.title)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                statusLine
                    .font(SD.Typography.callout.weight(.medium))
            }
            .accessibilityElement(children: .combine)

            if case .live = source.kind, aiView {
                AIPerfReadout(model: session.reader.overlayModel)
            }

            HStack(alignment: .top, spacing: SD.Space.lg) {
                Spacer(minLength: 0)
                if case .live = source.kind {
                    MediaControlButton(symbol: aiView ? "viewfinder.circle.fill" : "viewfinder",
                                       title: "AI view", selected: aiView, identifier: "camera.aiView") {
                        sdWithAnimation(SD.Motion.feedback) { aiView.toggle() }
                    }
                    .accessibilityValue(aiView ? "On, showing what the AI sees" : "Off, picture only")
                    .sensoryFeedback(.selection, trigger: aiView)
                }
                switch source.kind {
                case .live:
                    LiveSnapshotButton(reader: session.reader) { takeSnapshot(source) }
                case .demo:
                    MediaControlButton(symbol: "camera.fill", title: "Snapshot", identifier: "camera.snapshot") {
                        takeSnapshot(source)
                    }
                    .accessibilityHint("Takes a picture of the simulated scene to share")
                case .none:
                    EmptyView()
                }
                MediaControlButton(symbol: "square.dashed", title: "Detection areas", identifier: "camera.areas") {
                    showAreas = true
                }
                .accessibilityHint("Opens where this camera watches")
                Spacer(minLength: 0)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, SD.Space.lg)
        .padding(.top, SD.Space.xxl)
        .padding(.bottom, SD.Space.sm)
        .background(
            // A scrim, so the words never depend on the picture behind them.
            LinearGradient(colors: [SD.Colors.canvas.opacity(0), SD.Colors.canvas.opacity(0.88)],
                           startPoint: .top, endPoint: .bottom)
                .ignoresSafeArea()
                .allowsHitTesting(false)
        )
    }

    // MARK: Snapshot

    /// The frame on screen, as it is: the decoded picture from the camera (the
    /// clean picture -- the AI view's marks are drawn by the app, not in the
    /// frame), or in the demo the simulated scene, labelled as such. Nothing
    /// is uploaded: it goes wherever the person shares it.
    @MainActor private func takeSnapshot(_ source: CameraSource) {
        let now = Date()
        let stamp = now.formatted(date: .abbreviated, time: .shortened)
        var shot: CameraSnapshot?
        switch source.kind {
        case .live:
            guard session.reader.livenessModel.liveness.isLive, let image = session.reader.image else { return }
            let simulated = session.reader.overlayModel.summary.simulated
            shot = CameraSnapshot(image: image, title: device.name, taken: now,
                                  caption: "\(device.name) · \(stamp)" + (simulated ? " · Simulated video" : ""),
                                  simulated: simulated)
        case .demo:
            let frame = SimulatedFeedView.frame(preset: device.activePreset ?? "driver_safety",
                                                alert: instrument.kind == .alert,
                                                t: Date().timeIntervalSinceReferenceDate)
                .frame(width: 640, height: 480)
            let renderer = ImageRenderer(content: frame)
            renderer.scale = 2
            guard let image = renderer.uiImage else { return }
            shot = CameraSnapshot(image: image, title: device.name, taken: now,
                                  caption: "\(device.name) · \(stamp) · Simulated demo picture", simulated: true)
        case .none:
            return
        }
        shutterTaps += 1
        if !UIAccessibility.isReduceMotionEnabled {
            flash = true
            sdWithAnimation(SD.Motion.gentle) { flash = false }
        }
        snapshot = shot
    }
}

/// The snapshot control for a live stream: enabled only while the picture is
/// live (a faded, stalled frame is not "the camera now"). Observes the
/// liveness model only, never the per-frame reader.
private struct LiveSnapshotButton: View {
    @ObservedObject private var liveness: FeedLivenessModel
    let action: () -> Void

    init(reader: MJPEGReader, action: @escaping () -> Void) {
        _liveness = ObservedObject(wrappedValue: reader.livenessModel)
        self.action = action
    }

    var body: some View {
        MediaControlButton(symbol: "camera.fill", title: "Snapshot", identifier: "camera.snapshot", action: action)
            .disabled(!liveness.liveness.isLive)
            .opacity(liveness.liveness.isLive ? 1 : 0.45)
            .accessibilityHint(liveness.liveness.isLive ? "Takes a picture of the live view to share"
                               : "Available while the picture is live")
    }
}

/// The snapshot, to look at and share. Kept on this iPhone until shared.
struct SnapshotSheet: View {
    let snapshot: CameraSnapshot
    @Environment(\.dismiss) private var dismiss
    @State private var sharing = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: SD.Space.lg) {
                    Image(uiImage: snapshot.image)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .frame(maxWidth: .infinity)
                        .clipShape(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous))
                        .overlay(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous)
                            .strokeBorder(SD.Colors.plateEdge, lineWidth: 1))
                        .accessibilityLabel(snapshot.simulated ? "Snapshot of the simulated picture"
                                            : "Snapshot of the camera")
                    VStack(alignment: .leading, spacing: SD.Space.xs) {
                        Text(snapshot.title)
                            .font(SD.Typography.title)
                            .foregroundStyle(SD.Colors.textPrimary)
                            .fixedSize(horizontal: false, vertical: true)
                        Text(snapshot.taken.formatted(date: .abbreviated, time: .shortened))
                            .font(SD.Typography.callout)
                            .foregroundStyle(SD.Colors.textSecondary)
                        Label("Stays on this iPhone until you share it.", systemImage: "lock.fill")
                            .font(SD.Typography.callout)
                            .foregroundStyle(SD.Colors.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                        if snapshot.simulated {
                            Label("Simulated picture, not from a real camera", systemImage: "testtube.2")
                                .font(SD.Typography.callout)
                                .foregroundStyle(SD.Colors.warning)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    Button {
                        sharing = true
                    } label: {
                        Label("Share snapshot", systemImage: "square.and.arrow.up")
                    }
                    .buttonStyle(SDButtonStyle(kind: .primary))
                    .accessibilityIdentifier("camera.snapshot.share")
                }
                .padding(SD.Space.md)
            }
            .orynScreen()
            .navigationTitle("Snapshot")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
            .sheet(isPresented: $sharing) {
                SnapshotShareSheet(image: snapshot.image, caption: snapshot.caption)
                    .presentationDetents([.medium, .large])
                    .ignoresSafeArea()
            }
        }
        .tint(SD.Colors.accent)
    }
}
