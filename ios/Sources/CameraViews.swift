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

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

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
        default: Color.white.opacity(0.08)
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
                        .background(Circle().fill(Color.black.opacity(0.6)))
                        .frame(width: 44, height: 44)
                        .contentShape(Rectangle())
                }
                .buttonStyle(SDPressStyle(scale: 0.92))
                .padding(SD.Space.xxs)
                .accessibilityLabel("Full screen camera")
                .accessibilityIdentifier("camera.expand")
            }
        }
        .animation(SD.Motion.resolved(SD.Motion.status, reduceMotion: reduceMotion), value: instrument.kind)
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
                    .stroke(Color.white.opacity(cornerOpacity), style: StrokeStyle(lineWidth: 1.5, lineCap: .round))
                    .padding(SD.Space.md)
            }
            VStack(spacing: SD.Space.xs) {
                Image(systemName: symbol)
                    .sdScaledFont(22, relativeTo: .title2, weight: .light)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .accessibilityHidden(true)
                Text(copy.headline)
                    .font(SD.Typography.label)
                    .foregroundStyle(SD.Colors.textSecondary)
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

/// The camera, full screen: the same stream as the inline preview (no second
/// connection), the device's state along the bottom, and a close control.
/// Drag down or use the close button (or the VoiceOver escape gesture) to go
/// back.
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
    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        let source = CameraSource(state: state, device: device)
        ZStack {
            Color.black.ignoresSafeArea()
            Group {
                switch source.kind {
                case .demo:
                    SimulatedFeedView(preset: device.activePreset ?? "driver_safety",
                                      alert: instrument.kind == .alert)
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
        }
        .overlay(alignment: .top) { topBar }
        .overlay(alignment: .bottom) { bottomBar }
        .gesture(
            DragGesture(minimumDistance: 12)
                .onChanged { drag = $0.translation.height }
                .onEnded { value in
                    if value.translation.height > 120 { dismiss() } else {
                        sdWithAnimation(SD.Motion.standard) { drag = 0 }
                    }
                }
        )
        .preferredColorScheme(.dark)
        .accessibilityAction(.escape) { dismiss() }
    }

    private var topBar: some View {
        HStack(alignment: .top, spacing: SD.Space.sm) {
            if case .live = CameraSource(state: state, device: device).kind {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 6) {
                        MJPEGLiveIndicator(reader: session.reader, monitoringStopped: instrument.kind == .stopped)
                            .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                            .accessibilityShowsLargeContentViewer()
                        SimulatedBadgeIfNeeded(model: session.reader.overlayModel)
                    }
                    if aiView {
                        AIViewChrome(model: session.reader.overlayModel)
                            .transition(.opacity)
                    }
                }
            }
            Spacer()
            Button { dismiss() } label: {
                Image(systemName: "xmark")
                    .sdScaledFont(14, relativeTo: .subheadline, weight: .semibold)
                    // Drawn in a fixed frame: past XXXL the glyph would overflow it.
                    .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .frame(width: 40, height: 40)
                    .sdFloatingSurface(Circle(), shadow: false)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .buttonStyle(SDPressStyle(scale: 0.92))
            .accessibilityLabel("Close full screen camera")
            .accessibilityIdentifier("camera.close")
        }
        .padding(.horizontal, SD.Space.md)
        .padding(.top, SD.Space.xs)
    }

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

    private var bottomBar: some View {
        VStack(alignment: .leading, spacing: SD.Space.xxs) {
            if case .live = CameraSource(state: state, device: device).kind {
                HStack(spacing: SD.Space.xs) {
                    AIViewToggle(isOn: $aiView)
                        .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                    if aiView { AIPerfReadout(model: session.reader.overlayModel) }
                }
            }
            VStack(alignment: .leading, spacing: SD.Space.xxs) {
                Text(device.name)
                    .font(SD.Typography.headline)
                    .foregroundStyle(SD.Colors.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                statusLine
                    .font(SD.Typography.callout)
            }
            .accessibilityElement(children: .combine)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, SD.Space.lg)
        .padding(.top, SD.Space.xl)
        .padding(.bottom, SD.Space.md)
        .background(
            LinearGradient(colors: [.clear, Color.black.opacity(0.85)], startPoint: .top, endPoint: .bottom)
                .ignoresSafeArea()
        )
    }
}
