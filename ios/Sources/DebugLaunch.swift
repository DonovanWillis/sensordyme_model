import Foundation

/// Launch arguments for driving the app to a screen without touching it — used
/// to screenshot and check every ORYN EDGE screen in the simulator, e.g.
///
///     xcrun simctl launch booted com.sensordyme.app -orynDemo -orynOpenDevice
///
/// DEBUG builds only. In a Release build every flag is false and nothing here
/// can change what the app does.
enum DebugLaunch {
    #if DEBUG
    private static let args = ProcessInfo.processInfo.arguments

    /// Enter demo mode on launch (simulated device, no account needed).
    static var demo: Bool { args.contains("-orynDemo") }
    /// Push the first device's screen once the list loads.
    static var openDevice: Bool { args.contains("-orynOpenDevice") }
    /// Open Ask Jupiter on the device screen.
    static var openJupiter: Bool { args.contains("-orynOpenJupiter") }
    /// Open the device's event history.
    static var openHistory: Bool { args.contains("-orynOpenHistory") }
    /// Open the device's report (`Report` key).
    static var openReport: Bool { args.contains("-orynOpenReport") }
    /// Open the device's detection areas (`Areas` key).
    static var openZones: Bool { args.contains("-orynOpenZones") }
    /// Open one event's detail sheet: `latest`, or `experimental` (the newest
    /// experimental observation), e.g. `-orynOpenEvent experimental`.
    static var openEvent: String? { value(after: "-orynOpenEvent") }
    /// Scroll the device screen to its last section.
    static var scrollToBottom: Bool { args.contains("-orynScrollBottom") }
    /// Open the full-screen camera from the device screen (to record its zoom).
    static var openCamera: Bool { args.contains("-orynOpenCamera") }
    /// M13: open presentation mode from the device screen (screenshots, recordings).
    static var openPresentation: Bool { args.contains("-orynPresent") }
    /// Open one mode's detail from the device screen (`-orynOpenMode driver_safety`).
    static var openMode: String? { value(after: "-orynOpenMode") }
    /// Select a tab: devices, shop or settings.
    static var tab: String? { value(after: "-orynTab") }
    /// Text to pre-fill (and send) in Ask Jupiter.
    static var jupiterPrompt: String? { value(after: "-orynPrompt") }
    /// Open a Settings page: live, text, alerts, doctor or delete.
    static var settingsPage: String? { value(after: "-orynSettingsPage") }
    /// Scroll the device screen to a section (`-orynScrollTo modes`).
    static var scrollTarget: String? { value(after: "-orynScrollTo") }
    /// Open Add device (`wizard`) or Bluetooth setup (`bluetooth`) from the device list.
    static var openSetup: String? { value(after: "-orynOpenSetup") }
    /// Put the keyboard in the device screen's Ask Jupiter dock.
    static var focusJupiter: Bool { args.contains("-orynFocusJupiter") }
    /// Don't ask for notification permission (the prompt would cover the screen).
    static var noPermissionPrompt: Bool { args.contains("-orynNoPrompt") }
    /// Start signed out, so a UI test can begin at the sign-in screen. It calls the
    /// ordinary sign-out (the token is revoked and forgotten); it signs no one in.
    static var signOut: Bool { args.contains("-orynSignOut") }
    /// Sign in with an existing backend session (`-orynSession <token> <email>`), so the
    /// app can be driven against a local backend + virtual device (docs/VIRTUAL_DEVICE.md)
    /// without typing. The token comes from a real /v1/login; nothing is bypassed.
    static var session: (token: String, email: String)? {
        guard let index = args.firstIndex(of: "-orynSession"), args.indices.contains(index + 2) else { return nil }
        return (args[index + 1], args[index + 2])
    }

    /// Point the live feed at a device (`-orynDeviceFeed <url> <token>`), e.g. the
    /// virtual device's own feed (scripts/sim/uitest_control.py
    /// --device-dashboard-port), for renders of the camera states. Applied after
    /// sign-in (a new account clears the paired camera). A token of `-` means
    /// none: the M12 journey gives the camera's last-known address only, and
    /// the app must get in with its own local key.
    static var deviceFeed: (url: String, token: String)? {
        guard let index = args.firstIndex(of: "-orynDeviceFeed"), args.indices.contains(index + 2) else { return nil }
        let token = args[index + 2]
        return (args[index + 1], token == "-" ? "" : token)
    }

    /// `-orynBackendAllow <id>[,<id>…]`: discovery and selection ignore every
    /// backend whose `/v1/health` id is not listed (and any that reports none),
    /// so a UI test can never reach a real backend outside its own stack.
    static var backendAllow: [String]? {
        guard let raw = value(after: "-orynBackendAllow") else { return nil }
        let ids = raw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        return ids.isEmpty ? nil : ids
    }

    private static func value(after flag: String) -> String? {
        guard let index = args.firstIndex(of: flag), args.indices.contains(index + 1) else { return nil }
        return args[index + 1]
    }
    #else
    static let demo = false
    static let openDevice = false
    static let openJupiter = false
    static let openHistory = false
    static let openReport = false
    static let openZones = false
    static let openEvent: String? = nil
    static let scrollToBottom = false
    static let openCamera = false
    static let openPresentation = false
    static let openMode: String? = nil
    static let tab: String? = nil
    static let jupiterPrompt: String? = nil
    static let openSetup: String? = nil
    static let scrollTarget: String? = nil
    static let settingsPage: String? = nil
    static let focusJupiter = false
    static let session: (token: String, email: String)? = nil
    static let deviceFeed: (url: String, token: String)? = nil
    static let noPermissionPrompt = false
    static let signOut = false
    static let backendAllow: [String]? = nil
    #endif
}
