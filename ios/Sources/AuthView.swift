import SwiftUI

/// Sign in — the first screen of ORYN EDGE, and the one that establishes the
/// brand: the ORYN lockup on ink, two fields, one action.
///
/// Authentication is unchanged: the same `/v1/login` and `/v1/signup` calls, the
/// same validation (an email, 8+ character password), the same session handling.
/// There is deliberately no "Forgot password" — the backend has no reset
/// endpoint, and a link to nothing is worse than no link. "Remember me" is not
/// offered either: a session already persists in the Keychain until sign-out.
struct AuthView: View {
    @EnvironmentObject private var state: AppState
    @State private var email = ""
    @State private var password = ""
    @State private var isSignup = false
    @State private var revealPassword = false
    @State private var errorMessage: String?
    @State private var busy = false
    @FocusState private var focus: Field?
    @State private var showLocalSetup = false
    @ObservedObject private var local = LocalAccessCenter.shared
    @Environment(\.dynamicTypeSize) private var typeSize

    private enum Field { case email, password }

    private var canSubmit: Bool {
        !busy && email.contains("@") && password.count >= 8
    }

    var body: some View {
        NavigationStack {
            ZStack {
                AnimatedBrandBackground()

                ScrollView {
                    VStack(spacing: 0) {
                        OrynEdgeLockup(markHeight: 54)
                            .padding(.top, 64)
                            .padding(.bottom, 56)

                        // Why the user is suddenly looking at a login screen.
                        if let notice = state.signOutNotice {
                            ConnectionBanner(message: notice, title: "Signed out")
                                .padding(.bottom, SD.Space.lg)
                        }

                        form

                        alternatives
                            .padding(.top, SD.Space.xl)

                        footer
                            .padding(.top, SD.Space.xxl)
                    }
                    .padding(.horizontal, SD.Space.lg)
                    .padding(.bottom, SD.Space.xl)
                    .frame(maxWidth: 440)
                    .frame(maxWidth: .infinity)
                }
                .scrollDismissesKeyboard(.interactively)
                .scrollIndicators(.hidden)
            }
            .toolbar(.hidden, for: .navigationBar)
        }
        .tint(SD.Colors.accent)
        // No search kicked off here any more. The server is already being looked
        // for before this screen appears — `startBackendMonitoring()` runs on the
        // root view and keeps resolving on its own schedule — so asking again from
        // here was a second launch-time resolve that raced the first rather than
        // joining it, and a pinned address that does not answer got probed twice
        // before discovery ever ran.
    }

    // MARK: Form

    private var form: some View {
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            // Stacked at accessibility sizes: side by side, "Welcome back" was
            // squeezed into a hyphenated column ("WEL- COME BACK").
            (typeSize.isAccessibilitySize
                ? AnyLayout(VStackLayout(alignment: .leading, spacing: SD.Space.xxs))
                : AnyLayout(HStackLayout(alignment: .firstTextBaseline))) {
                Text(isSignup ? "Create your account" : "Sign in")
                    .font(SD.Typography.title)
                    .foregroundStyle(SD.Colors.textPrimary)
                if !typeSize.isAccessibilitySize { Spacer() }
                // textSecondary: thin 11 pt capitals in textTertiary measured
                // below the audit's contrast threshold on this screen.
                SDEyebrow(isSignup ? "New" : "Welcome back", color: SD.Colors.textSecondary)
            }
            .padding(.bottom, SD.Space.xs)

            OrynFieldChrome(icon: "envelope", focused: focus == .email) {
                TextField("", text: $email, prompt: orynPrompt("Email"))
                    .textContentType(.emailAddress)
                    .keyboardType(.emailAddress)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .focused($focus, equals: .email)
                    .submitLabel(.next)
                    .onSubmit { focus = .password }
                    // The title is empty (the prompt is the visible label), which
                    // left VoiceOver reading the field as just "text field".
                    .accessibilityLabel("Email")
                    .accessibilityIdentifier("auth.email")
            }

            OrynFieldChrome(icon: "lock", focused: focus == .password) {
                HStack(spacing: SD.Space.xs) {
                    Group {
                        if revealPassword {
                            TextField("", text: $password, prompt: orynPrompt("Password"))
                        } else {
                            SecureField("", text: $password, prompt: orynPrompt("Password"))
                        }
                    }
                    .textContentType(isSignup ? .newPassword : .password)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .focused($focus, equals: .password)
                    .submitLabel(.go)
                    .onSubmit(submit)
                    .accessibilityLabel("Password")
                    .accessibilityIdentifier("auth.password")

                    Button {
                        let wasFocused = focus == .password
                        revealPassword.toggle()
                        // Swapping SecureField for TextField drops focus; keep it.
                        if wasFocused { focus = .password }
                    } label: {
                        Image(systemName: revealPassword ? "eye.slash" : "eye")
                            .sdScaledFont(14, relativeTo: .subheadline)
                            // Drawn in a fixed frame: past XXXL the glyph would overflow it.
                            .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                            .foregroundStyle(SD.Colors.textTertiary)
                            .frame(width: 32, height: 32)
                            // 32 pt as drawn; 44 pt to touch.
                            .frame(width: 44, height: 44)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(revealPassword ? "Hide password" : "Show password")
                }
            }

            // Stated up front rather than as a failure after they hit the button.
            if isSignup && !password.isEmpty && password.count < 8 {
                Text("At least 8 characters")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .padding(.leading, SD.Space.xxs)
            }

            if let errorMessage {
                HStack(alignment: .firstTextBaseline, spacing: SD.Space.xs) {
                    Image(systemName: "exclamationmark.circle")
                    Text(errorMessage)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .font(SD.Typography.callout)
                .foregroundStyle(SD.Colors.danger)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.top, SD.Space.xxs)
                .transition(.opacity)
                .accessibilityElement(children: .combine)
                .accessibilityLabel("Error: \(errorMessage)")
                .accessibilityIdentifier("auth.error")
            }

            Button(action: submit) {
                ZStack {
                    if busy {
                        ProgressView().tint(SD.Colors.textOnAccent)
                    } else {
                        Text(isSignup ? "Create account" : "Sign in")
                    }
                }
            }
            .buttonStyle(SDButtonStyle(kind: .primary))
            .disabled(!canSubmit)
            .padding(.top, SD.Space.sm)
            // While busy the button shows only a spinner; say what it is doing.
            .accessibilityLabel(busy ? (isSignup ? "Creating account" : "Signing in")
                                : (isSignup ? "Create account" : "Sign in"))
            .accessibilityHint(canSubmit || busy ? "" : "Enter an email and a password of at least 8 characters")
            .accessibilityIdentifier("auth.submit")

            // The address is found on the network, not typed in, so say so while
            // it happens — otherwise the first seconds on a new phone look like
            // a frozen screen.
            if state.isLocatingBackend {
                HStack(spacing: SD.Space.xs) {
                    ProgressView().controlSize(.mini).tint(SD.Colors.textTertiary)
                    Text("Finding your server on this network…")
                        .font(SD.Typography.caption)
                        .foregroundStyle(SD.Colors.textTertiary)
                }
                .frame(maxWidth: .infinity)
                .accessibilityElement(children: .combine)
                .padding(.top, SD.Space.xs)
            }
        }
        .sdAnimation(SD.Motion.standard, value: errorMessage)
        .sdAnimation(SD.Motion.standard, value: isSignup)
    }

    // MARK: Alternatives

    private var alternatives: some View {
        VStack(spacing: SD.Space.md) {
            Button {
                sdWithAnimation(SD.Motion.standard) {
                    isSignup.toggle()
                    errorMessage = nil
                }
            } label: {
                // One sentence that wraps as a sentence. Two Texts side by side
                // split into two columns at accessibility sizes ("Create an
                // ac-count" hyphenated beside "New to ORYN EDGE?").
                (Text(isSignup ? "Already have an account? " : "New to ORYN EDGE? ")
                    .foregroundStyle(SD.Colors.textTertiary)
                 + Text(isSignup ? "Sign in" : "Create an account")
                    .foregroundStyle(SD.Colors.textPrimary)
                    .fontWeight(.medium))
                .font(SD.Typography.callout)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
                .frame(minHeight: 44)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            HStack(spacing: SD.Space.sm) {
                Rectangle().fill(SD.Colors.border).frame(height: 1)
                SDEyebrow("or", color: SD.Colors.textTertiary)
                Rectangle().fill(SD.Colors.border).frame(height: 1)
            }

            Button {
                state.enterDemo()
            } label: {
                Label("Explore the demo device", systemImage: "play.circle")
            }
            .buttonStyle(SDButtonStyle(kind: .secondary))

            Text("Simulated footage, clearly labelled throughout.")
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textTertiary)

            // M12 (C5): Bluetooth setup needs no account. It puts the camera on
            // Wi-Fi and pairs this iPhone with it; adding it to an account (the
            // claim) stays behind sign-in.
            Button {
                showLocalSetup = true
            } label: {
                Label("Set up a camera nearby", systemImage: "dot.radiowaves.left.and.right")
            }
            .buttonStyle(SDButtonStyle(kind: .secondary))
            .accessibilityIdentifier("auth.setupNearby")

            Text("Over Bluetooth, no account needed. Add it to an account later for backup and remote alerts.")
                .font(SD.Typography.caption)
                .foregroundStyle(SD.Colors.textTertiary)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)

            if !local.devices.isEmpty {
                NavigationLink {
                    LocalOnlyHomeView()
                } label: {
                    Label("Open cameras paired with this iPhone", systemImage: "video")
                }
                .buttonStyle(SDButtonStyle(kind: .secondary))
                .accessibilityIdentifier("auth.openLocal")
            }
        }
        .sheet(isPresented: $showLocalSetup) {
            SetupFlowView()
        }
    }

    private var footer: some View {
        VStack(spacing: SD.Space.sm) {
            NavigationLink {
                SettingsView()
            } label: {
                Label("Server settings", systemImage: "server.rack")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .frame(minHeight: 44)
                    .contentShape(Rectangle())
            }
            // Untracked: tracking made the audit report the line as clipped.
            Text("ORYN · SENSORDYME")
                .sdEyebrowFont()
                .foregroundStyle(SD.Colors.textTertiary)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func submit() {
        guard canSubmit else { return }
        busy = true
        errorMessage = nil
        focus = nil
        Task {
            defer { busy = false }
            do {
                // The session is bound to the backend that issued it (§6.1).
                let bound = isSignup
                    ? try await state.api.signupBound(email: email, password: password)
                    : try await state.api.loginBound(email: email, password: password)
                state.signIn(bound.auth, backendID: bound.backendID)
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }
}
