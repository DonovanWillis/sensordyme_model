import SwiftUI

/// Sign in — the first screen of ORYN EDGE, and the one that sets its tone:
/// the ORYN mark on a calm warm-white page, a welcome, the two fields on one
/// white card and one blue action. The other ways in (the demo, setting up a
/// camera nearby) are offered below as choices, not as competing buttons.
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
                // The plain warm page: grey text over the blue wash at the top
                // measured below the accessibility audit's contrast threshold.
                SD.Colors.background.ignoresSafeArea()

                ScrollView {
                    VStack(spacing: 0) {
                        OrynEdgeLockup(markHeight: 46)
                            .padding(.top, SD.Space.xxl)
                            .padding(.bottom, SD.Space.xl)

                        // Why the user is suddenly looking at a login screen.
                        if let notice = state.signOutNotice {
                            ConnectionBanner(message: notice, title: "Signed out")
                                .padding(.bottom, SD.Space.lg)
                        }

                        welcome
                            .padding(.bottom, SD.Space.lg)

                        form

                        switchMode
                            .padding(.top, SD.Space.sm)

                        alternatives
                            .padding(.top, SD.Space.xl)

                        footer
                            .padding(.top, SD.Space.xl)
                    }
                    .padding(.horizontal, SD.Space.lg)
                    .padding(.bottom, SD.Space.xl)
                    .frame(maxWidth: 460)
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

    // MARK: Welcome

    private var welcome: some View {
        VStack(spacing: SD.Space.xs) {
            Text(isSignup ? "Create your account" : "Welcome back")
                .sdScaledFont(28, relativeTo: .title, weight: .semibold)
                .foregroundStyle(SD.Colors.textPrimary)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityAddTraits(.isHeader)
                .contentTransition(.opacity)
            Text(isSignup
                 ? "One account for your SensorDyme devices, their alerts and their history."
                 : "Sign in to see your devices and what they're watching for.")
                .font(SD.Typography.body)
                .foregroundStyle(SD.Colors.textSecondary)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity)
    }

    // MARK: Form

    private var form: some View {
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            VStack(spacing: 0) {
                fieldRow(icon: "envelope", focused: focus == .email) {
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
                DSRowDivider(inset: SD.Space.md + 18 + SD.Space.sm)
                fieldRow(icon: "lock", focused: focus == .password) {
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
            }
            .background(DSCardBackground(radius: SD.Radius.lg, lift: 0.8))
            .overlay(
                RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous)
                    .strokeBorder(errorMessage != nil ? SD.Colors.danger.opacity(0.5)
                                  : focus != nil ? SD.Colors.borderFocus : Color.clear, lineWidth: 1)
            )
            .sdAnimation(SD.Motion.gentle, value: focus)

            // Stated up front rather than as a failure after they hit the button.
            if isSignup && !password.isEmpty && password.count < 8 {
                Label("At least 8 characters", systemImage: "info.circle")
                    .font(SD.Typography.caption)
                    .foregroundStyle(SD.Colors.textTertiary)
                    .padding(.leading, SD.Space.xxs)
            }

            if let errorMessage {
                DSNotice(errorMessage, symbol: "exclamationmark.circle.fill", tone: .danger)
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
            .padding(.top, SD.Space.xs)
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

    /// One field inside the sign-in card: its symbol, the field, 56 pt tall.
    private func fieldRow<Field: View>(icon: String, focused: Bool, @ViewBuilder field: () -> Field) -> some View {
        HStack(spacing: SD.Space.sm) {
            Image(systemName: icon)
                .sdScaledFont(15, relativeTo: .subheadline, weight: .regular)
                .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                .foregroundStyle(focused ? SD.Colors.accent : SD.Colors.textTertiary)
                .frame(width: 18)
                .accessibilityHidden(true)
            field()
                .font(SD.Typography.body)
                .foregroundStyle(SD.Colors.textPrimary)
                .tint(SD.Colors.accent)
        }
        .padding(.leading, SD.Space.md)
        .padding(.trailing, SD.Space.xs)
        .frame(minHeight: 56)
    }

    // MARK: Alternatives

    private var switchMode: some View {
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
                .foregroundStyle(SD.Colors.textSecondary)
             + Text(isSignup ? "Sign in" : "Create an account")
                .foregroundStyle(SD.Colors.accent)
                .fontWeight(.semibold))
            .font(SD.Typography.callout)
            .multilineTextAlignment(.center)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, minHeight: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private var alternatives: some View {
        VStack(alignment: .leading, spacing: SD.Space.sm) {
            Text("Other ways to start")
                .font(SD.Typography.headline)
                .foregroundStyle(SD.Colors.textPrimary)
                .padding(.horizontal, SD.Space.xxs)
                .accessibilityAddTraits(.isHeader)

            Button {
                state.enterDemo()
            } label: {
                DSOptionCard(symbol: "play.fill", tone: .brand, title: "Explore the demo",
                             subtitle: "A simulated device with simulated footage, clearly labelled throughout.")
            }
            .buttonStyle(SDPressStyle(scale: 0.98))
            .accessibilityIdentifier("auth.demo")

            // M12 (C5): Bluetooth setup needs no account. It puts the camera on
            // Wi-Fi and pairs this iPhone with it; adding it to an account (the
            // claim) stays behind sign-in.
            Button {
                showLocalSetup = true
            } label: {
                DSOptionCard(symbol: "dot.radiowaves.left.and.right", tone: .accent, title: "Set up a camera nearby",
                             subtitle: "Over Bluetooth, no account needed. Add it to an account later for backup and remote alerts.")
            }
            .buttonStyle(SDPressStyle(scale: 0.98))
            .accessibilityIdentifier("auth.setupNearby")

            if !local.devices.isEmpty {
                NavigationLink {
                    LocalOnlyHomeView()
                } label: {
                    DSOptionCard(symbol: "video.fill", tone: .success, title: "Cameras paired with this iPhone",
                                 subtitle: "Open them directly on this Wi-Fi.")
                }
                .buttonStyle(SDPressStyle(scale: 0.98))
                .accessibilityIdentifier("auth.openLocal")
            }
        }
        .sheet(isPresented: $showLocalSetup) {
            SetupFlowView()
        }
    }

    private var footer: some View {
        VStack(spacing: SD.Space.xs) {
            NavigationLink {
                SettingsView()
            } label: {
                Label("Server settings", systemImage: "server.rack")
                    .font(SD.Typography.caption.weight(.medium))
                    .foregroundStyle(SD.Colors.textSecondary)
                    .frame(minHeight: 44)
                    .contentShape(Rectangle())
            }
            .accessibilityIdentifier("auth.serverSettings")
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
