import XCTest

/// The app's user journeys, end to end: the real app (Debug build) in the iOS
/// Simulator, the real backend (cloud/app.py via sim.backend) and a virtual
/// SensorDyme (sim.virtual_device), started and faulted by
/// scripts/sim/uitest_control.py. Run them with scripts/sim/ios_uitest.sh.
///
/// Nothing is bypassed: a signed-in launch uses a token from a real /v1/login
/// (`-orynSession`, DebugLaunch.swift); sign-in itself is typed. Waits are for
/// conditions, each with a bound — no sleeps.
///
/// Every journey starts from its own fresh world (Stack.fresh, from setUp): a
/// new backend, account and device — claimed and ready, except for 03, which
/// pairs an unclaimed one — so no journey depends on another having run, and
/// any order passes. Each launch starts signed out (`-orynSignOut`) and signs
/// in to that test's own account, which also clears the previous account's
/// phone-local state in the app (AppState.claimLocalState).
final class OrynJourneysUITests: XCTestCase {
    private var app: XCUIApplication!

    /// Journeys that start with the device NOT on the account.
    private static let startUnclaimed: Set<String> = ["test03_Discovery"]
    /// Journeys whose device starts unpaired, on (simulated) Bluetooth only.
    private static let bluetoothPairing: Set<String> = ["test33_BluetoothPairingToBackend",
                                                        "test34_AutomaticClaimNoCode",
                                                        "test37_InterruptedPairingRetry"]
    /// Journeys whose device also serves its local API (M12), with a token.
    private static let localDashboard: Set<String> = ["test29_OfflineLocalCamera", "test30_PresentationMode",
                                                      "test31_LocalPresentation", "test32_BackendDownCustomerJourney"]
    /// Journeys whose virtual device runs another scenario than "attentive".
    private static let scenarios: [String: String] = ["test30_PresentationMode": "showcase",
                                                      "test31_LocalPresentation": "showcase",
                                                      "test32_BackendDownCustomerJourney": "showcase"]

    override func setUpWithError() throws {
        continueAfterFailure = false
        app = XCUIApplication()
        try Stack.requireController()
        let name = Stack.testName(self)
        let pairing = Self.bluetoothPairing.contains(name)
        try Stack.fresh(for: self, claimed: !Self.startUnclaimed.contains(name) && !pairing,
                        dashboard: Self.localDashboard.contains(name), scenario: Self.scenarios[name] ?? "attentive",
                        ble: pairing)
    }

    /// Set by `record(_:)`. `testRun.hasSucceeded` is not final during tearDown, so it
    /// read false for passing journeys too and every one got a FAIL_ screenshot.
    private var failed = false

    override func record(_ issue: XCTIssue) {
        // Only what fails the test: a warning-severity issue (Xcode 26 records
        // SwiftUI runtime warnings, e.g. journey 03's "Accessing Environment<Bool>'s
        // value outside of being installed on a View") left a FAIL_ shot on a pass.
        if issue.severity == .error { failed = true }
        super.record(issue)
    }

    override func tearDownWithError() throws {
        // What was on screen when it failed, named after the journey.
        if failed, let app, app.state == .runningForeground {
            shot("FAIL_\(name.split(separator: " ").last?.dropLast() ?? "")")
        }
        app?.terminate()
    }

    // MARK: Journeys

    func test01_Launch() throws {
        launch(signedIn: false)
        let email = app.textFields["auth.email"]
        XCTAssertTrue(email.waitForExistence(timeout: 20), "the sign-in screen shows")
        XCTAssertEqual(email.label, "Email", "the email field has a spoken name")
        XCTAssertEqual(app.secureTextFields["auth.password"].label, "Password")
        XCTAssertFalse(app.buttons["auth.submit"].isEnabled, "nothing to submit yet")
        shot("01_launch")
    }

    func test02_SignIn() throws {
        launch(signedIn: false)
        signIn(password: Stack.state()["password"] as? String ?? "")
        XCTAssertTrue(app.staticTexts["devices.title"].waitForExistence(timeout: 30), "signed in to the device list")
        shot("02_signed_in")
    }

    func test03_Discovery() throws {
        // Unclaimed by construction (setUp); said, never skipped, if it is not.
        XCTAssertNil(Stack.state()["device_id"] as? Int, "the fresh account starts with no device")
        launch()
        XCTAssertTrue(app.descendants(matching: .any)["state.empty"].waitForExistence(timeout: 30),
                      "an empty account says so, not 'loading' forever")
        shot("03a_no_devices")
        app.buttons["devices.add"].tap()
        let next = app.buttons["wizard.next"]
        for step in ["It's powered on", "I'm connected", "Device joined my Wi-Fi"] {
            XCTAssertTrue(next.waitForExistence(timeout: 10))
            XCTAssertEqual(next.label, step)
            next.tap()
        }
        let code = app.textFields["wizard.claimCode"]
        XCTAssertTrue(code.waitForExistence(timeout: 10))
        XCTAssertEqual(code.label, "Claim code")
        enter(Stack.state()["claim_code"] as? String ?? "", into: code)
        next.tap()
        XCTAssertTrue(app.buttons["wizard.done"].waitForExistence(timeout: 30), "the claim succeeded")
        shot("03b_paired")
        app.buttons["wizard.done"].tap()
        let card = app.buttons["device.card"]
        XCTAssertTrue(card.waitForExistence(timeout: 30))
        XCTAssertTrue(card.label.contains("SIMULATED"), "the virtual device is listed: \(card.label)")
        shot("03c_listed")
    }

    func test04_Ready() throws {
        launch()
        let card = app.buttons["device.card"]
        XCTAssertTrue(card.waitForExistence(timeout: 30))
        waitFor(card, labelContains: "Online", timeout: 60)
        card.tap()
        waitFor(monitoring, label: "All clear", timeout: 90)
        XCTAssertEqual(app.descendants(matching: .any)["detail.online"].label, "Online")
        shot("04_ready")
    }

    func test05_Stop() throws {
        launch(["-orynOpenDevice"])
        waitFor(monitoring, label: "All clear", timeout: 90)
        let protection = reveal(app.buttons["detail.protection"])
        XCTAssertTrue(protection.label.hasPrefix("Stop"), protection.label)
        protection.tap()
        let confirm = app.buttons["Stop monitoring"]
        XCTAssertTrue(confirm.waitForExistence(timeout: 10), "a stop asks first")
        confirm.tap()
        waitFor(monitoring, label: "Stopped", timeout: 60)
        waitFor(protection, labelContains: "Resume", timeout: 30)
        shot("05_stopped")
    }

    func test06_Resume() throws {
        Stack.post("/protection?action=stop")
        launch(["-orynOpenDevice"])
        waitFor(monitoring, label: "Stopped", timeout: 60)
        XCTAssertNotEqual(monitoring.label, "All clear", "a stopped device never reads as ready")
        let protection = reveal(app.buttons["detail.protection"])
        waitFor(protection, labelContains: "Resume", timeout: 30)
        fingerTap(protection)
        waitFor(monitoring, label: "All clear", timeout: 60)
        shot("06_resumed")
    }

    /// M14 regression check for journey 06's lost tap (see `fingerTap`): a
    /// press held well past the system-gesture gate's decision (~105 ms after
    /// touch-down), with the touch updates a held finger produces, still
    /// resumes. Nothing about the Resume button may depend on a tap being quick.
    func test06b_ResumeHeldPress() throws {
        Stack.post("/protection?action=stop")
        launch(["-orynOpenDevice"])
        waitFor(monitoring, label: "Stopped", timeout: 60)
        let protection = reveal(app.buttons["detail.protection"])
        waitFor(protection, labelContains: "Resume", timeout: 30)
        protection.press(forDuration: 0.4)
        waitFor(monitoring, label: "All clear", timeout: 60)
    }

    func test07_PresetBrowse() throws {
        launch(["-orynOpenDevice"])
        waitFor(monitoring, label: "All clear", timeout: 90)
        let driver = reveal(app.buttons["preset.row.driver_safety"])
        for id in ["security_monitoring", "baby_monitoring", "elderly_monitoring"] {
            XCTAssertTrue(app.buttons["preset.row.\(id)"].exists, "\(id) is listed")
        }
        XCTAssertEqual(driver.value as? String, "Active", "the running mode says Active")
        shot("07a_presets")
        app.buttons["preset.info.driver_safety"].tap()
        XCTAssertTrue(app.navigationBars["Driver Safety"].waitForExistence(timeout: 10), "the details sheet opens")
        shot("07b_preset_detail")
        app.navigationBars["Driver Safety"].buttons["Done"].tap()
    }

    func test08_PresetActivate() throws {
        launch(["-orynOpenDevice"])
        waitFor(monitoring, label: "All clear", timeout: 90)
        let strict = reveal(app.buttons["preset.variant.strict"])
        strict.tap()
        waitFor(strict, selected: true, timeout: 60)  // from what the device reports, not the tap
        XCTAssertFalse(app.buttons["preset.variant.standard"].isSelected)
        shot("08_preset_strict")
        let standard = reveal(app.buttons["preset.variant.standard"])
        standard.tap()
        waitFor(standard, selected: true, timeout: 60)
    }

    func test09_PresetReject() throws {
        launch(["-orynOpenDevice"])
        waitFor(monitoring, label: "All clear", timeout: 90)
        let security = reveal(app.buttons["preset.row.security_monitoring"])
        waitFor(security, value: "Not available on this device", timeout: 30)
        // The row opens the details (one activation path); Activate is what is off.
        // A finger's press, not tap(): the M14 lost-tap class (see `fingerTap`).
        // In the full run of 2026-12-10 this tap was synthesized ("Synthesize
        // event" in the log) and the row never opened; alone, on an idle Mac, it
        // passed -- the load-dependent touch-down/up split `fingerTap` explains.
        fingerTap(security)
        let activate = app.buttons["preset.activate"]
        XCTAssertTrue(activate.waitForExistence(timeout: 10), "the details open")
        XCTAssertFalse(activate.isEnabled, "a preset the role forbids can't be activated")
        shot("09_preset_rejected")
        fingerTap(app.navigationBars.buttons["Done"].firstMatch)
        XCTAssertEqual(app.buttons["preset.row.driver_safety"].value as? String, "Active", "the mode is unchanged")
    }

    func test10_JupiterPrompt() throws {
        launch(["-orynOpenDevice"])
        waitFor(monitoring, label: "All clear", timeout: 90)
        // The dock floats above the tab bar, outside the page: at the top of the
        // page it is the field. Reading down the page steps it aside as a
        // compact button (JupiterDockBehavior), and a tap on that button brings
        // the field back, focused. The page is dragged in its left gutter
        // (press-drag-hold, no glide), so no control is pressed.
        XCTAssertTrue(app.textFields["jupiter.input"].firstMatch.waitForExistence(timeout: 10),
                      "at the top of the page the dock is the field")
        let gutter = app.coordinate(withNormalizedOffset: .zero)
            .withOffset(CGVector(dx: 10, dy: app.frame.height * 0.62))
        gutter.press(forDuration: 0.05, thenDragTo: gutter.withOffset(CGVector(dx: 0, dy: -app.frame.height * 0.3)),
                     withVelocity: .slow, thenHoldForDuration: 0.3)
        let open = app.buttons["jupiter.open"]
        XCTAssertTrue(open.waitForExistence(timeout: 10), "reading down the page minimises the dock")
        XCTAssertTrue(open.isHittable, "the minimised dock can be tapped")
        open.tap()
        let input = app.textFields["jupiter.input"].firstMatch
        XCTAssertTrue(input.waitForExistence(timeout: 10), "a tap brings the field back")
        waitFor(input, keyboardFocus: true, timeout: 10)
        XCTAssertTrue(app.keyboards.firstMatch.waitForExistence(timeout: 10), "the field has the keyboard")
        // Focus must survive the screen's own refreshes (every 4 s, plus the
        // device list's every 10 s): a refresh that rebuilt the field would drop
        // the keyboard mid-sentence. Only a field that is found AND says it has
        // no focus counts: during a refresh XCUITest can briefly fail to resolve
        // the field (seen once in M8, ~20 s after the tap, with the field still
        // focused on screen), and the old journey typed through `input` at such
        // a moment — "neither element nor any descendant has keyboard focus".
        let lost = Stack.waitUntil(timeout: 11) { self.focusState(input) == false }
        if lost {  // what the app looked like at that moment, for diagnosis
            Stack.saveText(app.debugDescription, name: "10_focus_lost_tree", test: self)
            shot("10_focus_lost")
        }
        XCTAssertFalse(lost, "the field keeps keyboard focus across refreshes")
        // Typed into whatever holds focus (just shown to be the field), so the
        // keystrokes don't depend on re-resolving the field mid-refresh.
        app.typeText(Self.dwellPrompt)
        XCTAssertEqual(input.value as? String, Self.dwellPrompt, "the request went into the Ask Jupiter field")
        XCTAssertTrue(app.buttons["jupiter.send"].firstMatch.isEnabled, "a typed request can be sent")
        app.typeText("\n")  // the keyboard's Send key
        let explanation = app.staticTexts["jupiter.explanation"]
        XCTAssertTrue(explanation.waitForExistence(timeout: 45), "Jupiter answers")
        XCTAssertTrue(explanation.label.contains("marked area"), explanation.label)
        shot("10_jupiter_understood")
    }

    func test11_PolicyPreview() throws {
        openJupiter(prompt: Self.dwellPrompt)
        let preview = reveal(element("jupiter.preview"))
        XCTAssertTrue(preview.exists)
        XCTAssertTrue(app.staticTexts["Will watch for"].exists || label(containing: "Will watch for").exists)
        XCTAssertTrue(label(containing: "area is drawn").exists, "the preview says what the rule waits for")
        shot("11_policy_preview")
        XCTAssertTrue(app.buttons["jupiter.activate"].exists, "nothing is applied before Activate")
    }

    func test12_ZoneRequirement() throws {
        openJupiter(prompt: Self.dwellPrompt)
        let zone = reveal(element("jupiter.zoneRequirement"))
        XCTAssertTrue(zone.label.contains("Draw the"), zone.label)
        XCTAssertTrue(zone.label.contains("marked area"), zone.label)
        shot("12_zone_required")
    }

    func test13_RuleEnableDisable() throws {
        openJupiter(prompt: Self.dwellPrompt)
        let activate = reveal(app.buttons["jupiter.activate"])
        activate.tap()
        let confirm = app.buttons["Activate"]
        XCTAssertTrue(confirm.waitForExistence(timeout: 10), "activating asks first")
        confirm.tap()
        XCTAssertTrue(element("jupiter.applied").waitForExistence(timeout: 60))
        shot("13a_rule_sent")
        app.buttons["jupiter.done"].tap()
        let toggle = reveal(app.switches["rule.toggle"].firstMatch, timeout: 30)
        XCTAssertFalse(toggle.label.hasPrefix("Turn"), "the switch is named by its rule: \(toggle.label)")
        waitFor(toggle, value: "1", timeout: 30)
        toggle.tap()
        waitFor(toggle, value: "0", timeout: 30)  // what the server answered, not an optimistic flip
        shot("13b_rule_disabled")
        toggle.tap()
        waitFor(toggle, value: "1", timeout: 30)
        shot("13c_rule_enabled")
    }

    func test14_MonitoringStatus() throws {
        Stack.post("/device/start?scenario=detector_failure")
        launch(["-orynOpenDevice"])
        waitFor(monitoring, label: "Degraded", timeout: 120)
        shot("14a_degraded")
        // The fault lasts 40 s, but the device retries the detector with backoff
        // capped at 60 s (modules/driver_attention.py), so recovery can take ~100 s.
        waitFor(monitoring, label: "All clear", timeout: 180)
        shot("14b_ready_again")
    }

    func test15_Offline() throws {
        launch()
        let card = app.buttons["device.card"]
        XCTAssertTrue(card.waitForExistence(timeout: 30))
        waitFor(card, labelContains: "Online", timeout: 60)
        Stack.post("/device/stop")
        waitFor(card, labelContains: "Offline", timeout: 90)
        XCTAssertTrue(card.label.contains("Last seen"), "offline says since when: \(card.label)")
        shot("15a_offline_card")
        card.tap()
        waitFor(element("banner.message"), labelContains: "isn't reporting", timeout: 30)
        waitFor(monitoring, label: "Status unknown", timeout: 30)
        shot("15b_offline_detail")
    }

    func test16_Stale() throws {
        // The device (claimed and ready, setUp) restarts and loses the server 17 s
        // later, for 60 s. Not waited for: "All clear" before the outage. That
        // fits only in the gap between the restarted device's first report and
        // the outage being noticed, and in M8.1 run E the first report came 1 s
        // before the outage, so the journey waited out the outage and missed it.
        Stack.post("/device/start?scenario=backend_outage")
        launch(["-orynOpenDevice"])
        XCTAssertTrue(monitoring.waitForExistence(timeout: 30), "the device screen is open")
        let banner = element("banner.message")
        waitFor(banner, labelContains: "isn't reporting", timeout: 90)
        XCTAssertNotEqual(monitoring.label, "All clear", "a stale device is never healthy")
        XCTAssertEqual(monitoring.label, "Status unknown")
        shot("16a_stale")
        waitFor(monitoring, label: "All clear", timeout: 120)  // fresh again on its own
        waitForAbsence(banner, timeout: 30)
        shot("16b_fresh_again")
    }

    func test17_Recovery() throws {
        Stack.post("/device/stop")
        launch(["-orynOpenDevice"])
        waitFor(monitoring, label: "Status unknown", timeout: 90)
        Stack.post("/device/start?scenario=attentive")  // the device restarts
        waitFor(monitoring, label: "All clear", timeout: 120)
        waitForAbsence(element("banner.message"), timeout: 30)
        shot("17_recovered")
    }

    func test18_AlertHistory() throws {
        let before = Stack.state()["events"] as? Int ?? 0
        Stack.post("/device/start?scenario=drowsy")
        XCTAssertTrue(Stack.waitUntil(timeout: 120) { (Stack.state()["events"] as? Int ?? 0) > before },
                      "the drowsy scenario produced an alert on the backend")
        launch(["-orynOpenDevice", "-orynOpenHistory"])
        let row = app.descendants(matching: .any)["event.row"].firstMatch
        XCTAssertTrue(row.waitForExistence(timeout: 30), "the alert is in the history")
        XCTAssertTrue(["Alert", "Warning", "Event"].contains { row.label.contains($0) },
                      "severity is spoken: \(row.label)")
        shot("18a_history")
        row.tap()
        shot("18b_event_detail")
    }

    func test19_InvalidResponses() throws {
        launch()
        let card = app.buttons["device.card"]
        XCTAssertTrue(card.waitForExistence(timeout: 30))
        Stack.post("/mode?m=garbage")
        defer { Stack.post("/mode?m=pass") }
        let banner = element("banner.message")
        waitFor(banner, labelContains: "couldn't read its reply", timeout: 45)
        XCTAssertFalse(banner.label.contains("correct format"), "no raw decoder text: \(banner.label)")
        XCTAssertFalse(banner.label.contains("Can't reach"),
                       "the server answered: the headline must not say it is unreachable: \(banner.label)")
        XCTAssertTrue(card.exists, "the last good list stays on screen")
        waitFor(card, labelContains: "Unknown", timeout: 15)  // not a stale "Online"
        shot("19a_invalid_reply")
        Stack.post("/mode?m=pass")
        app.buttons["banner.retry"].tap()
        waitForAbsence(banner, timeout: 30)
        shot("19b_recovered")
    }

    func test20_ErrorMessaging() throws {
        // Expected to fail until the session is bound to the backend id (Stack.backendBindingReason).
        try Stack.expectingBackendBindingDefect { try journey20_ErrorMessaging() }
    }

    private func journey20_ErrorMessaging() throws {
        launch(signedIn: false)
        signIn(password: "not-the-password")
        let error = element("auth.error")
        XCTAssertTrue(error.waitForExistence(timeout: 30), "a refused sign-in says so")
        XCTAssertTrue(error.label.hasPrefix("Error:"), error.label)
        shot("20a_wrong_password")

        Stack.post("/mode?m=down")
        defer { Stack.post("/mode?m=pass") }
        launch()
        let banner = element("banner.message")
        waitFor(banner, labelContains: "Can't reach", timeout: 60)
        XCTAssertTrue(banner.label.contains("server") || banner.label.contains("backend"),
                      "the message says what is unreachable: \(banner.label)")
        XCTAssertFalse(banner.label.contains("Manual server address"),
                       "no error points at a manual address (contract §6.5): \(banner.label)")
        shot("20b_server_down")
        let mark = Stack.proxyRequests(since: 0).next
        Stack.post("/mode?m=pass")
        app.buttons["banner.retry"].tap()
        waitForAbsence(banner, timeout: 45)
        XCTAssertTrue(app.buttons["device.card"].waitForExistence(timeout: 30))
        // The recovery came from the stack's backend, by id: an app that adopted
        // another backend while this one was down sends nothing here (2026-12-10).
        let after = Stack.proxyRequests(since: mark).requests
        let stackID = Stack.state()["backend_id"] as? String ?? "?"
        XCTAssertFalse(after.isEmpty, "the app's requests after Retry reached the stack's backend")
        XCTAssertTrue(after.allSatisfy { ($0["backend_id"] as? String) == stackID },
                      "every request after Retry was answered by \(stackID): \(after)")
        shot("20c_server_back")
    }

    // MARK: Mission 7: the Driver Safety ("Distracted Driving") card, end to end

    /// Tap the card, read what it detects on THIS device and how far it is
    /// validated, activate, see the device's own confirmation, trigger a
    /// distraction, find it in history, break the detector, see degraded, recover.
    /// (The failed component named under the status is journey 25.)
    func test23_DriverSafetyCard() throws {
        launch(["-orynOpenDevice"])
        waitFor(monitoring, label: "All clear", timeout: 90)

        reveal(app.buttons["preset.row.driver_safety"]).tap()
        XCTAssertTrue(app.navigationBars["Driver Safety"].waitForExistence(timeout: 10), "the card opens its details")
        let face = element("preset.capability.face")
        XCTAssertTrue(face.waitForExistence(timeout: 10), "what it needs, checked on this device")
        XCTAssertTrue(face.label.contains("Working"), "face, as the device reports it: \(face.label)")
        waitFor(element("preset.monitoring"), label: "All clear", timeout: 30)
        XCTAssertFalse(app.staticTexts.containing(NSPredicate(format: "label CONTAINS[c] %@",
                                                              "validated for production")).firstMatch.exists,
                       "nothing on the card claims production validation")
        shot("23a_card_details")

        // The running mode with unchanged settings is not re-sent: since e952852
        // ("sends only changed settings") the button reads "Running on <device>"
        // and is disabled. A changed setting makes it "Save settings", and the
        // confirmation must still come from the DEVICE's report, not the tap.
        let activate = app.buttons["preset.activate"]
        XCTAssertTrue(activate.waitForExistence(timeout: 10))
        XCTAssertFalse(activate.isEnabled, "nothing to send while the settings are unchanged: \(activate.label)")
        let setting = reveal(app.sliders["Phone-use time before alert"])
        // Stricter (shorter) than the default: the device refuses a phone-use time
        // above its safety floor (2.0 s) -- see docs/E2E_PAIRING_MATRIX.md, defect D3.
        setting.adjust(toNormalizedSliderPosition: 0.15)
        waitFor(activate, label: "Save settings", timeout: 10)
        fingerTap(reveal(activate))
        let confirmed = element("preset.outcome.confirmed")
        Stack.expectingKnownDefect("D4", "ActivationStatus.evaluate compares the reported preset without "
                                   + "stripping '@settings', so a settings change the device applied never confirms") {
            XCTAssertTrue(confirmed.waitForExistence(timeout: 60), "the DEVICE confirms, not the tap")
            XCTAssertTrue(confirmed.label.contains("monitoring"), confirmed.label)
        }
        shot("23b_activated")
        app.navigationBars["Driver Safety"].buttons["Done"].tap()

        let before = Stack.state()["events"] as? Int ?? 0
        Stack.post("/device/start?scenario=phone")
        XCTAssertTrue(Stack.waitUntil(timeout: 120) { (Stack.state()["events"] as? Int ?? 0) > before },
                      "the scripted distraction produced an event on the backend")
        waitFor(monitoring, label: "All clear", timeout: 90)
        reveal(app.buttons["detail.history"]).tap()
        let row = app.descendants(matching: .any)["event.row"].firstMatch
        XCTAssertTrue(row.waitForExistence(timeout: 30), "the distraction is in the history")
        shot("23c_history")
        app.navigationBars.buttons.element(boundBy: 0).tap()

        Stack.post("/device/start?scenario=detector_failure")
        waitFor(monitoring, label: "Degraded", timeout: 120)
        shot("23d_degraded")
        waitFor(monitoring, label: "All clear", timeout: 180)
        shot("23e_recovered")
    }

    /// The occupancy companion runs beside Driver Safety on the same detections:
    /// the switch follows the device's report, both ways.
    func test24_CompanionNode() throws {
        launch(["-orynOpenDevice"])
        waitFor(monitoring, label: "All clear", timeout: 90)
        try requirePerception()
        let toggle = reveal(app.switches["node.toggle.people_counter"])
        // A fresh device (setUp) runs no companion: nothing left on by another test.
        waitFor(toggle, value: "0", timeout: 30)
        flip(toggle)
        waitFor(toggle, value: "1", timeout: 60)  // the device reports the node running
        let node = element("node.people_counter")
        XCTAssertTrue(node.waitForExistence(timeout: 30), "the node is listed as running")
        // As the device reports it, on the one evidence ladder the app uses
        // since e952852 (EvidenceRung.label, CapabilityTier.swift: "Simulated
        // tests" for the virtual device's synthetic tier; M8 said "Not yet
        // validated · simulated tests", M7 "Experimental"), and never claimed
        // as verified or production-validated.
        XCTAssertTrue(node.label.contains("Simulated tests"),
                      "the node says how far it is validated: \(node.label)")
        XCTAssertFalse(node.label.contains("Verified"), node.label)
        XCTAssertFalse(node.label.contains("Validated for production"), node.label)
        XCTAssertTrue(element("node.driver_safety").exists, "Driver Safety keeps running beside it")
        waitFor(monitoring, label: "All clear", timeout: 30)
        shot("24a_companion_on")
        flip(toggle)
        waitFor(toggle, value: "0", timeout: 60)
        waitForAbsence(node, timeout: 30)
        shot("24b_companion_off")
    }

    /// A failing perception component is named under the status, in the
    /// device's words, and disappears when it recovers.
    func test25_PerceptionDegraded() throws {
        launch(["-orynOpenDevice"])
        waitFor(monitoring, label: "All clear", timeout: 90)
        try requirePerception()
        Stack.post("/device/start?scenario=detector_failure")
        waitFor(monitoring, label: "Degraded", timeout: 120)
        let impaired = element("perception.degraded")
        XCTAssertTrue(impaired.waitForExistence(timeout: 30), "the failed component is named under the status")
        // The Label's icon and its text are separate accessibility elements that
        // both carry the identifier; the first match was the icon ("Warning",
        // exclamationmark.triangle's spoken name). The text names the component.
        let named = app.descendants(matching: .any).matching(NSPredicate(
            format: "identifier == %@ AND label CONTAINS %@", "perception.degraded", "Object detection")).firstMatch
        if !named.waitForExistence(timeout: 30) {
            Stack.saveText(app.debugDescription, name: "25_perception_tree", test: self)
        }
        XCTAssertTrue(named.exists, "the failed component is named in the device's words: \(impaired.label)")
        shot("25a_component_failed")
        waitFor(monitoring, label: "All clear", timeout: 180)
        waitForAbsence(impaired, timeout: 30)
        shot("25b_component_recovered")
    }

    // MARK: Mission 8: telemetry truth and readable failures

    /// The app receives stale telemetry: every reply from the server is fine,
    /// but the device data in it stops changing (a cache or replica replaying
    /// the last device list: online=true, last_seen frozen). The app must not
    /// keep saying ONLINE: the card, the count and the device screen go Stale
    /// together, and recover together.
    func test26_StaleTelemetry() throws {
        launch()
        let card = app.buttons["device.card"]
        XCTAssertTrue(card.waitForExistence(timeout: 30))
        waitFor(card, labelContains: "Online", timeout: 60)
        Stack.post("/mode?m=freeze")
        defer { Stack.post("/mode?m=pass") }
        // last_seen + live window (30 s) + clock tolerance (30 s), polled every 10 s.
        waitFor(card, labelContains: "Stale data", timeout: 100)
        XCTAssertFalse(card.label.contains("Online"), "stale is never online: \(card.label)")
        XCTAssertTrue(card.label.contains("showing its last report"), card.label)
        XCTAssertTrue(label(containing: "0 ONLINE").exists || label(containing: "0 online").exists,
                      "the summary counts it out")
        shot("26a_stale_card")
        card.tap()
        waitFor(element("detail.online"), labelContains: "Stale", timeout: 30)
        waitFor(monitoring, label: "Status unknown", timeout: 30)  // never "All clear" on old telemetry
        waitFor(element("banner.message"), labelContains: "may no longer be true", timeout: 30)
        shot("26b_stale_detail")
        Stack.post("/mode?m=pass")
        waitFor(element("detail.online"), label: "Online", timeout: 60)
        waitFor(monitoring, label: "All clear", timeout: 60)
        waitForAbsence(element("banner.message"), timeout: 30)
        shot("26c_fresh_again")
    }

    /// Replies the app can't use are said in words, with a headline that
    /// matches: a web page where SensorDyme should be, an empty body, a 500
    /// with the server's own detail, a proxy's 502 page — never raw JSON or
    /// HTML, never "request failed (502)", never silence. Ask Jupiter (its own
    /// request path) says the same.
    func test27_UnreadableReplies() throws {
        launch()
        let card = app.buttons["device.card"]
        XCTAssertTrue(card.waitForExistence(timeout: 30))
        defer { Stack.post("/mode?m=pass") }
        let banner = element("banner.message")
        let cases: [(mode: String, says: String, shot: String)] = [
            ("html", "Something else answered at this address", "27a_web_page"),
            ("empty", "empty reply", "27b_empty"),
            ("error500", "database is locked", "27c_server_error"),
            ("gateway", "gateway", "27d_gateway"),
        ]
        for fault in cases {
            Stack.post("/mode?m=\(fault.mode)")
            waitFor(banner, labelContains: fault.says, timeout: 45)
            for raw in ["<", "{", "request failed", "correct format"] {
                XCTAssertFalse(banner.label.contains(raw), "\(fault.mode): no raw reply text: \(banner.label)")
            }
            XCTAssertFalse(banner.label.contains("Can't reach"),
                           "\(fault.mode): the server answered; the headline must not say otherwise: \(banner.label)")
            waitFor(card, labelContains: "Unknown", timeout: 15)
            shot(fault.shot)
        }
        XCTAssertTrue(banner.label.contains("reported a problem") || banner.label.contains("gateway"), banner.label)
        Stack.post("/mode?m=pass")
        app.buttons["banner.retry"].tap()
        waitForAbsence(banner, timeout: 30)

        // Ask Jupiter's request fails with a server error: the screen says so.
        Stack.post("/mode?m=error500&path=/v1/ai/configure")
        app.terminate()
        launch(["-orynOpenDevice", "-orynOpenJupiter", "-orynPrompt", Self.dwellPrompt])
        let error = element("jupiter.error")
        XCTAssertTrue(error.waitForExistence(timeout: 60), "a failed request is shown, not a silent spinner")
        XCTAssertTrue(error.label.contains("database is locked"), error.label)
        XCTAssertFalse(error.label.contains("{"), error.label)
        shot("27e_jupiter_server_error")
    }

    // MARK: Mission 8.1: health freshness

    /// The device keeps polling, so the link is live, but its health sample
    /// stops changing (a wedged sampling thread re-sending one snapshot:
    /// `/health?freeze=1`). A successful poll proves the link, not the
    /// monitoring: after the backend's 30 s threshold (`_HEALTH_STALE_S`) the
    /// app says Connected but not updated, Stale, Status unknown — never
    /// "All clear" or "Protecting" — and recovers on the next poll after the
    /// samples flow again.
    func test28_FrozenHealthSnapshot() throws {
        launch()
        let card = app.buttons["device.card"]
        XCTAssertTrue(card.waitForExistence(timeout: 30))
        waitFor(card, labelContains: "Online", timeout: 60)
        XCTAssertTrue(label(containing: "1 ONLINE").exists || label(containing: "1 online").exists,
                      "the summary counts the live device")
        let frozen = Stack.post("/health?freeze=1")
        XCTAssertEqual(frozen["health_frozen"] as? Bool, true, "the device took the freeze: \(frozen)")
        defer { Stack.post("/health?freeze=0") }

        // Threshold 30 s, plus the device's sampling interval, plus the list's 10 s poll.
        waitFor(card, labelContains: "Connected, monitoring status not updated for", timeout: 75)
        XCTAssertTrue(card.label.contains("Connected — monitoring status not updated for"),
                      "the card line says so: \(card.label)")
        for claim in ["Online", "All clear", "Protecting"] {
            XCTAssertFalse(card.label.contains(claim), "frozen health never reads as '\(claim)': \(card.label)")
        }
        XCTAssertTrue(label(containing: "0 ONLINE").exists || label(containing: "0 online").exists,
                      "the summary counts it out")
        XCTAssertTrue(Stack.state()["device_running"] as? Bool == true, "the device is still running and polling")
        shot("28a_frozen_card")

        card.tap()
        // The pill reads STALE; VoiceOver hears what it means (its label).
        let presence = element("detail.online")
        waitFor(presence, labelContains: "Connected, monitoring status not updated for", timeout: 30)
        waitFor(monitoring, label: "Status unknown", timeout: 30)
        let banner = element("banner.message")
        waitFor(banner, labelContains: "It is connected, but its monitoring status hasn't been updated for",
                timeout: 30)
        XCTAssertTrue(banner.label.contains("so whether it is watching is unknown"), banner.label)
        shot("28b_frozen_detail")
        XCTAssertTrue(reveal(label(containing: "Health appears here while the device is reporting")).exists,
                      "the health card is withheld")
        XCTAssertTrue(reveal(label(containing: "Unknown — the device isn't reporting, so no capability")).exists,
                      "no capability row is shown as working")
        shot("28c_frozen_capabilities")
        for claim in ["All clear", "Protecting"] {
            XCTAssertFalse(app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", claim)).firstMatch.exists,
                           "nothing on the device screen says '\(claim)' on frozen health")
        }
        XCTAssertNotEqual(monitoring.label, "All clear")
        // The running mode's row is selected but unconfirmed: never the green
        // "Active" check on frozen health (M8.1 integrator finding).
        let modeRow = reveal(app.buttons["preset.row.driver_safety"])
        XCTAssertEqual(modeRow.value as? String, "Selected, status unknown",
                       "the running mode never reads Active on frozen health")
        shot("28c2_frozen_mode_row")

        // The samples flow again: the next device report is fresh, and the app's
        // next poll (4 s on this screen) shows it.
        let thawed = Stack.post("/health?freeze=0")
        XCTAssertEqual(thawed["health_frozen"] as? Bool, false, "the device took the thaw: \(thawed)")
        let started = Date()
        waitFor(presence, label: "Online", timeout: 30)
        waitFor(monitoring, label: "All clear", timeout: 30)
        waitForAbsence(banner, timeout: 15)
        Stack.saveText("recovered \(Int(Date().timeIntervalSince(started))) s after the thaw",
                       name: "28_recovery_time", test: self)
        shot("28d_recovered")
    }

    // MARK: Pairing -> backend binding -> automatic claim (docs/E2E_PAIRING_MATRIX.md)
    //
    // The device is the in-app SIMULATED Bluetooth peripheral (sim.ble_peripheral,
    // the device's real provisioning and proof-of-possession code; the app speaks
    // to it with -orynSimulatedBLE, BLESimulatedTransport.swift), which starts the
    // virtual device runtime against backend A once it has joined "Wi-Fi". Not a
    // radio test. Contract steps the app or the device does not implement yet run
    // inside Stack.expectingContractGap / expectingBackendBindingDefect: they are
    // reported as expected failures with the reason, never skipped.

    /// Scenarios 1-7, 9-11 with today's product: a fresh account with no device
    /// finds the unpaired device over Bluetooth, proves the setup code, gives it
    /// Wi-Fi; the device joins and reports to the stack's backend; the claim is
    /// the typed code (the legacy path the contract keeps for devices without
    /// attest); the device is listed and every app request was answered by
    /// backend A, by id.
    func test33_BluetoothPairingToBackend() throws {
        let mark = Stack.proxyRequests(since: 0).next
        try pairOverBluetooth()
        claimIfAsked(shotName: "33a_claim_step")
        finishSetup()
        let card = app.buttons["device.card"]
        XCTAssertTrue(card.waitForExistence(timeout: 30), "the paired device is listed")
        waitFor(card, labelContains: "Online", timeout: 90)
        XCTAssertTrue(Stack.state()["device_id"] is Int, "claimed on the stack's backend")
        assertOnlyStackBackend(since: mark)
        shot("33b_listed")
    }

    /// Scenarios 8 and 25 (contract §4.2, §5, §6.2): after Wi-Fi, the device
    /// vouches for the phone (BLE `attest`) and the app claims it with
    /// /v1/claims/attested -- the user is never asked for a claim code or any
    /// backend token or URL.
    func test34_AutomaticClaimNoCode() throws {
        try pairOverBluetooth()
        try Stack.expectingContractGap("automatic claim (sd-claim-v1: BLE attest + POST /v1/claims/attested)") {
            let code = app.textFields["setup.claimCode"], offer = app.buttons["setup.claim.useCode"]
            let asked = Stack.waitUntil(timeout: 60) { code.exists || offer.exists }
            XCTAssertFalse(asked, "the user is not asked for a claim code")
            XCTAssertTrue(Stack.waitUntil(timeout: 60) { Stack.state()["device_id"] is Int },
                          "the device is on the account without any code typed")
            XCTAssertFalse(label(containing: "token").exists, "nothing asks for a backend token")
            XCTAssertFalse(label(containing: "Server address").exists, "nothing asks for a backend URL")
        }
    }

    /// Scenario 16: the backend restarts (same data, id and address). The app
    /// keeps its session, recovers on its own and shows the device again.
    func test35_BackendRestart() throws {
        launch(["-orynOpenDevice"])
        waitFor(monitoring, label: "All clear", timeout: 90)
        let mark = Stack.proxyRequests(since: 0).next
        let restarted = Stack.post("/backend/restart")
        XCTAssertEqual(restarted["backend_running"] as? Bool, true, "the backend came back: \(restarted)")
        XCTAssertTrue(Stack.waitUntil(timeout: 60) {
            Stack.proxyRequests(since: mark).requests.contains {
                ($0["path"] as? String) == "/v1/devices" && ($0["status"] as? Int) == 200
            }
        }, "the app reloaded the devices from the restarted backend")
        waitFor(monitoring, label: "All clear", timeout: 60)
        XCTAssertFalse(app.textFields["auth.email"].exists, "a restart is not a sign-out")
        assertOnlyStackBackend(since: mark)
        shot("35_after_restart")
    }

    /// Scenario 20: a second SensorDyme backend (B, its own id, published over
    /// mDNS, the same email and password) is on the network while the app's
    /// backend (A) is unreachable. The app says A can't be reached, never moves
    /// to B, never sends B its token and never signs the user out.
    func test36_SecondBackendNeverAdopted() throws {
        let started = Stack.post("/backend-b/start?mdns=1")
        XCTAssertEqual(started["backend_b_running"] as? Bool, true, "backend B runs: \(started)")
        launch(["-orynOpenDevice"])
        waitFor(monitoring, label: "All clear", timeout: 90)
        try Stack.expectingBackendBindingDefect {
            Stack.post("/mode?m=down")
            let banner = element("banner.message")
            waitFor(banner, labelContains: "reach", timeout: 60)
            shot("36a_backend_a_down")
            // Long enough for discovery to find B and for a session check against it.
            let signedOut = app.textFields["auth.email"].waitForExistence(timeout: 45)
            XCTAssertFalse(signedOut, "the app never signed out because another backend refused its token")
            Stack.post("/mode?m=pass")
            app.buttons["banner.retry"].firstMatch.tap()
            waitFor(monitoring, label: "All clear", timeout: 60)
        }
    }

    /// Scenario 24: pairing is interrupted (the device powers off after the
    /// setup code was proven); the app says so and offers a way back; with the
    /// device back, a retry pairs it.
    func test37_InterruptedPairingRetry() throws {
        try pairOverBluetooth(sendWifi: false)
        Stack.post("/ble/stop")
        let failure = element("setup.failure")
        XCTAssertTrue(failure.waitForExistence(timeout: 60), "a lost device is said, not a spinner")
        shot("37a_interrupted")
        Stack.post("/ble/start")
        let again = app.buttons["setup.recover.searchAgain"]
        XCTAssertTrue(again.waitForExistence(timeout: 10), "the way back is offered: \(failure.label)")
        fingerTap(again)
        try pairOverBluetooth(relaunch: false)
        claimIfAsked(shotName: "37b_claim_step")
        finishSetup()
        XCTAssertTrue(app.buttons["device.card"].waitForExistence(timeout: 30), "paired after the retry")
        shot("37b_paired_after_retry")
    }

    /// Scenarios 13-14: the app is closed and opened again with nothing on the
    /// command line: the saved session reconnects to the same backend and the
    /// same device, without a sign-in.
    func test38_ReopenReconnects() throws {
        launch()
        let card = app.buttons["device.card"]
        XCTAssertTrue(card.waitForExistence(timeout: 30))
        waitFor(card, labelContains: "Online", timeout: 60)
        app.terminate()
        let mark = Stack.proxyRequests(since: 0).next
        app.launchArguments = ["-orynNoPrompt"] + Stack.extraLaunchArguments
        app.launch()
        XCTAssertTrue(card.waitForExistence(timeout: 30), "reopened straight to the device, no sign-in")
        waitFor(card, labelContains: "Online", timeout: 60)
        XCTAssertFalse(app.textFields["auth.email"].exists)
        assertOnlyStackBackend(since: mark)
        shot("38_reopened")
    }

    /// Scenario 15: every session the app's OWN backend issued becomes invalid
    /// (the backend restarts with a new signing secret; revoking the launch
    /// token alone is not enough: the app refreshes it on launch). A 401 from
    /// the BOUND backend is the one case that signs the user out, and it says so.
    func test39_RevokedSessionSignsOut() throws {
        launch()
        XCTAssertTrue(app.buttons["device.card"].waitForExistence(timeout: 30))
        let restarted = Stack.post("/backend/restart?rotate_secret=1")
        XCTAssertEqual(restarted["backend_running"] as? Bool, true, "the same backend came back: \(restarted)")
        // The app finds out on its next request (the list refreshes every 10 s).
        XCTAssertTrue(app.textFields["auth.email"].waitForExistence(timeout: 60), "back at sign-in")
        XCTAssertTrue(label(containing: "sign in again").exists || label(containing: "Signed out").exists,
                      "and it says why")
        shot("39_signed_out")
    }

    // MARK: Pairing helpers

    /// Launch at Bluetooth setup and pair with the stack's unpaired device: find,
    /// connect, prove the setup code, and (unless `sendWifi` is false) give it
    /// "SensorDyme Lab" and wait until the device has reported to backend A.
    private func pairOverBluetooth(sendWifi: Bool = true, relaunch: Bool = true) throws {
        let ble = Stack.bleLabel()
        let code = try XCTUnwrap(ble["setup_code"] as? String, "the unpaired device's label: \(ble)")
        let port = ble["port"] as? Int ?? 8791
        if relaunch {
            launch(["-orynSimulatedBLE", "127.0.0.1:\(port)", "-orynOpenSetup", "bluetooth"])
        }
        let connect = app.buttons["setup.connect"]
        XCTAssertTrue(connect.waitForExistence(timeout: 60), "the unpaired device is found over Bluetooth")
        shot("pair_found")
        fingerTap(connect)
        let field = app.textFields["setup.code"]
        XCTAssertTrue(field.waitForExistence(timeout: 30), "the setup code is asked for")
        // On a retry the field still holds the code typed the first time: replace it.
        let previous = landedCount(field)
        if previous > 0 {
            focus(field)
            app.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: previous))
        }
        enter(code, into: field)
        fingerTap(app.buttons["setup.prove"])
        let network = app.buttons.matching(NSPredicate(format: "label CONTAINS %@", "SensorDyme Lab")).firstMatch
        XCTAssertTrue(network.waitForExistence(timeout: 30), "proven: the device's Wi-Fi list")
        guard sendWifi else { return }
        fingerTap(network)
        let password = app.secureTextFields["setup.wifi.password"]
        XCTAssertTrue(password.waitForExistence(timeout: 10))
        enter("correct-horse-battery", into: password)
        fingerTap(app.buttons["setup.wifi.send"])
        XCTAssertTrue(Stack.waitUntil(timeout: 120) { Stack.state()["device_reported"] as? Bool == true },
                      "the device joined Wi-Fi and reported to the stack's backend")
    }

    /// The account step after the join, on either app flow: today's typed claim
    /// code; with contract §6.2, "Enter a claim code instead" first for a device
    /// that could not vouch -- or nothing at all when it did (automatic claim).
    private func claimIfAsked(shotName: String) {
        let code = app.textFields["setup.claimCode"], offer = app.buttons["setup.claim.useCode"]
        let skip = app.buttons["setup.mode.skip"], done = app.buttons["setup.done"]
        XCTAssertTrue(Stack.waitUntil(timeout: 120) { code.exists || offer.exists || skip.exists || done.exists },
                      "after joining: the account step, or the device already on the account")
        shot(shotName)
        if offer.exists && !code.exists {
            fingerTap(offer)
            XCTAssertTrue(code.waitForExistence(timeout: 10), "the claim-code field after 'Enter a claim code instead'")
        }
        guard code.exists else { return }  // claimed automatically (sd-claim-v1)
        enter(Stack.state()["claim_code"] as? String ?? "", into: code)
        fingerTap(app.buttons["setup.claim"])
    }

    /// Past the mode step (whichever the flow shows) to Done, then Done.
    private func finishSetup() {
        let skip = app.buttons["setup.mode.skip"], done = app.buttons["setup.done"]
        XCTAssertTrue(Stack.waitUntil(timeout: 90) { skip.exists || done.exists }, "the claim went through")
        if skip.exists { fingerTap(skip) }
        XCTAssertTrue(done.waitForExistence(timeout: 60), "setup finished")
        fingerTap(done)
    }

    /// Every app request since `mark` was answered by the stack's backend A, by id.
    private func assertOnlyStackBackend(since mark: Int, file: StaticString = #filePath, line: UInt = #line) {
        let stackID = Stack.state()["backend_id"] as? String ?? "?"
        let seen = Stack.proxyRequests(since: mark).requests
        XCTAssertFalse(seen.isEmpty, "the app talked to the stack's backend", file: file, line: line)
        let others = seen.filter { ($0["backend_id"] as? String) != stackID && ($0["status"] as? Int) != 502 }
        XCTAssertTrue(others.isEmpty, "answered by another backend than \(stackID): \(others)", file: file, line: line)
    }

    // MARK: Helpers

    /// Tap a field and wait until it HAS keyboard focus, tapping once more if
    /// it hasn't after 5 s. XCUITest's typeText waits for the app to go idle,
    /// not for focus, and SwiftUI makes a tapped field first responder a beat
    /// later: typing 0.46 s after the tap failed with "Neither element nor any
    /// descendant has keyboard focus" on the sign-in screen (M8 full run,
    /// journey 02) — the failure journey 10 was known for.
    private func focus(_ field: XCUIElement, file: StaticString = #filePath, line: UInt = #line) {
        field.tap()
        if !Stack.waitUntil(timeout: 5, { self.focusState(field) == true }) {
            field.tap()
        }
        waitFor(field, keyboardFocus: true, timeout: 10, file: file, line: line)
    }

    /// Focus a field (above), then type into the focused element. typeText can
    /// drop every character when the Simulator's keyboard channel is still
    /// connecting even after the field reports keyboard focus (M8.5 acceptance,
    /// journey 02: email landed, password stayed empty, submit stayed disabled).
    /// The typed text is verified by the field's value — bullets for a secure
    /// field, so by length — and a field that stayed empty is retried once; a
    /// partial landing fails here instead of running on dropped characters.
    private func enter(_ text: String, into field: XCUIElement, file: StaticString = #filePath, line: UInt = #line) {
        focus(field, file: file, line: line)
        app.typeText(text)
        if !text.isEmpty, landedCount(field) == 0 {
            focus(field, file: file, line: line)
            app.typeText(text)
        }
        let landed = Stack.waitUntil(timeout: 5) { self.landedCount(field) == text.count }
        XCTAssertTrue(landed, "typed \(text.count) characters, field shows \(landedCount(field))",
                      file: file, line: line)
    }

    /// How many characters the field is showing (0 when it only shows its placeholder).
    private func landedCount(_ field: XCUIElement) -> Int {
        guard let value = field.value as? String, value != field.placeholderValue else { return 0 }
        return value.count
    }

    private func hasFocus(_ element: XCUIElement) -> Bool {
        focusState(element) ?? false
    }

    /// The element's keyboard focus, or nil when it can't be resolved right now.
    private func focusState(_ element: XCUIElement) -> Bool? {
        guard element.exists else { return nil }
        return element.value(forKey: "hasKeyboardFocus") as? Bool
    }

    /// Flip a labelled switch by its knob: XCUITest taps an element's centre,
    /// which for a SwiftUI Toggle with a long label is the label, and iOS does
    /// not toggle a switch from its label (journey 24 tapped and nothing moved).
    private func flip(_ toggle: XCUIElement) {
        toggle.coordinate(withNormalizedOffset: CGVector(dx: 0.94, dy: 0.5)).tap()
    }

    private func waitFor(_ element: XCUIElement, keyboardFocus: Bool, timeout: TimeInterval,
                         file: StaticString = #filePath, line: UInt = #line) {
        let ok = Stack.waitUntil(timeout: timeout) { self.hasFocus(element) == keyboardFocus }
        XCTAssertTrue(ok, "\(element) keyboard focus == \(keyboardFocus)", file: file, line: line)
    }

    /// Skips, saying why, when the stack does not report `status.perception`
    /// (sd-perception/1) yet: that needs the M7 device and backend streams.
    /// A skip is reported as a skip, never as a pass.
    private func requirePerception() throws {
        let section = element("nodes.section")
        if !section.waitForExistence(timeout: 20) {
            throw XCTSkip("the device/backend don't report status.perception yet (M7 device + backend streams)")
        }
        _ = reveal(section)
    }

    /// M12 (docs/LOCAL_ACCESS.md, docs/PORTABLE_OPERATION.md C1-C3): the
    /// previously paired camera opens with the MacBook backend OFF.
    ///
    /// 1. Signed in, backend up: the account relays this iPhone's public key to
    ///    the camera; the app opens a device-signed local session and the live
    ///    view plays over it. No token is pasted anywhere (`-orynDeviceFeed`
    ///    gives the camera's last-known address only, token `-` = none), and the
    ///    camera's local API HAS a dashboard token, so loopback lets nothing in.
    /// 2. The backend process is stopped; the app cold-launches with the saved
    ///    session and nothing else: the camera is listed from the paired-camera
    ///    cache, opens, plays live over a new local session, and a stop sent
    ///    over the signed local path is confirmed from the camera's own state
    ///    (and the DEVICE records it as `local_app`).
    func test29_OfflineLocalCamera() throws {
        // Expected to fail until the session is bound to the backend id (Stack.backendBindingReason).
        try Stack.expectingBackendBindingDefect { try journey29_OfflineLocalCamera() }
    }

    private func journey29_OfflineLocalCamera() throws {
        openPairedCameraWithBackendDown(journey: "29")
        waitFor(element("local.monitoring"), labelContains: "protecting", timeout: 30)
        shot("29c_local_live_view")

        let protection = reveal(app.buttons["local.protection"])
        waitFor(protection, labelContains: "Stop, directly on the camera", timeout: 30)
        protection.tap()
        let confirm = app.buttons["Stop monitoring"]
        XCTAssertTrue(confirm.waitForExistence(timeout: 10), "a stop asks first")
        confirm.tap()
        waitFor(element("local.protectionNote"), labelContains: "the camera confirmed it", timeout: 60)
        waitFor(element("local.monitoring"), labelContains: "Stopped", timeout: 30)
        let device = Stack.get("/device/local")
        let applied = device["protection"] as? [String: Any] ?? [:]
        XCTAssertEqual(applied["state"] as? String, "stopped", "the DEVICE reports the stop: \(device)")
        XCTAssertEqual(applied["by"] as? String, "local_app", "sent over the signed local path: \(device)")
        shot("29d_local_stop_confirmed")
    }

    /// M13 (docs/LIVE_OVERLAY.md): presentation mode on the virtual device.
    ///
    /// The device runs the `showcase` scenario (a simulated head-turn every 40 s)
    /// and streams sd-overlay/1 over the phone's own local session. The device
    /// screen starts on the clean picture; presentation mode opens with the AI
    /// view on, the Simulated badge (the document says `sim: true`), the
    /// analysis state and the device's measured frame rate -- all read from the
    /// overlay. The driver panel then shows the simulated distraction as the
    /// device reports it, and the mode switch changes the mode the DEVICE
    /// reports (Driver Safety Standard -> Strict) without leaving the screen.
    func test30_PresentationMode() throws {
        launch(["-orynOpenDevice", "-orynDeviceFeed", "http://127.0.0.1:8899", "-"])
        waitFor(element("camera.liveness"), labelContains: "Live video", timeout: 120)
        let inlineToggle = element("ai.toggle")
        XCTAssertTrue(inlineToggle.waitForExistence(timeout: 10), "the live camera offers the AI view")
        XCTAssertEqual(inlineToggle.value as? String, "Off, picture only", "the clean picture is the default")
        XCTAssertTrue(element("ai.simulated").waitForExistence(timeout: 30),
                      "the simulated source is badged in the clean view too")
        shot("30a_device_clean_view")

        reveal(app.buttons["detail.present"]).tap()
        XCTAssertTrue(element("present.close").waitForExistence(timeout: 15), "presentation mode opens")
        XCTAssertTrue(element("ai.simulated").waitForExistence(timeout: 30), "Simulated badge in presentation")
        let toggle = element("ai.toggle")
        XCTAssertEqual(toggle.value as? String, "On, showing what the AI sees", "presentation opens on the AI view")
        waitFor(element("ai.state"), labelContains: "AI view: ", timeout: 30)
        waitFor(element("ai.perf"), labelContains: " fps", timeout: 30)
        XCTAssertFalse(element("ai.perf").label.contains("%"), "no percentages: \(element("ai.perf").label)")
        XCTAssertEqual(element("present.mode.driver_safety:standard").value as? String, "Active",
                       "the running mode, as the device reports it")
        shot("30b_presentation_ai_view")

        // The scenario's head-turn, as the device's overlay reports it.
        let panelState = element("driver.panel.state")
        waitFor(panelState, labelContains: "Head turned away", timeout: 100)
        shot("30c_presentation_distraction")

        // Landscape: the picture beside the panel; the exit and the switch still there.
        // Recorded rather than asserted: whether iOS rotates the app is the
        // app's orientation setting, not this screen's (the result names it).
        XCUIDevice.shared.orientation = .landscapeLeft
        let rotated = Stack.waitUntil(timeout: 10) {
            let close = self.element("present.close").frame
            return close.minX < 120 && self.app.windows.firstMatch.frame.width > self.app.windows.firstMatch.frame.height
        }
        XCTAssertTrue(element("present.close").waitForExistence(timeout: 10))
        XCTAssertTrue(element("ai.simulated").exists, "the Simulated badge stays in landscape")
        Stack.saveText("landscape: \(rotated ? "rotated" : "did not rotate"); window \(app.windows.firstMatch.frame)",
                       name: "30_landscape", test: self)
        shot("30c2_presentation_landscape")
        XCUIDevice.shared.orientation = .portrait
        _ = Stack.waitUntil(timeout: 10) {
            self.app.windows.firstMatch.frame.height > self.app.windows.firstMatch.frame.width
        }

        let strict = element("present.mode.driver_safety:strict")
        XCTAssertTrue(strict.waitForExistence(timeout: 10))
        // The alert banner above the chips comes and goes with the scenario's
        // events and moves them: tap once they have stayed put (settle).
        settle(strict)
        strict.tap()
        if !Stack.waitUntil(timeout: 5, { self.element("present.switching").exists || strict.isSelected }) {
            Stack.saveText("the first tap on Strict started nothing; tapped once more", name: "30_second_tap", test: self)
            settle(strict)
            strict.tap()
        }
        waitFor(strict, selected: true, timeout: 60)  // from what the device reports, not the tap
        XCTAssertNotEqual(element("present.mode.driver_safety:standard").value as? String ?? "", "Active",
                          "only one mode is active")
        shot("30d_presentation_switched")

        element("present.close").tap()
        XCTAssertTrue(app.buttons["detail.present"].waitForExistence(timeout: 15), "back on the device screen")
    }

    /// M13.1 (docs/LIVE_OVERLAY.md, docs/LOCAL_ACCESS.md): the AI view and
    /// presentation mode on a paired camera opened DIRECTLY, with the MacBook
    /// backend OFF.
    ///
    /// Paired as in journey 29 (the account relays this iPhone's key), then the
    /// backend is stopped and the app cold-launches with nothing else. The
    /// paired camera opens from the cache and plays over this iPhone's own
    /// sd-local-v1 session. The AI view is off by default and, toggled on,
    /// shows the overlay's state and the device's measured frame rate.
    /// Presentation mode opens over the direct connection: the Simulated badge,
    /// the distracted-driving panel with the `showcase` scenario's simulated
    /// head-turn, and the mode switch -- sent as a signed local command and
    /// selected only once the camera REPORTS Strict (checked on the device).
    func test31_LocalPresentation() throws {
        // Expected to fail until the session is bound to the backend id (Stack.backendBindingReason).
        try Stack.expectingBackendBindingDefect { try journey31_LocalPresentation() }
    }

    private func journey31_LocalPresentation() throws {
        openPairedCameraWithBackendDown(journey: "31")

        // The AI view: the clean picture is the default, and it is not remembered.
        let toggle = element("ai.toggle")
        XCTAssertTrue(toggle.waitForExistence(timeout: 15), "the paired camera's live view offers the AI view")
        XCTAssertEqual(toggle.value as? String, "Off, picture only", "the clean picture is the default")
        XCTAssertFalse(element("ai.state").exists, "no AI chrome on the clean picture")
        XCTAssertTrue(element("ai.simulated").waitForExistence(timeout: 30),
                      "the simulated source is badged in the clean view too")
        settle(toggle)
        toggle.tap()
        waitFor(toggle, value: "On, showing what the AI sees", timeout: 10)
        waitFor(element("ai.state"), labelContains: "AI view: ", timeout: 30)
        waitFor(element("ai.perf"), labelContains: " fps", timeout: 30)
        XCTAssertFalse(element("ai.perf").label.contains("%"), "no percentages: \(element("ai.perf").label)")
        shot("31c_local_ai_view")

        // Presentation mode, over the direct connection.
        let present = reveal(app.buttons["local.present"])
        settle(present)
        present.tap()
        if !element("present.close").waitForExistence(timeout: 5), present.exists, present.isHittable {
            Stack.saveText("the first tap on Present opened nothing; tapped once more", name: "31_second_tap", test: self)
            present.tap()
        }
        XCTAssertTrue(element("present.close").waitForExistence(timeout: 15), "presentation mode opens")
        XCTAssertTrue(element("ai.simulated").waitForExistence(timeout: 30), "Simulated badge in presentation")
        XCTAssertEqual(element("ai.toggle").value as? String, "On, showing what the AI sees",
                       "presentation opens on the AI view")
        waitFor(element("present.state"), value: "Direct connection", timeout: 30)
        waitFor(element("ai.perf"), labelContains: " fps", timeout: 30)
        XCTAssertFalse(element("present.rule").exists, "no Jupiter rule is claimed: the device runs none")
        // The running mode, as the camera reports it (its own /api/presets).
        waitFor(element("present.mode.driver_safety:standard"), value: "Active", timeout: 30)
        XCTAssertTrue(element("driver.panel").waitForExistence(timeout: 10), "the distracted-driving panel")
        shot("31d_local_presentation")

        // The scenario's head-turn, as the device's overlay reports it.
        waitFor(element("driver.panel.state"), labelContains: "Head turned away", timeout: 100)
        shot("31e_local_presentation_distraction")

        // The mode switch: the signed local command, confirmed by the camera.
        let strict = element("present.mode.driver_safety:strict")
        XCTAssertTrue(strict.waitForExistence(timeout: 10))
        settle(strict)
        strict.tap()
        if !Stack.waitUntil(timeout: 5, { self.element("present.switching").exists || strict.isSelected }) {
            Stack.saveText("the first tap on Strict started nothing; tapped once more", name: "31_second_tap_mode",
                           test: self)
            settle(strict)
            strict.tap()
        }
        waitFor(strict, selected: true, timeout: 60)  // from what the camera reports, not the tap
        XCTAssertNotEqual(element("present.mode.driver_safety:standard").value as? String ?? "", "Active",
                          "only one mode is active")
        let device = Stack.get("/device/local")
        XCTAssertEqual(device["preset"] as? String, "driver_safety:strict", "the DEVICE runs Strict: \(device)")
        XCTAssertFalse(element("present.switchFailed").exists, "no failure was reported")
        shot("31f_local_presentation_switched")

        element("present.close").tap()
        XCTAssertTrue(app.buttons["local.present"].waitForExistence(timeout: 15), "back on the paired camera")
        XCTAssertTrue(element("local.banner").exists, "still a direct connection")
    }

    /// M14 "Zero Day" §8: the whole customer journey with the MacBook backend
    /// OFF, against the real device protocol on SIMULATED hardware (the virtual
    /// SensorDyme: scripted camera and models, no Bluetooth, no Hailo).
    ///
    /// Cold launch -> the paired camera from the cache -> its identity verified
    /// (a device-signed sd-local-v1 session: "Connected directly") -> its health
    /// read fresh -> live video -> AI view -> Present -> Distracted Driving
    /// (Driver Safety) Strict, confirmed by the DEVICE -> a simulated head-turn
    /// event from the device's own journal reaches the foreground alert path
    /// once, and its sound decision is made exactly once: SILENT, because the
    /// event is simulated (AlertSound.decide, M11/M12: a simulated event never
    /// sounds; the once-only rule for a real event is checked in
    /// ios/Tests/LocalEventsTests.swift and AlertSoundTests.swift) -> the
    /// camera's history shows it -> the camera goes away (process stopped): the
    /// app says it is not answering, never "protecting" -> it comes back: live
    /// video again -> no event announced or decided twice.
    func test32_BackendDownCustomerJourney() throws {
        // Expected to fail until the session is bound to the backend id (Stack.backendBindingReason).
        try Stack.expectingBackendBindingDefect { try journey32_BackendDownCustomerJourney() }
    }

    private func journey32_BackendDownCustomerJourney() throws {
        Stack.post("/app/alert-decisions/clear")
        openPairedCameraWithBackendDown(journey: "32", notifications: true)

        // Identity and health: a verified session, and the camera's own fresh state.
        XCTAssertTrue(element("local.banner").exists, "a direct connection, said as one")
        waitFor(element("local.monitoring"), labelContains: "the camera reports it is protecting", timeout: 30)
        shot("32c_identity_health_live")

        // AI view on.
        let toggle = element("ai.toggle")
        XCTAssertTrue(toggle.waitForExistence(timeout: 15))
        settle(toggle)
        toggle.tap()
        waitFor(toggle, value: "On, showing what the AI sees", timeout: 10)
        XCTAssertTrue(element("ai.simulated").waitForExistence(timeout: 30), "simulated hardware is badged")

        // Present.
        let present = reveal(app.buttons["local.present"])
        settle(present)
        present.tap()
        if !element("present.close").waitForExistence(timeout: 5), present.exists, present.isHittable {
            Stack.saveText("the first tap on Present opened nothing; tapped once more", name: "32_second_tap", test: self)
            present.tap()
        }
        XCTAssertTrue(element("present.close").waitForExistence(timeout: 15), "presentation mode opens")
        waitFor(element("present.state"), value: "Direct connection", timeout: 30)
        XCTAssertTrue(element("ai.simulated").waitForExistence(timeout: 30), "Simulated badge in presentation")

        // Distracted Driving: the Driver Safety Strict variant, confirmed by the device.
        waitFor(element("present.mode.driver_safety:standard"), value: "Active", timeout: 30)
        let strict = element("present.mode.driver_safety:strict")
        XCTAssertTrue(strict.waitForExistence(timeout: 10))
        settle(strict)
        strict.tap()
        if !Stack.waitUntil(timeout: 5, { self.element("present.switching").exists || strict.isSelected }) {
            Stack.saveText("the first tap on Strict started nothing; tapped once more", name: "32_second_tap_mode",
                           test: self)
            settle(strict)
            strict.tap()
        }
        waitFor(strict, selected: true, timeout: 60)  // from what the camera reports
        XCTAssertEqual(Stack.get("/device/local")["preset"] as? String, "driver_safety:strict", "the DEVICE runs Strict")
        shot("32d_present_distracted_driving_strict")

        // A simulated-policy event: the scenario's head-turn, as the device reports it...
        waitFor(element("driver.panel.state"), labelContains: "Head turned away", timeout: 100)
        // ...reaches the foreground alert path from the camera's own journal,
        // and its sound decision is made once: silent, because it is simulated.
        var first: [String: Any] = [:]
        XCTAssertTrue(Stack.waitUntil(timeout: 90) {
            first = self.alertDecisions().first { ($0["path"] as? String) == "local" } ?? [:]
            return !first.isEmpty
        }, "the app decided the alert sound for a local event: \(alertDecisions())")
        XCTAssertEqual(first["simulated"] as? Bool, true, "the virtual device's event is flagged simulated: \(first)")
        XCTAssertEqual(first["decision"] as? String, "silent:simulated",
                       "a simulated event is shown, never sounded (AlertSound.decide): \(first)")
        let banner = XCUIApplication(bundleIdentifier: "com.apple.springboard").descendants(matching: .any)
            .matching(NSPredicate(format: "label CONTAINS %@", "Simulated · Driver alert")).firstMatch
        let bannerSeen = banner.waitForExistence(timeout: 10)
        shot("32e_simulated_event_foreground_alert")
        XCTAssertTrue(bannerSeen, "the foreground alert is shown, labelled simulated")
        // The banner sits over presentation's close key: let it go first.
        _ = Stack.waitUntil(timeout: 15) { !banner.exists }
        element("present.close").tap()
        XCTAssertTrue(app.buttons["local.present"].waitForExistence(timeout: 15), "back on the paired camera")

        // The camera's own history shows it.
        let row = reveal(label(containing: "(simulated)"), timeout: 40)
        XCTAssertTrue(row.exists, "the camera's history lists the simulated event")
        shot("32f_local_history")

        // The connection drops: the camera's process is stopped.
        Stack.post("/device/stop")
        let monitoring = element("local.monitoring")
        waitFor(monitoring, labelContains: "isn't answering", timeout: 60)
        XCTAssertFalse(monitoring.label.contains("protecting"), "never 'protecting' from memory: \(monitoring.label)")
        let liveness = element("camera.liveness")
        XCTAssertFalse(liveness.exists && liveness.label.contains("Live video"), "no live video claimed: \(liveness.label)")
        shot("32g_after_camera_stopped")

        // It comes back (a restart, like a Pi reboot): live video again, no re-pairing.
        Stack.post("/device/start?scenario=showcase")
        waitFor(monitoring, labelContains: "the camera reports it is protecting", timeout: 120)
        waitFor(element("camera.liveness"), labelContains: "Live video", timeout: 90)
        shot("32h_recovered_live")

        // Let at least one more poll of the camera's journal happen after the
        // restart, then: no event announced or decided twice.
        _ = Stack.waitUntil(timeout: 12) { false }
        let decisions = alertDecisions()
        let identities = decisions.compactMap { $0["identity"] as? String }
        XCTAssertEqual(identities.count, Set(identities).count, "no event decided twice: \(decisions)")
        XCTAssertFalse(decisions.contains { ($0["decision"] as? String) == "play" },
                       "nothing simulated ever sounded: \(decisions)")
        Stack.saveText(decisions.map { "\($0)" }.joined(separator: "\n"), name: "32_alert_decisions", test: self)
    }

    /// The app's own record of its alert-sound decisions (DEBUG, journey 32).
    private func alertDecisions() -> [[String: Any]] {
        Stack.get("/app/alert-decisions")["decisions"] as? [[String: Any]] ?? []
    }

    /// The system's notification prompt, answered "Allow" (journey 32 only).
    private func allowNotifications() {
        let allow = XCUIApplication(bundleIdentifier: "com.apple.springboard").buttons["Allow"]
        if allow.waitForExistence(timeout: 30) {
            allow.tap()
        } else {
            Stack.saveText("no notification prompt was shown", name: "notification_prompt", test: self)
        }
    }

    /// Journeys 29 and 31: pair (the account relays this iPhone's key to the
    /// camera, and the live view plays over the phone's own local session),
    /// stop the MacBook backend, cold-launch with the saved session and nothing
    /// else, and open the paired camera from the cache until it plays live.
    ///
    /// `notifications`: the first launch asks for notification permission (no
    /// -orynNoPrompt) and allows it in the system prompt, and the cold launch
    /// shows banners, so the app's foreground alert path is the real one.
    private func openPairedCameraWithBackendDown(journey: String, notifications: Bool = false) {
        XCTAssertEqual(Stack.state()["local_dashboard"] as? Bool, true, "this journey's device serves its local API")
        launch(["-orynOpenDevice", "-orynDeviceFeed", "http://127.0.0.1:8899", "-"], prompts: notifications)
        if notifications { allowNotifications() }
        let liveness = element("camera.liveness")
        // The account relays the key on the device's next report (~2 s); the
        // stream then opens on the phone's own session.
        waitFor(liveness, labelContains: "Live video", timeout: 120)
        XCTAssertTrue(Stack.waitUntil(timeout: 30) { (Stack.get("/device/local")["clients"] as? Int ?? 0) >= 1 },
                      "the camera trusts this iPhone's key: \(Stack.get("/device/local"))")
        shot("\(journey)a_paired_live_over_local_session")
        app.terminate()

        // The MacBook backend OFF: the app can reach no server at all.
        let stopped = Stack.post("/backend/stop")
        XCTAssertEqual(stopped["backend_running"] as? Bool, false, "the backend is stopped: \(stopped)")

        // A cold launch with the existing session and NO other launch arguments.
        app.launchArguments = (notifications ? [] : ["-orynNoPrompt"]) + Stack.extraLaunchArguments
        app.launch()
        XCTAssertTrue(app.staticTexts["devices.title"].waitForExistence(timeout: 30), "still signed in")
        let card = app.buttons["local.card"]
        XCTAssertTrue(card.waitForExistence(timeout: 30), "the paired camera is listed from the cache with the server down")
        XCTAssertFalse(card.label.contains("Protecting") && !card.label.contains("Connected"),
                       "never 'protecting' from the cache alone: \(card.label)")
        XCTAssertFalse(card.label.contains("Waiting for camera"),
                       "the pairing the camera confirmed in the first launch was remembered: \(card.label)")
        XCTAssertTrue(element("local.caption").label.contains("can't be reached"),
                      "the list says why these are direct connections: \(element("local.caption").label)")
        shot("\(journey)b_cold_launch_backend_down")
        waitFor(card, labelContains: "Connected directly on this network", timeout: 60)
        // The card grows a line as it connects; tap it once it has stayed put.
        // M13: in 2 of 4 runs the synthesized tap reached the app (UIKit logged
        // the touch) and the link did not open; the card is redrawn every
        // second while the list is live. One more tap only if the card is still
        // there, the way focus() taps a field once more -- a push that already
        // happened leaves no card to tap.
        settle(card)
        card.tap()
        if !element("local.banner").waitForExistence(timeout: 5), card.exists, card.isHittable {
            Stack.saveText("the first tap on the paired camera opened nothing; tapped once more",
                           name: "\(journey)_second_tap", test: self)
            card.tap()
        }
        XCTAssertTrue(element("local.banner").waitForExistence(timeout: 15), "the screen says it is a direct connection")
        XCTAssertTrue(label(containing: "Your account server can't be reached").waitForExistence(timeout: 5),
                      "and why: the account server is not reachable")
        waitFor(element("camera.liveness"), labelContains: "Live video", timeout: 90)
    }

    static let dwellPrompt = "Alert me if someone stays inside the marked area for longer than 10 seconds"

    private var monitoring: XCUIElement { element("detail.monitoring") }

    private func element(_ id: String) -> XCUIElement {
        app.descendants(matching: .any)[id].firstMatch
    }

    private func label(containing text: String) -> XCUIElement {
        app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS %@", text)).firstMatch
    }

    private func launch(_ extra: [String] = [], signedIn: Bool = true, prompts: Bool = false) {
        var args = (prompts ? [] : ["-orynNoPrompt"]) + ["-orynSignOut"]
        if signedIn {
            let session = Stack.session()
            // An empty token signs the app in with nothing to send (see uitest_control.py).
            XCTAssertFalse(session.token.isEmpty, "the scenario controller could not sign the demo account in")
            args += ["-orynSession", session.token, session.email]
        }
        app.launchArguments = args + extra + Stack.extraLaunchArguments
        app.launch()
    }

    private func openJupiter(prompt: String) {
        launch(["-orynOpenDevice", "-orynOpenJupiter", "-orynPrompt", prompt])
        XCTAssertTrue(app.staticTexts["jupiter.explanation"].waitForExistence(timeout: 60), "Jupiter answers")
    }

    private func signIn(password: String) {
        let email = app.textFields["auth.email"]
        XCTAssertTrue(email.waitForExistence(timeout: 20))
        enter(Stack.state()["email"] as? String ?? "", into: email)
        let field = app.secureTextFields["auth.password"]
        enter(password, into: field)
        let submit = app.buttons["auth.submit"]
        XCTAssertTrue(submit.isEnabled)
        submit.tap()
    }

    /// Scroll until the element sits between the bars, still, and return it.
    /// `isHittable` alone passed for a chip under the floating tab bar, and for
    /// a button under the translucent navigation bar: the tap landed on the bar.
    ///
    /// Exact drags, either way, instead of swipes up: a slow swipe glides ~400 pt,
    /// and in the stopped-device layout one carried the Resume button from below
    /// the window to above it; the loop could only swipe further up (M8.1 run E:
    /// "not reachable" after 10 swipes; run D: the tap hit the navigation bar).
    /// Each drag is a press-drag-hold (no glide) in the page's left gutter, so
    /// no control is pressed, by the distance that centres the element.
    @discardableResult
    private func reveal(_ element: XCUIElement, timeout: TimeInterval = 15,
                        file: StaticString = #filePath, line: UInt = #line) -> XCUIElement {
        XCTAssertTrue(element.waitForExistence(timeout: timeout), "\(element) exists", file: file, line: line)
        let nav = app.navigationBars.firstMatch
        let top = (nav.exists && nav.frame.height > 0 ? nav.frame.maxY : app.frame.minY + 100) + 16
        let bottom = app.frame.maxY * 0.78
        // Wholly inside the window; an element taller than it (a section), its centre,
        // which is where a tap goes.
        let inWindow = { () -> Bool in
            guard element.isHittable else { return false }
            let f = element.frame
            return f.height <= bottom - top ? (f.minY >= top && f.maxY <= bottom)
                                            : (f.midY >= top + 22 && f.midY <= bottom - 22)
        }
        var drags = 0
        // Pinned in place (a sheet's bottom action bar, outside any scroll view, with
        // no tab bar over it): dragging the page does not move it, and it is taken
        // where it is if it can be hit there.
        var pinned = false
        while element.exists && !inWindow() && drags < 12 {
            let before = element.frame
            let limit = (bottom - top) / 2 - 12
            let dy = max(-limit, min(limit, (top + bottom) / 2 - before.midY))  // > 0 moves content down
            let start = app.coordinate(withNormalizedOffset: .zero)
                .withOffset(CGVector(dx: 10, dy: (top + bottom) / 2 - dy / 2))
            start.press(forDuration: 0.05, thenDragTo: start.withOffset(CGVector(dx: 0, dy: dy)),
                        withVelocity: .slow, thenHoldForDuration: 0.3)
            drags += 1
            if element.frame == before && element.isHittable {
                pinned = true
                break
            }
        }
        XCTAssertTrue(pinned || inWindow(), "\(element) is reachable on screen, between the bars: \(element.frame)",
                      file: file, line: line)
        settle(element)
        return element
    }

    /// Until the element has stayed put for a second (at most 10 s). XCUITest
    /// resolves a tap's point, then synthesizes it ~0.6 s later: content that
    /// arrives late above the element (a banner after its network search, a
    /// card filling in) can move the target in between, and the tap lands
    /// beside it (M8.1 run B, journey 08: the Strict chip "tapped", nothing
    /// sent). Not a retry: the tap still happens once, on a still screen.
    private func settle(_ element: XCUIElement) {
        var last = element.frame
        var stillSince = Date()
        let deadline = Date().addingTimeInterval(10)
        while Date() < deadline {
            _ = XCTWaiter().wait(for: [XCTestExpectation(description: "still")], timeout: 0.25)
            let now = element.frame
            if now != last {
                last = now
                stillSince = Date()
            } else if Date().timeIntervalSince(stillSince) >= 1 {
                return
            }
        }
    }

    /// A tap as a finger makes it: a short press, which XCTest synthesizes with
    /// the touch updates a finger on the glass streams while it is down.
    ///
    /// Why not `tap()` (M14, journey 06's lost tap, evidence in
    /// ~/sensordyme-audit/2026-11-10/m14-evidence/streamC/test06-lost-tap-repro/):
    /// `tap()` can arrive as a touch-down and a touch-up and nothing between.
    /// On a loaded Mac the two were 150-164 ms apart, and iOS's
    /// system-gesture-gate event (UIKit EventDispatch
    /// "systemGestureStateChange: 1", ~105 ms after touch-down in every run) fell
    /// BETWEEN them. In both such taps ever recorded (M13.1 0a59734; M14,
    /// instrumented) the button never even showed pressed, and its action never
    /// ran. Every tap whose touch-up came before that event fired (9 of 9). So did
    /// every held press that spanned it with the touch updates a press streams
    /// (0.2 s and 0.5 s, 4 of 4), and every 0.12 s press (2 of 2). The app did
    /// nothing in between: no redraw of the button, no change of identity,
    /// enabled throughout (os_log instrumentation, since removed).
    private func fingerTap(_ element: XCUIElement) {
        element.press(forDuration: 0.06)
    }

    private func waitFor(_ element: XCUIElement, label: String, timeout: TimeInterval,
                         file: StaticString = #filePath, line: UInt = #line) {
        expectPredicate("label == %@", label, on: element, timeout: timeout, file: file, line: line)
    }

    private func waitFor(_ element: XCUIElement, labelContains text: String, timeout: TimeInterval,
                         file: StaticString = #filePath, line: UInt = #line) {
        expectPredicate("label CONTAINS %@", text, on: element, timeout: timeout, file: file, line: line)
    }

    private func waitFor(_ element: XCUIElement, value: String, timeout: TimeInterval,
                         file: StaticString = #filePath, line: UInt = #line) {
        expectPredicate("value == %@", value, on: element, timeout: timeout, file: file, line: line)
    }

    private func waitFor(_ element: XCUIElement, selected: Bool, timeout: TimeInterval,
                         file: StaticString = #filePath, line: UInt = #line) {
        let predicate = NSPredicate(format: "isSelected == %@", NSNumber(value: selected))
        let result = XCTWaiter().wait(for: [XCTNSPredicateExpectation(predicate: predicate, object: element)],
                                      timeout: timeout)
        XCTAssertEqual(result, .completed, "\(element) selected == \(selected)", file: file, line: line)
    }

    private func waitForAbsence(_ element: XCUIElement, timeout: TimeInterval,
                                file: StaticString = #filePath, line: UInt = #line) {
        let predicate = NSPredicate(format: "exists == false")
        let result = XCTWaiter().wait(for: [XCTNSPredicateExpectation(predicate: predicate, object: element)],
                                      timeout: timeout)
        XCTAssertEqual(result, .completed, "\(element) went away", file: file, line: line)
    }

    private func expectPredicate(_ format: String, _ argument: String, on element: XCUIElement,
                                 timeout: TimeInterval, file: StaticString, line: UInt) {
        let predicate = NSPredicate(format: format, argument)
        let result = XCTWaiter().wait(for: [XCTNSPredicateExpectation(predicate: predicate, object: element)],
                                      timeout: timeout)
        let seen = element.exists ? "label=\(element.label) value=\(String(describing: element.value))" : "missing"
        XCTAssertEqual(result, .completed, "waited \(Int(timeout)) s for \(format) \(argument); \(seen)",
                       file: file, line: line)
    }

    private func shot(_ name: String) {
        Stack.saveScreenshot(XCUIScreen.main.screenshot(), name: name, test: self)
    }
}
