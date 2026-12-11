import Foundation

// Run with ios/Tests/run.sh
// run.sh deps: PerceptionStatus CapabilityTier PresetLibrary StreamLiveness MJPEGStream PresetName

var failures = 0
func check(_ condition: Bool, _ what: String) {
    if condition { print("  ok   \(what)") } else { print("  FAIL \(what)"); failures += 1 }
}

func status(_ state: String, reasons: [String] = [], stale: Bool = false, mode: String? = "standard",
            allowed: [String]? = nil, additive: Bool? = nil,
            rejected: DeviceStatus.RulesRejection? = nil,
            presetRejection: DeviceStatus.PresetRejection? = nil) -> DeviceStatus {
    DeviceStatus(monitoringState: state, reasons: reasons, mode: mode, role: "driver_safety",
                 roleTitle: "Driver safety", allowedPresets: allowed,
                 rules: .init(active: [], additive: additive, rejected: rejected),
                 presetRejection: presetRejection, stale: stale)
}

func present(_ s: DeviceStatus?, online: Bool = true) -> MonitoringStatusPresentation? {
    MonitoringStatusPresentation.make(status: s, online: online)
}

print("never green unless the device reports ready:")
let ready = present(status("ready"))
check(ready?.label == "All clear" && ready?.tone == .ok, "ready is All clear, ok")
for state in ["failed", "stopped", "degraded", "starting", "unknown", "", "something_new"] {
    let p = present(status(state, reasons: ["why"]))
    check(p != nil && p?.tone != .ok, "\(state.isEmpty ? "(empty)" : state) is not ok-toned (got \(String(describing: p?.tone)))")
    check(p?.label != "All clear", "\(state.isEmpty ? "(empty)" : state) never reads All clear")
}

print("\neach state says what it is:")
check(present(status("failed", reasons: ["face: no landmarks"]))?.label == "Not monitoring",
      "failed reads Not monitoring")
check(present(status("failed"))?.tone == .critical, "failed is critical")
check(present(status("failed", reasons: ["face: no landmarks"]))?.detail == "Not monitoring — face: no landmarks",
      "failed carries the device's reason")
check(present(status("stopped"))?.label == "Stopped", "stopped reads Stopped")
check(present(status("stopped"))?.detail.contains("resumed") == true, "stopped without a reason still explains")
check(present(status("degraded", reasons: ["phone_use: needs objects"]))?.detail == "Degraded — phone_use: needs objects",
      "degraded shows its reason")
check(present(status("degraded"))?.tone == .caution, "degraded is caution")
check(present(status("starting"))?.label == "Starting", "starting reads Starting")
check(present(status("unknown"))?.label == "Status unknown", "unknown reads Status unknown")
check(present(status("unknown"))?.tone == .neutral, "unknown is neutral")

print("\nstale or offline is unknown, never the last ready:")
check(present(status("ready", stale: true))?.phase == .unknown, "a stale ready is unknown")
check(present(status("ready"), online: false)?.phase == .unknown, "an offline ready is unknown")
check(present(nil, online: false)?.phase == .unknown, "no status and offline is unknown")
check(present(nil, online: true) == nil, "no status and online keeps the pre-contract rendering")

print("\nthe pill:")
check(MonitoringStatusPresentation.pill(present(status("failed")), alertActive: false) == ("Not monitoring", .critical),
      "a failed device's pill")
check(MonitoringStatusPresentation.pill(present(status("ready")), alertActive: true) == ("Alert", .critical),
      "a recent alert wins")
check(MonitoringStatusPresentation.pill(nil, alertActive: false) == ("All clear", .ok),
      "an old backend keeps the old pill")

print("\nthe card subtitle:")
check(MonitoringStatusPresentation.cardSubtitle(modeTitle: "Driver Safety", presentation: present(status("ready")))
      == "Driver Safety", "ready shows just the mode")
check(MonitoringStatusPresentation.cardSubtitle(modeTitle: "Driver Safety", presentation: present(status("stopped")))
      == "Stopped · Driver Safety", "stopped prefixes the state")
check(MonitoringStatusPresentation.cardSubtitle(modeTitle: "Driver Safety", presentation: present(status("failed")))
      == "Not monitoring · Driver Safety", "failed prefixes the state")

print("\nhealth row vocabulary:")
check(StatusTone.ok.healthState == "ok" && StatusTone.caution.healthState == "warning"
      && StatusTone.critical.healthState == "failed" && StatusTone.neutral.healthState == "unknown",
      "tones map onto the health card's states")

print("\ncustom rules: replacing vs alongside, from the device's mode:")
check(MonitoringStatusPresentation.customRules(status: status("ready", mode: "standard_plus_custom"), legacyActive: true)
      == .alongside, "additive mode runs rules alongside the mode")
check(MonitoringStatusPresentation.customRules(status: status("ready", mode: "ai_custom"), legacyActive: true)
      == .replacing, "AI Custom replaces the mode")
check(MonitoringStatusPresentation.customRules(status: status("ready", mode: "standard"), legacyActive: true)
      == .none, "a device running only its mode runs no rules, whatever the stored config says")
check(MonitoringStatusPresentation.customRules(status: nil, legacyActive: true) == .replacing,
      "an old backend falls back to monitoring.active")
check(MonitoringStatusPresentation.customRules(status: status("ready", mode: nil, additive: true), legacyActive: true)
      == .alongside, "no mode reported, but an additive role: alongside")
check(MonitoringStatusPresentation.rulesAdditive(status("ready", additive: true)), "additive role")
check(!MonitoringStatusPresentation.rulesAdditive(status("ready", additive: false)), "non-additive role")

print("\nrejected rules are not shown as running:")
let refused = status("ready", rejected: .init(version: "v2", reasons: ["rule 0: 'dog' not detected"], at: 1))
check(MonitoringStatusPresentation.rejectedRulesNotice(refused)?.contains("'dog' not detected") == true,
      "the device's reason is shown")
check(MonitoringStatusPresentation.rejectedRulesNotice(refused)?.contains("aren't running") == true,
      "and they are said not to run")
check(MonitoringStatusPresentation.rejectedRulesNotice(status("ready")) == nil, "nothing refused, no notice")

print("\npreset availability:")
let driver = status("ready", allowed: ["driver_safety"])
check(MonitoringStatusPresentation.presetUnavailableReason("driver_safety", status: driver) == nil,
      "the allowed preset is available")
check(MonitoringStatusPresentation.presetUnavailableReason("baby_monitoring", status: driver)
      == "Not available for this device's role (Driver safety)", "another preset is unavailable, with the role")
check(MonitoringStatusPresentation.presetUnavailableReason("baby_monitoring", status: status("ready")) == nil,
      "no restriction reported: every preset is available")
check(MonitoringStatusPresentation.presetUnavailableReason("baby_monitoring", status: nil) == nil,
      "no status: every preset is available")
let dropped = status("ready", allowed: ["driver_safety"],
                     presetRejection: .init(preset: "baby_monitoring:nap_time", code: "role_forbids_preset",
                                            reason: "role is driver_safety", at: 1))
check(MonitoringStatusPresentation.presetUnavailableReason("baby_monitoring", status: dropped) == "role is driver_safety",
      "a dropped request shows the backend's reason on that preset")

print("\nlenient decoding:")
let json = """
{"monitoring_state": "failed", "monitoring_active": false, "protection": "not_protecting",
 "reasons": ["face: no landmarks"], "mode": "standard", "role": "driver_safety",
 "allowed_presets": ["driver_safety"], "capabilities": {"available": ["camera"],
 "impaired": [{"name": "face", "reason": "no landmarks"}], "starting": []},
 "rules": {"active": null, "additive": true, "rejected": null}, "last_rejection": null,
 "preset_rejection": null, "stale": false, "reported_at": 1700000000.5, "future_field": 1}
""".data(using: .utf8)!
let decoded = try? JSONDecoder().decode(DeviceStatus.self, from: json)
check(decoded?.monitoringState == "failed" && decoded?.monitoringActive == false, "the contract decodes")
check(decoded?.capabilities?.impaired?.first?.reason == "no landmarks", "impaired capabilities decode")
check(decoded?.rules?.additive == true && decoded?.rules?.active == nil, "rules decode, null active stays nil")
let odd = #"{"monitoring_state": 3, "reasons": "not a list", "allowed_presets": null, "stale": true}"#.data(using: .utf8)!
let oddDecoded = try? JSONDecoder().decode(DeviceStatus.self, from: odd)
check(oddDecoded != nil && oddDecoded?.monitoringState == nil && oddDecoded?.stale == true,
      "a wrong-typed field is dropped, not fatal to the device list")
check(present(oddDecoded)?.phase == .unknown, "and what is left reads as unknown")

print("\noptional fields from newer backends:")
let newer = #"{"monitoring_state": "stopped", "protection": "stopped", "last_command_id": "c9", "capabilities": {"available": ["face"], "evaluation": {"face": "benchmarked_offline"}}}"#.data(using: .utf8)!
let newerDecoded = try? JSONDecoder().decode(DeviceStatus.self, from: newer)
check(newerDecoded?.lastCommandID == "c9", "last_command_id decodes")
check(newerDecoded?.capabilities?.evaluation?["face"] == "benchmarked_offline", "per-capability evaluation decodes")
check(decoded?.lastCommandID == nil && decoded?.capabilities?.evaluation == nil, "and both are absent from older ones")

print("\ncapability health: never green when unknown or stale:")
let capable = DeviceStatus(
    monitoringState: "degraded",
    capabilities: .init(available: ["face", "camera"], impaired: [.init(name: "phone_use", reason: "object model missing")],
                        starting: ["pose"], evaluation: ["face": "benchmarked_offline", "camera": "validated_on_device"]),
    stale: false)
let health = CapabilityHealth.rows(status: capable, online: true)
check(health.notice == nil && health.rows.count == 4, "every capability gets a row")
check(health.rows.first?.name == "phone_use" && health.rows.first?.tone == .critical
      && health.rows.first?.detail.contains("object model missing") == true, "impaired first, with the reason")
check(health.rows.first(where: { $0.name == "pose" })?.tone == .caution, "starting is caution")
check(health.rows.first(where: { $0.name == "face" })?.detail == "Producing results · benchmarked offline only",
      "available carries its evaluation status")
check(health.rows.first(where: { $0.name == "camera" })?.detail.contains("validated on device") == true,
      "validated on device is said as such")
check(health.rows.first?.title == "Phone use", "names are humanised")
var staleCapable = capable
staleCapable.stale = true
check(CapabilityHealth.rows(status: staleCapable, online: true).rows.isEmpty, "a stale device shows no green rows")
check(CapabilityHealth.rows(status: capable, online: false).rows.isEmpty, "an offline device shows no green rows")
check(CapabilityHealth.rows(status: capable, online: false).notice?.hasPrefix("Unknown") == true, "and says unknown")
check(CapabilityHealth.rows(status: nil, online: true).notice?.contains("doesn't report") == true,
      "an old backend says it doesn't report them")
check(CapabilityHealth.rows(status: DeviceStatus(monitoringState: "ready", capabilities: nil, stale: false),
                            online: true).rows.isEmpty, "null capabilities show nothing as working")
check(CapabilityHealth.evaluationNote("something_new") == "validation unknown", "an unknown evaluation is unknown")

print("\nattention (M8): calibrating is said as calibrating, never as a failure:")
do {
    let calibrating = DeviceStatus(
        monitoringState: "starting", reasons: ["attention: starting"],
        capabilities: .init(available: ["face"], starting: ["attention"]), stale: false)
    let rows = CapabilityHealth.rows(status: calibrating, online: true).rows
    let attention = rows.first(where: { $0.name == "attention" })
    check(attention?.title == "Attention", "titled Attention")
    check(attention?.detail.hasPrefix("Calibrating to the driver") == true,
          "and explained, not a bare 'Starting': \(attention?.detail ?? "nil")")
    check(attention?.state == .starting && attention?.tone != .critical, "starting is never critical")
    let presented = MonitoringStatusPresentation.make(status: calibrating, online: true)
    check(presented?.label == "Starting", "the device is Starting")
    check(presented?.detail == "Starting — Attention: calibrating to the driver — look ahead normally; "
          + "usually done within 30 seconds", "with the reason in words, not 'attention: starting': \(presented?.detail ?? "")")
    let ready = DeviceStatus(monitoringState: "ready", capabilities: .init(available: ["attention"]), stale: false)
    check(CapabilityHealth.rows(status: ready, online: true).rows.first?.detail
          == "Calibrated to the driver's forward gaze · producing results", "calibrated says so")
    check(CapabilityHealth.humanReason("camera disconnected") == "camera disconnected", "other reasons unchanged")
    check(CapabilityHealth.humanReason("pose: starting") == "Body pose: starting body pose", "known names in words")
    check(CapabilityHealth.startingDetail("thermal").contains("not a failure"), "an unknown starting capability says it isn't failing")
}

print("\nM8.1: health freshness, separately from the link:")
do {
    let frozenJSON = """
    {"monitoring_state": "unknown", "monitoring_active": null, "protection": "unknown",
     "reasons": ["the device is connected, but its monitoring status has not been updated for 95 s"],
     "stale": true, "link_stale": false, "health_stale": true, "reported_at": 1700000000.5,
     "health_freshness": {"state": "stale", "verified": true, "age_s": 95.0, "threshold_s": 30,
       "observed_at": 1699999905.5, "received_at": 1699999906.0, "device_generated_at": 12.0,
       "boot_id": "9f1c2d3e4f5a6b7c", "generation": 42, "repeats": 47, "last_ignored": null}}
    """.data(using: .utf8)!
    let frozen = try? JSONDecoder().decode(DeviceStatus.self, from: frozenJSON)
    check(frozen?.linkStale == false && frozen?.healthStale == true, "link_stale and health_stale decode")
    check(frozen?.healthFreshness?.state == "stale" && frozen?.healthFreshness?.ageS == 95
          && frozen?.healthFreshness?.repeats == 47 && frozen?.healthFreshness?.observedAt == 1699999905.5,
          "health_freshness decodes")
    check(frozen?.monitoringEvidenceStale == true, "the evidence is stale")
    check(frozen?.isLive(online: true) == false, "a reachable device on stale evidence is not live")
    let shown = present(frozen)
    check(shown?.phase == .unknown && shown?.label == "Status unknown", "it reads Status unknown, never All clear")
    check(shown?.detail.contains("connected, but its monitoring status has not been updated") == true,
          "and says why in the backend's words")

    // A backend that sets health_freshness but (say) loses health_stale: still not fresh.
    var onlyFreshness = status("ready")
    onlyFreshness.healthFreshness = .init(state: "stale", ageS: 40)
    check(onlyFreshness.monitoringEvidenceStale && present(onlyFreshness)?.phase == .unknown,
          "health_freshness.state stale alone is enough to stop trusting a ready")
    var staleRows = DeviceStatus(monitoringState: "ready", capabilities: .init(available: ["face"]), stale: false)
    staleRows.healthStale = true
    check(CapabilityHealth.rows(status: staleRows, online: true).rows.isEmpty,
          "no green capability rows on stale evidence")

    var fresh = status("ready")
    fresh.linkStale = false
    fresh.healthStale = false
    fresh.healthFreshness = .init(state: "fresh", verified: true, ageS: 3)
    check(present(fresh)?.label == "All clear", "fresh evidence on a live link is still All clear")
    var unverified = status("ready")
    unverified.healthFreshness = .init(state: "unverified", verified: false)
    check(present(unverified)?.label == "All clear", "an older device (unverified) behaves as before")
    let oldBackend = #"{"monitoring_state": "ready", "stale": false}"#.data(using: .utf8)!
    let old = try? JSONDecoder().decode(DeviceStatus.self, from: oldBackend)
    check(old?.healthFreshness == nil && old?.healthStale == nil && old?.monitoringEvidenceStale == false,
          "a backend before M8.1 decodes with the new fields absent")
    let oddFreshness = #"{"stale": false, "health_freshness": {"state": 3, "age_s": "x"}, "health_stale": "yes"}"#
        .data(using: .utf8)!
    let oddDecodedFreshness = try? JSONDecoder().decode(DeviceStatus.self, from: oddFreshness)
    check(oddDecodedFreshness != nil && oddDecodedFreshness?.healthFreshness?.state == nil
          && oddDecodedFreshness?.healthStale == nil, "wrong-typed freshness fields are dropped, not fatal")
}

print("\nM8.4: camera_mode (owner Decision C) is decoded from the status:")
do {
    let reported = #"{"camera_mode": {"supported": true, "camera_only": false, "desired_camera_only": true, "#
        + #""pending": true, "remote_stream": "off_while_stopped", "command_id": "a1b2c3", "stale": false}}"#
    let status = try? JSONDecoder().decode(DeviceStatus.self, from: Data(reported.utf8))
    check(status?.cameraMode?.supported == true && status?.cameraMode?.cameraOnly == false
          && status?.cameraMode?.pending == true && status?.cameraMode?.remoteStream == "off_while_stopped",
          "every reported field")
    let presentation = CameraModePresentation.resolve(status?.cameraMode)
    check(presentation.kind == .offWhileStopped && presentation.pending, "presented as off, turning on")
    let none = try? JSONDecoder().decode(DeviceStatus.self, from: Data(#"{"stale": false}"#.utf8))
    check(none?.cameraMode == nil && CameraModePresentation.resolve(none?.cameraMode).kind == .unknown,
          "a backend before M8.4: unknown, no switch")
    let odd = try? JSONDecoder().decode(DeviceStatus.self, from: Data(#"{"camera_mode": "on"}"#.utf8))
    check(odd != nil && odd?.cameraMode == nil, "a malformed camera_mode is dropped, not fatal")
}

print("\nplain reasons (audit A6-5, PI-4):")
do {
    let aplay = "alert output sound unavailable: last playback failed: aplay exited 1: aplay: main:831: audio open error: Unknown error 524"
    let plain = DeviceReasonText.plain(aplay)
    check(plain == "the speaker can't play: no speaker or audio device is connected", "aplay 524 is speaker copy (got \(plain))")
    check(!plain.contains("aplay") && !plain.contains("524") && !plain.contains("main:831"), "no log text in the sentence")
    let degraded = present(status("degraded", reasons: [aplay]))
    check(degraded?.label == "Degraded", "still Degraded: the reason is reworded, never hidden")
    check(degraded?.detail == "Degraded — the speaker can't play: no speaker or audio device is connected",
          "the readout's sentence is the plain one (got \(degraded?.detail ?? "nil"))")
    check(DeviceReasonText.plain("alert output gpio_buzzer unavailable: gpio write failed") == "the buzzer isn't working",
          "another output is named, not explained as audio")
    check(DeviceReasonText.plain("aplay: audio open error: No such device") == "the speaker can't play: no speaker or audio device is connected",
          "a bare aplay failure is speaker copy too")
    check(DeviceReasonText.plain("face: starting") == CapabilityHealth.humanReason("face: starting"), "starting reasons keep their wording")
    check(DeviceReasonText.plain("camera: no new frame for 12.3s") == "camera: no new frame for 12.3s", "an unknown reason passes through unchanged")
    check(DeviceReasonText.plain("") == "", "empty stays empty")
}

print("\nalert output line (audit A6-9):")
do {
    let aplay = "alert output sound unavailable: last playback failed: aplay exited 1: aplay: main:831: audio open error: Unknown error 524"
    var s = status("degraded", reasons: [aplay])
    s.capabilities = .init(available: ["audible_alert", "camera"])
    let line = AlertOutputPresentation.make(status: s, online: true)
    check(line?.tone == .caution, "a sink down with another ready is a caution, never ok")
    check(line?.text.contains("speaker can't play") == true && line?.text.contains("another output reports ready") == true,
          "says the speaker is down and another output is ready (got \(line?.text ?? "nil"))")
    var none = status("degraded", reasons: [aplay])
    none.capabilities = .init(impaired: [.init(name: "audible_alert", reason: nil)])
    let down = AlertOutputPresentation.make(status: none, online: true)
    check(down?.tone == .critical && down?.text.hasPrefix("Alert sound: not working") == true,
          "no audible output at all is critical (got \(down?.text ?? "nil"))")
    var fine = status("ready")
    fine.capabilities = .init(available: ["audible_alert"])
    let ok = AlertOutputPresentation.make(status: fine, online: true)
    check(ok?.tone == .neutral && ok?.text == "Alert sound: the device reports it ready", "ready is the device's word, neutral")
    check(AlertOutputPresentation.make(status: s, online: false) == nil, "nothing claimed while offline")
    check(AlertOutputPresentation.make(status: status("ready", stale: true), online: true) == nil, "nothing claimed on stale status")
    check(AlertOutputPresentation.make(status: status("ready"), online: true) == nil, "nothing said when the device says nothing")
}

print("\nstale desired_preset (audit BE-2):")
do {
    check(!PendingModeCheck.stillPending(wanted: "driver_safety", desiredPreset: "elderly_monitoring", activePreset: "elderly_monitoring"),
          "another mode's leftover desired_preset is not this switch")
    check(PendingModeCheck.stillPending(wanted: "driver_safety", desiredPreset: "driver_safety@drowsy_seconds=2", activePreset: "elderly_monitoring"),
          "this mode, not yet running, is pending")
    check(!PendingModeCheck.stillPending(wanted: "driver_safety", desiredPreset: "driver_safety:strict", activePreset: "driver_safety:strict"),
          "running already: not pending")
    check(!PendingModeCheck.stillPending(wanted: "driver_safety", desiredPreset: nil, activePreset: "elderly_monitoring"),
          "nothing stored: not pending")
}

print(failures == 0 ? "\nall passed" : "\n\(failures) FAILED")
exit(failures == 0 ? 0 : 1)
