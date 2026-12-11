// run.sh deps: PresetName
import Foundation

// Run with ios/Tests/run.sh

var failures = 0
func check(_ condition: Bool, _ what: String) {
    if condition { print("  ok   \(what)") } else { print("  FAIL \(what)"); failures += 1 }
}

func decode<T: Decodable>(_ type: T.Type, _ json: String) -> T? {
    do { return try JSONDecoder().decode(type, from: Data(json.utf8)) } catch {
        print("  decode error: \(error)")
        return nil
    }
}

print("the catalog decodes the documented contract:")
let catalogJSON = """
{"catalog_version": "2026.11.1", "presets": [
  {"id": "driver_safety", "version": "3", "title": "Driver Safety", "description": "Eyes and phone",
   "variants": [{"id": "standard", "title": "Standard"}, {"id": "strict", "title": "Strict"}],
   "required_capabilities": ["face", "gaze"], "optional_capabilities": ["phone_use"], "hardware": ["ir_camera"],
   "temporal_policies": [{"event": "eyes_off_road", "description": "Eyes off the road", "sustain_s": 2}],
   "alert_patterns": {"eyes_off_road": "soft"},
   "settings": [
     {"key": "sensitivity", "title": "Sensitivity", "type": "number", "default": 0.6, "min": 0.3, "max": 0.9, "step": 0.1},
     {"key": "chime", "title": "Chime", "type": "bool", "default": true},
     {"key": "profile", "title": "Profile", "type": "enum", "default": "car", "options": ["car", "truck"]},
     {"key": "curve", "title": "Curve", "type": "spline"}
   ],
   "compatibility": {"exclusive_group": "primary"},
   "validation": {"status": "benchmarked_offline", "evidence": ["StateFarm accuracy 0.91", {"dataset": "DMD"}]},
   "limitations": ["Sunglasses hide the eyes"]},
  {"title": "No id here"},
  {"id": "pool_safety", "validation": {"status": "something_new"}}
]}
"""
let catalog = decode(PresetCatalog.self, catalogJSON)
check(catalog?.catalogVersion == "2026.11.1", "catalog_version")
check(catalog?.presets.count == 2, "a preset without an id is dropped, not fatal")
check(catalog?.source == .server, "decoded catalogs are from the server")
let driver = catalog?.preset("driver_safety")
check(driver?.variants.map(\.id) == ["standard", "strict"], "variants")
check(driver?.requiredCapabilities == ["face", "gaze"], "required capabilities")
check(driver?.hardware == ["ir_camera"], "hardware")
check(driver?.temporalPolicies.first?.sustainS == 2, "temporal policy sustain_s")
check(driver?.exclusiveGroup == "primary", "compatibility.exclusive_group")
check(driver?.validation.status == .benchmarkedOffline, "validation status")
check(driver?.validation.evidence == ["StateFarm accuracy 0.91", "DMD"], "evidence reduced to lines")
check(driver?.limitations == ["Sunglasses hide the eyes"], "limitations")
check(driver?.settings.count == 4, "every setting decodes")
check(driver?.settings.first?.kind == .number && driver?.settings.first?.step == 0.1, "number setting")
check(driver?.settings[2].options.map(\.value) == ["car", "truck"], "enum options from bare strings")
check(driver?.settings[3].kind == .unsupported("spline"), "an unknown setting type is kept, as unsupported")
let pool = catalog?.preset("pool_safety")
check(pool?.title == "Pool Safety", "a missing title falls back to the id")
check(pool?.validation.status == .unknown, "an unknown validation value reads as unknown")
check(catalog?.title(for: "driver_safety:strict") == "Driver Safety · Strict", "title with variant")
check(catalog?.title(for: "driver_safety:standard") == "Driver Safety", "standard variant is not named")
check(catalog?.title(for: "nope") == nil, "unknown preset has no catalog title")
check(decode(PresetCatalog.self, "{}")?.presets.isEmpty == true, "an empty object is an empty catalog, not an error")

print("\nper-device availability decodes:")
let deviceJSON = """
{"device_id": 3, "catalog_version": "2026.11.1", "active_preset": "driver_safety:strict", "stale": false,
 "presets": [
   {"id": "driver_safety", "available": true, "code": null, "reason": null, "active": true,
    "validation_status": "benchmarked_offline", "settings": {"sensitivity": 0.7, "chime": false}},
   {"id": "baby_monitoring", "available": false, "code": "role_forbids_preset", "reason": "Driver role", "active": false},
   {"id": "elderly_monitoring", "available": false, "code": "capability_impaired", "reason": "pose: model missing"},
   {"id": "security_monitoring", "available": false, "code": "device_stale"},
   {"id": "pool_safety", "available": false, "code": "planned"},
   {"id": "x", "available": false, "code": "capability_unsupported", "reason": "no IR camera"},
   {"id": "y", "available": false, "code": "brand_new_code"}
 ]}
"""
let device = decode(DevicePresets.self, deviceJSON)
check(device?.activePreset == "driver_safety:strict", "active_preset")
check(device?.state(for: "driver_safety")?.settings["sensitivity"] == .number(0.7), "current settings")
check(device?.state(for: "driver_safety")?.validationStatus == .benchmarkedOffline, "per-device validation status")
check(decode(DevicePresets.self, #"{"presets": [{"id": "a"}]}"#)?.presets.first?.available == true,
      "a missing `available` is not a refusal (the POST stays the authority)")

print("\nthe M7/M8 per-device fields decode (BE-6):")
let richJSON = """
{"device_id": 1, "active_preset": "driver_safety", "active_variant": "strict", "stale": false,
 "presets": [
   {"id": "driver_safety", "available": true, "active": true, "ready": false,
    "capabilities": [{"name": "face", "required": true, "state": "impaired", "reason": "face model idle", "source": "perception"},
                     {"name": "phone_use", "required": false, "state": "available"},
                     {"required": true, "state": "available"}],
    "validation_status": "unevaluated", "device_validation": "benchmarked_offline"},
   {"id": "fall_detection", "available": true, "ready": null, "capabilities": [],
    "device_validation": {"status": "code_only", "evidence": []}},
   {"id": "occupancy", "available": true, "ready": true, "device_validation": null}
 ],
 "preset_command": {"id": "a1b2c3", "target": "driver_safety:strict@drowsy_seconds=1.5", "outcome": "timed_out",
   "delivering": false, "requested_at": 1700000000.5, "age_s": 61.2, "timeout_s": 45, "deadline_at": 1700000045.5,
   "acked_at": null, "resolved_at": 1700000046, "code": "timed_out",
   "reason": "the device did not confirm this mode within 45 s"}}
"""
let rich = decode(DevicePresets.self, richJSON)
check(rich?.activeVariant == "strict", "active_variant")
let ds = rich?.state(for: "driver_safety")
check(ds?.ready == false, "ready false")
check(ds?.capabilities.count == 2, "capability rows (one without a name dropped)")
check(ds?.blockingCapabilities.map(\.name) == ["face"] && ds?.blockingCapabilities.first?.reason == "face model idle",
      "the blocking capability and its reason")
check(ds?.capabilities.last?.required == false, "optional capability")
check(ds?.deviceValidationStatus == "benchmarked_offline", "device_validation as a word")
check(rich?.state(for: "fall_detection")?.ready == nil, "ready null is unknown, not false")
check(rich?.state(for: "fall_detection")?.deviceValidationStatus == "code_only", "device_validation as an object")
check(rich?.state(for: "occupancy")?.ready == true && rich?.state(for: "occupancy")?.deviceValidation == nil,
      "ready true; null device_validation is none")
let cmd = rich?.presetCommand
check(cmd?.id == "a1b2c3" && cmd?.outcome == .timedOut && cmd?.isPending == false, "preset_command outcome")
check(cmd?.base == "driver_safety", "its base, without variant or settings")
check(cmd?.waitWindow == 45, "its window from deadline - requested")
check(cmd?.requestedAt(relativeTo: Date(timeIntervalSince1970: 2_000_000_000))
      == Date(timeIntervalSince1970: 2_000_000_000 - 61.2), "requested time from age_s on the phone's clock")
check(cmd?.code == "timed_out" && cmd?.reason?.contains("45 s") == true, "code and reason")
check(decode(DevicePresets.self, #"{"presets": []}"#)?.presetCommand == nil, "an older backend: no preset_command")
check(decode(DevicePresets.self, #"{"presets": [], "preset_command": {"target": "x"}}"#)?.presetCommand == nil,
      "a preset_command without an id is dropped, not fatal")
check(decode(DevicePresets.self, #"{"presets": [], "preset_command": {"id": "z", "target": "x", "outcome": "brand_new"}}"#)?
        .presetCommand?.outcome == .unknown, "an unknown outcome is not pending")
check(decode(PresetCommand.self, #"{"id": "p", "target": "baby_monitoring", "outcome": "pending", "timeout_s": 45}"#)?
        .delivering == true, "pending without `delivering` is delivering")
check(decode(PresetRequestReply.self, #"{"ok": true, "desired_preset": "baby_monitoring", "preset_command": {"id": "q", "target": "baby_monitoring", "outcome": "pending"}}"#)?
        .presetCommand?.id == "q", "the POST reply carries the command")
check(decode(PresetRequestReply.self, #"{"ok": true, "desired_preset": "x"}"#)?.presetCommand == nil,
      "an older POST reply decodes with no command")
check(decode(PresetWithdrawReply.self, #"{"ok": true, "withdrawn": true, "preset_command": null}"#)?.withdrawn == true,
      "the withdraw reply")

func availability(_ id: String) -> PresetAvailability { PresetAvailability.make(device?.state(for: id)) }
check(availability("driver_safety") == .open, "available is open")
check(availability("baby_monitoring") == PresetAvailability(blocksSelection: true, note: "Driver role"),
      "role refusal blocks with the backend's reason")
check(availability("elderly_monitoring").blocksSelection
      && availability("elderly_monitoring").note?.contains("pose: model missing") == true,
      "impaired capability blocks and says which")
check(!availability("security_monitoring").blocksSelection
      && availability("security_monitoring").note?.contains("isn't reporting") == true,
      "a stale device is said, not blocked (the request queues)")
check(availability("pool_safety").blocksSelection && availability("pool_safety").note?.hasPrefix("Planned") == true,
      "planned blocks and says planned")
check(availability("x").note == "This device can't do this: no IR camera", "unsupported capability")
check(availability("y").blocksSelection && availability("y").note == "Not available on this device",
      "an unknown code still blocks, with a generic reason")
check(PresetAvailability.make(nil) == .open, "no per-device answer is open (old server)")
do {
    // The real backend's role refusal, which the mode list used to show verbatim.
    let raw = "this device's role is 'driver_safety': preset 'elderly_monitoring' would stop driver_attention; "
        + "allowed: driver_safety"
    let state = DevicePresetState(id: "elderly_monitoring", available: false, code: "role_forbids_preset",
                                  reason: raw, active: false)
    let made = PresetAvailability.make(state, roleTitle: "Driver safety")
    check(made.blocksSelection, "a developer-worded role refusal still blocks")
    check(made.note == "Not available for this device's role (Driver safety)",
          "and reads as a sentence, naming the role: \(made.note ?? "nil")")
    check(PresetAvailability.readableReason("Driver role") == "Driver role", "a short sentence is kept")
    check(PresetAvailability.readableReason("pose: model missing") == "pose: model missing", "a plain reason is kept")
    check(PresetAvailability.readableReason("needs face_mesh") == nil, "an identifier is not shown")
}

print("\nvalidation is never overstated:")
for status in [ValidationStatus.unevaluated, .benchmarkedOffline, .evaluatedInDomain, .unknown] {
    let p = ValidationPresentation.make(status)
    check(!p.isValidated && !p.chip.hasPrefix("Validated"), "\(status) is not shown as validated (\(p.chip))")
}
check(ValidationPresentation.make(.validatedOnDevice).isValidated, "only validated_on_device is validated")
check(ValidationPresentation.make(.benchmarkedOffline).detail.contains("offline"), "benchmark says offline")

print("\nsettings form:")
let settings = driver?.settings ?? []
let initial = PresetSettingsForm.initialValues(settings, current: ["sensitivity": .number(0.7)])
check(initial["sensitivity"] == .number(0.7), "current value wins over the default")
check(initial["chime"] == .bool(true) && initial["profile"] == .string("car"), "defaults fill the rest")
check(initial["curve"] == nil, "an unsupported setting gets no value")
let sensitivity = settings[0]
check(PresetSettingsForm.normalized(0.74, for: sensitivity) == 0.7, "snaps to step")
check(PresetSettingsForm.normalized(5, for: sensitivity) == 0.9, "clamps to max")
check(PresetSettingsForm.normalized(-1, for: sensitivity) == 0.3, "clamps to min")
check(PresetSettingsForm.problems(settings, values: initial).isEmpty, "valid values have no problems")
let bad = PresetSettingsForm.problems(settings, values: ["sensitivity": .number(2), "profile": .string("boat"),
                                                         "chime": .string("yes")])
check(bad["sensitivity"]?.hasPrefix("At most") == true, "out of range number")
check(bad["profile"] != nil, "an option that isn't offered")
check(bad["chime"] != nil, "a bool that isn't a bool")
let changedEverything = ["sensitivity": .number(0.8), "chime": .bool(false), "profile": .string("truck"),
                         "curve": .string("x")] as [String: JSONValue]
let payload = PresetSettingsForm.payload(settings, values: changedEverything, initial: initial)
check(payload.keys.sorted() == ["chime", "profile", "sensitivity"], "unsupported types are never sent")

print("\nonly settings that mean something are sent (A1-1):")
// The device runs sensitivity 0.7 (customised); chime and profile are defaults.
check(PresetSettingsForm.payload(settings, values: initial, initial: initial) == ["sensitivity": .number(0.7)],
      "an untouched form sends only the value already customised, never the defaults")
let defaults = PresetSettingsForm.initialValues(settings, current: [:])
check(PresetSettingsForm.payload(settings, values: defaults, initial: defaults).isEmpty,
      "an unchanged form on defaults produces an empty settings payload")
check(PresetSettingsForm.payload(settings, values: defaults).isEmpty, "without `initial` too")
var backToDefault = initial
backToDefault["sensitivity"] = .number(0.6)
check(PresetSettingsForm.payload(settings, values: backToDefault, initial: initial) == ["sensitivity": .number(0.6)],
      "moving a customised setting back to its default is sent (it was changed)")
var oneChange = defaults
oneChange["chime"] = .bool(false)
check(PresetSettingsForm.payload(settings, values: oneChange, initial: defaults) == ["chime": .bool(false)],
      "one change sends one value")
var noise = defaults
noise["sensitivity"] = .number(0.6000000000001)
check(PresetSettingsForm.payload(settings, values: noise, initial: defaults).isEmpty, "float noise is not a change")
do {
    // Driver Safety's real schema: 7 settings whose defaults used to be sent in
    // full and encoded to 154 characters.
    let schema: [PresetSetting] = [
        .init(key: "distraction_seconds", title: "", kind: .number, defaultValue: .number(3)),
        .init(key: "drowsy_seconds", title: "", kind: .number, defaultValue: .number(2)),
        .init(key: "enable_hands", title: "", kind: .bool, defaultValue: .bool(true)),
        .init(key: "eyes_down_seconds", title: "", kind: .number, defaultValue: .number(2.5)),
        .init(key: "glance_min_count", title: "", kind: .number, defaultValue: .number(5)),
        .init(key: "perclos_threshold", title: "", kind: .number, defaultValue: .number(0.15)),
        .init(key: "phone_use_seconds", title: "", kind: .number, defaultValue: .number(2)),
    ]
    let start = PresetSettingsForm.initialValues(schema, current: [:])
    check(PresetSettingsForm.payload(schema, values: start, initial: start).isEmpty,
          "Driver Safety activated untouched sends no settings")
}
check(PresetSettingsForm.confirmed(sent: ["sensitivity": .number(0.7)], reported: ["sensitivity": .number(0.7000000001)]),
      "a reported number within float noise confirms")
check(!PresetSettingsForm.confirmed(sent: ["chime": .bool(true)], reported: [:]), "a missing key does not confirm")
check(PresetSettingsForm.format(2, "s") == "2 s" && PresetSettingsForm.format(0.5, nil) == "0.5", "number format")

print("\nrefusals keep the backend's detail:")
check(PresetActivationError.message(code: "invalid_setting", detail: "sensitivity must be <= 0.9")
      == "A setting was refused: sensitivity must be <= 0.9", "invalid_setting")
check(PresetActivationError.message(code: "incompatible_policy", detail: "pool rules need security")
      .contains("pool rules need security"), "incompatible_policy")
check(PresetActivationError.message(code: "role_forbids_preset", detail: "").hasSuffix("."), "no detail still reads")
check(PresetActivationError.message(code: nil, detail: "boom") == "boom", "uncoded keeps the detail")
check(PresetActivationError.message(code: "preset_too_long", detail: "").contains("settings"),
      "preset_too_long tells the person what to do")

print("\nan endpoint the server doesn't have:")
check(ServerSupport.endpointMissing(status: 404, code: nil), "uncoded 404 is a missing endpoint")
check(ServerSupport.endpointMissing(status: 405, code: nil), "405 too")
check(!ServerSupport.endpointMissing(status: 404, code: "device_not_found"), "a coded 404 is a real answer")
check(!ServerSupport.endpointMissing(status: 404, code: "rule_not_found"), "rule_not_found is a real answer")
check(!ServerSupport.endpointMissing(status: 500, code: nil), "500 is not 'unsupported'")

print("\nthe built-in fallback is labelled and claims nothing:")
let builtIn = PresetCatalog.builtIn([(id: "driver_safety", title: "Driver Safety", description: "d",
                                     variants: [(id: "standard", title: "Standard")])],
                                    reason: PresetCatalog.builtInBecauseOldServer)
check(builtIn.isBuiltIn, "built-in is marked")
check(builtIn.presets.first?.validation.status == .unknown, "built-in presets claim no validation")
check(builtIn.presets.first?.settings.isEmpty == true, "built-in presets offer no settings")

print("\nJSONValue round trip:")
let value = decode(JSONValue.self, #"{"a": [1, true, "x", null]}"#)
check(value == .object(["a": .array([.number(1), .bool(true), .string("x"), .null])]), "decodes")
check((value?.foundationObject as? [String: Any]) != nil, "converts for a request body")

print("\nrunning-mode names with settings parse:")
let full = PresetName.parse("driver_safety:strict@drowsy_seconds=1.5,phone_use_seconds=1")
check(full.base == "driver_safety" && full.variant == "strict", "base and variant without the settings")
check(full.settings == ["drowsy_seconds": "1.5", "phone_use_seconds": "1"], "settings")
let noVariant = PresetName.parse("baby_monitoring@still_seconds=20")
check(noVariant.base == "baby_monitoring" && noVariant.variant == nil, "settings with no variant")
check(PresetName.parse("security_monitoring").base == "security_monitoring", "plain name")
check(PresetName.parse(nil).base.isEmpty, "nil")

print("\nQA D3: a device's setting_limits narrow the catalog range:")
let limited = decode(DevicePresets.self, #"""
{"presets": [{"id": "driver_safety", "setting_limits": {"phone_use_seconds": {"max": 2.0}, "drowsy_seconds": {"min": 1.0, "max": 3.0}, "junk": 5}}]}
"""#)?.state(for: "driver_safety")
check(limited?.settingLimits["phone_use_seconds"] == SettingLimit(max: 2.0), "max-only limit decoded")
check(limited?.settingLimits["drowsy_seconds"] == SettingLimit(min: 1.0, max: 3.0), "both bounds decoded")
check(limited?.settingLimits["junk"] == nil, "a malformed entry is ignored")
check(decode(DevicePresets.self, #"{"presets": [{"id": "a"}]}"#)?.presets.first?.settingLimits.isEmpty == true,
      "an older backend: no limits")
let phoneUse = PresetSetting(key: "phone_use_seconds", title: "Phone use", kind: .number, defaultValue: .number(3.0),
                             min: 0.5, max: 4.0, step: 0.5, unit: "s")
let other = PresetSetting(key: "sensitivity", title: "Sensitivity", kind: .number, defaultValue: .number(0.5),
                          min: 0, max: 1, step: 0.1)
let narrowed = PresetSettingsForm.narrowed([phoneUse, other], limits: limited?.settingLimits ?? [:])
check(narrowed[0].max == 2.0 && narrowed[0].min == 0.5, "the slider tops out at the device's 2.0 s, not the catalog's 4.0")
check(narrowed[0].defaultValue == .number(2.0), "a default above the limit is clamped into it")
check(narrowed[1] == other, "a setting without a limit is unchanged")
check(PresetSettingsForm.narrowed([phoneUse], limits: [:]) == [phoneUse], "no limits: unchanged")
check(PresetSettingsForm.narrowed([phoneUse], limits: ["phone_use_seconds": SettingLimit(max: 9)])[0].max == 4.0,
      "a limit never widens the catalog range")
check(PresetSettingsForm.narrowed([phoneUse], limits: ["phone_use_seconds": SettingLimit(min: 1.5)])[0].min == 1.5,
      "a min-only limit raises the floor")
let start = PresetSettingsForm.initialValues(narrowed, current: ["phone_use_seconds": .number(3.5)])
check(start["phone_use_seconds"] == .number(2.0), "a current value above the limit starts clamped")
check(PresetSettingsForm.problems(narrowed, values: ["phone_use_seconds": .number(3.0)])["phone_use_seconds"] != nil,
      "a value beyond the device's limit is flagged before sending")

print(failures == 0 ? "\nall passed" : "\n\(failures) FAILED")
exit(failures == 0 ? 0 : 1)
