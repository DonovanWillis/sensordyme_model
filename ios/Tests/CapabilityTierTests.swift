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

print("the documented contract decodes:")
let json = """
{"registry_version": "2026-11-11.2", "tiers": ["exists_in_code"], "capabilities": [
  {"capability": "phone_detection", "kind": "objects", "model": "damo", "model_deployment": "shipping",
   "decoder": "legacy", "deployed_target": "hailo8l_int8", "tier": "image_level_benchmark",
   "device_verified": false, "production_validated": false, "evidence": ["x"], "experiment_evidence": []},
  {"capability": "hand_box_detection", "model_deployment": "candidate", "tier": "exists_in_code"},
  {"capability": "odd", "tier": "something_new", "production_validated": "yes"}
]}
"""
let response = decode(CapabilityTiersResponse.self, json)
check(response?.capabilities.count == 3, "three entries")
check(response?.capabilities[0].tier == .imageLevelBenchmark, "known tier")
check(response?.capabilities[2].tier == .unknown, "unknown tier is .unknown")
check(response?.capabilities[2].productionValidated == false, "a malformed flag decodes as false")
check(response?.capabilities[0].kind == "objects", "kind decodes")
check(response?.entries(forKinds: ["objects"]).map(\.capability) == ["phone_detection"], "filtered by kind")
check(response?.entries(forKinds: ["face"]).isEmpty == true, "no entries for an unrelated kind")

print("\nonly a shipping, production_permitted, production_validated capability is validated:")
for tier in CapabilityTier.allCases {
    for deployment in ["shipping", "candidate", "dev_only", nil] as [String?] {
        for flag in [false, true] {
            let entry = CapabilityTierEntry(capability: "c", tier: tier, modelDeployment: deployment,
                                            deviceVerified: flag, productionValidated: flag)
            let shown = CapabilityTierPresentation.make(entry)
            let expected = tier == .productionPermitted && deployment == "shipping" && flag
            if shown.isProductionValidated != expected {
                check(false, "\(tier.rawValue) / \(deployment ?? "nil") / \(flag)")
            }
            if !expected && shown.chip.lowercased().contains("validated for production") {
                check(false, "chip overclaims for \(tier.rawValue) / \(deployment ?? "nil")")
            }
        }
    }
}
check(true, "every tier x deployment x flag combination")

print("\nresearch capabilities say so, whatever tier the server sends:")
let research = CapabilityTierEntry(capability: "hand_box_detection", tier: .productionPermitted,
                                   modelDeployment: "candidate", deviceVerified: true, productionValidated: true)
check(CapabilityTierPresentation.make(research).chip == "Research only", "candidate model is research only")
check(!CapabilityTierPresentation.make(research).isProductionValidated, "never validated")

print("\neach tier reads as its rung on the one ladder:")
let expectedTierLabels: [CapabilityTier: String] = [
    .existsInCode: "Code only", .syntheticTests: "Simulated tests", .imageLevelBenchmark: "Image benchmark",
    .videoEvidence: "Video evidence", .deviceVerified: "Verified on device",
    .productionPermitted: "Verified on device", .unknown: "Validation unknown",
]
for tier in CapabilityTier.allCases {
    let shown = CapabilityTierPresentation.make(CapabilityTierEntry(capability: "c", tier: tier, modelDeployment: "shipping"))
    check(shown.chip == expectedTierLabels[tier] && !shown.isProductionValidated, "\(tier.rawValue) -> \(shown.chip)")
}
let approved = CapabilityTierPresentation.make(CapabilityTierEntry(capability: "c", tier: .productionPermitted,
    modelDeployment: "shipping", deviceVerified: true, productionValidated: true))
check(approved.chip == "Validated for production" && approved.isProductionValidated
      && approved.rung == .validatedForProduction, "only the full claim reads validated for production")
check(CapabilityTierPresentation.make(research).rung == nil, "research has no rung")

print("\nthe preset vocabulary lands on the same ladder:")
let expectedStatusLabels: [String?: String] = [
    "unevaluated": "Code only", "benchmarked_offline": "Image benchmark",
    "evaluated_in_domain": "Video evidence", "validated_on_device": "Verified on device",
    "something_new": "Validation unknown", nil: "Validation unknown",
]
for (raw, label) in expectedStatusLabels {
    check(EvidenceRung(validationStatus: raw).label == label, "\(raw ?? "nil") -> \(label)")
}
check(EvidenceRung(anyRaw: "synthetic_tests") == .simulatedTests, "anyRaw takes a tier")
check(EvidenceRung(anyRaw: "benchmarked_offline") == .imageBenchmark, "anyRaw takes a status")
check(EvidenceRung(anyRaw: "production_permitted") == .verifiedOnDevice, "a bare string never reaches production")
check(Set(EvidenceRung.allCases.map(\.label)).count == EvidenceRung.allCases.count, "every rung has its own label")
check(EvidenceRung.allCases.allSatisfy { !$0.label.lowercased().contains("not yet") }, "no rung repeats 'not yet validated'")

print("\nthe green guard:")
for rung in EvidenceRung.allCases {
    check(rung.mayShowGreen == (rung >= .verifiedOnDevice), "\(rung.label) green: \(rung.mayShowGreen)")
}
for raw in ["unevaluated", "benchmarked_offline", "evaluated_in_domain", "exists_in_code", "synthetic_tests",
            "image_level_benchmark", "video_evidence", "junk"] {
    if EvidenceRung(anyRaw: raw).mayShowGreen { check(false, "\(raw) must not be green") }
}
check(EvidenceRung(validationStatus: "validated_on_device").mayShowGreen, "validated_on_device may be green")
check(EvidenceRung(tier: .deviceVerified).mayShowGreen, "device_verified may be green")

print("\nthe catalog says it once:")
check(EvidenceLadder.catalogNotice(validationStatuses: ["unevaluated", "benchmarked_offline", "unevaluated"])
      == "No mode is validated on a device yet. Each mode shows how far it has been tested.",
      "today's catalog: one notice, no mode on a device")
check(EvidenceLadder.catalogNotice(validationStatuses: ["validated_on_device", "unevaluated", nil])
      == "1 of 3 modes are verified on a device. The others show how far they have been tested.",
      "some verified: counted, unknown counts as not verified")
check(EvidenceLadder.catalogNotice(validationStatuses: ["validated_on_device"]) == nil, "all verified: nothing to say")
check(EvidenceLadder.catalogNotice([]) == nil, "an empty catalog: nothing to say")
check(EvidenceLadder.catalogNotice([.unknown]) != nil, "unknown is never treated as verified")

print(failures == 0 ? "\nall passed" : "\n\(failures) FAILED")
exit(failures == 0 ? 0 : 1)
