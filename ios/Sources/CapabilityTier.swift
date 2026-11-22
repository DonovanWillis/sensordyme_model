import Foundation

// Product capability tiers as the BACKEND publishes them (GET /v1/capability-tiers,
// derived from core/model_registry.yaml; docs/MODEL_REGISTRY.md "Capability tiers"),
// and how the app puts them into words. Foundation only, so
// ios/Tests/CapabilityTierTests.swift can pin it down.
//
// The one rule: the app says "validated for production" only when the backend's
// `production_validated` is true AND the tier is production_permitted AND the
// model is shipping. A research or experiment-only capability can never read as
// validated, whatever string arrives.

/// The tier ladder, lowest first. `unknown` is anything this build does not know.
enum CapabilityTier: String, Equatable, Sendable, CaseIterable {
    case existsInCode = "exists_in_code"
    case syntheticTests = "synthetic_tests"
    case imageLevelBenchmark = "image_level_benchmark"
    case videoEvidence = "video_evidence"
    case deviceVerified = "device_verified"
    case productionPermitted = "production_permitted"
    case unknown

    init(raw: String?) {
        self = raw.flatMap(CapabilityTier.init(rawValue:)) ?? .unknown
    }
}

/// One entry of GET /v1/capability-tiers. Unknown or missing fields decode to
/// the most conservative value.
struct CapabilityTierEntry: Decodable, Equatable, Sendable {
    var capability: String
    /// objects | face | hands | pose: which perception capability it rests on.
    var kind: String?
    var tier: CapabilityTier
    var modelDeployment: String?
    var deviceVerified: Bool
    var productionValidated: Bool

    enum CodingKeys: String, CodingKey {
        case capability, tier, kind
        case modelDeployment = "model_deployment"
        case deviceVerified = "device_verified"
        case productionValidated = "production_validated"
    }

    init(capability: String, tier: CapabilityTier, modelDeployment: String? = nil,
         deviceVerified: Bool = false, productionValidated: Bool = false, kind: String? = nil) {
        self.capability = capability
        self.kind = kind
        self.tier = tier
        self.modelDeployment = modelDeployment
        self.deviceVerified = deviceVerified
        self.productionValidated = productionValidated
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        capability = (try? c.decodeIfPresent(String.self, forKey: .capability)) ?? ""
        kind = try? c.decodeIfPresent(String.self, forKey: .kind)
        tier = CapabilityTier(raw: try? c.decodeIfPresent(String.self, forKey: .tier))
        modelDeployment = try? c.decodeIfPresent(String.self, forKey: .modelDeployment)
        deviceVerified = (try? c.decodeIfPresent(Bool.self, forKey: .deviceVerified)) ?? false
        productionValidated = (try? c.decodeIfPresent(Bool.self, forKey: .productionValidated)) ?? false
    }
}

struct CapabilityTiersResponse: Decodable, Equatable, Sendable {
    var capabilities: [CapabilityTierEntry]

    /// The product capabilities resting on any of `kinds` (a preset's
    /// required and optional perception capabilities), most validated last.
    func entries(forKinds kinds: [String]) -> [CapabilityTierEntry] {
        capabilities.filter { $0.kind.map(kinds.contains) ?? false }
    }
}

// MARK: - One ladder for both taxonomies

/// The one evidence ladder the app speaks, lowest first. Both taxonomies the
/// backend sends land on it: the product capability tiers above (also what a
/// device node reports as `validation`), and the model-card evidence levels a
/// preset carries as `validation_status` (unevaluated, benchmarked_offline,
/// evaluated_in_domain, validated_on_device). The two raw vocabularies do not
/// overlap, so a string from either maps unambiguously.
///
/// Green is allowed only from `verifiedOnDevice` up; anything below, and
/// anything unknown, is never green.
enum EvidenceRung: Int, Comparable, CaseIterable, Sendable {
    case unknown = 0
    case codeOnly
    case simulatedTests
    case imageBenchmark
    case videoEvidence
    case verifiedOnDevice
    case validatedForProduction

    static func < (a: EvidenceRung, b: EvidenceRung) -> Bool { a.rawValue < b.rawValue }

    /// The rung for a product capability tier. `production_permitted` alone
    /// (without the backend's production_validated flag and a shipping model)
    /// is only device-verified: see `init(entry:)` for the full claim.
    init(tier: CapabilityTier) {
        switch tier {
        case .existsInCode: self = .codeOnly
        case .syntheticTests: self = .simulatedTests
        case .imageLevelBenchmark: self = .imageBenchmark
        case .videoEvidence: self = .videoEvidence
        case .deviceVerified, .productionPermitted: self = .verifiedOnDevice
        case .unknown: self = .unknown
        }
    }

    /// The rung for a preset's model-card `validation_status`.
    init(validationStatus raw: String?) {
        switch raw {
        case "unevaluated": self = .codeOnly
        case "benchmarked_offline": self = .imageBenchmark
        case "evaluated_in_domain": self = .videoEvidence
        case "validated_on_device": self = .verifiedOnDevice
        default: self = .unknown
        }
    }

    /// Either vocabulary (a node's `validation` has been seen in both). Never
    /// reaches `validatedForProduction`: a bare string cannot carry the
    /// production flag.
    init(anyRaw raw: String?) {
        let tier = CapabilityTier(raw: raw)
        self = tier == .unknown ? EvidenceRung(validationStatus: raw) : EvidenceRung(tier: tier)
    }

    /// The full claim for a registry entry: production only for a shipping
    /// model at production_permitted that the backend marks production_validated.
    init(entry: CapabilityTierEntry) {
        if entry.tier == .productionPermitted, entry.productionValidated, entry.modelDeployment == "shipping" {
            self = .validatedForProduction
        } else {
            self = EvidenceRung(tier: entry.tier)
        }
    }

    var label: String {
        switch self {
        case .unknown: "Validation unknown"
        case .codeOnly: "Code only"
        case .simulatedTests: "Simulated tests"
        case .imageBenchmark: "Image benchmark"
        case .videoEvidence: "Video evidence"
        case .verifiedOnDevice: "Verified on device"
        case .validatedForProduction: "Validated for production"
        }
    }

    var detail: String {
        switch self {
        case .unknown: "This server doesn't say how far this has been checked."
        case .codeOnly: "Implemented, not yet measured."
        case .simulatedTests: "Checked with simulated inputs only."
        case .imageBenchmark: "Measured offline on still photos. Not checked on video or on a device."
        case .videoEvidence: "Measured on recorded video. Not checked on a device."
        case .verifiedOnDevice: "Checked on SensorDyme hardware. Not yet approved for production."
        case .validatedForProduction: "Verified on SensorDyme hardware and approved for use."
        }
    }

    /// The only gate for a green (success) colour on validation.
    var mayShowGreen: Bool { self >= .verifiedOnDevice }
}

/// What to say about validation across the whole catalog, once, instead of a
/// "Not yet validated" on every row.
enum EvidenceLadder {
    /// One notice for a list of modes, or nil when every mode is verified on a
    /// device (or there is nothing to say). Unknown counts as not verified.
    static func catalogNotice(_ rungs: [EvidenceRung]) -> String? {
        guard !rungs.isEmpty else { return nil }
        let verified = rungs.filter(\.mayShowGreen).count
        if verified == rungs.count { return nil }
        if verified == 0 {
            return "No mode is validated on a device yet. Each mode shows how far it has been tested."
        }
        return "\(verified) of \(rungs.count) modes are verified on a device. "
            + "The others show how far they have been tested."
    }

    /// The same, from presets' raw `validation_status` strings.
    static func catalogNotice(validationStatuses: [String?]) -> String? {
        catalogNotice(validationStatuses.map(EvidenceRung.init(validationStatus:)))
    }
}

/// What to say about one capability's tier.
struct CapabilityTierPresentation: Equatable {
    let chip: String
    let detail: String
    /// True only for a shipping model at production_permitted that the backend
    /// also marks production_validated. The views colour nothing else green.
    let isProductionValidated: Bool

    /// The rung on the one ladder; nil for a research-only (non-shipping) model.
    var rung: EvidenceRung? = nil

    static func make(_ entry: CapabilityTierEntry) -> CapabilityTierPresentation {
        guard entry.modelDeployment == "shipping" else {
            return .init(chip: "Research only",
                         detail: "An experiment. Not part of what this device runs.",
                         isProductionValidated: false, rung: nil)
        }
        let rung = EvidenceRung(entry: entry)
        return .init(chip: rung.label, detail: rung.detail,
                     isProductionValidated: rung == .validatedForProduction, rung: rung)
    }
}
