import Foundation

/// Where an Ask Jupiter answer came from, said in words, so a proposal is never
/// read as something the camera saw and a keyword match is never dressed up as
/// a model's reading of the request.
///
/// Foundation-only and unit-tested (ios/Tests/JupiterProvenanceTests.swift). It
/// reads `AIProposal.source` and `jupiter.interpretation_confidence` exactly as
/// the server sent them and decides nothing else: whether a rule RUNS is the
/// device's answer (JupiterRequestPhase), never this.
struct JupiterProvenance: Equatable {
    enum Kind: Equatable {
        /// Jupiter's language model read the request.
        case model
        /// No model was reachable; the request matched a known mode by keywords.
        case keywordFallback
        /// The demo account's canned answer: no model and no server.
        case demo
        /// Nothing could be interpreted (the screen says so separately).
        case unavailable
        /// A value this app does not know: said plainly, never guessed.
        case unknown
    }

    let kind: Kind
    /// The section heading over the explanation.
    let heading: String
    /// One sentence: who produced this and that it is a proposal.
    let detail: String
    /// "Interpretation confidence 72%", only when the server measured it.
    let confidence: String?

    /// The sentence every proposal carries: this is a reading of what was
    /// typed, not an observation. Confirmed events live in Activity.
    static let notAnObservation = "This is a proposal from your words, not something the camera saw."

    init(source: String, model: String? = nil, interpretationScore: Double? = nil) {
        switch source {
        case "jupiter":
            kind = .model
            heading = "Jupiter understood"
            let who = model.map { $0.trimmingCharacters(in: .whitespaces) }.flatMap { $0.isEmpty ? nil : $0 }
            detail = who.map { "Interpreted by Jupiter's language model (\($0))." }
                ?? "Interpreted by Jupiter's language model."
        case "fallback":
            kind = .keywordFallback
            heading = "Matched by keywords"
            detail = "Jupiter's language model wasn't reachable, so your request was matched to a mode by its keywords. Check it before turning it on."
        case "demo":
            kind = .demo
            heading = "Demo answer"
            detail = "Simulated: the demo account's sample answer. No language model was consulted."
        case "unavailable":
            kind = .unavailable
            heading = "Not understood"
            detail = "No language model was available to read this request."
        default:
            kind = .unknown
            heading = "Jupiter's reading"
            detail = "The server didn't say how this was interpreted."
        }
        // Only a model's reading has an interpretation confidence; a score
        // on anything else would be a number about nothing.
        if kind == .model, let score = interpretationScore, score.isFinite {
            let percent = Int((min(max(score, 0), 1) * 100).rounded())
            confidence = "Interpretation confidence \(percent)%"
        } else {
            confidence = nil
        }
    }
}
