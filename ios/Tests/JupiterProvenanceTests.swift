import Foundation

// Run with ios/Tests/run.sh

var failures = 0
func check(_ condition: Bool, _ name: String) {
    if condition { print("  ok   \(name)") } else { failures += 1; print("  FAIL \(name)") }
}

print("each source is said for what it is:")
let model = JupiterProvenance(source: "jupiter", model: "llama3", interpretationScore: 0.92)
check(model.kind == .model, "jupiter is the model")
check(model.heading == "Jupiter understood", "only the model's reading is headed 'Jupiter understood'")
check(model.detail.contains("llama3"), "the model's name is said when the server sends it")
check(model.confidence == "Interpretation confidence 92%", "the measured score is shown as a percentage")

let fallback = JupiterProvenance(source: "fallback", interpretationScore: 0.9)
check(fallback.kind == .keywordFallback, "fallback is a keyword match")
check(fallback.heading != "Jupiter understood", "a keyword match is not headed as the model's understanding")
check(fallback.confidence == nil, "a keyword match carries no interpretation confidence")

let demo = JupiterProvenance(source: "demo")
check(demo.kind == .demo, "demo is demo")
check(demo.detail.hasPrefix("Simulated"), "a demo answer says it is simulated")

let unknown = JupiterProvenance(source: "something-new")
check(unknown.kind == .unknown, "an unknown source is not guessed")
check(unknown.heading != "Jupiter understood", "an unknown source is not claimed for the model")

print("confidence edges:")
check(JupiterProvenance(source: "jupiter").confidence == nil, "no score, no confidence line")
check(JupiterProvenance(source: "jupiter", interpretationScore: 1.4).confidence == "Interpretation confidence 100%",
      "an out-of-range score is clamped")
check(JupiterProvenance(source: "jupiter", interpretationScore: .nan).confidence == nil, "NaN is not shown")
check(JupiterProvenance(source: "jupiter", model: "  ").detail == "Interpreted by Jupiter's language model.",
      "a blank model name is not shown as a name")

print("every proposal says it is not an observation:")
check(JupiterProvenance.notAnObservation.contains("not something the camera saw"), "the sentence says so")

print(failures == 0 ? "\nall passed" : "\n\(failures) FAIL")
if failures > 0 { exit(1) }
