"""Module variants for the held-out comparison. ``baseline`` is the production module, unchanged.

Config-only variants run on the production code as committed. The ``transition_*``
and ``torso_*`` variants need two experimental entry paths that were measured and
NOT shipped (docs/research/FALL_EVAL_CAUCAFALL.md); to reproduce them apply
``research/fall_eval/experiments/entry_variants.patch`` to modules/fall_detection.py
first (``git apply``), and revert it afterwards.
"""

from __future__ import annotations

from collections.abc import Callable

#: Config-only variants (no code change): name -> overrides of modules.fall_detection.
CONFIG_VARIANTS: dict[str, dict] = {
    "preset_post_surgery": {"drop_velocity_threshold": 0.45, "stillness_duration_s": 1.0},
    "preset_active_senior": {"drop_velocity_threshold": 0.75, "stillness_duration_s": 2.0},
    # Lower frame-height drop threshold alone (the obvious knob).
    "drop_0.5": {"drop_velocity_threshold": 0.5},
    "drop_0.45": {"drop_velocity_threshold": 0.45},
    "drop_0.4": {"drop_velocity_threshold": 0.4},
    "drop_0.3": {"drop_velocity_threshold": 0.3},
}
# Lower drop threshold PAIRED with a longer required stillness (2026-12-10, second
# round): the drop threshold is where most misses are; the stillness requirement is
# what separates a fall from deliberately lying down. Selected on --split tune only.
for _d in (0.4, 0.45, 0.5):
    for _s in (2.0, 2.5, 3.0):
        CONFIG_VARIANTS[f"drop_{_d}_still_{_s}"] = {"drop_velocity_threshold": _d, "stillness_duration_s": _s}
#: Variants that need experiments/entry_variants.patch applied.
PATCH_VARIANTS: dict[str, dict] = {}
# Posture-transition entry grid: window (s) x minimum sustained upright (s).
for _w in (0.5, 1.0, 1.5, 2.0):
    for _u in (0.25, 0.5, 1.0):
        PATCH_VARIANTS[f"transition_w{_w}_u{_u}"] = {
            "fall_transition_entry_s": _w, "fall_transition_min_upright_s": _u}
# Torso-scaled drop entry (torso lengths / s), in addition to the unchanged frame-height threshold.
for _t in (1.5, 2.0, 2.5, 3.0, 4.0):
    PATCH_VARIANTS[f"torso_{_t}"] = {"drop_velocity_torso_threshold": _t}


class PatchNotAppliedError(RuntimeError):
    pass


def factory(variant: str, cfg: dict) -> Callable[[], object]:
    from modules.fall_detection import FallDetectionModule

    if variant == "baseline":
        return lambda: FallDetectionModule(dict(cfg))
    if variant in CONFIG_VARIANTS:
        merged = {**cfg, **CONFIG_VARIANTS[variant]}
        return lambda: FallDetectionModule(dict(merged))
    if variant in PATCH_VARIANTS:
        # Unknown config keys are silently ignored by the module, so refuse rather than
        # report baseline numbers under an experimental name.
        if not hasattr(FallDetectionModule, "_transition_entry"):
            raise PatchNotAppliedError(
                f"{variant} needs research/fall_eval/experiments/entry_variants.patch applied")
        merged = {**cfg, **PATCH_VARIANTS[variant]}
        return lambda: FallDetectionModule(dict(merged))
    raise KeyError(f"unknown variant {variant!r}")
