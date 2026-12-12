# ORYN EDGE iOS design system: Liquid Precision

The iPhone app (`ios/`) is the instrument panel for a SensorDyme. This document
covers how it looks, moves and is put together. It sits on top of the truth
logic (ConnectionTruth, DeviceStatus, PerceptionStatus, ProtectionControl,
ModeSwitchState) and never second-guesses it: the design decides how a state
is *shown* and never what the state *is*.

## 1. What was wrong (baseline critique, M8 RC `618880c`)

Baseline renders: `~/sensordyme-audit/2026-11-10/design-evidence/before/`.

1. **Everything is a card.** Device home stacked six bordered rectangles
   (feed, status chips, Ask Jupiter bar, mode card, custom rules card, manage
   card, health card, capabilities card). Every one used the same 14 pt radius
   and hairline, so nothing was more important than anything else.
2. **Status said three times, never once clearly.** An `ONLINE` pill, an
   `ALL CLEAR` pill, a green check in the mode row, a "Monitoring" row in the
   health card and a green refresh tick in the device-list header all competed.
   None of them was large enough to read at a glance.
3. **The camera was a dead rectangle.** A rule-of-thirds grid behind a
   paragraph of instructions, the same weight as the cards below it.
4. **Mono-caps everywhere.** Tracked SF Mono eyebrows were used for chips,
   section titles, validation badges and the tab bar. With one register for
   every label, it read as a terminal rather than an instrument.
5. **Mode library = six identical rows**, each with a `NOT YET VALIDATED` amber
   badge in caps. The flagship mode (Driver Safety, the Distracted Driving
   product) looked no different from a mode the device's role forbids.
6. **Ask Jupiter was a search field** plus a sentence, with no sense of what it
   can and cannot do. Its examples deliberately mixed supported and refused
   requests without saying which was which.
7. **Activity was a list in a box** under a 24-hour scrubber with one dot on it.
   There was no time hierarchy, and every row had the same weight whatever its
   severity.
8. **No continuity.** Every change of context was a push or a sheet sliding up
   over unrelated content.
9. **Noise passed off as liveness.** The device-list header flashed a green
   check every 10 s, meaning "the list refreshed", which is easy to read as "your
   device is fine".

## 2. Direction

**Liquid Precision**: a calm, camera-first instrument that feels alive because
it responds to interaction and to *real* device state, and to nothing else.

- **Composed, not assembled.** One composition per screen. Hierarchy comes from
  scale, weight, spacing and position. Containers are used only where they mean
  something: a control surface, the camera, a floating dock.
- **The camera is the centrepiece.** It is the largest thing on the device
  screen, with its controls floating over it, and it opens into full screen
  with a zoom.
- **One status readout.** A single instrument line says presence, monitoring
  state and mode, at a size readable at arm's length. It is never green before
  the device has confirmed `ready` on fresh telemetry.
- **Continuity.** A device card zooms into its home. A mode row zooms into its
  detail. The camera zooms into full screen. The Jupiter dock expands in place
  and its review sheet zooms out of it. All of these use native iOS 18
  navigation transitions and fall back to the standard ones on iOS 17.
- **Restraint.** Bone (`#F2F1ED`) is the single interactive accent. Signal
  orange is reserved for the ORYN/Jupiter brand moment and the live indicator.
  Data colours mean state and nothing else.

Out of scope by design: moving gradients, glowing orbs, breathing animations on
an unverified device, neon, card grids, decorative charts, and glass for its
own sake.

## 3. Tokens (`ios/Sources/Theme.swift`, `SD.*`)

### Colour

**Light is the primary ORYN EDGE look (2026-12): warm white page, white cards
with a hairline and a soft shadow, ORYN blue for anything you can act on.**
Dark keeps the original ink palette and is a choice in Settings → App
preferences (Light / Dark / Match iPhone). Every token is a light/dark pair
(`Color.sdTheme(light:dark:lightHC:darkHC:)`), and text and line tokens also
carry an Increase Contrast value in each theme. `tests/test_ios_contrast.py`
checks both themes. Contrast below is on each theme's page.

| Token | Light | Dark | Use |
|---|---|---|---|
| `background` | `#F6F5F2` warm white | `#0A0B0C` ink-900 | page |
| `surface` | `#FFFFFF` | `#0F1112` | cards, grouped rows |
| `surfaceRaised` | `#F1F0EC` | `#141618` | chips, tiles inside cards |
| `field` | `#F1F0EC` | `#191C1E` | inputs, the dock |
| `canvas` | `#000000` | `#000000` | behind video (both themes) |
| `textPrimary` | `#1C1C1E` (15.6:1) | `#F2F1ED` (17.9:1) | titles, values |
| `textSecondary` | `#55585E` (6.5:1) | `#B6BABE` (10.2:1) | body, details |
| `textTertiary` | `#676A70` (5.0:1) | `#8F959B` (6.4:1) | captions, metadata |
| `textDisabled` | `#9A9DA2` | `#6C7278` | placeholders only |
| `accent` | `#0A5BC4` ORYN blue (6.3:1 on white) | bone | the one interactive colour |
| `accentMuted` | `#F0F5FD` | `#202326` | selected chip, icon halo |
| `signal` | `#FF6A2B` | `#FF6A2B` | ORYN/Jupiter brand moment, LIVE dot |
| `success` | `#27713A` | `#8DBF63` | device-confirmed ready / working only |
| `warning` | `#8A5100` | `#E9B949` | starting, degraded, stale, waiting |
| `danger` | `#B92B24` | `#E5544B` | failed, refused, critical alert |
| `offline` | `#8A8D92` | `#6C7278` | offline, stopped, unknown |
| `switchOn` | accent blue | signal | a switch that is on |

Status and accent glyphs sit on their own muted wash (`accentMuted`, `successMuted`, …) at 5.4:1 or more in light: the accessibility audit measures rendered pixels, and anti-aliased symbol edges lose a little contrast, so 4.5:1 on paper is not enough.
| `shadow` | ink 7 % | (near none) | a card's lift in light |
| `plate` / `plateStrong` | black 60 % / 70 % | same | label and control plates over video |

Rule: **colour is never the only carrier.** Every state also has a word and a
distinct SF Symbol (section 6).

### Type

Apple-native (SF Pro / SF Mono) with Dynamic Type throughout. The scale is short:

| Role | Font | Notes |
|---|---|---|
| `display` | largeTitle-relative 32 semibold, -0.6 kern | screen titles (Your Devices) |
| `title` | title2 semibold | device name, sheet headers |
| `readout` | title3 semibold | the status readout ("All clear") |
| `headline` | headline semibold | row titles, flagship mode name |
| `body` | body | reading text |
| `callout` | callout | supporting sentences |
| `label` | subheadline medium | buttons, keys |
| `caption` | caption | metadata |
| `eyebrow` | caption medium mono, uppercase | section labels **only**; never on chips or badges |
| `metric` / `mono` | monospaced digits | technical readings: fps, ids, timings, counts |

Badges and chips now use sentence case in `label`/`caption` weight. Mono caps
are kept for section labels and machine values, where they carry meaning.

### Spacing (4 pt grid)

`xxs 4 · xs 8 · sm 12 · md 16 · lg 24 · xl 32 · xxl 48`. The page gutter is
`md` (16). Sections are separated by `xl` (32) of open space, not by borders.
Rows inside a section use `sm`.

### Radius (continuous corners throughout)

| Token | Value | Use |
|---|---|---|
| `sm` | 8 | small tags |
| `md` | 12 | buttons, fields, controls |
| `lg` | 20 | cards |
| `xl` | 24 | sheets' inner groups |
| `camera` | 24 | camera viewport (nested 24 → 20 → 12 keeps concentric spacing) |
| capsule | full | chips, the Jupiter dock, floating camera controls |

### Materials and depth

- `SDSurface.floating`: the floating dock and the camera's floating controls.
  On iOS 26 this is native Liquid Glass (`glassEffect`), on iOS 17/18
  `.ultraThinMaterial` over a tinted ink fill. **Reduce Transparency** swaps
  it for an opaque `field` fill with a hairline, and the screen stays fully
  legible.
- Nothing else is translucent. In light, depth is a white card on the warm
  page with a 0.5 pt hairline and one soft shadow (`SD.Elevation`: y 4,
  radius 14, ink 7 %); floating surfaces lift further (y 8, radius 24). In
  dark, depth is the surface steps (ink-900 → 850 → 800 → 750).
- No blur over live video. Overlays on the camera are opaque-ish black plates
  (60 %) so their contrast does not depend on the picture.

## 4. Motion (`SD.Motion`)

Native SwiftUI springs. Animation is applied at the **container** with
`.animation(_:value:)` keyed to a real state value, never per element and never
on a timer.

| Token | Definition | Use |
|---|---|---|
| `feedback` | `.spring(response: 0.18, dampingFraction: 0.9)` | press states, toggles of chrome |
| `standard` | `.spring(response: 0.34, dampingFraction: 0.88)` | most in-place changes |
| `spatial` | `.spring(response: 0.5, dampingFraction: 0.86)` | expand/collapse, dock expansion |
| `sheet` | `.spring(response: 0.42, dampingFraction: 0.9)` | content arriving in a sheet |
| `status` | `.easeInOut(duration: 0.35)` | status readout cross-fades (no bounce on truth) |
| `reveal` | `.easeOut(duration: 0.28)` + 40 ms stagger, max 8 items | capabilities in mode detail |
| `quick` | `.easeOut(duration: 0.12)` | legacy alias of feedback for buttons |

`SD.Motion.resolved(_:reduceMotion:)` returns `nil` (an instant change) for
spatial, sheet and reveal motion under Reduce Motion. The status cross-fade is
kept as an opacity fade. Zoom transitions are not applied under Reduce Motion,
so the standard push/sheet is used and full-screen camera presents without
animation.

Haptics (`.sensoryFeedback`) are tied to outcomes:

- `.impact(.light)` when a primary control is pressed (Activate, Stop, Resume,
  send to Jupiter), because the press is the real event;
- `.success` only when the **device** confirms (mode outcome confirmed,
  protection confirmed, Jupiter rule confirmed running);
- `.error` when the device or server refuses.

There is never a success haptic or animation on "sent".

### Live-state motion

| State | Visual | Motion |
|---|---|---|
| Connecting (nothing loaded) | steel readout "Connecting", camera placeholder | indeterminate hairline sweep under the readout; it stops as soon as there is an answer |
| Starting | amber hourglass, "Starting" | none (the device has not confirmed) |
| Ready ("All clear") | green check-shield; the camera frame stays neutral (a green box around a picture reads as "safe") | one-shot symbol bounce on the transition *into* ready from another state; nothing continuous |
| Monitoring alert (event < 60 s) | red bell, "Alert", camera frame danger 2 pt | the frame cross-fades in, with no pulsing |
| Degraded | amber triangle, camera frame tint goes amber | status cross-fade only |
| Stopped | steel pause, "Stopped"; capability lines read "Paused — monitoring is stopped" with a pause glyph (M8.2), real faults still show as faults | status cross-fade; Resume becomes the primary key |
| Failed ("Not monitoring") | red octagon | status cross-fade |
| Offline / stale / unknown | steel wifi.slash / clock / questionmark; camera placeholder desaturated and dimmed; the LIVE badge is removed | cross-fade; active visuals are interrupted at once |

No state uses a continuous breathing or pulse animation. The old presence-pill
pulse is removed.

## 5. Information architecture

Tabs: **Devices** (home), **Shop**, **Settings** (unchanged, so the journeys
and deep links hold).

1. **Your Devices**: device cards, each led by a camera-shaped tile with the
   presence chip. A tap zooms into the device home.
2. **Device home** (the signature screen), top to bottom:
   camera viewport (expand → full-screen camera) → identity + **status
   readout** (presence, monitoring state, mode, contextual Stop/Resume) →
   degraded/perception notice → action keys (Activity, Areas, Report) →
   recent activity (three latest) → **Monitoring modes** (flagship + library)
   → running-on-device nodes → custom rules → device health (expand in place;
   folded to one line only while the device reports and every component
   works, open by itself otherwise).
   The **Ask Jupiter dock** floats above the tab bar as the page's bottom
   safe-area inset (the page always ends above it). It steps aside as a
   compact button while the page is read, and is always that button at
   accessibility text sizes (section 9).
3. **Mode detail** (sheet, zooms from the row): identity, live state if
   running, capabilities as the device reports them (staggered reveal),
   validation, when it alerts, limitations, settings, Activate with pending →
   device-confirmed outcome.
4. **Ask Jupiter** (sheet, zooms from the dock): request → the phase strip
   (Request → Review → Sent → Running) → what Jupiter understood (open text)
   → the editable rule (the one surface) → not yet possible → the policy
   preview (will / won't watch for) → Activate, then the device's answer.
5. **Activity** (push): a chronological timeline grouped by day, with severity
   markers on a hairline spine. A row opens the event's explanation sheet.
   Notification taps still open the exact event (DevicesView →
   DeviceDetailView routing unchanged).
6. **Settings** (native grouped form in ORYN chrome): Account → Devices
   (Bluetooth setup, Live feed page: device, token, device health) → Alerts
   (when the app is closed, text messages) → Server (verified status,
   address, find, manual address, connection doctor) → Log out.
7. **Setup and onboarding**: a status tile + title + one line for every phase,
   the stepped checklist, and Bluetooth problems named as what they are.

## 6. Components (small set, `ios/Sources/Instrument.swift` and `Theme.swift`)

| Component | What it is for |
|---|---|
| `InstrumentState` | Presentation of presence + monitoring + alert as one of: connecting, ready, alert, starting, degraded, stopped, failed, offline, stale, unknown. It has a word, a symbol, a tone and a spoken label, and is Foundation-only and unit-tested (`ios/Tests/InstrumentStateTests.swift`). It **reads** ConnectionTruth/MonitoringStatusPresentation and never decides truth. |
| `StatusReadout` | The one compact status presentation on the device home (keeps `detail.online`, `detail.monitoring`). |
| `SDStatusPill` | Presence/state chip (sentence case, no pulse). |
| `CameraViewport` | Camera container: real MJPEG, demo feed or a truthful placeholder, floating controls, state frame, zoom source. |
| `LiveCameraView` | Full-screen camera, sharing the same stream (no second connection). |
| `InstrumentKey` | Contextual action key (icon + label, 44 pt+). |
| `SDSectionHeading` | Section label + optional trailing action, set on open space. |
| `ModeRow` / flagship treatment | Mode library rows (keep `preset.row.*`, `preset.info.*`, `preset.variant.*`). |
| `CapabilityLine` | A capability as the device reports it, with word and glyph. |
| `TimelineRow` | Activity row on the timeline spine (keeps `event.row`). |
| `JupiterDock` | Floating prompt surface (keeps `jupiter.input`, `jupiter.send`, `jupiter.dock`); compact form `jupiter.open`. Behaviour in `JupiterDockBehavior` (tested). |
| `JupiterPhaseStrip` | Request → Review → Sent → Running for an Ask Jupiter request (`jupiter.phase`), from `JupiterRequestPhase` (tested). |
| `PolicyPreview` | Will / won't watch for, with no ticks before activation. |
| `ConnectionBanner` | Unchanged API (`banner.connection`, `banner.message`, `banner.retry`), restyled. |
| `SetupStepper` | Onboarding progress (`SetupProgressView`). |
| `SetupBluetoothStatus` | Which Bluetooth problem setup has (permission, restriction, power, unsupported) and its fix (tested). |
| `SDSurface` | Floating material with a Reduce Transparency fallback. |
| `SDTag` | A neutral word in a capsule for a record's own state ("Requested", "Estimate"); no status colour. |
| `sdFieldSurface` | The one free-text input surface: ink-750 fill, a hairline that brightens on focus. |
| `sdSwitchTint` | On every `Toggle`: the app's root tint is bone, which every switch inherited. |

## 7. Accessibility

Kept from M8: Dynamic Type everywhere (AX sizes re-flow horizontal layouts into
vertical ones), 44 pt targets, VoiceOver labels that carry the state words,
`isSelected` traits, error announcements, and focus-safe typing in the Jupiter
field. Added: every state has a symbol and a word as well as a colour; Reduce
Motion removes spatial motion; Reduce Transparency removes all blur.

The accessibility audit's clear band also excludes the floating Jupiter dock,
because text scrolled under it is sampled through it, exactly like the tab bar
(`ios/UITests/AccessibilityAuditUITests.swift`).

## 8. Performance method

- **Isolation of high-frequency state.** `MJPEGReader` publishes a frame up to
  12–15 times a second. It is held by the device screen in `@State`, which
  keeps the reference without subscribing, and is observed only by the small
  frame views (`MJPEGFrame`). The device screen's body re-evaluates on its 4 s
  poll and on user interaction, never per frame.
- **No continuous animation** on the device screen, apart from the connecting
  hairline while nothing has loaded (it stops on the first answer) and the demo
  feed (demo mode only, paused under Reduce Motion).
- **Measured**, not assumed:
  - transitions: `xcrun simctl io <udid> recordVideo` while the journeys (and
    DEBUG launch hooks `-orynOpenCamera`, `-orynOpenMode <id>`) drive them, then
    frame sequences (`ffmpeg … fps=N,tile=8x2`) inspected frame by frame. That
    is how the capability reveal animating *during* the mode zoom was caught
    (it read as scattered text) and moved to after the zoom settles;
  - idle cost: the app's CPU sampled every 0.5 s for 20 s on each screen
    against the real backend and virtual device (results below);
  - Instruments' SwiftUI and Animation Hitches templates on a real iPhone are
    the hardware follow-up.
  Evidence: `~/sensordyme-audit/2026-11-10/design-evidence/` (`transitions/`,
  `perf/`, `after/`).

Results (iPhone Simulator, iOS 26.1, real backend + virtual device, app CPU
sampled every 0.5 s for 20 s after the screen settled):

| Screen | Mean | Median | Max |
|---|---|---|---|
| Your Devices (10 s poll) | 0.3 % | 0.0 % | 6.5 % |
| Device home, ready (4 s poll, Jupiter dock, camera placeholder) | 1.3 % | 0.1 % | 8.3 % |
| Demo device home (simulated feed, 30 fps then) | 9.0 % | 8.8 % | 22.8 % |
| Demo full-screen camera (same feed) | 14.3 % | 15.4 % | 22.2 % |

The device home is idle between polls: no continuous animation and no
per-telemetry redraw (the spikes are the 4 s poll). The only continuous cost
is the demo's simulated feed, which has since been halved to 15 fps; it is
paused under Reduce Motion. A real MJPEG stream redraws only `MJPEGFrame`.

Transitions verified frame by frame in the Simulator: device card → home
(zoom), camera → full screen (zoom, shared stream), mode row → detail (zoom),
Jupiter dock collapsed → expanded (keyboard-avoiding) and review sheet → back
into the dock, policy preview → "Sent… waiting for the device" (never active
before the device confirms), timeline row → in-place details, stale →
interrupted visuals (banner, dimmed camera, Stale pill, "Status unknown") →
recovered, stopped → "Resuming…" → device-confirmed "All clear".

## 9. M8.3 product refinements

Evidence: `~/sensordyme-audit/2026-11-10/m83-evidence/ios/` (`before/`,
`after/`, side-by-side `compare/`, `perf/`). Every screen below is rendered
at the default text size and at Accessibility XXXL.

### Ask Jupiter dock (`JupiterDock`, `JupiterDockBehavior`)

- It is the device screen's bottom **safe-area inset**: the page always ends
  above it, so nothing on the page is unreachable behind it, and it rises with
  the keyboard.
- **Two forms, one height (52 pt)**, so the page's inset never jumps:
  - the **field** (mark, prompt, send), opening in place with suggestions when
    focused;
  - the **compact button** (the Jupiter mark on the floating surface, trailing
    edge, `jupiter.open`).
- **Steps aside while the page is read**: 48 pt of deliberate downward travel
  past the top minimises it; 28 pt up, the top of the page or the end of the
  page restores it; a tap on the button restores it focused. Never while in
  use (focused, or a request typed). Reduce Motion: the change is instant.
- **Accessibility sizes**: always the compact button, fixed in size like a bar
  item, with the Large Content Viewer ("Ask Jupiter"); it opens the full Ask
  Jupiter screen, where the request has the whole width.
- Scroll position reaches it through `JupiterDockModel` (`@Observable`, held
  but never read by the device screen), so scrolling redraws the dock only, and
  only when its form changes. iOS 17 has no scroll tracking: the field stays.

### Ask Jupiter review (`AIConfigureView`, `JupiterRequestPhase`)

One strip under the request says where the request is:
**Request → Review → Sent → Running**.

- *Review*: "Nothing has changed yet." Suggestions are only requests the
  policy grammar parses into exactly one policy (re-checked with
  `jupiter/policy.py parse`); the refused example stays labelled.
- *Sent* (amber): the server has it, the device has not confirmed. A wait
  that runs out stays "hasn't confirmed yet"; it never becomes Running.
- *Running* (green, success haptic): only `ActivationFollowUp.confirmed`, i.e.
  what the device reported.
- *Failed* (red, with a word): the device refused it (Running → "Not
  running") or the activation request failed (Sent).
- Composition: understood text and limitations are open sections; only the
  editable rule (controls) and the will/won't preview (what Activate commits
  to) keep a surface. The rule is settled (disabled) once sent.

### Bluetooth setup (`SetupFlowView`, `SetupBluetoothStatus`)

Every phase has a status tile, a title and one line. Radio problems are named
from what the radio reported (CBManagerState) and the permission
(CBManagerAuthorization), each with its own fix:

| Problem | Fix offered |
|---|---|
| Permission denied | "Open Settings" (the app's page, where the permission lives) |
| Restricted | who can allow it; no button |
| Powered off | Control Centre; waits and carries on by itself (iOS has no link to Bluetooth, so no button pretends to) |
| Unsupported | said, instead of searching for ever (the iOS Simulator) |

The simulated peripheral exists only in DEBUG builds launched with
`-orynSimulatedBLE`; a device build never simulates a step.

### Settings

Account → Devices (Bluetooth setup; **Live feed**: device, token, device
health as the device reported it) → Alerts (when the app is closed; **Text
messages**: one draft, one Save, "Not saved yet", Remove number) → Server
(verified status, address, find, manual address, connection doctor) → Log
out. Every control acts or says it is unsaved; nothing is a placeholder.

### Idle cost, before and after (iPhone Simulator)

Same method as section 8 (the app's `ps %cpu` every 0.5 s for 20 s, after
15 s to settle, real backend + virtual device), but **interleaved**: the
machine is shared, and one 20 s window per screen moved by 5-20x with its
load. Before (66cf6b6 + DEBUG launch hooks) and after (the integrated M8.3
build) were installed in turn, three rounds each, on one fresh account;
n = 120 samples per cell. Evidence: `m83-evidence/ios/perf/interleaved/`.

| Screen | Before mean | Before median | After mean | After median |
|---|---|---|---|---|
| Your Devices | 0.7 % | 0.0 % | 0.5 % | 0.0 % |
| Device home | 1.7 % | 0.1 % | 1.6 % | 0.1 % |
| Device home, scrolled (dock minimised after) | 1.8 % | 0.1 % | 1.5 % | 0.1 % |
| Full-screen camera (placeholder) | 2.0 % | 0.1 % | 1.9 % | 0.1 % |
| Ask Jupiter review (sheet over the home) | 2.9 % | 0.3 % | 3.8 % | 0.5 % |
| Bluetooth setup | 1.4 % | 0.6 % | 0.9 % | 0.3 % |

- Setup's own 1 Hz timer (kept for the lockout countdown only) now runs only
  while a lockout runs. A 1 s cadence remains while searching: SetupFlow's
  search clock (`searchingSeconds`, shown as "Searching… N s"), which is the
  flow's, not the view's.
- The dock follows the scroll through `JupiterDockModel`, so scrolling never
  re-evaluates the device screen; the dock redraws only when its form changes.
- Everything else is within the run-to-run noise. The spikes on every screen
  are the 4 s (device) and 10 s (list) polls. Instruments on an iPhone
  (SwiftUI, Animation Hitches) remains the hardware follow-up.

## 10. M8.4 product completeness

Evidence: `~/sensordyme-audit/2026-11-10/m84-evidence/ios/` (`before/`,
`after/`, default and Accessibility XXXL for each screen).

### Activity and evidence (`EventEvidence`, `TimelineRow`, `EventDetailView`)

- An event is split the way a person asks about it: **observed** (the
  device's own words), **the device's conclusion** (its event type), the
  **confidence it recorded** (only when recorded; for a measured condition it is
  not a detector score), whether an **alert was requested** (alerted, merged,
  held back, not reported), what the **output** reported (M8.3
  `AlertDeliveryEvidence`), and what the record **lacks** (no signals, no
  confidence, no alert report, an arrival-time clock, a late delivery).
- **Experimental observations** (`experimental: true`, `severity: "log"`):
  a ring marker and the word "Experimental", never an alert colour; no
  notification; not counted as alerts or in Reports; "Experimental observation
  (not an alert)" in the row, the sheet and VoiceOver. Absent field: unchanged.
- Rows: the badges on their own line and the device's words under them; at
  accessibility sizes the time sits under the title. The sheet is titled
  "Event" unless the event alerted or was asked for.

### Ask Jupiter

- Every refusal has one headline from the backend's typed `code`
  (`JupiterRefusal`); a policy refusal says **why** (nothing enables it), any
  other **what it would take**. "Nothing to activate" says when rewording
  cannot help.
- The typed policy decides "Uses your area" vs "Draw the area named ... in
  Detection areas", and each rule folds out what it watches and doesn't.

### Device screen

- "About this device": Device ID, what it is set up for, last report.
- Recent activity merges each poll into what it shows (`EventFeed.merge`).

## 11. M13 AI view and presentation mode

What the device's AI saw is drawn by the app over the clean picture
(sd-overlay/1, `docs/LIVE_OVERLAY.md`); the clean picture stays the default.

- **Marks.** Thin continuous-corner boxes (1–1.6 pt): the driver in bone, other
  people and another person's phone in steel, the driver's phone in amber; the
  driver and their phone turn danger only while the device reports an alert
  condition. Labels are words and tracker ids on 66 % black plates ("Driver #3",
  "Phone · driver #9"); never a percentage. The face is an outline and two eye
  contours (amber when the device says the eyes are closed), never the mesh. The
  seat region is a dashed rounded rectangle labelled "Driver seat". Boxes the
  device carried from an earlier detector run draw at 45 %.
- **Chips** over footage use the existing plate (70 % black, hairline): the
  analysis state with its symbol, behaviours ("Head turned away · 2.1 s", amber
  dot while developing, danger once confirmed), "Eyes closed", "Head · Left" with
  a half-dial needle (head yaw; never gaze), the device's measured "14 fps ·
  Detector 11.8 ms · Frame 83 ms" in mono digits, and SIMULATED in amber for a
  simulated source, on every frame.
- **Motion.** Nothing animates by itself: the marks move because the device saw
  them move. Chips cross-fade (0.2 s) on a change of meaning only; durations tick
  at most 5×/s, the perf readout once a second.
- **Presentation mode.** Black, status bar hidden, the picture first with a 1 pt
  hairline that becomes a 3 pt danger outline during the device screen's alert
  minute; an alert banner (danger-muted fill, danger hairline) for the first 15 s
  of an alert or while the analysis reports an alert condition, in the device's
  words; the driver panel and the mode chips (bone when the device reports the
  mode, a spinner on the tapped chip until it does). Wider than tall: picture on
  the left, panel and chips in a 360 pt column. The mode chips are pinned under
  the scrolling panel, so a banner arriving never moves them under a finger.
