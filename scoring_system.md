# ProctorSense — Risk Scoring Architecture

This documents the actual implementation of the risk-scoring pipeline: the data structures, the formulas, the constants, and the rationale behind each design decision. It reflects the system as currently implemented, including one known latent bug in the data layer (flagged explicitly below). It does not cover the separate list of open functional bugs currently being triaged.

## 1. Pipeline overview

The architecture deliberately separates three concerns into three independent stages, each operating on a different time scale:

```mermaid
flowchart TD
    A[Webcam frame, per-frame cadence] --> B["Detection layer (worker.js)<br/>per-frame confidence + categorical classification"]
    B --> C["Aggregation layer: scoreWindow()<br/>5s rolling window → ratio thresholds → windowScore"]
    C --> D["State layer: updateRiskScore()<br/>exponential accumulation/decay → currentRisk"]
    D --> E["Gating layer: checkForFlag() / evaluateIncident()<br/>hysteresis + cooldown → incident emission"]
    E --> F[Incident card / flag UI]
```

| Layer | Time scale | Responsibility |
|---|---|---|
| Detection | per frame (~10–30fps) | Is a condition present *right now*, and how severe is it? |
| Aggregation | 5-second rolling window | Convert frame-level noise into a window-level confidence score |
| State | continuous, time-based | Maintain a smoothed, persistent risk value across windows |
| Gating | multi-window (confirmation + cooldown) | Suppress transient/flickering state changes before they reach the UI |

Collapsing these into a single function is the root cause of most flicker/false-positive classes of bugs — each layer exists specifically to filter a different category of noise that the layer below it can't filter on its own.

## 2. Detection layer

Per frame, the worker emits a confidence value (0–1) per signal: person presence, extra-person count, phone, device, gaze direction, motion.

Phone and device detections are further run through a **categorical classifier** rather than a flat confidence score. Each classifier returns a structured object:

```js
{ category: 'PHONE', severity: 'HIGH' | 'MEDIUM' | 'LOW', confidence: 0.0–1.0, explanation: string }
```

Severity is derived from screen-brightness analysis (mean luminance inside the bounding box vs. the full frame) and edge-of-frame clipping, not from detector confidence alone:

| Category | HIGH | MEDIUM | LOW |
|---|---|---|---|
| Phone | screen on (bright) | screen off/unclear (dark) | partially visible at frame edge |
| Device (laptop/TV) | screen off/unclear | screen on | only visible at frame edge |
| Gaze | away ≥5s continuous | away ≥3s continuous | away ≥1s continuous |

Phone and device use inverted screen-state logic by design: an active phone screen is the higher-risk case (suggests actively being used during the exam), while a *visible-but-off* secondary device is treated as higher risk than one actively in use (an off external device in frame is harder to explain as part of the legitimate exam setup than one that's clearly part of the candidate's workstation).

## 3. Aggregation layer — `scoreWindow()`

### 3.1 The rolling window

Six monotonic counters accumulate per frame for exactly `SCORE_INTERVAL_MS` (5,000ms): `framesAnalyzed`, `faceAbsentCount`, `multipleFacesCount`, `phoneDetectedCount`, `deviceDetectedCount`, `gazeAwayCount`. At the end of each interval, `scoreWindow()` is invoked, then the entire counter object is **reassigned to a fresh zeroed object** — not mutated in place. This is a true 5-second rolling window: every ratio computed inside `scoreWindow()` reflects only the most recent window, with no cross-window carryover.

### 3.2 Threshold-based point allocation

For each signal except multi-person, `scoreWindow()` computes `ratio = count / framesAnalyzed` for that window and applies a two-tier, mutually-exclusive (`if`/`else if`) threshold check — the higher tier preempts the lower one, points are not cumulative across tiers:

| Signal | Tier 1 (low) | Tier 1 points | Tier 2 (high) | Tier 2 points |
|---|---|---|---|---|
| Face absent | ratio > 0.20 | +20 | ratio > 0.50 | +40 |
| Phone detected | ratio > 0.10 | +20 | ratio > 0.30 | +40 |
| Gaze away | ratio > 0.20 | +20 | ratio > 0.40 | +40 |
| Device detected | ratio > 0.10 | +15 | ratio > 0.30 | +35 |

Multiple-person detection is the one exception: it's gated on an **absolute count within the window**, not a ratio — `multipleFacesCount > 2` contributes a flat +35 regardless of `framesAnalyzed`.

A secondary, continuous (non-thresholded) contribution comes from the raw gaze model score, independent of the binary away/not-away counter:

```js
gazeContribution = min(30, round(averageGazeScoreForWindow × 0.4))
```

This captures sub-threshold gaze instability (frequent glancing, oscillation) that the binary `gazeAwayCount` ratio alone would miss.

All contributions are summed and clamped to `[0, 100]` — this clamped sum is `windowScore`, the sole input to the state layer.

## 4. State layer — `updateRiskScore()`

`currentRisk` (the persistent, displayed score, range 0–100) is updated from `windowScore` via two structurally distinct update rules, each addressing a different failure mode:

**Accumulation** (when `windowScore > 0`):
```
currentRisk = min(100, max(windowScore, currentRisk + windowScore × ACCUMULATE_RATE))
```
`ACCUMULATE_RATE = 0.35`. This is a damped additive update, not a replacement — risk converges toward sustained evidence over several windows rather than snapping to the latest window's value, while the `max(windowScore, ...)` clause guarantees `currentRisk` never sits *below* the most recent window's own evidence.

**Decay** (when `windowScore = 0`):
```
decayFactor = 0.5^(elapsedMs / HALF_LIFE_MS)
currentRisk = currentRisk × decayFactor
```
`HALF_LIFE_MS = 3000`. This is continuous exponential decay parameterized by a half-life and actual wall-clock elapsed time (`Date.now()` delta), not a fixed per-tick multiplier — the decay rate is invariant to call frequency, timer drift, or tab throttling, which a fixed-multiplier-per-tick design is not.

The accumulation/decay split exists because the two directions have asymmetric requirements: accumulation must resist single-window noise (hence the damping factor), while decay must be predictable in absolute time (hence the half-life formulation) so that "how long until this clears" has a consistent answer regardless of system load.

## 5. Gating layer — confirmation + cooldown hysteresis

A `currentRisk` value crossing a threshold does not, by itself, emit an incident. Two independent hysteresis mechanisms sit between the state layer and the UI:

**Confirmation window** — a state transition (open or close) only commits after `N` *consecutive* evaluations agree, rather than on the first evaluation. This is a debounce: it converts a single noisy reading into a requirement for sustained evidence before any user-visible state change occurs.

**Cooldown period** — after a category closes, no new incident in that category can open for a fixed duration, even if the triggering condition recurs immediately. This rate-limits oscillation around the threshold boundary.

### 5.1 Constants

| Mechanism | Confirmation ticks | Cooldown | Open threshold | Close threshold | Tick interval |
|---|---|---|---|---|---|
| Main risk flag (`checkForFlag`) | 3 | 10,000ms | `currentRisk > 60` | `currentRisk < 30` | `SCORE_INTERVAL_MS` (5,000ms) |
| Per-category flag (`evaluateIncident`, PHONE/DEVICE/GAZE) | 3 | 10,000ms | category classifier returns non-null | classifier returns null | source-dependent (not fixed at 5,000ms) |

At 5,000ms ticks, the main flag's 3-tick confirmation requirement means a transition requires the condition to hold for ~15 seconds of real time before it's reflected in the UI in either direction.

### 5.2 Compound correlation

`triggerIncident()` checks, at the moment a new incident opens, whether any *other* category is already active. If so, the new incident is force-escalated to `severity: 'HIGH'` and tagged `correlated: true`, irrespective of what that category's own classifier returned. The rationale: co-occurring independent signals (e.g. phone + extra person, simultaneously) constitute stronger evidence jointly than the sum of their individual confidences would suggest, since the probability of two unrelated false positives co-occurring in the same window is low.



