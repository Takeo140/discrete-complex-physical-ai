# Discrete Complex Physical AI — Large-Scale Profile

## System specification for arrays of standard units

| Item | Value |
|---|---|
| Document | DCP-LARGE-0.1 |
| Version | 0.1 |
| Date | 2026-12-24 |
| Status | Draft, design specification |
| Base specification | DCP-SPEC-0.1 ([SPEC.md](SPEC.md)) |
| Reference implementation | discrete-complex-physical-ai 0.1.0 (single standard unit) |

## Status and honesty note

This document is a **design specification**. It has not been measured,
implemented at scale, or validated on real equipment. No claim is made that
a large system built to this profile will control any particular plant, or
that it will outperform existing control systems. The measured results and
limitations of the single standard unit are stated in
[README.md](README.md); they do not transfer automatically to a large
array.

The purpose of this profile is narrower: to fix, in advance, how standard
units are arranged, layered, connected, parameterized, and switched
safely, so that a small system and a large system remain the same kind of
thing.

## Requirement language

- **must** — required for conformance with this profile.
- **should** — strongly recommended; deviation should be documented.
- **may** — optional implementation or operation.
- **out of scope** — not specified here.

## 1. Principle: scale by arrangement, not by redefinition

The basic symbol and the standard unit **must not change** when a system
grows. A large physical AI is not a different model; it is standard units
arranged in larger numbers, in layers, with defined connections and time
scales.

The following are fixed by DCP-SPEC-0.1 and are inherited unchanged:

| Item | Fixed value |
|---|---:|
| Phase | 16 levels, 4 bits |
| Amplitude | 4 levels, 2 bits (including 0) |
| Symbol | 6-bit discrete complex number |
| State | 256 elements per unit |
| Connections | 32 per element |
| Input / output | 32 channels each |
| Weight | 1 byte (1 delay bit, 3 amplitude bits, 4 phase bits) |
| Learning | external to the unit |
| Inference | fixed parameters, deterministic integer computation |

Only four things change with scale:

1. the number of units,
2. the layering,
3. the connection topology between units,
4. the time scales at which layers run.

Because the unit does not change, a small system and a large system connect
in the same format: the same symbol is computed with, communicated, and
implemented in chips at every scale.

In short: the small specification (DCP-SPEC-0.1) is the specification of a
**part**; this profile is the specification of a **system** made of those
parts. It defines arrangement, layering, communication, parameter bundles,
and safe switching — not a new model.

## 2. Scale classes

| Class | Units | Total state elements | Intended scale |
|---|---:|---:|---|
| P-S | 1 | 256 | single axis, single machine part |
| P-M | 64 | 16,384 | one machine, one robot |
| P-L | 1,024 | 262,144 | production line, plant section |
| P-XL | 16,384 | 4,194,304 | whole factory, large structure |

These classes are reference points, not hard limits. A conforming system
**may** use any unit count; when a class is claimed, the unit count and
total state count **must** be stated.

Parameters are about 16.5 KB per unit (16,532-byte parameter file,
DCP-SPEC-0.1 §10). Stored naively, that is about 17 MB at P-L and about
271 MB at P-XL. Systems **should** instead share parameters among units of
the same type and store only per-unit differences (see §6), so that
parameter size grows with the number of unit *types* and adjustments, not
simply with the number of units.

## 3. Layers and time scales

Units are organized in layers. Lower layers run fast and close narrow
loops; upper layers run slowly and see widely.

| Layer | Role | Tick rate (guide) | Typical implementation |
|---|---|---:|---|
| Level 0 | local control, reflex, stabilization | 10 kHz – 100 kHz | chip, FPGA |
| Level 1 | coordination between axes and parts | 1 kHz – 10 kHz | chip, GPU |
| Level 2 | coordination of a line or whole machine | 100 Hz – 1 kHz | GPU |
| Level 3 | prediction, planning, state evaluation | 1 Hz – 100 Hz | GPU |

Requirements:

- Each layer's tick rate **must** be stated in the order specification.
  The same parameters behave differently at different tick rates
  (DCP-SPEC-0.1 §12).
- A unit belongs to exactly one layer. Communication between layers uses
  the channel allocation of §4 and the frames of §5.
- **Separation of safety from scale:** Level 0 **must** continue to run
  if every GPU and every upper layer stops. Local stabilization and the
  safe state must not depend on upper-layer computation, on a network, or
  on a general-purpose operating system. In a large system, the safety
  side stays local.
- Upper layers issue commands and corrections; they **must not** bypass
  Level 0 to drive actuators directly, except where the order
  specification explicitly defines such a path and its safety case.

## 4. Connections between units

### 4.1 Channel allocation (recommended profile)

Each unit has 32 input channels and 32 output channels. For multi-unit
systems, the following allocation is recommended. A system that uses a
different allocation **should** document it in the manifest (§6).

| Channels | Input | Output |
|---|---|---|
| 0–7 | sensors | actuators |
| 8–15 | neighboring units | neighboring units |
| 16–23 | commands from above | reports upward |
| 24–27 | summaries from below | commands downward |
| 28–31 | safety, external signals | state, faults |

### 4.2 Summary versus full state

Units **should not** exchange their full state every tick. The basic
inter-unit payload is a **summary of 32 symbols = 24 bytes** (32 × 6 bits),
carried on the output channels. The full state (256 symbols packed into
192 bytes, DCP-SPEC-0.1 §11.1) is for monitoring, recording, and digital
twins, and **may** be sent at a lower rate or on request.

Summaries use the same 6-bit symbol as computation. No format conversion
other than packing and unpacking is permitted on the control path.

## 5. Communication frame extension

The single-unit state frame (DCP-SPEC-0.1 §11.2) carries no unit identity.
For multi-unit systems, frames are extended with:

| Field | Size | Meaning |
|---|---:|---|
| Unit ID | 24 bits | sender identity within the system |
| Layer | 8 bits | sender layer (0–3; other values reserved) |
| Payload type | 8 bits | summary, full state, command, fault, etc. |
| Sequence number | — | per-sender, wrapping |
| Timestamp | — | sender tick time, wrapping |
| CRC | — | integrity check over header and payload |

Exact field order, widths of the sequence number, timestamp, and CRC, and
payload-type assignments **must** be fixed by the order specification
until a later version of this profile standardizes them.

### 5.1 Freshness over completeness

In physical control, freshness matters more than completeness:

- A receiver **must** discard stale frames rather than act on them.
  Retransmission to recover an old frame is not required; the newest
  valid frame wins.
- Sequence numbers and timestamps exist so that staleness can be judged,
  not so that every frame can be accounted for.
- The maximum acceptable frame age **must** be stated per connection in
  the order specification.

### 5.2 Loss of communication

If communication from above is lost, or frames exceed their maximum age:

- the amplitude of commands from above **must** be reduced stepwise
  toward 0, at a rate stated in the order specification;
- control **must** revert to local (Level 0) operation;
- the unit **must not** hold the last upper-layer command indefinitely,
  and must not extrapolate it.

Recovery is the reverse path: when fresh frames resume, upper-layer
authority is restored stepwise, not instantaneously, unless the order
specification defines a safe faster path.

## 6. Parameter bundles

At large scale, parameters are delivered as a **bundle**, not a single
file. A bundle contains:

- **Manifest** — system composition, versions, target equipment, tick
  rates per layer, input/output conversion, limits, channel allocation if
  non-standard, and the disclosure scope (below).
- **Shared parameters** — parameter files shared by units of the same
  type.
- **Per-unit differences** — gain (`gain_shift`), input/output maps, and
  individual adjustments, stored as differences from the shared
  parameters.
- **Verification references** — pointers to test vectors, validation
  records, and the operating-mode history (§7) under which the bundle was
  verified.
- **Hashes, and signatures where required** — integrity of every file in
  the bundle. As in DCP-SPEC-0.1, a CRC detects corruption, not tampering;
  where tampering matters, signatures **should** be used.

Disclosure scope:

- Tuned weights live inside the bundle, so the manifest **must** state
  explicitly what is public and what is order-specific. Reference
  parameters (for reproduction and testing) and order parameters (tuned
  for a specific plant) **must** be kept distinguishable.
- Parameter switching follows DCP-SPEC-0.1 §10.5: at tick boundaries,
  preferably stopped or in a safe state, with failure behavior stated in
  advance. In a layered system, switching **should** proceed layer by
  layer, lowest-risk first, and a failed switch in one unit **must not**
  leave neighboring units in an undefined mixture of versions; the
  manifest states which version combinations are valid.

## 7. Operating modes

Every unit, and the system as a whole, operates in one of these modes:

| Mode | Meaning |
|---|---|
| Monitor | observe only; no output |
| Shadow | compute in parallel; compare with the real control |
| Assist | issue only upper-layer commands or corrections |
| Closed-loop | participate in real control |
| Safe | outputs driven to the defined safe state |

Requirements:

- A new parameter bundle or a new layer **must** pass through Shadow —
  running in parallel and compared against the real control — before it
  is switched into Closed-loop. Direct entry into Closed-loop is not
  conforming.
- The criteria for leaving Shadow (comparison metrics, duration, fault
  counts) **must** be stated in the order specification and recorded in
  the verification references.
- Transition to Safe **must** be possible from every mode, including on
  watchdog fault, communication loss (§5.2), and parameter verification
  failure. The concrete safe state is defined per equipment, as in
  DCP-SPEC-0.1 §15.
- Mode is part of the reported state (channels 28–31), so that upper
  layers and operators can always tell which mode a unit is in.

## 8. Learning and prediction

Learning stays outside the control loop, at every scale:

- Learning **may** run on external GPUs, using any method. The
  standardization boundary is unchanged: learning results become order
  parameters (connections, weights, maps, `gain_shift`) in a bundle (§6).
- The same array of units **should** be reproduced on the simulation side,
  so candidate parameters are tried against a twin of the real system
  before they touch it.
- **Prediction** is performed by copying the current state and running it
  forward a few ticks to a few hundred ticks. Predicted results are
  sequences of phase/amplitude symbols, directly comparable with measured
  symbols, with no unit conversion in between.
- **Online learning inside the control loop must not be performed.**
  Adaptation, where wanted, produces candidate parameters on the Shadow
  side; candidates are verified there and only then switched in (§6, §7).

## 9. Relation to DCP-SPEC-0.1

- DCP-SPEC-0.1 defines the symbol, the standard unit, its update rule,
  parameter format, and single-unit communication. This profile does not
  modify any of it. Where this profile and DCP-SPEC-0.1 appear to
  conflict, DCP-SPEC-0.1 governs the unit, and this profile governs the
  arrangement.
- A P-S system (one unit) conforming to DCP-SPEC-0.1 is the degenerate
  case of this profile.
- Conformance claims **must** state both documents and versions, e.g.
  "DCP-SPEC-0.1 unit, DCP-LARGE-0.1 profile, class P-M, layers 0–2".
- Versioning follows DCP-SPEC-0.1 §17: this profile, the parameter
  format, and the frame format are versioned independently. Incompatible
  changes require a version increment.

## 10. Out of scope

- Learning algorithms, and any claim about achievable control performance.
- Sensor and actuator electrical specifications, connectors, wiring, and
  communication physical layers.
- Functional-safety certification. Conformance with this profile does not
  imply conformance with any safety standard; the separation rules in §3,
  §5.2, and §7 are design requirements, not a certification.
- Image recognition, language understanding, and long-horizon planning as
  general intelligence. Level 3 prediction and planning here mean
  symbol-sequence rollout and evaluation within the control system (§8).

## 11. Summary

A large-scale physical AI under this profile is not a new model
specification. It is a specification of how standard units are **arranged,
layered, connected, parameterized as bundles, and switched safely** —
with the basic symbol and the standard unit unchanged from the smallest
system to the largest.

The small specification defines the part. This profile defines the
system.
