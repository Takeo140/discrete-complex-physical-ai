# Discrete Complex Physical AI Standard Unit Specification

## Discrete Complex Physical AI Standard Unit Specification

| Item | Content |
|---|---|
| Document number | DCP-SPEC-0.1 |
| Version | 0.1 |
| Status | Draft, reference-implementation edition |
| Issue date | December 24, 2026 |
| Corresponding reference implementation | discrete-complex-physical-ai 0.1.0 |
| Parameter format | Version 1 |
| Communication frame format | Version 1 |

### Revision history

| Version | Date | Content |
|---|---|---|
| 0.1 | December 24, 2026 | Initial edition. Defines phase 16, amplitude 4, state 256, connections 32, and input/output 32 as the standard format |

### Requirement expressions

- **must**: a requirement mandatory for conformance
- **should**: a strongly recommended requirement
- **may**: an optional implementation or operation
- **out of scope**: a matter not specified in this specification

## 1 Purpose and positioning

This specification defines a discrete-complex linear-algebra physical AI model
as a standard unit usable in manufacturing and control systems. It is
computation by discrete complex states, phase rotation, and quantization, and
can also be called **discrete quantum-computing AI**. No quantum hardware is
used, however. It is deterministic integer computation on classical hardware.

The aim is not maximum speed. It is **control, communication, and chips
passing through the same standard**, deterministic 1-tick updates, and
activity reduction in the direction of lower power. The purpose is to achieve
all of the following together.

- Standardize hardware and input/output formats to enable mass production and replacement
- Confine equipment-specific differences to order parameters
- Perform learning externally and make inference deterministic and bounded
- Make the discrete complex symbols used in computation identical to those used in communication
- Allow bit-by-bit comparison of software reference implementations and chip implementations

The core is deterministic computation (table lookup + integer addition +
quantization), not a learning model itself. Learning is only one way to
determine parameters externally; analytical and computational methods such as
least squares, system identification, quantization of linear maps, and expert
design can be used equally. Evaluation separates (1) correctness,
determinism, boundedness, communication volume, activity, and latency as a
computation standard from (2) the performance of the parameter-determination
method.

This document is a prototype specification (Draft), not an established
standard. There is as yet no validation on chips, FPGAs, real sensors, or
real robots.

## 2 Scope

### 2.1 In scope

- The format of discrete complex symbols
- The standard unit with 256 state elements
- The state update rule and quantization
- The logical format of 32 input channels and 32 output channels
- The binary and JSON formats of order parameters
- State communication frames
- The boundary for converting learning results into order parameters
- Methods of conformance verification
- Logical requirements needed for chip implementation

Intended uses are equipment control where phase, synchronization, and
stabilization matter, such as motors, inverters, transport axes, vibration
systems, rotating machinery, robot joints, and multi-axis synchronization.

### 2.2 Out of scope

- Learning algorithms themselves
- Higher intelligence such as image recognition, language understanding, and long-term planning
- Electrical specifications of sensors and actuators
- Connectors, wiring, and communication physical layers
- Product specifications such as supply voltage, operating temperature, EMC, and enclosures
- Functional-safety certification itself
- Differential communication formats (out of scope for Version 1. When needed,
  define separately as an upper protocol or optional extension. The optional
  extension in Section 11.3 is one example)
- Multi-tick inference (out of scope for the base standard. It is the optional
  extension in Section 10.3)

Electrical specifications, environmental specifications, and safety
certification must be stated separately in product specifications and
applicable standards. Conformance to this specification alone does not imply
conformance to functional-safety certification.

## 3 Terms

| Term | Definition |
|---|---|
| Symbol | A 6-bit discrete complex number consisting of 4-bit phase and 2-bit amplitude |
| State element | One symbol inside the standard unit. Numbered 0 to 255 |
| State | The set of 256 state elements |
| Connection | A pair of source and weight input to a state element |
| Weight | 1 byte consisting of 1-bit delay, 3-bit amplitude, and 4-bit phase |
| tick | The minimum time unit of state update |
| Standard unit | The inference unit with 256 state elements defined in this specification |
| Order parameters | A set of parameters created externally to suit equipment or use |
| gain_shift | A value from 0 to 7 that adjusts quantization thresholds by a power of two |
| Reference implementation | The software implementation that defines the computation results of this specification |
| Effective connection | A connection whose weight amplitude and source amplitude are both nonzero. A proxy indicator of activity |
| Activity | Power proxy indicators such as effective connection count, active element count, mean amplitude, and differential communication volume. Not a joule measurement |

## 4 Design principles

### 4.1 Separation of standard and order

The format of the standard unit is fixed. Equipment-specific differences are
expressed by order parameters consisting of sources, weights, input/output
maps, and gain_shift.

### 4.2 Deterministic inference

For the same initial state, same parameters, and same input sequence, the
same state sequence and output sequence must always be obtained. Random
numbers, floating-point rounding, and environment-dependent approximations
must not be used during inference.

### 4.3 Boundedness

State amplitude and output amplitude are limited to a maximum of 3.
Regardless of learning results or input magnitude, the state must not
diverge. Boundedness is not a proof of control stability, however.
Oscillation and limit cycles can occur, so they must be checked for each
parameter set and each use.

### 4.4 Isomorphism of computation and communication

State, input, output, and communication payloads are based on the same
discrete complex symbols. Format conversion is limited to packing and
unpacking.

### 4.5 Separation of learning and inference

Learning is performed externally. The standard unit does not learn; it only
performs inference with fixed order parameters. Learning algorithms are not
standardized.

### 4.6 Parallelism and the low-power direction

The 256 elements are updated synchronously, and each element is a reduction of
32 connections. It expands readily into element parallelism and connection
parallelism, so GPU-style batch updates, element parallelism on chips, and
the same format as communication symbols all pass through in the same form.
It is not a standard aiming at maximum speed, but at deterministic 1-tick
updates and low activity.

Connections and elements with amplitude 0 contribute exactly 0 and can be
skipped. On a chip, stopping equivalent to clock gating is possible. Power
consumption (joules) is not claimed in this specification. Activity should be
measured and reported as a proxy indicator.

## 5 System configuration

The standard unit consists of an input map, a state update section, an output
map, a parameter holding section, and a state communication section.

| Component | Function |
|---|---|
| Input map | Injects 32 channels of input symbols into state elements |
| State update section | Synchronously updates the 256-element state |
| Output map | Reads out 32 channels of output symbols from state elements |
| Parameter holding section | Holds sources, weights, input/output maps, and gain_shift |
| State communication section | Packs the state into 192 bytes and sends/receives it |

To scale up, connect multiple standard units. Each unit is responsible for a
local dynamical system and synchronizes by exchanging state symbols. For small
uses, only some elements may be used (the rest stop at amplitude 0).

## 6 Basic symbol (the five numbers)

> **Phase 16, amplitude 4, state 256, connections 32, weight 1 byte**

### 6.1 Phase and amplitude

One element is a 6-bit discrete complex symbol.

| Item | Bits | Range | Meaning |
|---|---:|---|---|
| Phase | 4 | 0 to 15 | 16 directions on the complex plane |
| Amplitude | 2 | 0 to 3 | Signal magnitude, strength, likelihood |

One phase step is 22.5 degrees. Phase 0 is the positive real axis, phase 4
the positive imaginary axis, phase 8 the negative real axis, and phase 12
the negative imaginary axis. Amplitude 0 represents no signal. When amplitude
is 0, phase must be normalized to 0.

Amplitude level center values may be regarded as 0, 0.25, 0.50, 0.75 in
correspondence with external continuous quantities. The core integer
computation uses the amplitude levels themselves (0 to 3).

### 6.2 Encoding

The symbol code is `code = (phase << 2) + amplitude`. The code range is 0 to
63. Software APIs must reject codes of 64 or more as invalid values.

## 7 Standard unit

| Item | Value |
|---|---:|
| State elements | 256 |
| Connections per element | 32 |
| Total state connections | 8,192 |
| Input channels | 32 |
| Output channels | 32 |
| State retention | Current state and previous-tick state |
| Update method | Synchronous update of all elements |
| Logical delay | 1 tick |

State element numbers are 0 to 255, and input and output channel numbers are
0 to 31. Immediately after reset, the current state and previous-tick state
must all be amplitude 0. Loading an initial state may be implemented as a
test mode or extension function.

## 8 State update

### 8.1 Update rule

The next state of state element i is defined by the following equation.

```text
x_i(t+1) = Q( sum_j w_ij * x_j(t - d_ij) + sum_k v_ik * u_k(t) )
```

Here x is a state symbol, u an input symbol, w a state-connection weight, v
an input-connection weight, d delay, and Q quantization. All state elements
must be updated synchronously using the same current state and previous-tick
state. A new state in the middle of updating must not be used as input to
other elements in the same tick.

### 8.2 Connections and weights

Each state element has 32 connection slots. Each slot consists of a 1-byte
source state number and a 1-byte weight.

| Bits | Item | Range |
|---|---|---|
| 7 | Delay | 0 is current state, 1 is previous-tick state |
| 6 to 4 | Weight amplitude | 0 to 7 |
| 3 to 0 | Phase rotation | 0 to 15 |

Weight amplitude 0 represents disconnection. In this case, the phase and
delay values must not affect the result. The order of connection slots does
not affect the mathematical result due to commutativity of integer addition.
The order within the parameter file must be preserved, however.

### 8.3 I/Q accumulation

When applying a weight to a symbol, rotate the phase by
`rotated_phase = (symbol_phase + weight_phase) mod 16`, and the contribution
magnitude is `magnitude = symbol_amplitude * weight_amplitude`. The rotated
vector is added to the accumulator as
`unit_vector[rotated_phase] * magnitude`, using the I/Q table in Appendix A
(unit vectors, magnitude 256). Input map contributions follow the same rule.

Accumulation must be performed exactly in integer arithmetic. Rounding before
quantization, floating-point conversion, and approximation must not be used.
The accumulator must have at least signed 20-bit I and Q components. Signed
24 bits is recommended for implementation margin. When the accumulator
overflows, sign-inverting wraparound must not occur (saturate instead). The
reachable accumulation magnitude of conforming parameters is less than 2^19
and fits exactly in 20 bits.

Connections whose weight amplitude or source amplitude is 0 contribute 0 and
may be skipped. They are not counted as effective connections in activity
counting.

### 8.4 Quantization

Let r be the magnitude of the I/Q accumulation vector. The unit vector
magnitude is 256.

| Condition | Output amplitude |
|---|---:|
| `r < 128 * 2^gain_shift` | 0 |
| `r < 384 * 2^gain_shift` | 1 |
| `r < 640 * 2^gain_shift` | 2 |
| Otherwise | 3 |

The output phase is the one of the 16 phases nearest to the angle of the
accumulation vector. Exactly on a boundary, round toward increasing phase
number (at the phase 15/0 boundary, choose 0). When amplitude is 0, phase is
0. gain_shift is in the range 0 to 7 and is included in the order parameters.

The reference implementation quantizes by squared-magnitude comparison and
integer dot products, without square roots or atan2. Chip implementations
must use equivalent integer determination.

### 8.5 Delay

Connections with delay bit 0 refer to the current state. Connections with
delay bit 1 refer to the previous-tick state. After state update, the
pre-update current state becomes the next tick's previous-tick state.

## 9 Input/output

### 9.1 Input map

The input map consists of 32 entries. Each entry is a 1-byte injection-target
state number and a 1-byte weight. Multiple channels may inject into the same
state element. Input is latched at the start of the tick and must not change
during state update. In Version 1, the delay bit of input map weights must
be 0.

### 9.2 Output map

The output map consists of 32 entries. Each entry is a 1-byte readout-source
state number and a 1-byte weight. The output phase is the readout source
state's phase plus the output weight's phase. The output amplitude retains
the readout source state's amplitude. When output weight amplitude is 0, or
readout source amplitude is 0, the output is amplitude 0. Multiple channels
may read out the same state element. Output should be held until the next
tick. In Version 1, the delay bit of output map weights must be 0.

### 9.3 Encoding scalar quantities

A signed scalar quantity can basically be encoded by quantizing positive
values to phase 0, negative values to phase 8, and absolute value to
amplitude 0 to 3. Periodic quantities such as rotation angle, AC phase, and
vibration phase map directly to phase 0 to 15. I/Q signals are quantized to
the nearest discrete complex symbol. The specific conversion from sensor
values to symbols must be defined in the equipment-specific order
specification.

## 10 Parameter format

### 10.1 Binary format

Binary parameters consist of a 20-byte header and a 16,512-byte payload. The
whole file is 16,532 bytes. Numbers are little-endian. Core recurrent
parameters are 16,384 bytes, and input/output maps are 128 bytes.

### 10.2 Header

| Offset | Size | Item | Value |
|---:|---:|---|---|
| 0 | 4 | Magic | DCP1 in ASCII |
| 4 | 1 | Format version | 1 |
| 5 | 2 | State elements | 256 |
| 7 | 1 | Connections | 32 |
| 8 | 1 | Input channels | 32 |
| 9 | 1 | Output channels | 32 |
| 10 | 1 | gain_shift | 0 to 7 |
| 11 | 1 | Reserved | 0 when writing |
| 12 | 4 | Payload length | 16,512 |
| 16 | 4 | Payload CRC32 | IEEE CRC32 |

The reader must verify the magic, version, dimensions, payload length, and
CRC32. Output must not be enabled with parameters that fail verification. The
reserved byte is 0 when writing and may be ignored when reading.

### 10.3 Payload layout

| Offset | Size | Content |
|---:|---:|---|
| 20 | 8,192 | Source state numbers. 256 rows x 32 columns |
| 8,212 | 8,192 | State connection weights. 256 rows x 32 columns |
| 16,404 | 64 | Input map. 32 entries x 2 bytes |
| 16,468 | 64 | Output map. 32 entries x 2 bytes |

Sources and weights are stored in ascending state element number order.
Within each row, in ascending connection slot number order.

### 10.4 JSON format

The JSON format is used for inspection, difference checking, and order work.
It must include format, version, state_size, fan_in, input_channels,
output_channels, gain_shift, sources, weights, input_map, and output_map.
Numbers are decimal integers. Values must not change in mutual conversion
between JSON format and binary format.

### 10.5 Parameter management

Order parameters should be stored in association with version number, creation
date, target equipment, and verification records. Parameter switching must be
performed at tick boundaries. Switching with equipment stopped, or in a safe
state, is recommended. When switching fails, whether to retain the old
parameters or set output to amplitude 0 must be stated in the product
specification. CRC32 is for corruption detection, not tamper prevention. When
needed, electronic signatures should be used separately.

Parameters outside the core, such as sensor encoding and output decoding, are
not included in the above and must be counted separately.

## 11 Communication format

### 11.1 State packing

The 256-element state is packed into 192 bytes.

| Part | Size | Layout |
|---|---:|---|
| Phase part | 128 bytes | Phases of 2 elements stored in 1 byte |
| Amplitude part | 64 bytes | Amplitudes of 4 elements stored in 1 byte |

In the phase part, the earlier element is the upper 4 bits and the later
element the lower 4 bits. In the amplitude part, elements are stored in order
into bits 7 to 6, 5 to 4, 3 to 2, and 1 to 0. Phase-only transmission is 128
bytes but drops amplitude, so it is lossy and is not a Version 1 state frame.

### 11.2 State frame

The state frame is 205 bytes. Numbers are little-endian.

| Offset | Size | Item |
|---:|---:|---|
| 0 | 2 | Magic. DP in ASCII |
| 2 | 1 | Frame version. 1 |
| 3 | 2 | Sequence number |
| 5 | 4 | Timestamp. Milliseconds |
| 9 | 2 | Payload length. 192 |
| 11 | 192 | State payload |
| 203 | 2 | CRC16-CCITT |

The CRC16-CCITT generator polynomial is 0x1021 and the initial value is
0xFFFF. The CRC covers from the frame start to the payload end and is stored
little-endian. Sequence number and timestamp wrap at their respective bit
widths. The receiver must verify version, payload length, and CRC.

### 11.3 Multi-unit connection and differential format (optional extension)

The state frame does not include a unit ID. When connecting multiple units to
the same bus, the source must be identified by physical port, upper protocol,
or equipment-side wiring.

The differential format, which sends only changed elements, is out of scope
for Version 1. When needed, define it separately as an upper protocol or
optional extension. The reference implementation implements the following as
an optional extension. It is not a requirement of conformance class D.

```text
Magic "DD" | version u8=1 | flags u8=0 |
timestamp u32 LE | count u16 LE |
items: count x (element number u8, symbol code u8) |
CRC16-CCITT (whole preceding part, stored little-endian)
```

Overhead is 12 bytes, and 2 bytes per changed element. When state changes
densely it becomes larger than the full state frame, so the sender should
choose the smaller. Multi-unit synchronization policy (clock source, delay,
resynchronization) is undefined.

## 12 Timing and parallel implementation

Tick frequency is chosen to suit the dynamics of the target equipment. Even
with the same parameters, physical behavior changes when tick frequency
changes, so tick frequency must be stated in the order specification.
Recommended classes are as follows.

| Class | Tick frequency | Assumption |
|---|---:|---|
| L | 1kHz | Process systems, low-speed equipment |
| M | 10kHz | Transport, vibration, motion control |
| H | 100kHz | Motor current, power conversion, high-speed stabilization |

Input is latched at the start of the tick, and output obtained after state
update is held until the next tick. Logical delay is 1 tick. Implementations
must state maximum jitter in the product specification. Jitter of less than
1 percent of the tick period is recommended.

Update is a parallel reduction of 256 elements x 32 connections. GPU-style
batch updates, SIMD, and element parallelism on chips must all give the same
integer result. Parallelization is not a reason to change results. Because
communication symbols and computation symbols have the same format, format
conversion in multi-unit connection is packing only.

### 12.1 Multi-tick inference (optional extension)

The base standard is 1 tick per input, fixed 1-tick delay. Multi-tick
inference is an optional extension outside the base guarantee, used only by
applications with delay margin. With K internal ticks (K=1 is the base), the
same 32 input symbols are held and re-injected every tick, state is updated by
the normal tick rules, and output is read after the K-th tick ends. Delay,
table lookups, integer additions, and activity become K times. K must always
be stated in performance claims, and K>1 results must not be reported as base
standard results.

## 13 Learning and order

### 13.1 Positioning of learning

Learning is performed outside the standard unit. Learning methods may be
arbitrary, such as learning continuous complex models, quantization-aware
learning, system identification, optimization, expert design, and conversion
from existing control laws. The boundary to standardize is the point at which
learning results are converted into this specification's sources, weights,
input/output maps, and gain_shift.

### 13.2 Quantization conversion

When converting from a continuous complex matrix, the basis is: for each state
element, select up to 32 connections with large absolute values, quantize
connection angles to the nearest of 16 phases, absolute values to weight
amplitude 0 to 7, set delay bits on needed connections, and fill insufficient
connection slots with weight amplitude 0. Quantization-aware learning, or
readjustment after quantization, should be performed. After conversion,
closed-loop verification with the reference implementation must be performed.

In parameter determination, record not only accuracy but also activity
(effective connection count, fraction of amplitude 0, mean amplitude,
differential communication volume), and report both accuracy and activity.

### 13.3 Deliverables

| Deliverable | Content |
|---|---|
| Binary parameters | Format loaded into the standard unit |
| JSON parameters | For inspection and difference checking |
| Test vectors | Initial state, input sequence, expected output, state code sequence and its SHA256 |
| Verification record | Stability, disturbance response, output range, abnormal-operation behavior, activity |
| Order specification | Tick frequency, input/output conversion, target equipment, version number |

## 14 Verification and conformance

### 14.1 Conformance classes

| Class | Target | Main requirements |
|---|---|---|
| A | Parameter file | Format, dimensions, CRC, ranges |
| B | Software implementation | Bit-by-bit agreement with the reference implementation |
| C | Hardware unit | Update rule, timing, abnormal-operation behavior |
| D | Communication implementation | Packing, frame, CRC |

When claiming conformance, the class and specification version must be stated.

### 14.2 Test vectors

Test vectors must include the 256-element initial state, 32 input channels per
tick, 32 expected output channels per tick, and the state code sequence per
tick and its SHA256. Software implementations and hardware units must agree
bit by bit against the test vectors.

### 14.3 Verification items

At least the following must be verified.

- Encoding and decoding of symbols and weights
- Quantization thresholds and phase boundaries (at boundaries, toward increasing phase number)
- Output disabling on parameter CRC mismatch
- State after reset
- Reproducibility for the same input sequence
- Output amplitude not exceeding 3
- State frame CRC mismatch detection
- Tick delay and jitter
- Behavior at parameter switching

When incorporating into equipment, closed-loop stability, disturbance
response, sensor abnormality, actuator saturation, and recovery from power
loss must be verified separately.

## 15 Safety and abnormal-operation behavior

The amplitude limits of state and output are structural safety elements. They
do not prevent output of a wrong phase, however, so equipment-side safety
mechanisms must not be omitted.

- When parameter verification fails, do not enable output
- Invalid input channels can be disconnected by amplitude 0 or weight amplitude 0
- On watchdog abnormality, transition to the safe state defined on the equipment side
- Do not cause accumulator wraparound
- State the behavior when parameter switching fails

The specific content of the safe state must be defined for each target
equipment.

## 16 Chip implementation requirements

Chip implementations must satisfy the following.

- Phase rotation can be processed by 4-bit addition
- I/Q conversion is processed equivalently to the table in Appendix A
- State update is performed exactly in integer arithmetic
- Current state and previous-tick state are held separately
- Output is enabled only after parameter CRC verification
- Processing time per tick can be fixed

A configuration that does not require floating-point arithmetic, exponential
functions, division, or general multipliers for inference is recommended. A
configuration in which amplitude-0 connections and elements can stop in a
clock-gating-equivalent manner is desirable. As a test mode, state readout,
initial-state writing, and single-tick execution should be implemented.
Supply voltage, power consumption, operating temperature, package, EMC, and
reliability must be stated in the product specification. This specification
does not claim power consumption figures.

## 17 Version management and compatibility

Specification version, parameter format version, and communication frame
version are each managed independently. For incompatible format changes, the
corresponding format version must be increased. Readers must reject
unsupported format versions. When giving new meaning to reserved items, it
must be confirmed that old implementations do not malfunction.

## Appendix A I/Q table

Unit vectors are represented with magnitude 256.

| Phase | I | Q | Phase | I | Q |
|---:|---:|---:|---:|---:|---:|
| 0 | 256 | 0 | 8 | -256 | 0 |
| 1 | 237 | 98 | 9 | -237 | -98 |
| 2 | 181 | 181 | 10 | -181 | -181 |
| 3 | 98 | 237 | 11 | -98 | -237 |
| 4 | 0 | 256 | 12 | 0 | -256 |
| 5 | -98 | 237 | 13 | 98 | -237 |
| 6 | -181 | 181 | 14 | 181 | -181 |
| 7 | -237 | 98 | 15 | 237 | -98 |

Rotated I/Q is obtained by a 64-entry table lookup (amplitude 4 x phase 16).

## Appendix B Encoding examples

| Target | Value | Code |
|---|---|---:|
| Symbol | Phase 5, amplitude 2 | 22 |
| Symbol | Phase 15, amplitude 3 | 63 |
| Weight | Delay 1, amplitude 5, phase 9 | 217 |
| Weight | Delay 0, amplitude 1, phase 0 | 16 |
| Disconnection | Weight amplitude 0 | 0 recommended |

Symbol code 22 is 010110 in binary, and weight code 217 is 11011001 in
binary.

## Appendix C Correspondence with the reference implementation

| File | Corresponding content |
|---|---|
| model.py | State update, quantization, parameter format, communication frame, activity counting |
| quantize.py | Conversion from continuous complex models to order parameters |
| make_example_params.py | Example parameter and test vector generation |
| demo.py | 32-tick operation check |
| evaluate.py | Synthetic physical-system benchmark, activity, proxy measurement of parallel update |
| train.py | External parameter determination of bundled example parameters (quantization-aware training) |
| test_model.py | Basic tests concerning conformance |
| params/example.dcp | Binary parameter example |
| params/example.json | JSON parameter example |
| test_vectors.json | Test vector example |
| metrics.json | Measured values, activity, training history |

When there is a discrepancy between the reference implementation and this
specification, the version must be stated and which is authoritative must be
recorded in the revision history.

## Appendix D Decisions at alignment

This specification aligns the first standard (DCP-SPEC-0.1) and the aligned
prototype into one, and there is only one definition, in this document.

- Accumulation arithmetic adopts the first standard. Contributions are
  `unit_vector[rotated_phase] * symbol_amplitude * weight_amplitude`, and
  quantization thresholds are `(128, 384, 640) << gain_shift`. Alternative
  scaling by fractional weights is not adopted.
- The quantizer is implemented by integer determination (squared-magnitude
  comparison + dot products), rounding toward increasing phase number at
  phase boundaries. Boundary handling versus atan2/square-root definitions is
  made unique by this document.
- Differential frames and multi-tick inference are out of scope for Version
  1 / the base standard and are separated as optional extensions.
- The delay bit of input/output map weights is 0 in Version 1, and the
  reference implementation rejects violations.
- Activity is defined as a power proxy indicator and distinguished from joule
  measurement.
