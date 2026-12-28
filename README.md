# Discrete Complex Physical AI

A **prototype** computation core and standard for physical AI, in the form
of discrete-complex linear-algebra AI — it can also be called discrete
quantum-computing AI. No quantum hardware is used: it is deterministic
integer computation on classical hardware, based on discrete complex
states, phase rotation, and quantization.

The aim is for control, communication, and chips to pass through the same
discrete complex symbol, with all numbers aligned to powers of two. The
goal is not raw speed, but a deterministic one-tick update, a single
standard format throughout, and activity reduction in the direction of
lower power.

The core is deterministic computation (table lookup + integer addition +
quantization), not a learning model itself. Learning is only one way to
determine parameters externally; analytical methods such as least squares
and system identification can also be used. Differences between
applications are absorbed by order parameters tailored to system
integrators, manufacturing, and control sites.

The specification is [SPEC.md](SPEC.md) (v1.0, Normative). Paper: https://doi.org/10.5281/zenodo.25588531 —
Release: [v0.1.0](https://github.com/Takeo140/discrete-complex-physical-ai/releases/tag/v0.1.0).
Large-scale arrangement profile: [LARGE-PROFILE.md](LARGE-PROFILE.md).

## Core of the standard

| Item | Specification |
|---|---:|
| Phase | 16 levels, 4 bits |
| Amplitude | 4 levels, 2 bits (including 0) |
| State | 256 elements |
| Connections | 32 per element (8,192 total) |
| Input | 32 channels (with input map) |
| Output | 32 channels (with output map) |
| Weight | 1 byte per connection (1 delay bit, 3 amplitude bits, 4 phase bits) |
| Parameters | 16,512-byte payload (16,532-byte file) |
| Update | Fixed 1 tick by default; multiple ticks are an optional extension |
| Accumulator | Signed 20 bits or more (24 bits recommended); wraparound prohibited |

The quantizer is an integer decision procedure and uses no atan2 or square
root. At a phase boundary, rounding goes in the direction of increasing
phase number. Ties, near-zero values, and saturation are also defined
uniquely in the specification.

The update of 256 elements × 32 connections parallelizes easily. Whether
updated in bulk in GPU style or element-parallel on a chip, the integer
result is the same. Because the communication symbol and the computation
symbol share the same format, connecting multiple units requires only
packing, no format conversion. No measurement on a real GPU has been made.

Connections and elements with amplitude 0 contribute exactly 0 and can be
skipped. On a chip, clock-gating-equivalent stopping is possible. Power
consumption (joules) has not been measured; activity is reported as a
proxy indicator.

## Running

The reference implementation has no dependencies and runs on Python 3.9 or
later.

```bash
python demo.py
python verify.py params/example.dcp --vectors test_vectors.json
python verify.py params/trained.dcp --vectors test_vectors_trained.json
python -m unittest test_model -v
python -m unittest discover -s server -v
```

Benchmark evaluation (requires numpy):

```bash
python evaluate.py
```

External training of the bundled trained parameters (requires numpy):

```bash
python train.py
```

## Example

```python
from model import DiscreteComplexPhysicalAI, Symbol

model = DiscreteComplexPhysicalAI.load("params/trained.dcp", use_int_quantizer=True)
inputs = [Symbol(phase=channel % 16, amplitude=2) for channel in range(32)]
outputs = model.step(inputs)                 # default: 1 tick
print(outputs[:8])
print(model.state_codes[:16])
```

## Measurements (synthetic physical-system benchmark, prototype)

Conditions: five synthetic systems, window 16, training seed 42, test
seed 999, 11,500 test windows, normalized RMSE. The external linear
encoder/decoder (580 float32, 2,320 bytes) sits outside the core and is
counted separately. See [metrics.json](metrics.json) for details.

| Item | Value |
|---|---:|
| Persistence RMSE | 0.0153 |
| Integer model RMSE (default 1 tick) | 0.1140 |
| Multiple ticks 2 / 4 / 8 | 0.1146 / 0.1144 / 0.1145 (no improvement) |
| Effective connections | 263 / tick (about 3.2% of the nominal 8,192) |
| Active elements | 36.6 / 256 (amplitude 0 = 85.7%) |
| Mean amplitude level | 0.188 |
| State communication | Full state 192 bytes (205-byte frame); phase only 128 bytes |
| Differential frame (optional extension) | Mean 29.3 bytes (8.7 changed elements/tick) |
| Python latency | Sequential 0.26–0.28 ms/tick (example/trained, about 3,600–3,900 ticks/s); benchmark about 0.15 ms/tick (about 6,500 ticks/s) (proxy measurement, not chip/GPU latency) |
| Boundedness | 100,000 ticks of random input, maximum amplitude level 3, no breakdown |

**Performance is at prototype stage and does not reach persistence.**
The linear-extrapolation ceiling is RMSE about 0.0021, and a continuous
surrogate reached about 0.0073, but 6-bit quantization and the narrow
input/output are the bottleneck, leaving the integer model at 0.1140.
Multiple ticks did not improve it either. Closing the gap to practical
performance is future work; the claim of this prototype lies in the form
of the standard, the reference implementation, and the activity profile.

In computation proxy terms, 263 effective connections/tick is about 3.2%
of the nominal 8,192 connections. Even when compared with a Transformer
(603,136 MACs/token) or the Energy AI DCE (67,072 MACs/token), this is a
comparison of ops proxies, not a claim about power itself. Joules have
not been measured.

## Limitations

- This is a prototype. Synthetic systems only; no validation on real
  sensors, real robots, FPGAs, chips, or real GPUs.
- Energy in joules has not been measured. Activity is a proxy indicator.
- Boundedness is not a stability proof. Oscillation and limit cycles can
  occur.
- Multiple ticks and differential frames are optional extensions, separate
  from the guarantees of the base standard / Version 1.
- Training is a single seed, short quantization-aware training. The
  external encoder/decoder is float and is not included in the core's
  16,512-byte payload.
- No practical closed-loop control evaluation (pendulum stabilization,
  phase synchronization, etc.) has been performed.

## Files

- `model.py`: bit-exact reference implementation, pure-integer quantizer,
  parameter format, communication frames
- `quantize.py`: converts continuous complex matrices into sparse
  32-connection standard parameters
- `codec.py`: scalar / I-Q sensor encoding and decoding, differential
  state frames
- `cluster.py`: multi-unit execution over CRC16-protected state frames
- `transport.py`: adaptive DP/DD framing, streaming parser, loopback and UDP links, watchdog node
- `verify.py`: CRC, test-vector, boundedness, perturbation, and
  integer-consistency verification
- `make_example_params.py`: hand-made local-coupling example and test
  vector generation
- `demo.py`: example model, trained model, and two-unit cluster demo
- `evaluate.py`: synthetic physical-system benchmark, activity, and
  parallel-update proxy measurement (numpy)
- `train.py`: external training pipeline (discrete coordinate ascent against the
  exact integer quantizer, output alignment; numpy)
- `test_model.py`: unit tests (12 tests)
- `dcp_inference.h` / `bench_c99.c`: single-header pure-C99 inference
  engine and benchmark (trained model about 1.0 us/tick measured in
  the reference environment)
- `SPEC.md`: specification v1.0 (Normative)
- `params/example.dcp` / `example.json`: bundled example parameters
- `params/trained.dcp` / `trained.json`: externally trained parameters
- `test_vectors_trained.json`: test vectors for the trained parameters
- `external_encoder_decoder.npz`: external encoder/decoder for the
  benchmark
- `test_vectors.json`: test vectors for implementation matching (with
  state SHA256)
- `metrics.json`: measured values, activity, training history
- `server/`: GPU/server-class batched execution of many standard
  units (NumPy CPU measured, PyTorch/CUDA optional and unmeasured),
  minimal HTTP server, throughput benchmark — see
  [server/README.md](server/README.md)
- `chip/`: synthesizable Verilog RTL for one standard unit with
  reference test vectors (design only; no FPGA/ASIC validation) —
  see [chip/README.md](chip/README.md)
- `.github/workflows/ci.yml`: CI (tests and demo)

## Design policy

- Standardize the form; tailor the contents by order
- Finish computation deterministically in 1 tick; mark any added inference
  explicitly as an optional extension
- Align the computation format and the communication format on the same
  discrete complex symbol
- Scale by connecting multiple 256-element standard units
- State and output are structurally bounded by quantization
- Amplitude 0 can stop. Measure activity; make no claim about power

## License

Apache-2.0

## Proof
Machine-checked invariants of the arithmetic core are in [proof/](proof/README.md). Learning and accuracy are measured, not proved.




## Maintenance Status & Disclaimer

This repository is published **as-is for archival and reference purposes only**. It is not actively maintained and will not receive future updates.

- **Issues & Pull Requests:** Not accepted. Bug reports, feature requests, and PRs will not be reviewed or merged.
- **Provenance & Verification:** Code and documentation in this repository include AI-generated content. Real-world physical behavior and safety constraints have not been verified.
- **Liability:** Provided "AS IS" without warranty of any kind. Use, modify, and redistribute at your own risk. You are free to fork this repository and continue development independently.
- **License:** Apache License 2.0
