# Model Card — Discrete Complex Physical AI

Open weights for a prototype discrete-complex linear-algebra physical AI
standard cell. No quantum hardware is used: deterministic integer
computation on classical hardware.

- Code and specification: https://github.com/Takeo140/discrete-complex-physical-ai
- Hugging Face: https://huggingface.co/Takeo140/discrete-complex-physical-ai
- Paper: https://doi.org/10.5281/zenodo.25588531
- License: Apache-2.0

## Standard cell

Phase 16 (4 bits), amplitude 4 (2 bits, including 0), state 256,
fan-in 32, input/output 32 channels, weight 1 byte
(delay 1 / amplitude 3 / phase 4), parameters 16,532 bytes.
Inference is pure integer: IQ table lookup, integer addition, and
fixed-point tangent-threshold phase quantization (`quantize_vector_int`).
No floating point, atan2, or division at inference time.

## Weights

- `params/example.dcp` / `example.json`: bundled example parameters
- `params/trained.dcp` / `trained.json`: externally trained parameters
- `test_vectors.json` / `test_vectors_trained.json`: conformance vectors

## Measured performance

Trained model, held-out coupled-wave test, pure-integer inference:
exact symbol 60.8%, exact phase 69.5%, within one phase step 99.9%,
angle error 6.87 degrees, amplitude MAE 0.126. Active connections 41,
CRC32 0x31a99715. C99 inference (dcp_inference.h) measured about
1.0 us/tick for the trained model in the reference environment.

Synthetic physical-system benchmark (five systems: pendulum,
damped oscillator, projectile with drag, orbit, Lorenz-63):
integer model normalized RMSE 0.1140 (1 tick; 2 / 4 / 8 ticks
0.1146 / 0.1144 / 0.1145, no improvement) vs persistence 0.0153 —
prototype stage, does not reach persistence. Effective
connections 262.8/tick, active elements 36.6/256
(amplitude 0 = 85.7%), mean amplitude level 0.188, differential
frame (optional extension) mean 29.3 bytes. Joules unmeasured;
no real sensor, robot, FPGA, chip, or GPU validation.
Boundedness is not a stability proof.

## Intended use

Learning and large-scale search on GPU; field inference as a 16KB
pure-integer edge unit (microcontroller / CPU / FPGA). Data-center
use is many standard units in parallel under the same format.

## Verification

```bash
python verify.py params/example.dcp --vectors test_vectors.json
python verify.py params/trained.dcp --vectors test_vectors_trained.json
python -m unittest test_model -v
```
