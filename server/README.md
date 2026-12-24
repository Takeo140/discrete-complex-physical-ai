# GPU / server-class batched execution (prototype)

Many discrete-complex standard units updated in bulk, for the
large-scale arrangement profile ([../LARGE-PROFILE.md](../LARGE-PROFILE.md)).
The standard unit is unchanged: phase 16, amplitude 4, state 256,
fan-in 32, input/output 32 channels, 1-byte weights. Scaling is by
arrangement only — more units, same symbol, same integer arithmetic.

## What is here

- `batch.py` — `UnitArray`: N standard units ticking together.
  Parameters can be shared by all units (the large-profile shared
  case) or given per unit. Only connections with non-zero weight
  amplitude are processed; those contribute exactly zero in the
  reference implementation too, so results are unchanged.
- `app.py` — minimal HTTP/JSON server (stdlib only, no auth/TLS;
  bind to localhost or put it behind your own gateway).
- `benchmark.py` — throughput at scale classes P-M (64 units) and
  P-L (1,024 units), for the bundled example parameters and for a
  dense synthetic worst case (all 8,192 connections/unit active).
- `test_batch.py` — bit-exactness tests against `../model.py`.
- `benchmark_results.json` — measured results quoted below.

## Backends

- **NumPy (CPU)** — vectorized, bit-exact against the reference
  implementation, including delay connections, per-unit parameters,
  gain_shift, and quantizer phase-boundary ties (tests in
  `test_batch.py`).
- **PyTorch (optional)** — integer tensors on CPU or CUDA.
  `backend="auto"` selects PyTorch only when it is installed *and* a
  CUDA device is available; otherwise NumPy. Force it with
  `backend="torch"`, `device="cuda"` or `"cpu"`.

**No real-GPU measurement has been made.** The development
environment has no GPU and no PyTorch installed, so the PyTorch path
is untested there (its test is skipped without PyTorch) and every
number below is CPU/NumPy. Joules are not measured.

## Usage

```python
from model import Parameters
from server.batch import UnitArray

array = UnitArray(Parameters.load("params/example.dcp"),
                  num_units=1024)          # P-L scale class
outputs = array.step([0] * 32)             # broadcast input, 1 tick
outputs = array.step(inputs)               # inputs: (1024, 32) codes
print(array.state_codes.shape)             # (1024, 256)
print(array.last_activity)                 # activity proxy, not joules
```

Symbol codes are integers 0..63, `code = (phase << 2) | amplitude`.

HTTP server:

```bash
python -m server.app --units 64 --port 8765
curl localhost:8765/health
curl -X POST localhost:8765/step -H 'Content-Type: application/json' \
     -d '{"inputs": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}'
```

Endpoints: `GET /health`, `POST /reset`, `POST /step`, `POST /run`
(JSON; see `app.py` docstring).

Benchmark and tests:

```bash
python -m server.benchmark --units 64 1024 --output server/benchmark_results.json
python -m unittest server.test_batch -v
```

## Measured throughput (CPU/NumPy only)

Development environment, 2026-12-24: Linux x86_64, AMD EPYC 9D64
(shared vCPUs), Python 3.12, NumPy 1.26, no GPU, no PyTorch.
Fixed random inputs, state evolving, outputs not copied out
(`return_outputs=False`). Shared-CPU variance is significant;
treat these as order-of-magnitude prototype numbers.

| Parameters | Units (class) | Active conn./unit | Array ticks/s | Unit-ticks/s | ms/array-tick |
|---|---:|---:|---:|---:|---:|
| example.dcp | 64 (P-M) | 627 | 235 | 15,010 | 4.26 |
| example.dcp | 1,024 (P-L) | 627 | 13.3 | 13,621 | 75.2 |
| dense synthetic | 64 (P-M) | 8,192 | 48.6 | 3,113 | 20.6 |
| dense synthetic | 1,024 (P-L) | 8,192 | 2.37 | 2,432 | 421 |

Reading: on this shared CPU, a P-L array with the example parameters
ticks at roughly 13 Hz, and a fully dense P-L array at roughly
2.4 Hz. That is a server-side coordination/prediction rate
(large-profile Levels 2–3 territory), not a Level 0 local-control
rate; Level 0 belongs on chip/FPGA (see [../chip/README.md](../chip/README.md)).
A real GPU would change these numbers, but by how much is
**unmeasured** — the integer gather/segment-sum shape is GPU-friendly
in principle, nothing more is claimed.

## Limitations

- Prototype. No GPU measurement, no PyTorch test in the development
  environment, no joules measured.
- Predictive performance is unchanged from the single unit
  (RMSE 0.1141 vs persistence 0.0153 on synthetic systems; see
  [../README.md](../README.md)). Batching adds scale, not accuracy.
- The HTTP server is a minimal prototype: no authentication, no
  TLS, no rate limiting, single shared array state.
- Inter-unit communication, layering, parameter bundles, and
  operating modes from the large profile are specified in
  `../LARGE-PROFILE.md` but not implemented here; this code ticks
  independent units in bulk.
