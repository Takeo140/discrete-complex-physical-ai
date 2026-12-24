# Chip RTL: one standard unit (prototype)

Synthesizable Verilog-2001 for a single discrete-complex physical AI
standard unit (DCP-SPEC-0.1). The format is the fixed one, unchanged
at any scale:

| Item | Value |
|---|---:|
| Phase | 16 levels, 4 bits |
| Amplitude | 4 levels, 2 bits (including 0) |
| Symbol | 6 bits, `{phase, amplitude}` |
| State | 256 elements (current + previous + next banks) |
| Connections | 32 per element, 8,192 total |
| Input / output | 32 channels each |
| Weight | 1 byte (delay 1, amplitude 3, phase 4 bits) |
| Accumulator | signed 24-bit, saturating, no wraparound |
| Quantizer | integer dot products; no atan2, no square root |

This is a **design only**. Nothing has been manufactured, and no
FPGA, ASIC, timing-closure, or power validation has been done.

## Files

- `dcp_contrib.v` — one connection's contribution: I/Q table lookup
  (SPEC appendix A) times `symbol_amplitude * weight_amplitude`.
- `dcp_quantize.v` — integer quantizer: squared-magnitude amplitude
  thresholds `(128, 384, 640) << gain_shift`, nearest phase by dot
  product, phase-boundary ties round toward the increasing phase
  number including the 15 → 0 wrap.
- `dcp_unit.v` — the standard unit: parameter memories, state banks,
  input map, recurrent update, output map, tick FSM.
- `tb_dcp_unit.v` — testbench against reference vectors.
- `gen_vectors.py` — regenerates `vectors/` from `../model.py`.
- `vectors/` — parameter payload, initial state, 4 ticks of inputs,
  expected outputs, expected final state (with SHA256 in
  `vectors.json`).
- `Makefile` — `make test` (needs Icarus Verilog), `make vectors`.

## Architecture

Sequential prototype: **one connection per clock**.

```
reset clear (768) -> clear accumulators (256) -> input map (32)
-> compute (256 targets x 32 connections) -> output map (32)
```

One tick is **8,512 clocks**. Purely as arithmetic, *if* a given
FPGA/ASIC implementation closed timing at 100 MHz, that would be
85.1 µs/tick, about 11,700 ticks/s per unit. That clock rate is
**not measured or verified**; it is an illustration of the cycle
count, not a performance claim. Parallel lanes (several
targets/connections per clock) can cut the cycle count without
changing the format, at area cost; that optimization is not done
here.

Memories, as coded: parameter store 16,512 bytes (sources 8 KB,
weights 8 KB, maps 128 bytes), state 3 × 256 × 6 bits, accumulators
256 × 2 × 24 bits. Asynchronous reads are used for state/accumulator
arrays, so synthesis will map them to registers/distributed RAM
rather than block RAM unless restructured. No resource utilization
numbers are claimed; none have been measured.

## Interface (`dcp_unit`)

- `clk`, `rst_n` (synchronous, active low; reset clears state banks,
  ~768 clocks, `busy` high meanwhile)
- `start` (pulse while idle), `busy`, `done` (1-clock pulse),
  `tick_cycles` (clocks used by the last tick)
- `gain_shift[2:0]`, sampled at `start`
- `in_symbols[191:0]`, `out_symbols[191:0]` — 32 channels × 6 bits,
  channel `c` at bits `[c*6 +: 6]`
- Parameter load (idle only): `param_we`, `param_addr[14:0]`,
  `param_data[7:0]`, payload byte order of the `.dcp` file:
  sources `0..8191`, weights `8192..16383`,
  input map `16384..16447`, output map `16448..16511`
- State load/read (idle only, test/shadow extension): `state_we`,
  `state_load_prev`, `state_addr`, `state_data`, `state_rd_addr`,
  `state_rd_data`

## Verification status

- Test vectors are generated from the bit-exact reference
  implementation (`../model.py`) with the bundled example parameters
  (`gain_shift=3`), 4 ticks, checking every output symbol and the
  full final state.
- **The testbench has not been run in the development environment**:
  no Verilog simulator (iverilog/verilator) is installed there. The
  three RTL files were syntax-parsed with PyVerilog, and the FSM
  sequencing (bank rotation, cycle count, vector expectations) was
  mirrored in Python and matched the vectors, but that is not a
  substitute for RTL simulation. Run `make test` where Icarus
  Verilog is available; a PASS there is the real check.
- No synthesis, place-and-route, timing, power, FPGA, or ASIC
  results exist. Joules are not measured anywhere in this project;
  amplitude-0 skipping/clock gating is a design possibility, not a
  measured saving.

## Intended use

Level 0 local control in the large-scale profile
([../LARGE-PROFILE.md](../LARGE-PROFILE.md)): the unit that must keep
running if every GPU and upper layer stops. Server/GPU-class bulk
execution of many units is in [../server/README.md](../server/README.md).
Manufacturing a chip is out of scope here.
