"""Generate RTL test vectors from the bit-exact reference implementation.

Writes into chip/vectors/:
  params.hex            16,512 payload bytes, one hex byte per line
  initial_state.hex     256 symbol codes
  inputs.hex            TICKS lines x 192-bit packed input symbols
  expected_outputs.hex  TICKS lines x 192-bit packed output symbols
  expected_state.hex    256 symbol codes after the last tick
  vectors.json          metadata (gain_shift, ticks, state SHA256)

Packing: channel c occupies bits [c*6 +: 6] of the 192-bit word.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from make_example_params import demo_inputs, initial_state
from model import DiscreteComplexPhysicalAI, Parameters

TICKS = 4


def pack192(codes) -> str:
    value = 0
    for channel, code in enumerate(codes):
        value |= int(code) << (channel * 6)
    return f"{value:048x}"


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out = Path(__file__).resolve().parent / "vectors"
    out.mkdir(exist_ok=True)

    params = Parameters.load(root / "params" / "example.dcp")
    payload = params.payload()
    assert len(payload) == 16512
    (out / "params.hex").write_text(
        "".join(f"{byte:02x}\n" for byte in payload)
    )

    initial = initial_state()
    (out / "initial_state.hex").write_text(
        "".join(f"{code:02x}\n" for code in initial)
    )

    model = DiscreteComplexPhysicalAI(params)
    model.reset(initial)
    input_lines, output_lines = [], []
    for tick in range(TICKS):
        inputs = demo_inputs(tick)
        outputs = model.step(inputs)
        input_lines.append(pack192(inputs))
        output_lines.append(pack192([symbol.code for symbol in outputs]))
    (out / "inputs.hex").write_text("\n".join(input_lines) + "\n")
    (out / "expected_outputs.hex").write_text("\n".join(output_lines) + "\n")
    (out / "expected_state.hex").write_text(
        "".join(f"{code:02x}\n" for code in model.state_codes)
    )
    metadata = {
        "parameter_file": "params/example.dcp",
        "gain_shift": params.gain_shift,
        "ticks": TICKS,
        "initial_state": "make_example_params.initial_state()",
        "inputs": "make_example_params.demo_inputs(tick)",
        "final_state_sha256": hashlib.sha256(
            bytes(model.state_codes)
        ).hexdigest(),
        "note": "generated from model.py reference implementation",
    }
    (out / "vectors.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"wrote vectors to {out} (gain_shift={params.gain_shift}, ticks={TICKS})")


if __name__ == "__main__":
    main()
