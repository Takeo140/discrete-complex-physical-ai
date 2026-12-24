"""Generate conformance test vectors for the bundled parameters.

Format (SPEC section 14.2): initial state, per-tick inputs, expected
outputs, per-tick state codes and their SHA256. Deterministic inputs.
"""
import hashlib
import json
from pathlib import Path

import random

from model import DiscreteComplexPhysicalAI, Symbol


def build_vectors(parameter_file="params/example.dcp", ticks=8, seed=7):
    root = Path(__file__).resolve().parent
    model = DiscreteComplexPhysicalAI.load(root / parameter_file)
    model.reset()
    rng = random.Random(seed)
    inputs_list, states, outputs_list, hashes = [], [], [], []
    for _ in range(ticks):
        codes = [rng.randrange(64) for _ in range(32)]
        codes = [int(c) if c & 0b11 else 0 for c in codes]
        outputs = model.step([Symbol.from_code(c) for c in codes])
        inputs_list.append(codes)
        states.append(model.state_codes)
        outputs_list.append([s.code for s in outputs])
        hashes.append(hashlib.sha256(bytes(model.state_codes)).hexdigest())
    return {
        "format": "discrete-complex-physical-ai-test-vectors",
        "version": 1,
        "spec": "DCP-SPEC-0.1",
        "parameter_file": parameter_file,
        "initial_state": [0] * 256,
        "inputs": inputs_list,
        "states_after_tick": states,
        "outputs_after_tick": outputs_list,
        "state_sha256_after_tick": hashes,
    }


def main():
    root = Path(__file__).resolve().parent
    vectors = build_vectors()
    (root / "test_vectors.json").write_text(
        json.dumps(vectors, indent=2) + "\n", encoding="utf-8")
    print("wrote test_vectors.json")


if __name__ == "__main__":
    main()
