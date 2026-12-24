"""Bit-exactness tests: batched array vs the reference implementation."""

import copy
import json
import sys
import threading
import unittest
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from make_example_params import build_example_parameters, demo_inputs, initial_state
from model import DiscreteComplexPhysicalAI, Parameters, quantize_vector
from server.app import make_server
from server.batch import UnitArray

ROOT = Path(__file__).resolve().parent.parent


def canonical(rng, shape):
    codes = rng.integers(0, 64, size=shape).astype(np.uint8)
    return np.where(codes & 0b11, codes, 0).astype(np.uint8)


class BatchTests(unittest.TestCase):
    def check_against_reference(self, params_list, shared_params=None, ticks=16):
        units = len(params_list)
        if shared_params is not None:
            array = UnitArray(shared_params, num_units=units, backend="numpy")
        else:
            array = UnitArray(params_list, backend="numpy")
        references = [DiscreteComplexPhysicalAI(p) for p in params_list]
        rng = np.random.default_rng(7)
        initial = canonical(rng, (units, 256))
        array.reset(initial)
        for unit, reference in enumerate(references):
            reference.reset(initial[unit].tolist())
        for _ in range(ticks):
            inputs = canonical(rng, (units, 32))
            outputs = array.step(inputs)
            for unit, reference in enumerate(references):
                expected = reference.step(inputs[unit].tolist())
                self.assertEqual(
                    outputs[unit].tolist(), [symbol.code for symbol in expected]
                )
                self.assertEqual(
                    array.state_codes[unit].tolist(), reference.state_codes
                )

    def test_shared_example_params_bit_exact(self):
        params = Parameters.load(ROOT / "params" / "example.dcp")
        self.check_against_reference([params] * 4, shared_params=params)

    def test_delay_connections_bit_exact(self):
        # Hand-made local-coupling parameters include delay=1 connections.
        params = build_example_parameters()
        self.check_against_reference([params] * 3, shared_params=params)

    def test_distinct_params_bit_exact(self):
        base = build_example_parameters()
        variants = []
        for gain in (0, 3, 5):
            params = copy.deepcopy(base)
            params.gain_shift = gain
            params.validate()
            variants.append(params)
        self.check_against_reference(variants)

    def test_broadcast_input_and_demo(self):
        params = Parameters.load(ROOT / "params" / "example.dcp")
        array = UnitArray(params, num_units=2, backend="numpy")
        reference = DiscreteComplexPhysicalAI(params)
        array.reset(initial_state())
        reference.reset(initial_state())
        for tick in range(8):
            outputs = array.step(demo_inputs(tick))
            expected = [s.code for s in reference.step(demo_inputs(tick))]
            self.assertEqual(outputs[0].tolist(), expected)
            self.assertEqual(outputs[1].tolist(), expected)

    def test_quantizer_matches_reference(self):
        array = UnitArray(Parameters.empty(), num_units=1, backend="numpy")
        rng = np.random.default_rng(3)
        acc = rng.integers(-200000, 200000, size=(1, 256, 2))
        for gain in range(8):
            array.gain_shift = np.array([gain])
            codes = array._quantize_numpy(acc.copy())[0]
            expected = [
                quantize_vector(int(i), int(q), gain).code for i, q in acc[0]
            ]
            self.assertEqual(codes.tolist(), expected)
        for i_val, q_val in [(392, 76), (392, -76), (0, 768), (127, 0), (128, 0)]:
            acc = np.zeros((1, 256, 2), dtype=np.int64)
            acc[0, 0] = [i_val, q_val]
            array.gain_shift = np.array([0])
            self.assertEqual(
                int(array._quantize_numpy(acc)[0, 0]),
                quantize_vector(i_val, q_val).code,
            )

    def test_http_server(self):
        params = Parameters.load(ROOT / "params" / "example.dcp")
        array = UnitArray(params, num_units=2, backend="numpy")
        server = make_server("127.0.0.1", 0, array)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as resp:
                health = json.load(resp)
            self.assertEqual(health["units"], 2)
            body = json.dumps({"inputs": demo_inputs(0)}).encode()
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/step",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request) as resp:
                result = json.load(resp)
            reference = DiscreteComplexPhysicalAI(params)
            expected = [s.code for s in reference.step(demo_inputs(0))]
            self.assertEqual(result["outputs"][0], expected)
        finally:
            server.shutdown()
            server.server_close()

    def test_torch_backend_if_available(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch not installed in this environment")
        params = build_example_parameters()
        array = UnitArray(params, num_units=3, backend="torch", device="cpu")
        reference = DiscreteComplexPhysicalAI(params)
        rng = np.random.default_rng(11)
        initial = canonical(rng, (256,))
        array.reset(initial)
        reference.reset(initial.tolist())
        for _ in range(8):
            inputs = canonical(rng, (32,))
            outputs = array.step(inputs)
            expected = [s.code for s in reference.step(inputs.tolist())]
            self.assertEqual(outputs[0].tolist(), expected)
            self.assertEqual(array.state_codes[0].tolist(), reference.state_codes)


if __name__ == "__main__":
    unittest.main()
