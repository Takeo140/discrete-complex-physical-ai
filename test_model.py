import tempfile
import unittest
from pathlib import Path

from make_example_params import build_example_parameters, demo_inputs, initial_state
from model import (
    DiscreteComplexPhysicalAI,
    Parameters,
    Symbol,
    decode_weight,
    encode_weight,
    pack_diff_frame,
    pack_state,
    pack_state_frame,
    quantize_vector,
    unpack_diff_frame,
    unpack_state,
    unpack_state_frame,
)
from quantize import quantize_matrix


class ModelTests(unittest.TestCase):
    def test_symbol_and_weight_encoding(self):
        self.assertEqual(Symbol(15, 3).code, 63)
        self.assertEqual(Symbol.from_code(63), Symbol(15, 3))
        weight = encode_weight(9, 5, 1)
        self.assertEqual(decode_weight(weight), (9, 5, 1))

    def test_quantizer(self):
        # SPEC 8.4 thresholds (128, 384, 640) << gain_shift on magnitude.
        self.assertEqual(quantize_vector(0, 0), Symbol(0, 0))
        self.assertEqual(quantize_vector(127, 0), Symbol(0, 0))
        self.assertEqual(quantize_vector(128, 0), Symbol(0, 1))
        self.assertEqual(quantize_vector(383, 0), Symbol(0, 1))
        self.assertEqual(quantize_vector(384, 0), Symbol(0, 2))
        self.assertEqual(quantize_vector(639, 0), Symbol(0, 2))
        self.assertEqual(quantize_vector(640, 0), Symbol(0, 3))
        self.assertEqual(Symbol(9, 0), Symbol(0, 0))  # canonical zero
        self.assertEqual(quantize_vector(0, 768), Symbol(4, 3))
        # Phase boundary rounds toward increasing phase number.
        self.assertEqual(quantize_vector(392, 76), Symbol(1, 2))
        self.assertEqual(quantize_vector(392, -76), Symbol(0, 2))
        # gain_shift scales thresholds.
        self.assertEqual(quantize_vector(256, 0, gain_shift=1), Symbol(0, 1))

    def test_parameter_round_trip(self):
        parameters = build_example_parameters()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.dcp"
            parameters.save(path)
            loaded = Parameters.load(path)
        self.assertEqual(loaded.sources, parameters.sources)
        self.assertEqual(loaded.weights, parameters.weights)
        self.assertEqual(loaded.input_map, parameters.input_map)
        self.assertEqual(loaded.output_map, parameters.output_map)
        self.assertEqual(loaded.gain_shift, parameters.gain_shift)

    def test_step_is_deterministic(self):
        parameters = build_example_parameters()
        first = DiscreteComplexPhysicalAI(parameters)
        second = DiscreteComplexPhysicalAI(parameters)
        first.reset(initial_state())
        second.reset(initial_state())
        for tick in range(8):
            self.assertEqual(first.step(demo_inputs(tick)), second.step(demo_inputs(tick)))
            self.assertEqual(first.state_codes, second.state_codes)

    def test_state_packing_and_frame(self):
        state = [Symbol(index % 16, index % 4) for index in range(256)]
        packed = pack_state(state)
        self.assertEqual(len(packed), 192)
        self.assertEqual(unpack_state(packed), state)
        frame = pack_state_frame(state, sequence=7, timestamp_ms=123456)
        sequence, timestamp, unpacked = unpack_state_frame(frame)
        self.assertEqual(sequence, 7)
        self.assertEqual(timestamp, 123456)
        self.assertEqual(unpacked, state)

    def test_diff_frame_crc(self):
        prev = [Symbol(index % 16, index % 4) for index in range(256)]
        state = list(prev)
        state[3] = Symbol(5, 2)
        state[200] = Symbol(0, 0)
        frame = pack_diff_frame(prev, state, timestamp=12345)
        timestamp, decoded = unpack_diff_frame(frame, prev)
        self.assertEqual(timestamp, 12345)
        self.assertEqual(decoded, state)
        bad = bytearray(frame)
        bad[12] ^= 0x01
        with self.assertRaises(ValueError):
            unpack_diff_frame(bytes(bad), prev)

    def test_test_vectors_and_multitick(self):
        import json
        root = Path(__file__).resolve().parent
        vectors = json.loads((root / "test_vectors.json").read_text())
        model = DiscreteComplexPhysicalAI.load(root / vectors["parameter_file"])
        model.reset(vectors["initial_state"])
        import hashlib
        for inputs, expected_state, expected_out, expected_hash in zip(
                vectors["inputs"], vectors["states_after_tick"],
                vectors["outputs_after_tick"],
                vectors["state_sha256_after_tick"]):
            outputs = model.step([Symbol.from_code(c) for c in inputs])
            self.assertEqual(model.state_codes, expected_state)
            self.assertEqual([s.code for s in outputs], expected_out)
            self.assertEqual(
                hashlib.sha256(bytes(model.state_codes)).hexdigest(),
                expected_hash)
        # Multi-tick extension: K=1 equals base step; state stays bounded.
        model.reset()
        inputs = [Symbol.from_code(c) for c in vectors["inputs"][0]]
        out1 = model.step_multi(inputs, ticks=1)
        state1 = model.state_codes
        model.reset()
        self.assertEqual(model.step(inputs), out1)
        self.assertEqual(model.state_codes, state1)
        for _ in range(200):
            model.step_multi(inputs, ticks=4)
            self.assertTrue(all(s.amplitude <= 3 for s in model.state))

    def test_activity_and_delay_bit_rejection(self):
        parameters = build_example_parameters()
        model = DiscreteComplexPhysicalAI(parameters)
        model.reset(initial_state())
        model.step(demo_inputs(0))
        activity = model.last_activity
        self.assertLessEqual(activity["effective_connections"], 8192 + 32)
        self.assertGreaterEqual(activity["active_elements"], 0)
        self.assertIn("diff_frame_bytes", activity)
        # Version 1: input/output map delay bit must be 0.
        bad = build_example_parameters()
        bad.input_map = [(0, encode_weight(0, 1, 1))] + list(bad.input_map[1:])
        with self.assertRaises(ValueError):
            bad.validate()

    def test_quantize_matrix(self):
        matrix = [[complex(1, 0), complex(0, 0.5), complex(-0.25, 0)]]
        sources, weights = quantize_matrix(matrix, fan_in=2, max_amplitude=1.0)
        self.assertEqual(sources, [[0, 1]])
        self.assertEqual(decode_weight(weights[0][0]), (0, 7, 0))
        self.assertEqual(decode_weight(weights[0][1]), (4, 4, 0))


if __name__ == "__main__":
    unittest.main()
