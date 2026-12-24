"""Reference implementation of a discrete complex physical AI model.

Discrete-complex linear-algebra AI, also describable as discrete quantum
computation AI: discrete complex states, phase rotations, and quantization
executed on classical hardware. No quantum hardware is used.

Specification summary:
- 16 phases (4 bits) and 4 amplitudes (2 bits) per symbol
- 256 state elements, 32 recurrent connections per element
- 32 input channels and 32 output channels
- one-byte weights: delay (1 bit), amplitude (3 bits), phase (4 bits)
- integer arithmetic only in the recurrent update
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple, Union

__version__ = "0.1.0"

PHASES = 16
AMPLITUDES = 4
STATE_SIZE = 256
FAN_IN = 32
INPUT_CHANNELS = 32
OUTPUT_CHANNELS = 32
UNIT_SCALE = 256
AMP_THRESHOLDS = (128, 384, 640)
MAGIC = b"DCP1"
FORMAT_VERSION = 1
HEADER = struct.Struct("<4sBHBBBBBII")
FRAME_HEADER = struct.Struct("<2sBHIH")
FRAME_MAGIC = b"DP"

# Fixed integer tables (no floating point in the tick path).
UNIT_VECTORS = (
    (256, 0), (237, 98), (181, 181), (98, 237),
    (0, 256), (-98, 237), (-181, 181), (-237, 98),
    (-256, 0), (-237, -98), (-181, -181), (-98, -237),
    (0, -256), (98, -237), (181, -181), (237, -98),
)
# Symbol amplitude centres in units of 1/256; level 0 is exact silence.
STATE_AMP_CENTERS = (0, 64, 128, 192)
# Weight amplitude is an integer level 0..7 (DCP-SPEC-0.1 section 8.3):
# contribution magnitude = symbol_amplitude * weight_amplitude, times the
# unit vector (magnitude 256). Input-map weights use the same levels.
WEIGHT_AMP_VALUES = (0, 1, 2, 3, 4, 5, 6, 7)
INPUT_GAIN_VALUES = WEIGHT_AMP_VALUES
# SYMBOL_IQ[amplitude][phase] = (I, Q) in units of 1/256.
SYMBOL_IQ = tuple(
    tuple(
        (0, 0) if amp == 0 else
        ((STATE_AMP_CENTERS[amp] * UNIT_VECTORS[phase][0]) >> 8,
         (STATE_AMP_CENTERS[amp] * UNIT_VECTORS[phase][1]) >> 8)
        for phase in range(PHASES)
    )
    for amp in range(AMPLITUDES)
)
# Accumulator: at least signed 20-bit, signed 24-bit recommended
# (DCP-SPEC-0.1 section 8.3). No wraparound; saturate instead.
# Exact reachable magnitude is below 2^19, so saturation never triggers
# for conforming parameters.
ACC_LIMIT = (1 << 23) - 1

SymbolLike = Union[int, "Symbol"]


def _check_int(name: str, value: int, low: int, high: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")


@dataclass(frozen=True)
class Symbol:
    """A discrete complex symbol: 4-bit phase and 2-bit amplitude."""

    phase: int = 0
    amplitude: int = 0

    def __post_init__(self) -> None:
        _check_int("phase", self.phase, 0, PHASES - 1)
        _check_int("amplitude", self.amplitude, 0, AMPLITUDES - 1)
        if self.amplitude == 0 and self.phase != 0:
            object.__setattr__(self, "phase", 0)  # canonical zero

    @property
    def code(self) -> int:
        return (self.phase << 2) | self.amplitude

    @classmethod
    def from_code(cls, code: int) -> "Symbol":
        _check_int("symbol code", code, 0, 63)
        return cls(phase=code >> 2, amplitude=code & 0b11)

    def rotated(self, phase_delta: int) -> "Symbol":
        return Symbol((self.phase + phase_delta) % PHASES, self.amplitude)


def encode_symbol(phase: int, amplitude: int) -> int:
    return Symbol(phase, amplitude).code


def decode_symbol(code: int) -> Symbol:
    return Symbol.from_code(code)


def encode_weight(phase: int, amplitude: int, delay: int = 0) -> int:
    """Encode a one-byte weight.

    Bit layout: delay[7], amplitude[6:4], phase[3:0].
    Amplitude zero disconnects the connection.
    """

    _check_int("weight phase", phase, 0, 15)
    _check_int("weight amplitude", amplitude, 0, 7)
    _check_int("weight delay", delay, 0, 1)
    return (delay << 7) | (amplitude << 4) | phase


def decode_weight(weight: int) -> Tuple[int, int, int]:
    """Return (phase, amplitude, delay)."""

    _check_int("weight", weight, 0, 255)
    return weight & 0x0F, (weight >> 4) & 0x07, (weight >> 7) & 0x01


def quantize_vector(i_value: int, q_value: int, gain_shift: int = 0) -> Symbol:
    """Quantize an integer I/Q accumulator to a 6-bit symbol.

    Integer arithmetic only (no atan2, no square root): amplitude by
    squared magnitude against thresholds (128, 384, 640) << gain_shift;
    phase is the nearest of 16 phases by integer dot product, and exactly
    on a phase boundary it rounds toward the increasing phase number
    (DCP-SPEC-0.1 section 8.4), including the 15 -> 0 boundary.
    """
    _check_int("gain_shift", gain_shift, 0, 7)
    i_value = max(-ACC_LIMIT - 1, min(ACC_LIMIT, int(i_value)))
    q_value = max(-ACC_LIMIT - 1, min(ACC_LIMIT, int(q_value)))
    magnitude_sq = i_value * i_value + q_value * q_value
    thresholds = tuple(value << gain_shift for value in AMP_THRESHOLDS)
    if magnitude_sq < thresholds[0] * thresholds[0]:
        return Symbol(0, 0)
    if magnitude_sq < thresholds[1] * thresholds[1]:
        amplitude = 1
    elif magnitude_sq < thresholds[2] * thresholds[2]:
        amplitude = 2
    else:
        amplitude = 3
    dots = [i_value * unit_i + q_value * unit_q for unit_i, unit_q in UNIT_VECTORS]
    best_dot = max(dots)
    tied = [phase for phase, dot in enumerate(dots) if dot == best_dot]
    if len(tied) == 1:
        phase = tied[0]
    elif 15 in tied and 0 in tied:
        phase = 0  # boundary rounds toward increasing phase number (wrap)
    else:
        phase = max(tied)
    return Symbol(phase, amplitude)


def _normalize_codes(values: Iterable[SymbolLike], expected: int, name: str) -> List[int]:
    items = list(values)
    if len(items) != expected:
        raise ValueError(f"{name} must contain {expected} symbols")
    codes: List[int] = []
    for item in items:
        if isinstance(item, Symbol):
            codes.append(item.code)
        else:
            codes.append(Symbol.from_code(item).code)
    return codes


@dataclass
class Parameters:
    """Order parameters for one standard chip unit."""

    sources: List[List[int]]
    weights: List[List[int]]
    input_map: List[Tuple[int, int]]
    output_map: List[Tuple[int, int]]
    gain_shift: int = 0
    state_size: int = STATE_SIZE
    fan_in: int = FAN_IN
    input_channels: int = INPUT_CHANNELS
    output_channels: int = OUTPUT_CHANNELS

    def __post_init__(self) -> None:
        self.input_map = [tuple(item) for item in self.input_map]
        self.output_map = [tuple(item) for item in self.output_map]
        self.validate()

    @classmethod
    def empty(cls) -> "Parameters":
        return cls(
            sources=[[index] * FAN_IN for index in range(STATE_SIZE)],
            weights=[[0] * FAN_IN for _ in range(STATE_SIZE)],
            input_map=[(index, 0) for index in range(INPUT_CHANNELS)],
            output_map=[(index, 0) for index in range(OUTPUT_CHANNELS)],
        )

    def validate(self) -> None:
        if (self.state_size, self.fan_in, self.input_channels, self.output_channels) != (
            STATE_SIZE,
            FAN_IN,
            INPUT_CHANNELS,
            OUTPUT_CHANNELS,
        ):
            raise ValueError("this reference implementation uses the fixed 256/32/32/32 format")
        _check_int("gain_shift", self.gain_shift, 0, 7)
        if len(self.sources) != self.state_size or len(self.weights) != self.state_size:
            raise ValueError("sources and weights must have one row per state element")
        for row in self.sources:
            if len(row) != self.fan_in:
                raise ValueError("each source row must contain fan_in entries")
            for source in row:
                _check_int("source", source, 0, self.state_size - 1)
        for row in self.weights:
            if len(row) != self.fan_in:
                raise ValueError("each weight row must contain fan_in entries")
            for weight in row:
                _check_int("weight", weight, 0, 255)
        if len(self.input_map) != self.input_channels:
            raise ValueError("input_map must have one entry per input channel")
        if len(self.output_map) != self.output_channels:
            raise ValueError("output_map must have one entry per output channel")
        for target, weight in self.input_map:
            _check_int("input target", target, 0, self.state_size - 1)
            _check_int("input weight", weight, 0, 255)
            if weight & 0x80:
                raise ValueError("Version 1 input-map weight delay bit must be 0")
        for source, weight in self.output_map:
            _check_int("output source", source, 0, self.state_size - 1)
            _check_int("output weight", weight, 0, 255)
            if weight & 0x80:
                raise ValueError("Version 1 output-map weight delay bit must be 0")

    def payload(self) -> bytes:
        data = bytearray()
        for row in self.sources:
            data.extend(row)
        for row in self.weights:
            data.extend(row)
        for target, weight in self.input_map:
            data.extend((target, weight))
        for source, weight in self.output_map:
            data.extend((source, weight))
        return bytes(data)

    def save(self, path: Union[str, Path]) -> None:
        payload = self.payload()
        header = HEADER.pack(
            MAGIC,
            FORMAT_VERSION,
            self.state_size,
            self.fan_in,
            self.input_channels,
            self.output_channels,
            self.gain_shift,
            0,
            len(payload),
            zlib.crc32(payload) & 0xFFFFFFFF,
        )
        Path(path).write_bytes(header + payload)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Parameters":
        data = Path(path).read_bytes()
        if len(data) < HEADER.size:
            raise ValueError("parameter file is too short")
        (
            magic,
            version,
            state_size,
            fan_in,
            input_channels,
            output_channels,
            gain_shift,
            _reserved,
            payload_len,
            crc,
        ) = HEADER.unpack_from(data)
        if magic != MAGIC:
            raise ValueError("invalid parameter magic")
        if version != FORMAT_VERSION:
            raise ValueError(f"unsupported parameter version: {version}")
        payload = data[HEADER.size :]
        if len(payload) != payload_len:
            raise ValueError("parameter payload length mismatch")
        if zlib.crc32(payload) & 0xFFFFFFFF != crc:
            raise ValueError("parameter CRC mismatch")
        expected = state_size * fan_in * 2 + (input_channels + output_channels) * 2
        if payload_len != expected:
            raise ValueError("parameter payload has an unexpected size")

        offset = 0
        sources: List[List[int]] = []
        for _ in range(state_size):
            sources.append(list(payload[offset : offset + fan_in]))
            offset += fan_in
        weights: List[List[int]] = []
        for _ in range(state_size):
            weights.append(list(payload[offset : offset + fan_in]))
            offset += fan_in
        input_map: List[Tuple[int, int]] = []
        for _ in range(input_channels):
            input_map.append((payload[offset], payload[offset + 1]))
            offset += 2
        output_map: List[Tuple[int, int]] = []
        for _ in range(output_channels):
            output_map.append((payload[offset], payload[offset + 1]))
            offset += 2
        return cls(
            sources=sources,
            weights=weights,
            input_map=input_map,
            output_map=output_map,
            gain_shift=gain_shift,
            state_size=state_size,
            fan_in=fan_in,
            input_channels=input_channels,
            output_channels=output_channels,
        )

    def to_dict(self) -> dict:
        return {
            "format": "discrete-complex-physical-ai",
            "version": FORMAT_VERSION,
            "state_size": self.state_size,
            "fan_in": self.fan_in,
            "input_channels": self.input_channels,
            "output_channels": self.output_channels,
            "gain_shift": self.gain_shift,
            "sources": self.sources,
            "weights": self.weights,
            "input_map": [list(item) for item in self.input_map],
            "output_map": [list(item) for item in self.output_map],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Parameters":
        return cls(
            sources=[list(row) for row in data["sources"]],
            weights=[list(row) for row in data["weights"]],
            input_map=[tuple(item) for item in data["input_map"]],
            output_map=[tuple(item) for item in data["output_map"]],
            gain_shift=int(data.get("gain_shift", 0)),
            state_size=int(data.get("state_size", STATE_SIZE)),
            fan_in=int(data.get("fan_in", FAN_IN)),
            input_channels=int(data.get("input_channels", INPUT_CHANNELS)),
            output_channels=int(data.get("output_channels", OUTPUT_CHANNELS)),
        )

    def save_json(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "Parameters":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class DiscreteComplexPhysicalAI:
    """Bit-exact reference model for inference.

    Learning is performed outside this model. The resulting order
    parameters are loaded into a standard unit and executed tick by tick.
    """

    def __init__(self, parameters: Parameters | None = None) -> None:
        self.parameters = parameters if parameters is not None else Parameters.empty()
        self.parameters.validate()
        self._connections = []
        for row_sources, row_weights in zip(self.parameters.sources, self.parameters.weights):
            row = []
            for source, weight in zip(row_sources, row_weights):
                phase, amplitude, delay = decode_weight(weight)
                row.append((source, phase, amplitude, delay))
            self._connections.append(tuple(row))
        self._inputs_by_target: List[List[Tuple[int, int, int]]] = [
            [] for _ in range(self.parameters.state_size)
        ]
        for channel, (target, weight) in enumerate(self.parameters.input_map):
            phase, amplitude, _delay = decode_weight(weight)
            if amplitude:
                self._inputs_by_target[target].append((channel, phase, amplitude))
        self._outputs = []
        for source, weight in self.parameters.output_map:
            phase, amplitude, _delay = decode_weight(weight)
            self._outputs.append((source, phase, amplitude))
        self.last_activity = {}
        self.reset()

    @classmethod
    def load(cls, path: Union[str, Path]) -> "DiscreteComplexPhysicalAI":
        return cls(Parameters.load(path))

    def save(self, path: Union[str, Path]) -> None:
        self.parameters.save(path)

    def reset(self, initial_state: Iterable[SymbolLike] | None = None) -> None:
        if initial_state is None:
            self._state = [0] * self.parameters.state_size
        else:
            self._state = _normalize_codes(
                initial_state, self.parameters.state_size, "initial_state"
            )
        self._previous = list(self._state)

    def set_state(self, state: Iterable[SymbolLike]) -> None:
        self.reset(state)

    @property
    def state(self) -> List[Symbol]:
        return [Symbol.from_code(code) for code in self._state]

    @property
    def state_codes(self) -> List[int]:
        return list(self._state)

    def step(self, inputs: Iterable[SymbolLike] | None = None) -> List[Symbol]:
        if inputs is None:
            input_codes = [0] * self.parameters.input_channels
        else:
            input_codes = _normalize_codes(
                inputs, self.parameters.input_channels, "inputs"
            )

        current = self._state
        previous = self._previous
        new_state: List[int] = []
        # Activity proxy for power (joules are not measured): connections
        # with weight amplitude 0 or source amplitude 0 contribute exactly
        # zero and can be skipped / clock-gated in hardware.
        effective_recurrent = 0
        effective_input = 0

        for target, connections in enumerate(self._connections):
            acc_i = 0
            acc_q = 0
            for source, weight_phase, weight_amp, delay in connections:
                if weight_amp == 0:
                    continue
                code = (previous if delay else current)[source]
                symbol_amp = code & 0b11
                if symbol_amp == 0:
                    continue
                effective_recurrent += 1
                phase = ((code >> 2) + weight_phase) & 0x0F
                unit_i, unit_q = UNIT_VECTORS[phase]
                magnitude = symbol_amp * weight_amp
                acc_i += unit_i * magnitude
                acc_q += unit_q * magnitude

            for channel, weight_phase, weight_amp in self._inputs_by_target[target]:
                code = input_codes[channel]
                symbol_amp = code & 0b11
                if symbol_amp == 0:
                    continue
                effective_input += 1
                phase = ((code >> 2) + weight_phase) & 0x0F
                unit_i, unit_q = UNIT_VECTORS[phase]
                magnitude = symbol_amp * weight_amp
                acc_i += unit_i * magnitude
                acc_q += unit_q * magnitude

            new_state.append(
                quantize_vector(acc_i, acc_q, self.parameters.gain_shift).code
            )

        self._previous = current
        self._state = new_state
        active = sum(1 for code in new_state if code & 0b11)
        changed = sum(1 for old, new in zip(current, new_state) if old != new)
        self.last_activity = {
            "effective_recurrent_connections": effective_recurrent,
            "effective_input_connections": effective_input,
            "effective_connections": effective_recurrent + effective_input,
            "nominal_connections": STATE_SIZE * FAN_IN,
            "active_elements": active,
            "zero_amplitude_fraction": 1.0 - active / STATE_SIZE,
            "mean_amplitude_level": sum(code & 0b11 for code in new_state) / STATE_SIZE,
            "changed_elements": changed,
            "diff_frame_bytes": 12 + 2 * changed,
            "table_lookups": effective_recurrent + effective_input,
            "integer_adds_approx": 2 * (effective_recurrent + effective_input) + STATE_SIZE,
        }

        outputs: List[Symbol] = []
        for source, weight_phase, weight_amp in self._outputs:
            code = self._state[source]
            amplitude = code & 0b11
            if weight_amp == 0 or amplitude == 0:
                outputs.append(Symbol(0, 0))
            else:
                outputs.append(
                    Symbol(((code >> 2) + weight_phase) & 0x0F, amplitude)
                )
        return outputs

    def run(self, input_sequence: Iterable[Iterable[SymbolLike]]) -> List[List[Symbol]]:
        return [self.step(inputs) for inputs in input_sequence]

    def step_multi(self, inputs: Iterable[SymbolLike] | None = None,
                   ticks: int = 1) -> List[Symbol]:
        """Optional multi-tick inference extension (not the base spec).

        The same inputs are held and re-injected for `ticks` internal ticks;
        outputs are read after the last tick. Latency and operations scale
        by `ticks`. ticks=1 is the base specification.
        """
        _check_int("ticks", ticks, 1, 1024)
        outputs: List[Symbol] = []
        for _ in range(ticks):
            outputs = self.step(inputs)
        return outputs


def pack_phase_state(state: Iterable[SymbolLike]) -> bytes:
    codes = [item.code if isinstance(item, Symbol) else Symbol.from_code(item).code for item in state]
    if len(codes) % 2:
        raise ValueError("phase packing requires an even number of symbols")
    packed = bytearray()
    for index in range(0, len(codes), 2):
        packed.append(((codes[index] >> 2) << 4) | (codes[index + 1] >> 2))
    return bytes(packed)


def pack_amplitude_state(state: Iterable[SymbolLike]) -> bytes:
    codes = [item.code if isinstance(item, Symbol) else Symbol.from_code(item).code for item in state]
    if len(codes) % 4:
        raise ValueError("amplitude packing requires a multiple of four symbols")
    packed = bytearray()
    for index in range(0, len(codes), 4):
        packed.append(
            ((codes[index] & 3) << 6)
            | ((codes[index + 1] & 3) << 4)
            | ((codes[index + 2] & 3) << 2)
            | (codes[index + 3] & 3)
        )
    return bytes(packed)


def pack_state(state: Iterable[SymbolLike]) -> bytes:
    items = list(state)
    return pack_phase_state(items) + pack_amplitude_state(items)


def unpack_state(data: bytes, state_size: int = STATE_SIZE) -> List[Symbol]:
    phase_len = state_size // 2
    amplitude_len = state_size // 4
    if len(data) != phase_len + amplitude_len:
        raise ValueError("packed state length mismatch")
    phases: List[int] = []
    for byte in data[:phase_len]:
        phases.extend((byte >> 4, byte & 0x0F))
    amplitudes: List[int] = []
    for byte in data[phase_len:]:
        amplitudes.extend(((byte >> 6) & 3, (byte >> 4) & 3, (byte >> 2) & 3, byte & 3))
    return [Symbol(phase, amplitude) for phase, amplitude in zip(phases, amplitudes)]


def crc16_ccitt(data: bytes, initial: int = 0xFFFF) -> int:
    crc = initial
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def pack_state_frame(
    state: Iterable[SymbolLike], sequence: int, timestamp_ms: int
) -> bytes:
    _check_int("sequence", sequence, 0, 0xFFFF)
    _check_int("timestamp_ms", timestamp_ms, 0, 0xFFFFFFFF)
    payload = pack_state(state)
    header = FRAME_HEADER.pack(FRAME_MAGIC, FORMAT_VERSION, sequence, timestamp_ms, len(payload))
    crc = crc16_ccitt(header + payload)
    return header + payload + struct.pack("<H", crc)


def unpack_state_frame(data: bytes) -> Tuple[int, int, List[Symbol]]:
    if len(data) < FRAME_HEADER.size + 2:
        raise ValueError("state frame is too short")
    magic, version, sequence, timestamp_ms, payload_len = FRAME_HEADER.unpack_from(data)
    if magic != FRAME_MAGIC or version != FORMAT_VERSION:
        raise ValueError("invalid state frame header")
    expected_len = FRAME_HEADER.size + payload_len + 2
    if len(data) != expected_len:
        raise ValueError("state frame length mismatch")
    expected_crc = struct.unpack_from("<H", data, len(data) - 2)[0]
    if crc16_ccitt(data[:-2]) != expected_crc:
        raise ValueError("state frame CRC mismatch")
    payload = data[FRAME_HEADER.size : FRAME_HEADER.size + payload_len]
    return sequence, timestamp_ms, unpack_state(payload)


# ----- differential state frames -----
DIFF_MAGIC = b"DD"
DIFF_HEADER = struct.Struct("<2sBBIH")  # magic, version, flags, timestamp, count


def pack_diff_frame(previous_state, state, timestamp: int) -> bytes:
    """Encode changed elements only: 12-byte overhead + 2 bytes/change."""
    _check_int("timestamp", timestamp, 0, 0xFFFFFFFF)
    prev = _normalize_codes(previous_state, STATE_SIZE, "previous_state")
    cur = _normalize_codes(state, STATE_SIZE, "state")
    entries = bytearray()
    count = 0
    for index, (old, new) in enumerate(zip(prev, cur)):
        if old != new:
            entries += bytes((index, new))
            count += 1
    header = DIFF_HEADER.pack(DIFF_MAGIC, FORMAT_VERSION, 0, timestamp, count)
    payload = header + bytes(entries)
    return payload + struct.pack("<H", crc16_ccitt(payload))


def unpack_diff_frame(data: bytes, previous_state) -> Tuple[int, List[Symbol]]:
    """Apply a diff frame to previous_state; CRC mismatch rejects it."""
    if len(data) < DIFF_HEADER.size + 2:
        raise ValueError("diff frame is too short")
    magic, version, _flags, timestamp, count = DIFF_HEADER.unpack_from(data)
    if magic != DIFF_MAGIC or version != FORMAT_VERSION:
        raise ValueError("invalid diff frame header")
    if len(data) != DIFF_HEADER.size + 2 * count + 2:
        raise ValueError("diff frame length mismatch")
    expected_crc = struct.unpack_from("<H", data, len(data) - 2)[0]
    if crc16_ccitt(data[:-2]) != expected_crc:
        raise ValueError("diff frame CRC mismatch")
    codes = _normalize_codes(previous_state, STATE_SIZE, "previous_state")
    offset = DIFF_HEADER.size
    for _ in range(count):
        index, code = data[offset], data[offset + 1]
        codes[index] = Symbol.from_code(code).code
        offset += 2
    return timestamp, [Symbol.from_code(code) for code in codes]
