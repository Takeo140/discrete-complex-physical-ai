"""Batched (GPU/server-class) execution of many standard units.

The standard unit itself is unchanged (DCP-SPEC-0.1): 16 phases,
4 amplitudes, 256 state elements, 32 connections per element,
32 input/output channels, 1-byte weights.  Scaling here is only by
arrangement (DCP-LARGE-0.1): many units are updated in bulk.

Backends
--------
numpy : vectorized CPU implementation.  Bit-exact against the
        reference implementation in ``model.py`` (see test_batch.py).
torch : optional.  Used automatically only when PyTorch is installed
        *and* a CUDA device is available; can also be forced with
        ``backend="torch"`` (CPU or CUDA).  Integer tensors only, so
        the arithmetic is the same integer arithmetic as the
        reference.  No real-GPU measurement has been made in the
        development environment (no GPU, no PyTorch installed there);
        see server/README.md.

Only connections whose weight amplitude is non-zero are stored and
processed; weight-amplitude-0 connections contribute exactly zero in
the reference implementation as well, so skipping them does not
change results.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model import (  # noqa: E402
    ACC_LIMIT,
    AMP_THRESHOLDS,
    INPUT_CHANNELS,
    OUTPUT_CHANNELS,
    STATE_SIZE,
    UNIT_VECTORS,
    Parameters,
    decode_weight,
)

# CONTRIB[weight_byte, symbol_code] = (I, Q) integer contribution.
# magnitude = symbol_amplitude * weight_amplitude (max 3*7=21),
# rotated unit vector has magnitude 256, so entries fit in int16;
# int32 is used for accumulation headroom.
def _build_contrib_table() -> np.ndarray:
    table = np.zeros((256, 64, 2), dtype=np.int32)
    for weight in range(256):
        phase, amp, _delay = decode_weight(weight)
        if amp == 0:
            continue
        for code in range(64):
            symbol_amp = code & 0b11
            if symbol_amp == 0:
                continue
            rotated = ((code >> 2) + phase) & 0x0F
            magnitude = symbol_amp * amp
            table[weight, code, 0] = UNIT_VECTORS[rotated][0] * magnitude
            table[weight, code, 1] = UNIT_VECTORS[rotated][1] * magnitude
    return table


CONTRIB = _build_contrib_table()
# Packed single-int form of CONTRIB for the numpy hot path:
# (di + _PACK_BIAS) | ((dq + _PACK_BIAS) << 24), flattened by
# weight * 64 + code.  |di|, |dq| <= 5376 and a target sums at most
# 64 contributions, so each half stays below 2**24 (no cross-carry).
_PACK_BIAS = 8192
CONTRIB_PACKED = (
    (CONTRIB[..., 0].astype(np.int64) + _PACK_BIAS)
    | ((CONTRIB[..., 1].astype(np.int64) + _PACK_BIAS) << 24)
).ravel()
UNIT_ARRAY = np.array(UNIT_VECTORS, dtype=np.int64)  # [16, 2]


def _canonical(codes: np.ndarray) -> np.ndarray:
    """Validate symbol codes and canonicalize amplitude-0 to code 0."""
    arr = np.asarray(codes)
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError("symbol codes must be integers")
    if arr.size and (arr.min() < 0 or arr.max() > 63):
        raise ValueError("symbol codes must be between 0 and 63")
    arr = arr.astype(np.uint8)
    return np.where(arr & 0b11, arr, np.uint8(0)).astype(np.uint8)


def _active_connections(params: Parameters):
    """(target, source, weight, delay) for weight-amplitude != 0."""
    target, source, weight, delay = [], [], [], []
    for tgt, (src_row, w_row) in enumerate(zip(params.sources, params.weights)):
        for src, w in zip(src_row, w_row):
            if (w >> 4) & 0x07:
                target.append(tgt)
                source.append(src)
                weight.append(w)
                delay.append((w >> 7) & 0x01)
    return (
        np.array(target, dtype=np.int64),
        np.array(source, dtype=np.int64),
        np.array(weight, dtype=np.int64),
        np.array(delay, dtype=bool),
    )


def _segments(segment_ids: np.ndarray):
    """Start indices / present ids for np.add.reduceat over sorted ids."""
    if segment_ids.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    present, starts = np.unique(segment_ids, return_index=True)
    return starts.astype(np.int64), present.astype(np.int64)


class UnitArray:
    """Many standard units updated in bulk, bit-exact vs model.py.

    Parameters may be shared (one ``Parameters`` replicated over
    ``num_units`` units, the large-profile shared-parameter case) or
    given per unit (a sequence of ``Parameters``).
    """

    def __init__(
        self,
        parameters: Union[Parameters, Sequence[Parameters]],
        num_units: Optional[int] = None,
        backend: str = "auto",
        device: Optional[str] = None,
    ) -> None:
        if isinstance(parameters, Parameters):
            if num_units is None:
                num_units = 1
            if num_units < 1:
                raise ValueError("num_units must be >= 1")
            self.shared = True
            self._params_list = [parameters]
            self.num_units = int(num_units)
        else:
            self._params_list = list(parameters)
            if not self._params_list:
                raise ValueError("at least one unit is required")
            if num_units is not None and num_units != len(self._params_list):
                raise ValueError("num_units does not match parameters sequence")
            self.shared = False
            self.num_units = len(self._params_list)
        for params in self._params_list:
            params.validate()

        self.gain_shift = np.array(
            [p.gain_shift for p in self._params_list], dtype=np.int64
        )
        if self.shared:
            self.gain_shift = np.repeat(self.gain_shift, self.num_units)

        # Recurrent connections (active only).
        if self.shared:
            tgt, src, wgt, dly = _active_connections(self._params_list[0])
            self._conn_target = tgt
            self._conn_source = src
            self._conn_weight = wgt
            self._conn_delay = dly
            self._seg_starts, self._seg_present = _segments(tgt)
            self.active_connections_per_unit = int(tgt.size)
        else:
            units, tgts, srcs, wgts, dlys = [], [], [], [], []
            counts = []
            for unit, params in enumerate(self._params_list):
                tgt, src, wgt, dly = _active_connections(params)
                counts.append(int(tgt.size))
                units.append(np.full(tgt.shape, unit, dtype=np.int64))
                tgts.append(tgt)
                srcs.append(src)
                wgts.append(wgt)
                dlys.append(dly)
            self._conn_unit = np.concatenate(units)
            self._conn_target = np.concatenate(tgts)
            self._conn_source = np.concatenate(srcs)
            self._conn_weight = np.concatenate(wgts)
            self._conn_delay = np.concatenate(dlys)
            seg_ids = self._conn_unit * STATE_SIZE + self._conn_target
            self._seg_starts, self._seg_present = _segments(seg_ids)
            self.active_connections_per_unit = counts

        self._has_delay = bool(self._conn_delay.any())
        self._all_delay = bool(self._conn_delay.size and self._conn_delay.all())

        # Input / output maps.
        if self.shared:
            params = self._params_list[0]
            self._in_target = np.array([t for t, _ in params.input_map], dtype=np.int64)
            self._in_weight = np.array([w for _, w in params.input_map], dtype=np.int64)
            self._out_source = np.array([s for s, _ in params.output_map], dtype=np.int64)
            self._out_weight = np.array([w for _, w in params.output_map], dtype=np.int64)
        else:
            self._in_target = np.array(
                [[t for t, _ in p.input_map] for p in self._params_list], dtype=np.int64
            )
            self._in_weight = np.array(
                [[w for _, w in p.input_map] for p in self._params_list], dtype=np.int64
            )
            self._out_source = np.array(
                [[s for s, _ in p.output_map] for p in self._params_list], dtype=np.int64
            )
            self._out_weight = np.array(
                [[w for _, w in p.output_map] for p in self._params_list], dtype=np.int64
            )

        # Precomputed hot-path indices and packed-accumulator bias.
        if self.shared:
            self._conn_index = self._conn_source + self._conn_delay.astype(np.int64) * STATE_SIZE
            self._conn_weight_offset = self._conn_weight * 64
            self._in_index = (
                np.arange(self.num_units)[:, None] * STATE_SIZE + self._in_target[None, :]
            ).ravel()
            self._in_weight_offset = self._in_weight * 64
            bias = np.zeros(STATE_SIZE, dtype=np.int64)
            if self._conn_target.size:
                bias += np.bincount(self._conn_target, minlength=STATE_SIZE)
            # All 32 input entries are summed (amp-0 entries contribute
            # exactly the packed bias), so count every input channel.
            bias += np.bincount(self._in_target, minlength=STATE_SIZE)
            self._acc_bias = bias * _PACK_BIAS
        else:
            self._conn_index = (
                self._conn_unit * (2 * STATE_SIZE)
                + self._conn_source
                + self._conn_delay.astype(np.int64) * STATE_SIZE
            )
            self._conn_weight_offset = self._conn_weight * 64
            self._in_index = (
                np.arange(self.num_units)[:, None] * STATE_SIZE + self._in_target
            ).ravel()
            self._in_weight_offset = (self._in_weight * 64).ravel()
            bias = np.zeros(self.num_units * STATE_SIZE, dtype=np.int64)
            if self._conn_target.size:
                bias += np.bincount(
                    self._conn_unit * STATE_SIZE + self._conn_target,
                    minlength=self.num_units * STATE_SIZE,
                )
            bias += np.bincount(
                self._in_index, minlength=self.num_units * STATE_SIZE
            )
            self._acc_bias = (bias * _PACK_BIAS).reshape(self.num_units, STATE_SIZE)
        self._in_amp_nonzero = ((self._in_weight >> 4) & 0x07) != 0
        self._out_weight_amp = (self._out_weight >> 4) & 0x07
        self._out_weight_phase = self._out_weight & 0x0F

        # Backend selection.
        if backend not in ("auto", "numpy", "torch"):
            raise ValueError("backend must be 'auto', 'numpy', or 'torch'")
        self._torch = None
        self.device = "cpu"
        if backend in ("auto", "torch"):
            try:
                import torch
            except ImportError:
                torch = None
            if torch is not None and (backend == "torch" or torch.cuda.is_available()):
                self._torch = torch
                self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            elif backend == "torch":
                raise RuntimeError("backend='torch' requested but PyTorch is not installed")
        self.backend = "torch" if self._torch is not None else "numpy"

        self.last_activity = {}
        self._state = np.zeros((self.num_units, STATE_SIZE), dtype=np.uint8)
        self._previous = np.zeros_like(self._state)
        self._t_state = None
        self._t_previous = None
        if self.backend == "torch":
            self._init_torch()
        self.reset()

    # -- torch setup -------------------------------------------------
    def _init_torch(self) -> None:
        torch = self._torch
        dev = self.device
        if self.shared:
            unit = np.zeros(self._conn_target.shape, dtype=np.int64)
            conn_unit = np.repeat(np.arange(self.num_units), self._conn_target.size)
            conn_target = np.tile(self._conn_target, self.num_units)
            conn_source = np.tile(self._conn_source, self.num_units)
            conn_weight = np.tile(self._conn_weight, self.num_units)
            conn_delay = np.tile(self._conn_delay, self.num_units)
            del unit
        else:
            conn_unit = self._conn_unit
            conn_target = self._conn_target
            conn_source = self._conn_source
            conn_weight = self._conn_weight
            conn_delay = self._conn_delay
        self._t_conn_index = torch.tensor(
            conn_unit * STATE_SIZE + conn_source, dtype=torch.int64, device=dev
        )
        self._t_conn_segment = torch.tensor(
            conn_unit * STATE_SIZE + conn_target, dtype=torch.int64, device=dev
        )
        self._t_conn_weight = torch.tensor(conn_weight, dtype=torch.int64, device=dev)
        self._t_conn_delay = torch.tensor(conn_delay, dtype=torch.bool, device=dev)
        self._t_contrib = torch.tensor(CONTRIB.astype(np.int64), device=dev)
        self._t_unit_vectors = torch.tensor(UNIT_ARRAY, device=dev)
        self._t_gain = torch.tensor(self.gain_shift, dtype=torch.int64, device=dev)
        # Input map flattened over units.
        if self.shared:
            in_target = np.tile(self._in_target, self.num_units)
            in_weight = np.tile(self._in_weight, self.num_units)
            out_source = np.tile(self._out_source, self.num_units)
            out_weight = np.tile(self._out_weight, self.num_units)
        else:
            in_target = self._in_target.ravel()
            in_weight = self._in_weight.ravel()
            out_source = self._out_source.ravel()
            out_weight = self._out_weight.ravel()
        unit_offsets = np.repeat(np.arange(self.num_units) * STATE_SIZE, INPUT_CHANNELS)
        self._t_in_segment = torch.tensor(
            unit_offsets + in_target, dtype=torch.int64, device=dev
        )
        self._t_in_weight = torch.tensor(in_weight, dtype=torch.int64, device=dev)
        out_offsets = np.repeat(np.arange(self.num_units) * STATE_SIZE, OUTPUT_CHANNELS)
        self._t_out_index = torch.tensor(
            out_offsets + out_source, dtype=torch.int64, device=dev
        )
        self._t_out_weight = torch.tensor(out_weight, dtype=torch.int64, device=dev)

    # -- state handling ----------------------------------------------
    def reset(self, initial_state=None) -> None:
        if initial_state is None:
            state = np.zeros((self.num_units, STATE_SIZE), dtype=np.uint8)
        else:
            arr = _canonical(np.asarray(initial_state))
            if arr.shape == (STATE_SIZE,):
                arr = np.broadcast_to(arr, (self.num_units, STATE_SIZE)).copy()
            if arr.shape != (self.num_units, STATE_SIZE):
                raise ValueError(
                    f"initial_state must have shape ({STATE_SIZE},) or "
                    f"({self.num_units}, {STATE_SIZE})"
                )
            state = arr
        self._state = state
        self._previous = state.copy()
        if self.backend == "torch":
            torch = self._torch
            self._t_state = torch.tensor(
                state.astype(np.int64), dtype=torch.int64, device=self.device
            )
            self._t_previous = self._t_state.clone()

    @property
    def state_codes(self) -> np.ndarray:
        if self.backend == "torch":
            return self._t_state.detach().cpu().numpy().astype(np.uint8)
        return self._state.copy()

    def _prepare_inputs(self, inputs) -> np.ndarray:
        if inputs is None:
            return np.zeros((self.num_units, INPUT_CHANNELS), dtype=np.uint8)
        arr = _canonical(np.asarray(inputs))
        if arr.shape == (INPUT_CHANNELS,):
            arr = np.broadcast_to(arr, (self.num_units, INPUT_CHANNELS)).copy()
        if arr.shape != (self.num_units, INPUT_CHANNELS):
            raise ValueError(
                f"inputs must have shape ({INPUT_CHANNELS},) or "
                f"({self.num_units}, {INPUT_CHANNELS})"
            )
        return arr

    # -- numpy path ----------------------------------------------------
    def _quantize_iq(self, i_val: np.ndarray, q_val: np.ndarray) -> np.ndarray:
        """Pure-integer tangent-sector quantization (SPEC 5.2)."""
        thresholds = (
            np.array(AMP_THRESHOLDS, dtype=np.int64)[None, :]
            << self.gain_shift[:, None]
        )
        thresholds_sq = thresholds * thresholds
        mag_sq = i_val * i_val + q_val * q_val
        amplitude = (
            (mag_sq >= thresholds_sq[:, 0:1]).astype(np.int64)
            + (mag_sq >= thresholds_sq[:, 1:2])
            + (mag_sq >= thresholds_sq[:, 2:3])
        )
        abs_i = np.abs(i_val)
        scaled_q = np.abs(q_val) << 20
        sector = (
            (scaled_q >= abs_i * 208575).astype(np.int64)
            + (scaled_q >= abs_i * 700636)
            + (scaled_q >= abs_i * 1569305)
            + (scaled_q >= abs_i * 5271548)
        )
        # phase = (base + sign * sector) & 15, where base is 0 or 8 and
        # sign is +1 when i/q share a sign category, else -1.
        base = np.where(i_val >= 0, 0, 8)
        sign = np.where((i_val < 0) ^ (q_val < 0), -1, 1)
        phase = (base + sign * sector) & 0x0F
        return np.where(amplitude == 0, 0, (phase << 2) | amplitude).astype(np.uint8)

    def _quantize_numpy(self, acc: np.ndarray) -> np.ndarray:
        acc = np.clip(acc.astype(np.int64), -ACC_LIMIT - 1, ACC_LIMIT)
        return self._quantize_iq(acc[..., 0], acc[..., 1])

    def _step_numpy(self, inputs: np.ndarray, return_outputs: bool):
        units = self.num_units
        acc = np.zeros((units, STATE_SIZE), dtype=np.int64)
        effective = 0
        both = np.concatenate([self._state, self._previous], axis=1)
        if self.shared:
            if self._conn_source.size:
                codes = both[:, self._conn_index]
                effective += int(np.count_nonzero(codes & 0b11))
                contrib = CONTRIB_PACKED[self._conn_weight_offset + codes]
                acc[:, self._seg_present] = np.add.reduceat(
                    contrib, self._seg_starts, axis=1
                )
            in_contrib = CONTRIB_PACKED[self._in_weight_offset + inputs]
        else:
            if self._conn_source.size:
                codes = both.ravel()[self._conn_index]
                effective += int(np.count_nonzero(codes & 0b11))
                contrib = CONTRIB_PACKED[self._conn_weight_offset + codes]
                acc.reshape(-1)[self._seg_present] = np.add.reduceat(
                    contrib, self._seg_starts, axis=0
                )
            in_contrib = CONTRIB_PACKED[
                self._in_weight_offset + inputs.ravel()
            ].reshape(units, INPUT_CHANNELS)
        effective += int(
            np.count_nonzero((inputs & 0b11) & self._in_amp_nonzero)
        )
        # Packed sums are integers below 2**53, so float64 bincount
        # weights represent them exactly.
        acc += np.bincount(
            self._in_index,
            weights=in_contrib.ravel().astype(np.float64),
            minlength=units * STATE_SIZE,
        ).astype(np.int64).reshape(units, STATE_SIZE)
        acc_i = (acc & 0xFFFFFF) - self._acc_bias
        acc_q = (acc >> 24) - self._acc_bias
        new_state = self._quantize_iq(acc_i, acc_q)
        self._previous = self._state
        self._state = new_state
        self._record_activity(effective, new_state)
        if not return_outputs:
            return None
        return self._outputs_numpy(new_state)

    def _outputs_numpy(self, state: np.ndarray) -> np.ndarray:
        if self.shared:
            codes = state[:, self._out_source]
        else:
            codes = np.take_along_axis(state, self._out_source, axis=1)
        amplitude = codes & 0b11
        phase = ((codes >> 2) + self._out_weight_phase) & 0x0F
        return np.where(
            (amplitude == 0) | (self._out_weight_amp == 0),
            0,
            (phase << 2) | amplitude,
        ).astype(np.uint8)

    # -- torch path ----------------------------------------------------
    def _step_torch(self, inputs: np.ndarray, return_outputs: bool):
        torch = self._torch
        dev = self.device
        units = self.num_units
        in_codes = torch.tensor(
            inputs.astype(np.int64), dtype=torch.int64, device=dev
        )
        acc = torch.zeros((units * STATE_SIZE, 2), dtype=torch.int64, device=dev)
        if self._t_conn_index.numel():
            codes = torch.where(
                self._t_conn_delay,
                self._t_previous.reshape(-1)[self._t_conn_index],
                self._t_state.reshape(-1)[self._t_conn_index],
            )
            contrib = self._t_contrib[self._t_conn_weight, codes]
            acc.index_add_(0, self._t_conn_segment, contrib)
        in_contrib = self._t_contrib[self._t_in_weight, in_codes.reshape(-1)]
        acc.index_add_(0, self._t_in_segment, in_contrib)
        acc = acc.reshape(units, STATE_SIZE, 2)
        acc = torch.clamp(acc, -ACC_LIMIT - 1, ACC_LIMIT)
        mag_sq = acc[..., 0] ** 2 + acc[..., 1] ** 2
        thresholds = (
            torch.tensor(AMP_THRESHOLDS, dtype=torch.int64, device=dev)[None, :]
            << self._t_gain[:, None]
        )
        amplitude = (
            (mag_sq >= thresholds[:, 0:1] ** 2).to(torch.int64)
            + (mag_sq >= thresholds[:, 1:2] ** 2)
            + (mag_sq >= thresholds[:, 2:3] ** 2)
        )
        i_val, q_val = acc[..., 0], acc[..., 1]
        abs_i, abs_q = i_val.abs(), q_val.abs()
        scaled_q = abs_q << 20
        sector = torch.zeros_like(i_val)
        for boundary in (208575, 700636, 1569305, 5271548):
            sector = sector + (scaled_q >= abs_i * boundary).to(torch.int64)
        phase = torch.where(
            i_val >= 0,
            torch.where(q_val >= 0, sector, (16 - sector) & 0x0F),
            torch.where(q_val >= 0, (8 - sector) & 0x0F, (8 + sector) & 0x0F),
        )
        new_state = torch.where(
            amplitude == 0, torch.zeros_like(amplitude), (phase << 2) | amplitude
        )
        self._t_previous = self._t_state
        self._t_state = new_state
        self.last_activity = {}
        if not return_outputs:
            return None
        codes = new_state.reshape(-1)[self._t_out_index].reshape(units, OUTPUT_CHANNELS)
        weight = self._t_out_weight.reshape(units, OUTPUT_CHANNELS)
        out_amp = codes & 0b11
        weight_amp = (weight >> 4) & 0x07
        out_phase = ((codes >> 2) + (weight & 0x0F)) & 0x0F
        outputs = torch.where(
            (out_amp == 0) | (weight_amp == 0),
            torch.zeros_like(codes),
            (out_phase << 2) | out_amp,
        )
        return outputs.detach().cpu().numpy().astype(np.uint8)

    def _record_activity(self, effective: int, new_state: np.ndarray) -> None:
        active = int(np.count_nonzero(new_state & 0b11))
        total = self.num_units * STATE_SIZE
        self.last_activity = {
            "effective_connections_total": effective,
            "effective_connections_per_unit": effective / self.num_units,
            "nominal_connections_per_unit": STATE_SIZE * 32,
            "active_elements_total": active,
            "zero_amplitude_fraction": 1.0 - active / total,
        }

    # -- public step ---------------------------------------------------
    def step(self, inputs=None, return_outputs: bool = True) -> Optional[np.ndarray]:
        """Advance every unit by 1 tick.

        ``inputs``: symbol codes, shape (32,) broadcast to all units
        or (num_units, 32).  Returns output codes (num_units, 32),
        or None when ``return_outputs`` is False (benchmark mode;
        on GPU this avoids a device-to-host copy per tick).
        """
        prepared = self._prepare_inputs(inputs)
        if self.backend == "torch":
            return self._step_torch(prepared, return_outputs)
        return self._step_numpy(prepared, return_outputs)

    def run(self, input_sequence: Sequence) -> np.ndarray:
        """Run a sequence of ticks; returns outputs [ticks, units, 32]."""
        outputs: List[np.ndarray] = []
        for inputs in input_sequence:
            outputs.append(self.step(inputs))
        if not outputs:
            return np.zeros((0, self.num_units, OUTPUT_CHANNELS), dtype=np.uint8)
        return np.stack(outputs)
