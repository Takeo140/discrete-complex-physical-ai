"""Evaluate bundled parameters on the synthetic physical benchmark.

Requires numpy. The core evaluation is exact integer arithmetic (batched
mirror of model.py); float is used only in the external linear
encoder/decoder. Benchmark: 5 synthetic systems, RK4 dt=0.025, window 16,
test seed 999. Activity counters are a power proxy only; joules are not
measured. The batched update is the GPU-like parallel form (all 256
elements updated at once); no real GPU is measured here.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import (AMP_THRESHOLDS, DiscreteComplexPhysicalAI, IQ_LUT,
                   Parameters, Symbol, UNIT_VECTORS)

SYMBOL_I = np.array([[IQ_LUT[(p << 2) | a][0] for p in range(16)] for a in range(4)], dtype=np.int32)
SYMBOL_Q = np.array([[IQ_LUT[(p << 2) | a][1] for p in range(16)] for a in range(4)], dtype=np.int32)
UNIT_I = np.array([u[0] for u in UNIT_VECTORS], dtype=np.int64)
UNIT_Q = np.array([u[1] for u in UNIT_VECTORS], dtype=np.int64)


def deriv(sys_id, s):
    if sys_id == 0:
        return np.array([s[1], -9.8 * np.sin(s[0]) - 0.1 * s[1], 0, 0])
    if sys_id == 1:
        return np.array([s[1], -4 * s[0] - 0.3 * s[1], s[3], -9 * s[2] - 0.2 * s[3]])
    if sys_id == 2:
        v = np.hypot(s[1], s[3])
        return np.array([s[1], -0.05 * v * s[1], s[3], -9.8 - 0.05 * v * s[3]])
    if sys_id == 3:
        r = max(np.hypot(s[0], s[2]), 0.2)
        return np.array([s[1], -s[0] / r**3, s[3], -s[2] / r**3])
    return np.array([10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1],
                     s[0] * s[1] - 8 / 3 * s[2], 0]) * 0.1


def windows(seed, n_traj, win=16):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for _ in range(n_traj):
        sys_id = int(rng.integers(5))
        s = rng.normal(0, 0.7, 4)
        s[2] = abs(s[2]) + 0.5
        if sys_id == 4:
            s = np.array([rng.normal(0, 5), rng.normal(0, 5), 25 + rng.normal(0, 5), 0.0])
        traj, dt = [], 0.025
        for _ in range(200):
            traj.append(s.copy())
            k1 = deriv(sys_id, s); k2 = deriv(sys_id, s + dt / 2 * k1)
            k3 = deriv(sys_id, s + dt / 2 * k2); k4 = deriv(sys_id, s + dt * k3)
            s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        traj = np.array(traj, dtype=np.float32)
        for i in range(0, len(traj) - win, 4):
            X.append(traj[i:i + win]); Y.append(traj[i + win])
    return np.array(X), np.array(Y)


def quantize_iq(acc_i, acc_q, gain_shift=0):
    """Exact integer quantizer, vectorized mirror of model.quantize_vector.

    acc units are the accumulator units of SPEC section 8.3 (unit vector
    magnitude 256 times amplitude-level products). For external encoder
    inputs, callers scale float symbol values by 1024 (=256*4) so that
    amplitude centres 0.25/0.50/0.75 map to levels 1/2/3.
    """
    acc_i = np.clip(acc_i, -(1 << 23), (1 << 23) - 1).astype(np.int64)
    acc_q = np.clip(acc_q, -(1 << 23), (1 << 23) - 1).astype(np.int64)
    mag_sq = acc_i * acc_i + acc_q * acc_q
    amp = np.zeros(mag_sq.shape, dtype=np.int64)
    for level, threshold in enumerate(AMP_THRESHOLDS, start=1):
        t = threshold << gain_shift
        amp = np.where(mag_sq >= t * t, level, amp)
    dots = acc_i[..., None] * UNIT_I + acc_q[..., None] * UNIT_Q
    best = np.max(dots, axis=-1, keepdims=True)
    tied = dots == best
    # Boundary rounds toward increasing phase number; 15/0 tie -> 0.
    phase = np.max(np.where(tied, np.arange(16), -1), axis=-1)
    phase = np.where(tied[..., 15] & tied[..., 0], 0, phase)
    phase = np.where(amp == 0, 0, phase)
    return (phase << 2 | amp).astype(np.uint8)


def encode_inputs(ext, x):
    h = x @ ext["encoder_weight"].T + ext["encoder_bias"]
    acc_i = np.round(h[:, 0::2] * 1024).astype(np.int64)
    acc_q = np.round(h[:, 1::2] * 1024).astype(np.int64)
    return quantize_iq(acc_i, acc_q)


def evaluate(params, ext, X, Y, ticks_per_input=1, batch=512, activity=False):
    topology = np.array(params.sources, dtype=np.uint8)
    weights = np.array(params.weights, dtype=np.uint8)
    phase_w = (weights & 0x0F).astype(np.int64)
    wamp = ((weights >> 4) & 0x07).astype(np.int64)
    delay = ((weights >> 7) & 0x01).astype(bool)
    preds = []
    act = {"effective_connections": [], "active_elements": [],
           "mean_amplitude_level": [], "changed_elements": []}
    for start in range(0, len(X), batch):
        xb = X[start:start + batch]
        state = np.zeros((len(xb), 256), dtype=np.uint8)
        prev = np.zeros_like(state)
        for t in range(X.shape[1]):
            inp = encode_inputs(ext, xb[:, t])
            for _ in range(ticks_per_input):
                cur_amp, cur_phase = state & 0x3, state >> 2
                prev_amp, prev_phase = prev & 0x3, prev >> 2
                src_amp = np.where(delay, prev_amp[:, topology], cur_amp[:, topology]).astype(np.int64)
                src_phase = np.where(delay, prev_phase[:, topology], cur_phase[:, topology]).astype(np.int64)
                rot = (src_phase + phase_w) & 0xF
                magnitude = src_amp * wamp
                acc_i = np.sum(UNIT_I[rot] * magnitude, axis=2)
                acc_q = np.sum(UNIT_Q[rot] * magnitude, axis=2)
                eff = np.sum((src_amp > 0) & (wamp > 0), axis=(1, 2))
                for channel, (target, weight) in enumerate(params.input_map):
                    wphase, wamp_idx = weight & 0xF, (weight >> 4) & 0x7
                    if wamp_idx == 0:
                        continue
                    code = inp[:, channel]
                    rot_i = ((code >> 2) + wphase) & 0xF
                    mag = (code & 0x3).astype(np.int64) * wamp_idx
                    acc_i[:, target] += UNIT_I[rot_i] * mag
                    acc_q[:, target] += UNIT_Q[rot_i] * mag
                    eff = eff + (mag > 0)
                new_state = quantize_iq(acc_i, acc_q, params.gain_shift)
                if activity:
                    act["effective_connections"].append(float(np.mean(eff)))
                    act["active_elements"].append(float(np.mean(np.sum((new_state & 0x3) > 0, axis=1))))
                    act["mean_amplitude_level"].append(float(np.mean(new_state & 0x3)))
                    act["changed_elements"].append(float(np.mean(np.sum(new_state != state, axis=1))))
                prev, state = state, new_state
        out_codes = []
        for source, weight in params.output_map:
            code = state[:, source]
            if ((weight >> 4) & 0x7) == 0:
                out_codes.append(np.zeros(len(xb), dtype=np.uint8))
            else:
                phase = np.where((code & 0x3) == 0, 0, ((code >> 2) + (weight & 0xF)) & 0xF)
                out_codes.append((phase << 2 | (code & 0x3)).astype(np.uint8))
        out = np.stack(out_codes, axis=1)
        dec = np.concatenate([SYMBOL_I[out & 0x3, out >> 2] / 1024.0,
                              SYMBOL_Q[out & 0x3, out >> 2] / 1024.0], axis=1)
        preds.append(dec @ ext["decoder_weight"].T + ext["decoder_bias"])
    pred = np.concatenate(preds)
    rmse = float(np.sqrt(np.mean((pred - Y) ** 2)))
    if activity:
        summary = {k: float(np.mean(v)) for k, v in act.items()}
        summary["zero_amplitude_fraction"] = 1.0 - summary["active_elements"] / 256.0
        summary["diff_frame_bytes_mean"] = 12.0 + 2.0 * summary["changed_elements"]
        summary["table_lookups_per_tick"] = summary["effective_connections"]
        summary["integer_adds_per_tick_approx"] = 2.0 * summary["effective_connections"] + 256.0
        return rmse, summary
    return rmse


def latency_benchmark(params, ext, X):
    """Sequential Python vs vectorized batched update (proxy, not GPU)."""
    model = DiscreteComplexPhysicalAI(params)
    rng = np.random.default_rng(1)
    inputs = [[Symbol(int(p), int(a)) for p, a in
               zip(rng.integers(0, 16, 32), rng.integers(0, 4, 32))]
              for _ in range(300)]
    model.reset()
    for inp in inputs[:50]:
        model.step(inp)
    t0 = time.perf_counter()
    for inp in inputs[50:]:
        model.step(inp)
    sequential_ms = (time.perf_counter() - t0) / 250 * 1000
    # Vectorized: one tick for a batch of 512 windows, amortized per cell.
    xb = X[:512, -1:]
    yb = X[:512, -1]
    evaluate(params, ext, xb, yb, batch=512)
    t0 = time.perf_counter()
    reps = 20
    for _ in range(reps):
        evaluate(params, ext, xb, yb, batch=512)
    vectorized_ms = (time.perf_counter() - t0) / reps / 512 * 1000
    return sequential_ms, vectorized_ms


def main():
    params = Parameters.load(HERE / "params" / "benchmark.dcp")
    ext = np.load(HERE / "external_encoder_decoder.npz")
    Xte, Yte = windows(999, 250)
    mu, sd = ext["mu"], ext["sd"]
    Xtn, Ytn = (Xte - mu) / sd, (Yte - mu) / sd
    persistence = float(np.sqrt(np.mean((Xtn[:, -1] - Ytn) ** 2)))
    print("persistence_rmse", persistence)
    for k in (1, 2, 4, 8):
        t0 = time.time()
        rmse, act = evaluate(params, ext, Xtn, Ytn, ticks_per_input=k, activity=True)
        print(f"ticks_per_input={k} integer_rmse={rmse:.6f} sec={time.time() - t0:.1f}")
        if k == 1:
            print("activity_per_tick", {kk: round(vv, 3) for kk, vv in act.items()})
    seq_ms, vec_ms = latency_benchmark(params, ext, Xtn)
    print(f"sequential_python_ms_per_tick={seq_ms:.3f}")
    print(f"vectorized_batched_ms_per_cell_tick={vec_ms:.4f} (proxy, not GPU)")


if __name__ == "__main__":
    main()
