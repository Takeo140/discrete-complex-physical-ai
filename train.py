"""Parameter determination for the bundled example (external to the core).

Structured order parameters within DCP-SPEC-0.1, unchanged five numbers:
- elements 0..31: interface. Next state = Q(input symbol contribution
  + recurrent correction from the previous interface/register symbols).
- elements 32..63 / 64..95 / 96..127: exact copy registers of the
  interface (3 duplicate connections, weight amplitude 1, phase 0).
- elements 128..255: unused (weight amplitude 0, clock-gated).
- input map channel k -> element k, weight amplitude 7; output map
  element k -> channel k. gain_shift is an order parameter (default 3).

Training is quantization-aware: soft quantization of symbols and weights
is annealed to the exact hard quantization (straight-through), then the
exported integer parameters are evaluated with evaluate.py's exact
integer mirror. Learning is only one external parameter-determination
method; the core itself is deterministic computation.

Requires torch and numpy. Data: synthetic benchmark windows from
evaluate.windows (train seed 42, validation split, test seed 999).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import evaluate, windows
from model import Parameters, encode_weight

torch.set_num_threads(4)
PHASES = torch.exp(1j * torch.arange(16) * 2 * math.pi / 16)
LEVELS = torch.tensor([0., 0.25, 0.5, 0.75])


def qsoft(z, levels, sigma, kappa):
    amp = z.abs()
    w = torch.softmax(-(amp.unsqueeze(-1) - levels) ** 2 / (2 * sigma * sigma), dim=-1)
    qamp = (w * levels).sum(-1)
    zn = z / torch.clamp(amp, min=1e-6)
    cos = (zn.unsqueeze(-1) * PHASES.conj()).real
    wp = torch.softmax(kappa * cos, dim=-1)
    unit = (wp.to(torch.complex64) * PHASES).sum(-1)
    unit = unit / torch.clamp(unit.abs(), min=1e-6)
    return qamp.to(torch.complex64) * unit


def qhard(z, step=0.25, mx=0.75):
    amp = z.abs()
    qamp = torch.clamp(torch.round(amp / step) * step, 0, mx)
    ps = 2 * math.pi / 16
    qphase = torch.round(torch.angle(z) / ps) * ps
    q = torch.polar(qamp, qphase)
    q = torch.where(qamp == 0, torch.zeros_like(q), q)
    return z + (q - z).detach()


class Surrogate(nn.Module):
    """Interface-correction surrogate, exact in structure to the export."""

    def __init__(self, gain_shift=4):
        super().__init__()
        self.gain_shift = gain_shift
        self.scale = float(1 << gain_shift)
        self.enc = nn.Linear(4, 64)
        self.dec = nn.Linear(64, 4)
        with torch.no_grad():
            self.enc.weight.zero_(); self.enc.bias.zero_()
            self.dec.weight.zero_(); self.dec.bias.zero_()
            for i in range(32):
                j, k = i // 8, i % 8
                self.enc.weight[2 * i, j] = 0.50
                self.enc.bias[2 * i] = (k - 3.5) * 0.06
                self.enc.bias[2 * i + 1] = ((k % 4) - 1.5) * 0.12
                # interface approx (7/scale)*enc, enc approx 0.30*x_j
                self.dec.weight[j, 2 * i] = 1.0 / (8 * 0.50 * 7.0 / self.scale)
        self.W_re = nn.Parameter(torch.randn(32, 4, 32) * 0.02)
        self.W_im = nn.Parameter(torch.randn(32, 4, 32) * 0.02)
        mask = torch.zeros(32, 4, 32)
        for o in range(32):
            mask[o, :, (o // 8) * 8:(o // 8 + 1) * 8] = 1
        self.register_buffer("mask", mask)
        self.sigma, self.kappa, self.alpha, self.wquant = 0.08, 3.0, 0.0, 0.0

    def quant(self, z):
        return (1 - self.alpha) * qsoft(z, LEVELS, self.sigma, self.kappa) \
            + self.alpha * qhard(z)

    def encode(self, x):
        h = self.enc(x).reshape(-1, 32, 2)
        return self.quant(torch.complex(h[..., 0], h[..., 1]))

    def weights(self):
        W = torch.complex(self.W_re, self.W_im) * self.mask
        levels = torch.arange(8, dtype=torch.float32) / self.scale
        if self.wquant > 0:
            W = (1 - self.wquant) * qsoft(W, levels, self.sigma * 0.5, self.kappa) \
                + self.wquant * qhard(W, 1.0 / self.scale, 7.0 / self.scale)
        return W

    def forward(self, x_seq):
        B, T, _ = x_seq.shape
        iface = torch.zeros(B, 32, dtype=torch.complex64)
        regs = [torch.zeros(B, 32, dtype=torch.complex64) for _ in range(3)]
        W = self.weights()
        preds = []
        for t in range(T):
            hist = torch.stack([iface] + regs, dim=1)
            acc = (7.0 / self.scale) * self.encode(x_seq[:, t]) \
                + torch.einsum("bhc,ohc->bo", hist, W)
            new_iface = self.quant(acc)
            regs = [iface, regs[0], regs[1]]
            iface = new_iface
            preds.append(self.dec(torch.cat([iface.real, iface.imag], dim=1)))
        return torch.stack(preds, dim=1)


def export_parameters(model):
    """Export exact integer order parameters (SPEC Version 1 format)."""
    with torch.no_grad():
        W = (torch.complex(model.W_re, model.W_im) * model.mask).numpy()
    sources = [[i] * 32 for i in range(256)]
    weights = [[0] * 32 for _ in range(256)]
    # Copy registers: 3 duplicate connections, weight amplitude 1, phase 0
    # copy a symbol exactly under SPEC arithmetic (amp a -> magnitude a).
    for block in range(3):
        for i in range(32):
            row = 32 * (block + 1) + i
            src = 32 * block + i
            sources[row] = [src] * 3 + [row] * 29
            weights[row] = [encode_weight(0, 1, 0)] * 3 + [0] * 29
    # Interface correction rows.
    for o in range(32):
        j = o // 8
        srcs, wgts = [], []
        for h in range(4):
            for c in range(j * 8, (j + 1) * 8):
                srcs.append(32 * h + c)
                value = W[o, h, c]
                amp_level = int(np.clip(np.round(abs(value) * model.scale), 0, 7))
                phase = int(np.mod(np.round(np.angle(value) / (2 * np.pi / 16)), 16))
                wgts.append(encode_weight(phase, amp_level, 0) if amp_level else 0)
        sources[o] = srcs
        weights[o] = wgts
    input_map = [(k, encode_weight(0, 7, 0)) for k in range(32)]
    output_map = [(k, encode_weight(0, 7, 0)) for k in range(32)]
    return Parameters(sources=sources, weights=weights, input_map=input_map,
                      output_map=output_map, gain_shift=model.gain_shift)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gain-shift", type=int, default=3)
    ap.add_argument("--steps-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    Xtr, Ytr = windows(42, 1200)
    Xte, Yte = windows(999, 250)
    mu, sd = Xtr.reshape(-1, 4).mean(0), Xtr.reshape(-1, 4).std(0) + 1e-6
    Xn, Yn = (Xtr - mu) / sd, (Ytr - mu) / sd
    Xtn, Ytn = (Xte - mu) / sd, (Yte - mu) / sd
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(Xn))
    val_idx, fit_idx = perm[:5200], perm[5200:]

    torch.manual_seed(args.seed)
    model = Surrogate(gain_shift=args.gain_shift)
    Xt = torch.tensor(Xn[fit_idx]); Yt = torch.tensor(Yn[fit_idx])

    def eval_rmse(X, Y, ticks=16):
        model.eval(); preds = []
        with torch.no_grad():
            for i in range(0, len(X), 512):
                preds.append(model(torch.tensor(X[i:i + 512, -ticks:]))[:, -1].numpy())
        model.train()
        return float(np.sqrt(np.mean((np.concatenate(preds) - Y) ** 2)))

    history = {"init_val16": eval_rmse(Xn[val_idx], Yn[val_idx])}
    print("init val16", history["init_val16"], flush=True)

    def train(steps, lr, label, ticks=4, bs=256, **schedule):
        steps = max(1, int(steps * args.steps_scale))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        g = torch.Generator().manual_seed(1)
        t0 = time.time()
        for step in range(steps):
            f = min(1.0, step / max(1, steps * 0.85))
            for name, (a, b) in schedule.items():
                if name == "sigma":
                    value = math.exp(math.log(a) + (math.log(b) - math.log(a)) * f)
                else:
                    value = a + (b - a) * f
                setattr(model, name, value)
            idx = torch.randint(len(Xt), (bs,), generator=g)
            xb = Xt[idx][:, -ticks:]
            targets = torch.cat([xb[:, 1:], Yt[idx].unsqueeze(1)], dim=1)
            pred = model(xb)
            loss = F.mse_loss(pred[:, -1], targets[:, -1]) \
                + 0.3 * F.mse_loss(pred, targets) \
                + 1e-6 * torch.complex(model.W_re, model.W_im).abs().mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if (step + 1) % 1000 == 0:
                print(label, step + 1, "loss", round(loss.item(), 6),
                      "val16", round(eval_rmse(Xn[val_idx], Yn[val_idx]), 6),
                      "sec", round(time.time() - t0), flush=True)
        history[label + "_val16"] = eval_rmse(Xn[val_idx], Yn[val_idx])
        print(label, "done val16", history[label + "_val16"],
              "test16", eval_rmse(Xtn, Ytn), flush=True)

    train(5000, 2e-3, "qsoft", sigma=(0.08, 0.02), kappa=(3, 20))
    train(3500, 1e-3, "qsoft2", sigma=(0.02, 0.012), kappa=(20, 40),
          wquant=(0, 1))
    train(3500, 7e-4, "hard", alpha=(0, 1))
    train(2500, 4e-4, "hard2")

    params = export_parameters(model)
    params.save(HERE / "params" / "example.dcp")
    params.save_json(HERE / "params" / "example.json")
    ext = {
        "encoder_weight": model.enc.weight.detach().numpy(),
        "encoder_bias": model.enc.bias.detach().numpy(),
        "decoder_weight": model.dec.weight.detach().numpy(),
        "decoder_bias": model.dec.bias.detach().numpy(),
        "mu": mu, "sd": sd,
    }
    np.savez(HERE / "external_encoder_decoder.npz", **ext)
    torch.save(model.state_dict(), HERE / "surrogate.pt")

    persistence = float(np.sqrt(np.mean((Xtn[:, -1] - Ytn) ** 2)))
    result = {"persistence_rmse": persistence, "history": history,
              "gain_shift": args.gain_shift}
    for k in (1, 2, 4, 8):
        rmse, act = evaluate(params, ext, Xtn, Ytn, ticks_per_input=k, activity=True)
        result[f"integer_rmse_ticks{k}"] = rmse
        if k == 1:
            result["activity_per_tick"] = act
        print(f"exact integer ticks={k} rmse={rmse:.6f}", flush=True)
    print(json.dumps(result, indent=2))
    (HERE / "train_result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
