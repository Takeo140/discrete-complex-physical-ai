#!/usr/bin/env python3
"""
DCP-PHYS-LARGE-0.1  P-M クラス (64ユニット) 階層協調シミュレーション
  構成:
    Level 0: 48 ユニット (局所サーボ軸・隣接リング結合)
    Level 1: 12 ユニット (4軸ごとのグループ協調)
    Level 2:  3 ユニット (16軸ごとの区画協調)
    Level 3:  1 ユニット (ライン全体予測・監督)
    合計:    64 ユニット (P-M)
"""

import math
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dcp_phys_large_ai as dcp


def encode_signed_to_symbol(val: float, scale: float = 1.0) -> dcp.ComplexSymbol:
    norm = val / max(1e-6, scale)
    mag = min(3.0, abs(norm) * 3.0)
    if mag < 0.35:
        return dcp.ComplexSymbol(0, 0)
    amp = min(3, max(1, int(round(mag))))
    phase = 0 if norm >= 0 else 8
    return dcp.ComplexSymbol(phase=phase, amp=amp)


def decode_symbol_to_signed(sym: dcp.ComplexSymbol) -> float:
    return sym.to_complex().real


def make_tuned_shared_set(name: str) -> dcp.SharedParameterSet:
    """外部学習済みの標準共有パラメータ (同型ユニット間で共有)。"""
    sp = dcp.SharedParameterSet(
        name=name,
        phase_shifts=[0] * dcp.UNIT_CONNECTIONS,
        weights=[0.5] * dcp.UNIT_CONNECTIONS,
        damping=0.45,
        input_gain=1.15,
    )
    sp.weights[0] = 1.95   # センサー誤差 (P項)
    sp.weights[1] = 0.85   # 速度 (D項)
    sp.phase_shifts[1] = 8 # 逆位相で減衰
    sp.weights[8] = 0.30   # 隣接ユニット協調入力
    sp.weights[16] = 1.85  # 上位指令
    return sp


def main() -> None:
    rng = random.Random(2026)

    # 1. P-M (64ユニット) パラメータ束を構築
    hierarchy = {"Level_0": 48, "Level_1": 12, "Level_2": 3, "Level_3": 1}
    bundle = dcp.build_default_bundle(scale_class="P-M", hierarchy=hierarchy)
    for k in hierarchy:
        bundle.shared_sets[k] = make_tuned_shared_set(k)
    bundle.manifest["timeout_policy"] = {"upper_cmd_timeout_ms": 40, "decay_step_per_tick": 1}
    bundle.seal()

    system = dcp.DCPSystem(bundle)
    assert system.check_unique_unit_ids()
    assert len(system.units) == 64

    l0_units = [u for u in system.units.values() if u.level == dcp.HierarchyLevel.LEVEL_0]
    l1_units = [u for u in system.units.values() if u.level == dcp.HierarchyLevel.LEVEL_1]
    l2_units = [u for u in system.units.values() if u.level == dcp.HierarchyLevel.LEVEL_2]
    l3_units = [u for u in system.units.values() if u.level == dcp.HierarchyLevel.LEVEL_3]

    # ユニット別のわずかな個体差 (差分パラメータ)
    for i, u in enumerate(l0_units):
        u.delta = dcp.UnitDelta(
            gain=0.92 + 0.16 * ((i % 7) / 6.0),
            phase_bias=0,
            max_output_amp=3,
            max_amp_slew=3,
        )
        u._upper_timeout_ms = 40
        u._freshness = dcp.FreshnessTracker(timeout_ms=40)

    n_axes = len(l0_units)
    pos = np.zeros(n_axes, dtype=float)
    vel = np.zeros(n_axes, dtype=float)
    dt = 0.05
    total_ticks = 180

    # ログ配列
    ts = np.arange(total_ticks) * dt
    pos_hist = np.zeros((n_axes, total_ticks), dtype=float)
    err_hist = np.zeros((n_axes, total_ticks), dtype=float)
    target_hist = np.zeros(total_ticks, dtype=float)
    fallback_count_hist = np.zeros(total_ticks, dtype=int)
    safe_count_hist = np.zeros(total_ticks, dtype=int)
    frame_bytes_hist = np.zeros(total_ticks, dtype=int)

    shadow_pass_count = 0
    shadow_mae_list = []

    for t in range(total_ticks):
        now_ms = t * 50

        # モード遷移
        if t == 20:
            system.broadcast_mode(dcp.OperatingMode.SHADOW)
        elif t == 40:
            # Shadow 検証を全 Level 0 ユニットで実施
            for u in l0_units:
                rec = dcp.run_shadow_validation(u, horizon_ticks=8, seed=10 + (u.unit_id & 0xFF))
                if rec.passed:
                    shadow_pass_count += 1
                shadow_mae_list.append(rec.summary_mae)
            for u in l1_units + l2_units + l3_units:
                u.shadow_validated = True
            system.broadcast_mode(dcp.OperatingMode.ASSIST)
        elif t == 65:
            system.broadcast_mode(dcp.OperatingMode.CLOSED_LOOP)
        elif t == 155:
            # 上位許可なしで全64ユニットを即時 Safe へ
            system.trigger_safe_all(reason_code=0x0500)

        # 目標軌道 (軸ごとに少し位相差を持たせたライン協調目標)
        base_target = 0.0 if t < 15 else (1.0 if t < 115 else 0.7)
        target_hist[t] = base_target

        gpu_alive = not (125 <= t < 155)
        bytes_this_tick = 0

        # Level 3 -> Level 2 -> Level 1 -> Level 0 への要約/指令フレーム集計 (実エンコード検証)
        if gpu_alive and t < 155:
            # Level 1 (12台) から要約フレーム (42B)
            for u1 in l1_units:
                f = u1.make_summary_frame(now_ms)
                bytes_this_tick += len(f.encode())
            # Level 2 (3台) から要約フレーム
            for u2 in l2_units:
                f = u2.make_summary_frame(now_ms)
                bytes_this_tick += len(f.encode())
            # Level 3 (1台) から要約フレーム
            for u3 in l3_units:
                f = u3.make_summary_frame(now_ms)
                bytes_this_tick += len(f.encode())

        # Level 0 (48軸) の更新
        next_pos = pos.copy()
        next_vel = vel.copy()
        u_ctrl_all = np.zeros(n_axes, dtype=float)

        for i, unit in enumerate(l0_units):
            err = base_target - pos[i]
            # 隣接軸 (i-1, i+1) との誤差を協調チャンネルに投入
            left_err = pos[(i - 1) % n_axes] - pos[i]
            right_err = pos[(i + 1) % n_axes] - pos[i]
            neighbor_sym = encode_signed_to_symbol(0.5 * (left_err + right_err), scale=1.0)

            inps = [dcp.ComplexSymbol(0, 0) for _ in range(dcp.UNIT_CHANNELS)]
            inps[0] = encode_signed_to_symbol(err, scale=1.0)
            inps[1] = encode_signed_to_symbol(vel[i], scale=1.5)
            inps[8] = neighbor_sym

            # GPU稼働中のみ上位指令フレームを送信
            if gpu_alive and t < 155:
                parent_l1 = l1_units[i // 4]
                cmd_syms = [dcp.ComplexSymbol(0, 0)] * dcp.SUMMARY_SYMBOLS
                cmd_syms[16] = encode_signed_to_symbol(err, scale=1.0)
                cmd_frame = dcp.DCPFrame(
                    level=1,
                    unit_id=parent_l1.unit_id,
                    payload_type=dcp.PayloadType.COMMAND,
                    seq=parent_l1.next_seq(),
                    timestamp_ms=now_ms,
                    payload=dcp.pack_summary(cmd_syms),
                )
                raw_cmd = cmd_frame.encode()
                bytes_this_tick += len(raw_cmd)
                unit.receive_upper_command(cmd_frame, now_ms=now_ms)

            out = unit.step(inps, now_ms=now_ms, gpu_alive=gpu_alive)
            u_val = decode_symbol_to_signed(out[0]) * 0.55 + decode_symbol_to_signed(out[16]) * 0.45
            u_ctrl_all[i] = u_val

            # 局所外乱: tick 90..95 に軸10..15のみ強い外乱 (-2.4)
            dist = -2.4 if (90 <= t <= 95 and 10 <= i <= 15) else 0.0
            # 微小なプロセスノイズ
            noise = rng.uniform(-0.02, 0.02) if t < 155 else 0.0
            # 隣接軸との弱い物理結合 (ライン上の張力/振動)
            mech_couple = 0.08 * ((pos[(i - 1) % n_axes] - pos[i]) + (pos[(i + 1) % n_axes] - pos[i]))

            nv = 0.80 * vel[i] + (u_val + dist + noise + mech_couple) * dt * 2.5
            np_val = pos[i] + nv * dt
            next_vel[i] = nv
            next_pos[i] = np_val

            pos_hist[i, t] = np_val
            err_hist[i, t] = base_target - np_val

        pos = next_pos
        vel = next_vel
        fallback_count_hist[t] = sum(1 for u in l0_units if u.local_fallback_active)
        safe_count_hist[t] = sum(1 for u in system.units.values() if u.mode == dcp.OperatingMode.SAFE)
        frame_bytes_hist[t] = bytes_this_tick

    # 集計ログ
    healthy_axes = [i for i in range(n_axes) if not (10 <= i <= 15)]
    fault_axes = list(range(10, 16))
    print(f"Total units: {len(system.units)} (L0={len(l0_units)}, L1={len(l1_units)}, L2={len(l2_units)}, L3={len(l3_units)})")
    print(f"Shadow validation pass: {shadow_pass_count}/{len(l0_units)} (avg summary MAE={np.mean(shadow_mae_list):.4f})")
    print(f"Closed-loop steady MAE (t=65..89, all 48 axes): {np.mean(np.abs(err_hist[:, 65:90])):.4f}")
    print(f"During disturbance (t=90..102): faulted(10-15) peak={np.max(np.abs(err_hist[fault_axes, 90:103])):.4f}, "
          f"healthy(other 42) avg MAE={np.mean(np.abs(err_hist[healthy_axes, 90:103])):.4f}")
    print(f"Post-recovery MAE (t=105..114, all 48 axes): {np.mean(np.abs(err_hist[:, 105:115])):.4f}")
    print(f"GPU stop fallback active L0 units (t=135): {fallback_count_hist[135]}/48")
    print(f"Safe shutdown units (t=160): {safe_count_hist[160]}/64")
    print(f"Avg frame traffic during active control: {np.mean(frame_bytes_hist[40:125]):.0f} B/tick "
          f"({np.mean(frame_bytes_hist[40:125]) * 20 / 1000:.2f} kB/s @ 20Hz sim)")

    # グラフ作成 (3パネル)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(11.5, 9.0), sharex=True, gridspec_kw={"height_ratios": [2.0, 1.8, 1.1]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    bands = [
        (0,      20*dt,  "#E2E8F0", "Monitor"),
        (20*dt,  40*dt,  "#DBEAFE", "Shadow"),
        (40*dt,  65*dt,  "#FEF3C7", "Assist"),
        (65*dt,  125*dt, "#DCFCE7", "Closed-loop"),
        (125*dt, 155*dt, "#FFEDD5", "GPU Stop\n(Fallback)"),
        (155*dt, 180*dt, "#FEE2E2", "Safe"),
    ]
    for x0, x1, color, label in bands:
        ax1.axvspan(x0, x1, color=color, alpha=0.50, zorder=0)
        ax1.text((x0 + x1) / 2, 1.24, label, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E293B")
        ax3.axvspan(x0, x1, color=color, alpha=0.45, zorder=0)

    # Panel 1: 48軸の位置応答
    for i in healthy_axes:
        ax1.plot(ts, pos_hist[i], color="#64748B", alpha=0.18, linewidth=0.8)
    ax1.plot(ts, target_hist, linestyle="--", color="#334155", linewidth=1.8, label="Target Position")
    ax1.plot(ts, np.mean(pos_hist[healthy_axes], axis=0), color="#0F4C81", linewidth=2.3, label="Healthy Axes Mean (42 units)")
    ax1.plot(ts, np.mean(pos_hist[fault_axes], axis=0), color="#DC2626", linewidth=2.0, label="Disturbed Axes Mean (10-15)")
    ax1.axvspan(90*dt, 96*dt, color="#DC2626", alpha=0.15)
    ax1.set_ylim(-0.15, 1.38)
    ax1.set_ylabel("Position (norm)", fontsize=10)
    ax1.set_title("DCP-PHYS-LARGE-0.1  |  P-M Class (64 Units: L0=48, L1=12, L2=3, L3=1) Coordination Simulation",
                  fontsize=12, fontweight="bold", pad=12, color="#0F172A")
    ax1.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    # Panel 2: 全48軸の絶対誤差ヒートマップ
    im = ax2.imshow(
        np.abs(err_hist),
        aspect="auto",
        origin="lower",
        extent=[ts[0], ts[-1], 0, n_axes - 1],
        cmap="magma_r",
        vmin=0.0,
        vmax=1.0,
    )
    ax2.set_ylabel("Level 0 Axis ID (0-47)", fontsize=10)
    ax2.set_title("Absolute Tracking Error Across All 48 Level 0 Axes (Local Disturbance Isolated at Axes 10-15, t=4.5s)",
                  fontsize=9.5, color="#1E293B", pad=5)
    cbar = fig.colorbar(im, ax=ax2, pad=0.012, aspect=20)
    cbar.set_label("|Error|", fontsize=8.5)

    # Panel 3: Fallback / Safe ユニット数推移
    ax3.plot(ts, fallback_count_hist, color="#EA580C", linewidth=2.1, label="Level 0 in Local Fallback (/48)")
    ax3.plot(ts, safe_count_hist, color="#B91C1C", linewidth=2.1, linestyle="--", label="All Units in Safe Mode (/64)")
    ax3.set_ylim(-3, 70)
    ax3.set_ylabel("Unit Count", fontsize=10)
    ax3.set_xlabel("Time (seconds, 1 tick = 50 ms)", fontsize=10)
    ax3.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax3.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    out_png = "dcp_simulation_pm64.png"
    plt.savefig(out_png, dpi=160, bbox_inches="tight")
    print(f"Saved chart: {os.path.abspath(out_png)}")


if __name__ == "__main__":
    main()
