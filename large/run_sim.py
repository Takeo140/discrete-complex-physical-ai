#!/usr/bin/env python3
"""
DCP-PHYS-LARGE-0.1 物理制御シミュレーション
  - 制御対象: 1軸サーボモーター (角速度・位置の1次遅れ＋慣性モデル)
  - フェーズ: Monitor -> Shadow -> Assist -> Closed-loop (外乱あり) -> GPU停止 (局所フォールバック) -> Safe
  - 出力: 数値ログ + グラフ画像 (dcp_simulation.png)
"""

import math
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# 既存のリファレンス実装を読み込み
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dcp_phys_large_ai as dcp


def encode_signed_to_symbol(val: float, scale: float = 1.0) -> dcp.ComplexSymbol:
    """実数誤差/指令(-scale..+scale)を離散複素数シンボルに変換 (正=位相0, 負=位相8)。"""
    norm = val / max(1e-6, scale)
    mag = min(3.0, abs(norm) * 3.0)
    if mag < 0.35:
        return dcp.ComplexSymbol(0, 0)
    amp = min(3, max(1, int(round(mag))))
    phase = 0 if norm >= 0 else 8
    return dcp.ComplexSymbol(phase=phase, amp=amp)


def decode_symbol_to_signed(sym: dcp.ComplexSymbol) -> float:
    """離散複素数シンボルを実数制御入力 (-3..+3) に復号 (実部 cos(theta)*amp)。"""
    return sym.to_complex().real


def make_sensor_frame(error: float, velocity: float, emergency: bool = False):
    inps = [dcp.ComplexSymbol(0, 0) for _ in range(dcp.UNIT_CHANNELS)]
    err_sym = encode_signed_to_symbol(error, scale=1.0)
    vel_sym = encode_signed_to_symbol(velocity, scale=1.5)
    # センサーチャンネル 0..7
    inps[0] = err_sym
    inps[1] = vel_sym
    if emergency:
        inps[28] = dcp.ComplexSymbol(phase=8, amp=3)
    return inps


def eval_params(sp: dcp.SharedParameterSet, ticks: int = 80) -> float:
    """外部学習用の評価関数: ステップ目標への追従 MAE。"""
    unit = dcp.StandardUnit(
        unit_id=dcp.make_unit_id(1, 0, 1),
        level=dcp.HierarchyLevel.LEVEL_0,
        tick_hz=200,
        shared_params=sp,
        delta=dcp.UnitDelta(gain=1.0, phase_bias=0, max_output_amp=3, max_amp_slew=3),
        upper_timeout_ms=60,
    )
    unit.shadow_validated = True
    unit.set_mode(dcp.OperatingMode.CLOSED_LOOP)

    pos, vel = 0.0, 0.0
    dt = 0.05
    err_sum = 0.0
    for t in range(ticks):
        target = 1.0 if t >= 5 else 0.0
        err = target - pos
        cmd_syms = [dcp.ComplexSymbol(0, 0)] * dcp.SUMMARY_SYMBOLS
        cmd_syms[16] = encode_signed_to_symbol(err, scale=1.0)
        frame = dcp.DCPFrame(2, dcp.make_unit_id(1, 2, 0), dcp.PayloadType.COMMAND, t, t * 5, dcp.pack_summary(cmd_syms))
        unit.receive_upper_command(frame, now_ms=t * 5)

        out = unit.step(make_sensor_frame(err, vel), now_ms=t * 5, gpu_alive=True)
        u = decode_symbol_to_signed(out[0]) * 0.55 + decode_symbol_to_signed(out[16]) * 0.45
        vel = 0.80 * vel + u * dt * 2.5
        pos += vel * dt
        err_sum += abs(err)
    return err_sum / ticks


def external_train_parameters(seed: int = 42, iterations: int = 120):
    """第12章: 外部でのパラメータ探索 (ランダムサーチ + 局所微調整)。"""
    rng = random.Random(seed)
    best_sp = dcp.SharedParameterSet(
        name="Level_0_motor",
        phase_shifts=[0] * dcp.UNIT_CONNECTIONS,
        weights=[0.5] * dcp.UNIT_CONNECTIONS,
        damping=0.55,
        input_gain=1.0,
    )
    best_loss = eval_params(best_sp)
    init_loss = best_loss

    for i in range(iterations):
        cand = dcp.SharedParameterSet(
            name="Level_0_motor",
            phase_shifts=list(best_sp.phase_shifts),
            weights=list(best_sp.weights),
            damping=max(0.1, min(0.85, best_sp.damping + rng.uniform(-0.12, 0.12))),
            input_gain=max(0.5, min(2.0, best_sp.input_gain + rng.uniform(-0.2, 0.2))),
        )
        # 誤差チャンネル(0), 速度ダンピング(1), 上位指令(16)を中心に調整
        cand.weights[0] = max(0.1, min(2.5, cand.weights[0] + rng.uniform(-0.35, 0.35)))
        cand.weights[1] = max(0.0, min(1.5, cand.weights[1] + rng.uniform(-0.25, 0.25)))
        cand.weights[16] = max(0.1, min(2.5, cand.weights[16] + rng.uniform(-0.35, 0.35)))
        cand.phase_shifts[0] = 0
        cand.phase_shifts[16] = 0
        cand.phase_shifts[1] = 8  # 速度の逆位相 = 簡易D項(減衰)

        loss = eval_params(cand)
        if loss < best_loss:
            best_loss = loss
            best_sp = cand

    return best_sp, init_loss, best_loss


def main():
    # 1. 外部学習でパラメータ最適化
    trained_sp, init_loss, trained_loss = external_train_parameters(seed=42, iterations=120)
    print(f"External training MAE: {init_loss:.4f} -> {trained_loss:.4f}")

    # 2. 実機ユニット作成
    unit = dcp.StandardUnit(
        unit_id=dcp.make_unit_id(1, 0, 1),
        level=dcp.HierarchyLevel.LEVEL_0,
        tick_hz=200,
        shared_params=trained_sp,
        delta=dcp.UnitDelta(gain=1.0, phase_bias=0, max_output_amp=3, max_amp_slew=3),
        upper_timeout_ms=40,
    )

    # タイムライン設定 (全 220 ticks = 11.0秒相当, 1 tick = 50ms)
    #   0- 24: Monitor      (実出力なし)
    #  25- 54: Shadow       (並行検証, 実出力なし)
    #  55- 89: Assist       (振幅上限1で限定制御)
    #  90-149: Closed-loop  (実制御, tick 120-124 に外乱注入)
    # 150-189: GPU Stop     (上位通信断 -> 局所フォールバックで指令減衰)
    # 190-219: Safe         (安全チャンネル発報 -> 即時振幅0)
    total_ticks = 220
    dt = 0.05
    pos, vel = 0.0, 0.0

    ts, targets, positions, control_u, upper_amps, modes, fallback_flags = [], [], [], [], [], [], []
    seq = 0

    for t in range(total_ticks):
        now_ms = t * 50
        # モード遷移
        if t == 25:
            unit.set_mode(dcp.OperatingMode.SHADOW)
        elif t == 55:
            # Shadow 検証を実行してから次フェーズへ
            val_rec = dcp.run_shadow_validation(unit, horizon_ticks=15, seed=7)
            print(f"Shadow validation: passed={val_rec.passed}, mae={val_rec.summary_mae}, safe_ok={val_rec.safe_transition_ok}")
            unit.set_mode(dcp.OperatingMode.ASSIST)
        elif t == 90:
            unit.set_mode(dcp.OperatingMode.CLOSED_LOOP)

        # 目標値 (0.0 -> 1.0 -> 0.5)
        if t < 15:
            target = 0.0
        elif t < 130:
            target = 1.0
        else:
            target = 0.6

        err = target - pos
        gpu_alive = not (150 <= t < 190)
        emergency = (t >= 190)

        # 上位指令フレーム送信 (GPU稼働中のみ)
        if gpu_alive and not emergency:
            cmd_syms = [dcp.ComplexSymbol(0, 0)] * dcp.SUMMARY_SYMBOLS
            cmd_syms[16] = encode_signed_to_symbol(err, scale=1.0)
            frame = dcp.DCPFrame(
                level=2,
                unit_id=dcp.make_unit_id(1, 2, 0),
                payload_type=dcp.PayloadType.COMMAND,
                seq=seq,
                timestamp_ms=now_ms,
                payload=dcp.pack_summary(cmd_syms),
            )
            seq = (seq + 1) & 0xFFFF
            unit.receive_upper_command(frame, now_ms=now_ms)

        # ユニット推論ステップ
        out = unit.step(make_sensor_frame(err, vel, emergency=emergency), now_ms=now_ms, gpu_alive=gpu_alive)
        u = decode_symbol_to_signed(out[0]) * 0.55 + decode_symbol_to_signed(out[16]) * 0.45

        # 外乱パルス (tick 120..124)
        disturbance = -2.2 if 120 <= t <= 124 else 0.0
        # サーボ物理モデル更新
        vel = 0.80 * vel + (u + disturbance) * dt * 2.5
        pos += vel * dt

        ts.append(t * dt)
        targets.append(target)
        positions.append(pos)
        control_u.append(u)
        upper_amps.append(unit._upper_cmd[0].amp)
        modes.append(unit.mode.name)
        fallback_flags.append(unit.local_fallback_active)

    # 区間別メトリクス出力
    def mean_abs_err(start_t, end_t):
        return sum(abs(targets[i] - positions[i]) for i in range(start_t, end_t)) / (end_t - start_t)

    print(f"MAE Monitor      (  0- 24): {mean_abs_err(0, 25):.4f}")
    print(f"MAE Shadow       ( 25- 54): {mean_abs_err(25, 55):.4f}")
    print(f"MAE Assist       ( 55- 89): {mean_abs_err(55, 90):.4f}")
    print(f"MAE Closed-loop  ( 90-119): {mean_abs_err(90, 120):.4f}")
    print(f"Peak dist err    (120-135): {max(abs(targets[i]-positions[i]) for i in range(120,136)):.4f}")
    print(f"MAE Recovery     (136-149): {mean_abs_err(136, 150):.4f}")
    print(f"Upper amp after GPU stop (t=155): {upper_amps[155]}")
    print(f"Control u in Safe (t=195): {control_u[195]:.4f}, mode={modes[195]}")

    # グラフ描画
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.1]})
    fig.patch.set_facecolor("#FFFFFF")

    bands = [
        (0,    25*dt,  "#E2E8F0", "Monitor"),
        (25*dt, 55*dt, "#DBEAFE", "Shadow"),
        (55*dt, 90*dt, "#FEF3C7", "Assist"),
        (90*dt, 150*dt,"#DCFCE7", "Closed-loop"),
        (150*dt,190*dt,"#FFEDD5", "GPU Stop\n(Fallback)"),
        (190*dt,220*dt,"#FEE2E2", "Safe"),
    ]
    for ax in (ax1, ax2):
        for x0, x1, color, _ in bands:
            ax.axvspan(x0, x1, color=color, alpha=0.55, zorder=0)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)

    for x0, x1, _, label in bands:
        ax1.text((x0 + x1) / 2, 1.24, label, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E293B")

    ax1.plot(ts, targets, linestyle="--", color="#475569", linewidth=1.8, label="Target Position")
    ax1.plot(ts, positions, color="#0F4C81", linewidth=2.3, label="Actual Position (Servo Plant)")
    ax1.axvspan(120*dt, 125*dt, color="#DC2626", alpha=0.18, label="Disturbance Pulse (-2.2)")
    ax1.set_ylim(-0.25, 1.38)
    ax1.set_ylabel("Position (normalized)", fontsize=10, color="#1E293B")
    ax1.set_title("DCP-PHYS-LARGE-0.1  |  Mode Progression, Disturbance, GPU-Stop Fallback & Safe Shutdown", fontsize=12, fontweight="bold", pad=12, color="#0F172A")
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    ax2.plot(ts, control_u, color="#0D9488", linewidth=1.9, label="Actuator Control u (decoded 6-bit)")
    ax2.step(ts, [a * 0.5 for a in upper_amps], where="post", color="#EA580C", linewidth=1.6, linestyle="-.", label="Upper Cmd Amp (x0.5)")
    ax2.axhline(0, color="#334155", linewidth=0.8)
    ax2.set_ylabel("Control / Cmd", fontsize=10, color="#1E293B")
    ax2.set_xlabel("Time (seconds, 1 tick = 50 ms)", fontsize=10, color="#1E293B")
    ax2.set_ylim(-2.1, 2.1)
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    out_png = "dcp_simulation.png"
    plt.savefig(out_png, dpi=160, bbox_inches="tight")
    print(f"Saved chart: {os.path.abspath(out_png)}")


if __name__ == "__main__":
    main()
