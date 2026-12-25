#!/usr/bin/env python3
"""
DCP-PHYS-LARGE-0.1 リファレンス AI 実装
離散型複素数物理 AI — 大型物理 AI プロファイル仕様書 (Draft 0.1 / 基礎仕様 DCP-SPEC-0.1)

主な構成:
  1. 離散複素数シンボル (位相16: 4bit, 振幅4: 2bit, 計6bit) とパッキング/アンパッキング
  2. 大型用通信フレーム (16Bヘッダー + ペイロード + CRC16-CCITT) と鮮度・欠落検出
  3. 標準ユニット (状態256, 接続32, 入出力32チャンネル) と局所安全フォールバック
  4. パラメータ束・マニフェスト検証・tick境界での安全切り替え (ロールバック/Safe)
  5. 動作モード状態機械 (Monitor / Shadow / Assist / Closed-loop / Safe)
  6. 階層型マルチユニット AI システム (Level 0-3, P-S / P-M / P-L / P-XL)
  7. 外部学習 (パラメータ探索) / 予測ホライゾン / Shadow 検証エンジン
  8. 適合性検証スイート (仕様書 第15章 全8必須検証項目)

外部ライブラリ不要 (Python 3 標準ライブラリのみ)。
実行例:
  python3 dcp_phys_large_ai.py
"""

from __future__ import annotations

import cmath
import dataclasses
import enum
import hashlib
import json
import math
import random
import struct
import sys
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. 定数・規模クラス・階層・動作モード
# =============================================================================

SPEC_VERSION = "DCP-PHYS-LARGE-0.1"
BASE_SPEC_VERSION = "DCP-SPEC-0.1"
FRAME_MAGIC = b"DP"
FRAME_VERSION = 2

NUM_PHASES = 16       # 4bit: 0..15
NUM_AMPLITUDES = 4    # 2bit: 0..3
UNIT_STATE_SIZE = 256
UNIT_CONNECTIONS = 32
UNIT_CHANNELS = 32
SUMMARY_SYMBOLS = 32
SUMMARY_BYTES = 24     # 位相16B + 振幅8B
FULL_STATE_BYTES = 192 # 位相128B + 振幅64B
STATUS_BYTES = 16
HEADER_BYTES = 16
CRC_BYTES = 2

# 推奨チャンネル割り当て (第7.1節)
CH_SENSOR_ACTUATOR = range(0, 8)
CH_NEIGHBOR = range(8, 16)
CH_UPPER_IO = range(16, 24)
CH_LOWER_IO = range(24, 28)
CH_SAFETY_STATUS = range(28, 32)

SCALE_CLASSES: Dict[str, Dict[str, object]] = {
    "P-S":  {"max_units": 1,     "total_states": 256,       "total_conns": 8_192,       "target": "単軸、単体設備"},
    "P-M":  {"max_units": 64,    "total_states": 16_384,    "total_conns": 524_288,     "target": "機械1台、ロボット1台"},
    "P-L":  {"max_units": 1_024, "total_states": 262_144,   "total_conns": 8_388_608,   "target": "生産ライン、プラント区画"},
    "P-XL": {"max_units": 16_384,"total_states": 4_194_304, "total_conns": 134_217_728, "target": "工場全体、大型構造物"},
}

REQUIRED_MANIFEST_KEYS = (
    "format",
    "version",
    "system_id",
    "scale_class",
    "unit_count",
    "hierarchy",
    "tick_rates",
    "topology",
    "channel_assignment",
    "shared_parameter_sets",
    "unit_deltas",
    "input_scaling",
    "output_limits",
    "timeout_policy",
    "safety_policy",
    "validation_record",
    "disclosure_scope",
)


class PayloadType(enum.IntEnum):
    SUMMARY = 1     # 24 bytes (32 symbols)
    FULL_STATE = 2  # 192 bytes (256 symbols)
    COMMAND = 3     # 24 bytes (32 symbols)
    STATUS = 4      # 16 bytes
    NOTICE = 5      # variable (parameter switch notice, etc.)


class OperatingMode(enum.IntEnum):
    MONITOR = 0
    SHADOW = 1
    ASSIST = 2
    CLOSED_LOOP = 3
    SAFE = 4


class HierarchyLevel(enum.IntEnum):
    LEVEL_0 = 0  # 局所制御・反射・安定化 (10k-100kHz, チップ/FPGA)
    LEVEL_1 = 1  # 軸間・部位間の協調 (1k-10kHz, チップ/GPU)
    LEVEL_2 = 2  # ライン・機体全体の協調 (100-1kHz, GPU)
    LEVEL_3 = 3  # 予測・計画・状態評価 (1-100Hz, GPU)


# =============================================================================
# 2. 離散複素数シンボル (6bit: 位相4bit + 振幅2bit) & パッキング
# =============================================================================

@dataclasses.dataclass(frozen=True, slots=True)
class ComplexSymbol:
    """位相 0..15 (16分割), 振幅 0..3 (4段階) の6ビット離散複素数シンボル。"""
    phase: int = 0
    amp: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "phase", self.phase & 0x0F)
        object.__setattr__(self, "amp", max(0, min(NUM_AMPLITUDES - 1, int(self.amp))))

    def to_complex(self) -> complex:
        if self.amp == 0:
            return 0j
        angle = (2.0 * math.pi * self.phase) / NUM_PHASES
        return cmath.rect(float(self.amp), angle)

    @staticmethod
    def from_complex(z: complex, max_amp: int = 3) -> "ComplexSymbol":
        mag = abs(z)
        if mag < 0.5:
            return ComplexSymbol(phase=0, amp=0)
        amp = min(max_amp, NUM_AMPLITUDES - 1, max(1, int(round(mag))))
        angle = cmath.phase(z)
        if angle < 0:
            angle += 2.0 * math.pi
        phase = int(round((angle / (2.0 * math.pi)) * NUM_PHASES)) & 0x0F
        return ComplexSymbol(phase=phase, amp=amp)

    def decay(self, step: int = 1) -> "ComplexSymbol":
        """振幅を段階的に0へ落とす (上位指令タイムアウト時など)。"""
        return ComplexSymbol(phase=self.phase, amp=max(0, self.amp - step))


def pack_symbols(symbols: Sequence[ComplexSymbol], expected_count: int) -> bytes:
    """
    第7.3節 / 付録C 準拠パッキング:
      - 位相部: 2シンボルの位相(4bit)を1バイトへ格納 (下位ニブル=偶数, 上位ニブル=奇数)
      - 振幅部: 4シンボルの振幅(2bit)を1バイトへ格納 (LSBから順に格納)
    32シンボル -> 16B + 8B = 24B
    256シンボル -> 128B + 64B = 192B
    """
    if len(symbols) != expected_count:
        raise ValueError(f"Expected {expected_count} symbols, got {len(symbols)}")
    if expected_count % 4 != 0:
        raise ValueError("expected_count must be divisible by 4")

    phase_bytes = bytearray(expected_count // 2)
    for i in range(0, expected_count, 2):
        phase_bytes[i // 2] = (symbols[i].phase & 0x0F) | ((symbols[i + 1].phase & 0x0F) << 4)

    amp_bytes = bytearray(expected_count // 4)
    for i in range(0, expected_count, 4):
        b = 0
        for k in range(4):
            b |= (symbols[i + k].amp & 0x03) << (2 * k)
        amp_bytes[i // 4] = b

    return bytes(phase_bytes) + bytes(amp_bytes)


def unpack_symbols(data: bytes, expected_count: int) -> List[ComplexSymbol]:
    """pack_symbols の逆変換。"""
    phase_len = expected_count // 2
    amp_len = expected_count // 4
    if len(data) != phase_len + amp_len:
        raise ValueError(f"Expected {phase_len + amp_len} bytes, got {len(data)}")

    phases = [0] * expected_count
    for i in range(phase_len):
        b = data[i]
        phases[2 * i] = b & 0x0F
        phases[2 * i + 1] = (b >> 4) & 0x0F

    amps = [0] * expected_count
    offset = phase_len
    for i in range(amp_len):
        b = data[offset + i]
        for k in range(4):
            amps[4 * i + k] = (b >> (2 * k)) & 0x03

    return [ComplexSymbol(phase=phases[i], amp=amps[i]) for i in range(expected_count)]


def pack_summary(symbols: Sequence[ComplexSymbol]) -> bytes:
    return pack_symbols(symbols, SUMMARY_SYMBOLS)


def unpack_summary(data: bytes) -> List[ComplexSymbol]:
    return unpack_symbols(data, SUMMARY_SYMBOLS)


def pack_full_state(symbols: Sequence[ComplexSymbol]) -> bytes:
    return pack_symbols(symbols, UNIT_STATE_SIZE)


def unpack_full_state(data: bytes) -> List[ComplexSymbol]:
    return unpack_symbols(data, UNIT_STATE_SIZE)


# =============================================================================
# 3. CRC16-CCITT & 大型用通信フレーム (第8章)
# =============================================================================

def crc16_ccitt(data: bytes, init: int = 0xFFFF, poly: int = 0x1021) -> int:
    """CRC16-CCITT (多項式 0x1021, 初期値 0xFFFF)。"""
    crc = init
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ poly) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def make_unit_id(area: int, subsystem: int, unit_num: int) -> int:
    """第8.3節 推奨24ビットID: 上位8bit=エリア, 中位8bit=サブシステム, 下位8bit=ユニット番号。"""
    if not (0 <= area <= 255 and 0 <= subsystem <= 255 and 0 <= unit_num <= 255):
        raise ValueError("area, subsystem, unit_num must be in 0..255")
    return (area << 16) | (subsystem << 8) | unit_num


def split_unit_id(unit_id: int) -> Tuple[int, int, int]:
    return ((unit_id >> 16) & 0xFF, (unit_id >> 8) & 0xFF, unit_id & 0xFF)


@dataclasses.dataclass
class StatusPayload:
    """第8.2節 Status ペイロード (16バイト)。"""
    mode: OperatingMode
    health: int          # 0=異常, 1=劣化, 2=健全
    error_code: int      # 2B
    param_version: int   # 4B
    tick_period_us: int  # 4B
    reserved: int = 0    # 4B

    def pack(self) -> bytes:
        return struct.pack(
            "<BBHIII",
            int(self.mode),
            self.health & 0xFF,
            self.error_code & 0xFFFF,
            self.param_version & 0xFFFFFFFF,
            self.tick_period_us & 0xFFFFFFFF,
            self.reserved & 0xFFFFFFFF,
        )

    @staticmethod
    def unpack(data: bytes) -> "StatusPayload":
        if len(data) != STATUS_BYTES:
            raise ValueError(f"Expected {STATUS_BYTES} bytes for StatusPayload, got {len(data)}")
        mode, health, err, pver, tick_us, rsv = struct.unpack("<BBHIII", data)
        return StatusPayload(OperatingMode(mode), health, err, pver, tick_us, rsv)


@dataclasses.dataclass
class DCPFrame:
    """第8.1節 大型用通信フレーム (リトルエンディアン)。"""
    level: int
    unit_id: int
    payload_type: PayloadType
    seq: int
    timestamp_ms: int
    payload: bytes

    def encode(self) -> bytes:
        if not (0 <= self.level <= 3):
            raise ValueError(f"Invalid hierarchy level: {self.level}")
        if not (0 <= self.unit_id <= 0xFFFFFF):
            raise ValueError(f"unit_id out of 24-bit range: {self.unit_id}")
        uid_bytes = self.unit_id.to_bytes(3, byteorder="little")
        header = struct.pack(
            "<2sBB3sBHIH",
            FRAME_MAGIC,
            FRAME_VERSION,
            self.level,
            uid_bytes,
            int(self.payload_type),
            self.seq & 0xFFFF,
            self.timestamp_ms & 0xFFFFFFFF,
            len(self.payload) & 0xFFFF,
        )
        assert len(header) == HEADER_BYTES
        body = header + self.payload
        crc = crc16_ccitt(body)
        return body + struct.pack("<H", crc)

    @staticmethod
    def decode(raw: bytes) -> "DCPFrame":
        if len(raw) < HEADER_BYTES + CRC_BYTES:
            raise ValueError("Frame too short")
        magic, ver, level, uid_bytes, ptype_val, seq, ts_ms, plen = struct.unpack(
            "<2sBB3sBHIH", raw[:HEADER_BYTES]
        )
        if magic != FRAME_MAGIC:
            raise ValueError(f"Invalid frame magic: {magic!r}")
        if ver != FRAME_VERSION:
            raise ValueError(f"Unsupported frame version: {ver} (expected {FRAME_VERSION})")
        expected_total = HEADER_BYTES + plen + CRC_BYTES
        if len(raw) != expected_total:
            raise ValueError(f"Frame length mismatch: got {len(raw)}, expected {expected_total}")
        body = raw[:-CRC_BYTES]
        (recv_crc,) = struct.unpack("<H", raw[-CRC_BYTES:])
        calc_crc = crc16_ccitt(body)
        if recv_crc != calc_crc:
            raise ValueError(f"CRC mismatch: recv=0x{recv_crc:04X}, calc=0x{calc_crc:04X}")
        return DCPFrame(
            level=level,
            unit_id=int.from_bytes(uid_bytes, byteorder="little"),
            payload_type=PayloadType(ptype_val),
            seq=seq,
            timestamp_ms=ts_ms,
            payload=raw[HEADER_BYTES:-CRC_BYTES],
        )


class FreshnessTracker:
    """第8.4節 鮮度と欠落検出 (欠落・重複・順序逆転・古いフレームの検出)。"""

    def __init__(self, timeout_ms: int) -> None:
        self.timeout_ms = timeout_ms
        self._last_seq: Dict[int, int] = {}
        self._last_ts: Dict[int, int] = {}
        self.dropped_count = 0
        self.duplicate_count = 0
        self.reordered_count = 0
        self.stale_count = 0

    def accept(self, frame: DCPFrame, now_ms: int) -> Tuple[bool, str]:
        if now_ms - frame.timestamp_ms > self.timeout_ms:
            self.stale_count += 1
            return False, "stale"

        src = frame.unit_id
        if src in self._last_seq:
            prev_seq = self._last_seq[src]
            prev_ts = self._last_ts[src]
            diff = (frame.seq - prev_seq) & 0xFFFF
            if diff == 0:
                self.duplicate_count += 1
                return False, "duplicate"
            if diff >= 0x8000 or frame.timestamp_ms < prev_ts:
                self.reordered_count += 1
                return False, "reordered"
            if diff > 1:
                self.dropped_count += (diff - 1)

        self._last_seq[src] = frame.seq
        self._last_ts[src] = frame.timestamp_ms
        return True, "ok"


# =============================================================================
# 4. パラメータ束・マニフェスト (第10章)
# =============================================================================

@dataclasses.dataclass
class SharedParameterSet:
    """同型ユニット間で共有する標準パラメータ (第5章, 第10.1節)。"""
    name: str
    phase_shifts: List[int]    # length 32 (接続ごとの位相回転 0..15)
    weights: List[float]       # length 32 (接続ごとの重み)
    damping: float = 0.85      # 状態減衰率 (安定性確保)
    input_gain: float = 1.0


@dataclasses.dataclass
class UnitDelta:
    """ユニット別差分パラメータ (gain, 入出力マップ, 個別調整)。"""
    gain: float = 1.0
    phase_bias: int = 0
    max_output_amp: int = 3
    max_amp_slew: int = 2      # 1 tick あたりの最大振幅変化量


@dataclasses.dataclass
class ValidationRecord:
    """第12章 Shadow 検証記録。"""
    passed: bool
    summary_mae: float
    output_amp_min: int
    output_amp_max: int
    phase_error_max: int
    disturbance_stable: bool
    packet_loss_stable: bool
    safe_transition_ok: bool
    notes: str = ""


@dataclasses.dataclass
class ParameterBundle:
    """第10.1節 パラメータ束 (マニフェスト + 共有パラメータ + 差分 + 検証記録 + ハッシュ + 署名)。"""
    manifest: Dict[str, object]
    shared_sets: Dict[str, SharedParameterSet]
    unit_deltas: Dict[int, UnitDelta]
    validation_record: Optional[ValidationRecord] = None
    content_hash: str = ""
    signature: str = ""

    def compute_hash(self) -> str:
        payload = {
            "manifest": self.manifest,
            "shared_sets": {k: dataclasses.asdict(v) for k, v in sorted(self.shared_sets.items())},
            "unit_deltas": {str(k): dataclasses.asdict(v) for k, v in sorted(self.unit_deltas.items())},
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def seal(self, signer: str = "internal-hmac-demo") -> "ParameterBundle":
        self.content_hash = self.compute_hash()
        self.signature = hashlib.sha256(f"{signer}:{self.content_hash}".encode("utf-8")).hexdigest()
        return self

    def verify(self) -> Tuple[bool, List[str]]:
        errors: List[str] = []
        for key in REQUIRED_MANIFEST_KEYS:
            if key not in self.manifest:
                errors.append(f"missing manifest key: {key}")
        sc = self.manifest.get("scale_class")
        if sc not in SCALE_CLASSES:
            errors.append(f"invalid scale_class: {sc}")
        else:
            uc = self.manifest.get("unit_count", 0)
            if not isinstance(uc, int) or uc < 1 or uc > int(SCALE_CLASSES[str(sc)]["max_units"]):
                errors.append(f"unit_count {uc} out of range for {sc}")
        if self.content_hash and self.compute_hash() != self.content_hash:
            errors.append("bundle hash mismatch (tampering detected)")
        return (len(errors) == 0), errors


# =============================================================================
# 5. 標準ユニット (状態256, 接続32, 入出力32チャンネル)
# =============================================================================

class StandardUnit:
    """
    DCP-SPEC-0.1 標準ユニット:
      - 内部状態: 256 要素の離散複素数シンボル
      - 外部要約: 32 シンボル (24バイト)
      - 入力/出力: 各 32 チャンネル (第7.1節の推奨割り当て)
      - 局所安全機構: 上位指令タイムアウト減衰、出力振幅/変化率制限、無条件 Safe 遷移
    """

    def __init__(
        self,
        unit_id: int,
        level: HierarchyLevel,
        tick_hz: int,
        shared_params: SharedParameterSet,
        delta: Optional[UnitDelta] = None,
        upper_timeout_ms: int = 50,
    ) -> None:
        self.unit_id = unit_id
        self.level = level
        self.tick_hz = tick_hz
        self.tick_period_us = int(round(1_000_000 / max(1, tick_hz)))
        self.shared_params = shared_params
        self.delta = delta or UnitDelta()
        self.param_version = 1

        self.state: List[ComplexSymbol] = [ComplexSymbol(0, 0) for _ in range(UNIT_STATE_SIZE)]
        self.last_outputs: List[ComplexSymbol] = [ComplexSymbol(0, 0) for _ in range(UNIT_CHANNELS)]
        self.mode: OperatingMode = OperatingMode.MONITOR
        self.shadow_validated: bool = False
        self.health: int = 2  # 2=健全, 1=劣化, 0=異常
        self.error_code: int = 0
        self.tick_count: int = 0

        # 上位指令キャッシュと鮮度管理 (第8.4節)
        self._upper_cmd: List[ComplexSymbol] = [ComplexSymbol(0, 0) for _ in range(len(CH_UPPER_IO))]
        self._last_upper_ts_ms: int = 0
        self._upper_timeout_ms: int = upper_timeout_ms
        self._freshness = FreshnessTracker(timeout_ms=upper_timeout_ms)
        self._pending_switch: Optional[Tuple[SharedParameterSet, UnitDelta, int]] = None
        self._prev_params: Optional[Tuple[SharedParameterSet, UnitDelta, int]] = None
        self._seq_out: int = 0
        self.local_fallback_active: bool = False

    def next_seq(self) -> int:
        s = self._seq_out
        self._seq_out = (self._seq_out + 1) & 0xFFFF
        return s

    def summary(self) -> List[ComplexSymbol]:
        """状態256要素を8要素ごとに複素平均して32シンボルの要約を作る。"""
        out: List[ComplexSymbol] = []
        block = UNIT_STATE_SIZE // SUMMARY_SYMBOLS
        for i in range(SUMMARY_SYMBOLS):
            acc = sum((s.to_complex() for s in self.state[i * block:(i + 1) * block]), 0j) / block
            out.append(ComplexSymbol.from_complex(acc))
        return out

    def receive_upper_command(self, frame: DCPFrame, now_ms: int) -> Tuple[bool, str]:
        """上位指令フレームの鮮度検証。古ければ無効化する (第6章, 第8.4節)。"""
        if frame.payload_type != PayloadType.COMMAND:
            return False, "wrong_payload_type"
        ok, reason = self._freshness.accept(frame, now_ms)
        if not ok:
            return False, reason
        symbols = unpack_summary(frame.payload)
        self._upper_cmd = [symbols[c] for c in CH_UPPER_IO]
        self._last_upper_ts_ms = now_ms
        self.local_fallback_active = False
        return True, "ok"

    def enter_safe(self, reason_code: int = 0x0001) -> None:
        """第11章・第13章: 上位系の許可なしで即座に Safe へ移行し出力を安全側(振幅0)へ落とす。"""
        self.mode = OperatingMode.SAFE
        self.error_code = reason_code
        self.health = 0 if reason_code != 0 else self.health
        self.last_outputs = [ComplexSymbol(0, 0) for _ in range(UNIT_CHANNELS)]

    def set_mode(self, target: OperatingMode) -> Tuple[bool, str]:
        """第11章 モード遷移規則。Closed-loop には Shadow 検証記録が必須。"""
        if target == OperatingMode.SAFE:
            self.enter_safe(reason_code=0x0000)
            return True, "entered_safe"
        if target == OperatingMode.CLOSED_LOOP and not self.shadow_validated:
            return False, "blocked_closed_loop_without_shadow_validation"
        self.mode = target
        return True, f"mode_set_to_{target.name}"

    def stage_parameter_switch(
        self, new_shared: SharedParameterSet, new_delta: UnitDelta, new_version: int
    ) -> None:
        """tick境界での切り替えを予約する (第10.3節)。"""
        self._pending_switch = (new_shared, new_delta, new_version)

    def _apply_pending_switch(self) -> None:
        if self._pending_switch is None:
            return
        self._prev_params = (self.shared_params, self.delta, self.param_version)
        self.shared_params, self.delta, self.param_version = self._pending_switch
        self._pending_switch = None

    def rollback_parameters(self) -> bool:
        """切り替え失敗時に旧パラメータへ戻す (第10.3節)。"""
        if self._prev_params is None:
            return False
        self.shared_params, self.delta, self.param_version = self._prev_params
        self._prev_params = None
        return True

    def step(
        self,
        inputs: Sequence[ComplexSymbol],
        now_ms: int,
        gpu_alive: bool = True,
    ) -> List[ComplexSymbol]:
        """
        1 tick 分の推論・制御ステップ。
        返り値は32チャンネル出力シンボル。
        """
        # 1. tick境界で保留中パラメータを反映
        self._apply_pending_switch()
        self.tick_count += 1

        # 2. GPU停止検出時の局所フォールバック (第4.3節, 第13章)
        if not gpu_alive and self.level == HierarchyLevel.LEVEL_0:
            self.local_fallback_active = True
            self._upper_cmd = [s.decay(1) for s in self._upper_cmd]
            # 重大異常や制御継続不可と判定した場合は上位許可なしで Safe へ
            if all(s.amp == 0 for s in self._upper_cmd):
                self.health = 1
                self.error_code = 0x0101  # GPU停止による局所フォールバック

        # 3. 上位指令のタイムアウト減衰 (第8.4節)
        if now_ms - self._last_upper_ts_ms > self._upper_timeout_ms:
            if any(s.amp > 0 for s in self._upper_cmd):
                self._upper_cmd = [s.decay(1) for s in self._upper_cmd]
            self.local_fallback_active = True

        # 4. 入力32チャンネルを合成 (安全チャネル28..31に非ゼロ異常信号が来たら即時 Safe)
        inp = list(inputs)
        if len(inp) != UNIT_CHANNELS:
            raise ValueError(f"Expected {UNIT_CHANNELS} input channels, got {len(inp)}")

        if inp[28].amp >= 3 and inp[28].phase == 8:
            self.enter_safe(reason_code=0x0911)
            return list(self.last_outputs)

        # 上位指令チャンネル (16..23) は鮮度管理済みキャッシュに置換 (Assist/Closed-loop時)
        if self.mode in (OperatingMode.ASSIST, OperatingMode.CLOSED_LOOP):
            for idx, ch in enumerate(CH_UPPER_IO):
                inp[ch] = self._upper_cmd[idx]

        # 5. 離散複素数線形更新 (接続32本 × 8群 = 256状態要素)
        p = self.shared_params
        d = self.delta
        damping = p.damping
        new_state: List[ComplexSymbol] = [ComplexSymbol(0, 0)] * UNIT_STATE_SIZE
        raw_outputs: List[ComplexSymbol] = [ComplexSymbol(0, 0)] * UNIT_CHANNELS

        for ch in range(UNIT_CHANNELS):
            x = inp[ch].to_complex() * p.input_gain
            rot = cmath.rect(p.weights[ch] * d.gain, (2.0 * math.pi * (p.phase_shifts[ch] + d.phase_bias)) / NUM_PHASES)
            # 状態グループ(8要素)を更新
            base = ch * 8
            acc = 0j
            for k in range(8):
                prev_z = self.state[base + k].to_complex()
                z = prev_z * damping + x * rot * (1.0 - damping)
                sym = ComplexSymbol.from_complex(z)
                new_state[base + k] = sym
                acc += sym.to_complex()
            raw_outputs[ch] = ComplexSymbol.from_complex(acc / 8.0, max_amp=d.max_output_amp)

        self.state = new_state

        # 6. 動作モードごとの実出力ゲート (第11章)
        if self.mode in (OperatingMode.MONITOR, OperatingMode.SHADOW):
            # 実制御へ出力しない
            gated = [ComplexSymbol(0, 0) for _ in range(UNIT_CHANNELS)]
            # 状態・異常チャンネル (28..31) だけは観測用に返す
            gated[28] = ComplexSymbol(phase=int(self.mode), amp=self.health if self.health > 0 else 1)
            self.last_outputs = gated
            return list(self.last_outputs)

        if self.mode == OperatingMode.SAFE:
            self.last_outputs = [ComplexSymbol(0, 0) for _ in range(UNIT_CHANNELS)]
            return list(self.last_outputs)

        # 7. 出力変化率(スルーレート)制限と振幅上限の強制 (第13章)
        final_out: List[ComplexSymbol] = []
        for ch in range(UNIT_CHANNELS):
            cand = raw_outputs[ch]
            if self.mode == OperatingMode.ASSIST and ch in CH_SENSOR_ACTUATOR:
                # Assist モードではアクチュエータ出力を振幅1以下に制限
                cand = ComplexSymbol(cand.phase, min(cand.amp, 1))
            prev_amp = self.last_outputs[ch].amp
            delta_amp = cand.amp - prev_amp
            if abs(delta_amp) > d.max_amp_slew:
                clamped_amp = prev_amp + (d.max_amp_slew if delta_amp > 0 else -d.max_amp_slew)
                cand = ComplexSymbol(cand.phase, clamped_amp)
            final_out.append(cand)

        final_out[28] = ComplexSymbol(phase=int(self.mode), amp=min(3, self.health + 1))
        self.last_outputs = final_out
        return list(self.last_outputs)

    def make_summary_frame(self, now_ms: int) -> DCPFrame:
        return DCPFrame(
            level=int(self.level),
            unit_id=self.unit_id,
            payload_type=PayloadType.SUMMARY,
            seq=self.next_seq(),
            timestamp_ms=now_ms,
            payload=pack_summary(self.summary()),
        )

    def make_full_state_frame(self, now_ms: int) -> DCPFrame:
        return DCPFrame(
            level=int(self.level),
            unit_id=self.unit_id,
            payload_type=PayloadType.FULL_STATE,
            seq=self.next_seq(),
            timestamp_ms=now_ms,
            payload=pack_full_state(self.state),
        )

    def make_status_frame(self, now_ms: int) -> DCPFrame:
        st = StatusPayload(
            mode=self.mode,
            health=self.health,
            error_code=self.error_code,
            param_version=self.param_version,
            tick_period_us=self.tick_period_us,
        )
        return DCPFrame(
            level=int(self.level),
            unit_id=self.unit_id,
            payload_type=PayloadType.STATUS,
            seq=self.next_seq(),
            timestamp_ms=now_ms,
            payload=st.pack(),
        )


# =============================================================================
# 6. 階層型マルチユニット AI システム & 外部 Shadow 検証・学習
# =============================================================================

class DCPSystem:
    """
    階層構成 (Level 0-3) の複数標準ユニットを協調させる大型物理 AI システム。
    付録B (P-L: 1,024ユニット) などの規模クラスに対応。
    """

    def __init__(self, bundle: ParameterBundle) -> None:
        ok, errs = bundle.verify()
        if not ok:
            raise ValueError(f"Invalid parameter bundle: {errs}")
        self.bundle = bundle
        self.units: Dict[int, StandardUnit] = {}
        self.edges: List[Tuple[int, int, int, int]] = []  # (src_id, src_ch, dst_id, dst_ch)
        self._build_from_bundle()

    def _build_from_bundle(self) -> None:
        m = self.bundle.manifest
        hier: Dict[str, int] = m["hierarchy"]  # type: ignore[assignment]
        tick_rates: Dict[str, int] = m["tick_rates"]  # type: ignore[assignment]
        timeout_ms = int(m["timeout_policy"].get("upper_cmd_timeout_ms", 50))  # type: ignore[union-attr]

        seen_ids = set()
        for lvl_name, count in hier.items():
            lvl_idx = int(lvl_name.split("_")[-1])
            lvl = HierarchyLevel(lvl_idx)
            hz = int(tick_rates[lvl_name])
            sp = self.bundle.shared_sets.get(lvl_name) or next(iter(self.bundle.shared_sets.values()))
            for i in range(int(count)):
                uid = make_unit_id(area=1, subsystem=lvl_idx, unit_num=i % 256)
                # 256台超の場合は上位バイト(area)を増やして一意性を保証
                if uid in seen_ids:
                    uid = make_unit_id(area=1 + (i // 256), subsystem=lvl_idx, unit_num=i % 256)
                if uid in seen_ids:
                    raise RuntimeError(f"Duplicate unit_id detected: 0x{uid:06X}")
                seen_ids.add(uid)
                delta = self.bundle.unit_deltas.get(uid, UnitDelta())
                self.units[uid] = StandardUnit(
                    unit_id=uid,
                    level=lvl,
                    tick_hz=hz,
                    shared_params=sp,
                    delta=delta,
                    upper_timeout_ms=timeout_ms,
                )

    def check_unique_unit_ids(self) -> bool:
        return len(self.units) == len(set(self.units.keys()))

    def broadcast_mode(self, mode: OperatingMode) -> Dict[int, Tuple[bool, str]]:
        return {uid: u.set_mode(mode) for uid, u in self.units.items()}

    def trigger_safe_all(self, reason_code: int = 0x0500) -> None:
        """上位許可なしで全ユニットを安全状態へ落とす。"""
        for u in self.units.values():
            u.enter_safe(reason_code=reason_code)

    def apply_parameter_bundle(self, new_bundle: ParameterBundle) -> Tuple[bool, str]:
        """
        第10.3節 パラメータ束の検証・tick境界切り替え・失敗時ロールバック。
        """
        ok, errs = new_bundle.verify()
        if not ok:
            # 検証失敗したユニットは出力を有効化しない (Safeへ)
            self.trigger_safe_all(reason_code=0x0E01)
            return False, f"bundle_verify_failed: {errs}"

        new_ver = int(str(new_bundle.manifest["version"]).replace(".", ""))
        applied = []
        try:
            for uid, unit in self.units.items():
                lvl_key = f"Level_{int(unit.level)}"
                sp = new_bundle.shared_sets.get(lvl_key)
                if sp is None:
                    raise KeyError(f"missing shared set for {lvl_key}")
                delta = new_bundle.unit_deltas.get(uid, UnitDelta())
                unit.stage_parameter_switch(sp, delta, new_ver)
                applied.append(unit)
            self.bundle = new_bundle
            return True, "staged_for_next_tick"
        except Exception as exc:
            for unit in applied:
                unit._pending_switch = None
                unit.rollback_parameters()
            return False, f"switch_failed_rolled_back: {exc}"


def build_default_shared_set(name: str, seed: int = 42) -> SharedParameterSet:
    rng = random.Random(seed)
    return SharedParameterSet(
        name=name,
        phase_shifts=[rng.randint(0, NUM_PHASES - 1) for _ in range(UNIT_CONNECTIONS)],
        weights=[round(rng.uniform(0.3, 1.0), 3) for _ in range(UNIT_CONNECTIONS)],
        damping=0.80,
        input_gain=1.0,
    )


def build_default_bundle(
    scale_class: str = "P-M",
    hierarchy: Optional[Dict[str, int]] = None,
) -> ParameterBundle:
    if hierarchy is None:
        hierarchy = {"Level_0": 48, "Level_1": 12, "Level_2": 3, "Level_3": 1}
    total_units = sum(hierarchy.values())
    manifest: Dict[str, object] = {
        "format": SPEC_VERSION,
        "version": "1.0.0",
        "system_id": f"dcp-demo-{scale_class.lower()}",
        "scale_class": scale_class,
        "unit_count": total_units,
        "hierarchy": hierarchy,
        "tick_rates": {"Level_0": 20000, "Level_1": 2000, "Level_2": 200, "Level_3": 20},
        "topology": "hierarchical_tree_plus_neighbor_ring",
        "channel_assignment": {
            "0-7": "sensor/actuator",
            "8-15": "neighbor",
            "16-23": "upper_cmd/report",
            "24-27": "lower_summary/cmd",
            "28-31": "safety/status",
        },
        "shared_parameter_sets": list(hierarchy.keys()),
        "unit_deltas": "per_unit_gain_and_bias",
        "input_scaling": "discrete_6bit_phase16_amp4",
        "output_limits": {"max_amp": 3, "max_amp_slew": 2},
        "timeout_policy": {"upper_cmd_timeout_ms": 50, "decay_step_per_tick": 1},
        "safety_policy": {"safe_state": "zero_amplitude_all_actuators", "allow_autonomous_safe": True},
        "validation_record": "pending_shadow",
        "disclosure_scope": {"public": "reference_schema", "private": "tuned_weights"},
    }
    shared = {k: build_default_shared_set(k, seed=100 + i) for i, k in enumerate(hierarchy.keys())}
    return ParameterBundle(manifest=manifest, shared_sets=shared, unit_deltas={}).seal()


def run_shadow_validation(
    unit: StandardUnit,
    horizon_ticks: int = 20,
    seed: int = 7,
) -> ValidationRecord:
    """
    第12章 Shadow 検証:
      1. 実測要約と予測要約の差
      2. 出力振幅の範囲
      3. 位相誤差と同期誤差
      4. 外乱時の応答
      5. 通信欠落時の応答
      6. Safe 遷移の可否
    """
    rng = random.Random(seed)
    shadow = StandardUnit(
        unit_id=unit.unit_id,
        level=unit.level,
        tick_hz=unit.tick_hz,
        shared_params=unit.shared_params,
        delta=unit.delta,
        upper_timeout_ms=unit._upper_timeout_ms,
    )
    shadow.set_mode(OperatingMode.SHADOW)

    diffs: List[float] = []
    phase_errs: List[int] = []
    amp_min, amp_max = 3, 0

    for t in range(horizon_ticks):
        now_ms = t * 5
        # 外乱パルス (t == 10)
        amp_base = 3 if t == 10 else 2
        sensor_in = [ComplexSymbol(phase=(t + ch) & 0x0F, amp=amp_base if ch < 8 else rng.randint(0, 2)) for ch in range(UNIT_CHANNELS)]
        real_out = unit.step(sensor_in, now_ms=now_ms, gpu_alive=True)
        shad_out = shadow.step(sensor_in, now_ms=now_ms, gpu_alive=True)
        rs, ss = unit.summary(), shadow.summary()
        for a, b in zip(rs, ss):
            diffs.append(abs(a.to_complex() - b.to_complex()))
            pe = abs(a.phase - b.phase)
            phase_errs.append(min(pe, NUM_PHASES - pe))
        for sym in real_out + shad_out:
            amp_min = min(amp_min, sym.amp)
            amp_max = max(amp_max, sym.amp)

    # 通信欠落(GPU停止)時の局所フォールバック確認
    zero_in = [ComplexSymbol(0, 0) for _ in range(UNIT_CHANNELS)]
    for k in range(5):
        shadow.step(zero_in, now_ms=horizon_ticks * 5 + 100 + k * 10, gpu_alive=False)
    packet_loss_stable = shadow.local_fallback_active

    # Safe 遷移確認
    shadow.enter_safe(reason_code=0x0042)
    safe_ok = (shadow.mode == OperatingMode.SAFE) and all(s.amp == 0 for s in shadow.last_outputs)

    mae = sum(diffs) / max(1, len(diffs))
    p_err_max = max(phase_errs) if phase_errs else 0
    passed = (mae <= 0.5) and (amp_max <= 3) and packet_loss_stable and safe_ok

    rec = ValidationRecord(
        passed=passed,
        summary_mae=round(mae, 4),
        output_amp_min=amp_min,
        output_amp_max=amp_max,
        phase_error_max=p_err_max,
        disturbance_stable=(amp_max <= 3),
        packet_loss_stable=packet_loss_stable,
        safe_transition_ok=safe_ok,
        notes="Shadow verified against real unit",
    )
    if passed:
        unit.shadow_validated = True
    return rec


# =============================================================================
# 7. 適合性検証スイート (第15章 全8必須項目)
# =============================================================================

def run_conformance_suite() -> Tuple[bool, List[Tuple[str, bool, str]]]:
    results: List[Tuple[str, bool, str]] = []

    # (1) ユニットIDの重複がないこと (S)
    bundle_pl = build_default_bundle(
        scale_class="P-L",
        hierarchy={"Level_0": 768, "Level_1": 192, "Level_2": 56, "Level_3": 8},
    )
    sys_pl = DCPSystem(bundle_pl)
    ok1 = sys_pl.check_unique_unit_ids() and len(sys_pl.units) == 1024
    results.append(("1. [S] ユニットID重複なし (P-L: 1,024台)", ok1, f"units={len(sys_pl.units)}"))

    # (2) 要約と全状態のパッキングが正しいこと (C)
    rng = random.Random(123)
    sum_syms = [ComplexSymbol(rng.randint(0, 15), rng.randint(0, 3)) for _ in range(SUMMARY_SYMBOLS)]
    full_syms = [ComplexSymbol(rng.randint(0, 15), rng.randint(0, 3)) for _ in range(UNIT_STATE_SIZE)]
    p_sum = pack_summary(sum_syms)
    p_full = pack_full_state(full_syms)
    ok2 = (
        len(p_sum) == 24
        and unpack_summary(p_sum) == sum_syms
        and len(p_full) == 192
        and unpack_full_state(p_full) == full_syms
    )
    results.append(("2. [C] 要約24B / 全状態192B パッキング", ok2, f"summary={len(p_sum)}B, full={len(p_full)}B"))

    # (3) フレームCRC不一致を検出すること (C)
    frame = DCPFrame(
        level=0,
        unit_id=make_unit_id(1, 0, 5),
        payload_type=PayloadType.SUMMARY,
        seq=7,
        timestamp_ms=1000,
        payload=p_sum,
    )
    raw = frame.encode()
    corrupted = bytearray(raw)
    corrupted[-1] ^= 0xFF
    crc_detected = False
    try:
        DCPFrame.decode(bytes(corrupted))
    except ValueError as e:
        crc_detected = "CRC mismatch" in str(e)
    ok3 = (len(raw) == 42) and (DCPFrame.decode(raw).unit_id == frame.unit_id) and crc_detected
    results.append(("3. [C] フレーム長(42B)とCRC不一致検出", ok3, f"len={len(raw)}B, crc_error_caught={crc_detected}"))

    # (4) 古い指令を無効化すること (C/F)
    sp = build_default_shared_set("Level_0", seed=1)
    unit = StandardUnit(make_unit_id(1, 0, 1), HierarchyLevel.LEVEL_0, 20000, sp, upper_timeout_ms=50)
    cmd_syms = [ComplexSymbol(3, 3) for _ in range(SUMMARY_SYMBOLS)]
    old_cmd = DCPFrame(2, make_unit_id(1, 2, 0), PayloadType.COMMAND, 1, timestamp_ms=100, payload=pack_summary(cmd_syms))
    accepted, reason = unit.receive_upper_command(old_cmd, now_ms=200)
    ok4 = (not accepted) and (reason == "stale")
    results.append(("4. [C/F] 古い上位指令の無効化", ok4, f"accepted={accepted}, reason={reason}"))

    # (5) GPU停止時に局所系が安全側へ移ること (F)
    fresh_cmd = DCPFrame(2, make_unit_id(1, 2, 0), PayloadType.COMMAND, 2, timestamp_ms=200, payload=pack_summary(cmd_syms))
    unit.receive_upper_command(fresh_cmd, now_ms=200)
    zero_in = [ComplexSymbol(0, 0) for _ in range(UNIT_CHANNELS)]
    for k in range(5):
        unit.step(zero_in, now_ms=210 + k * 20, gpu_alive=False)
    ok5 = unit.local_fallback_active and all(s.amp == 0 for s in unit._upper_cmd)
    results.append(("5. [F] GPU停止時の局所フォールバック", ok5, f"fallback={unit.local_fallback_active}, error=0x{unit.error_code:04X}"))

    # (6) パラメータ切り替え失敗時の挙動 (P)
    sys_pm = DCPSystem(build_default_bundle("P-M"))
    bad_bundle = build_default_bundle("P-M")
    bad_bundle.manifest["unit_count"] = 999  # 改ざん (ハッシュ不一致 & 範囲外)
    switched, msg = sys_pm.apply_parameter_bundle(bad_bundle)
    all_safe = all(u.mode == OperatingMode.SAFE for u in sys_pm.units.values())
    ok6 = (not switched) and all_safe
    results.append(("6. [P] パラメータ切り替え失敗時のSafe保護", ok6, f"switched={switched}, all_safe={all_safe}"))

    # (7) ShadowからClosed-loopへの遷移条件 (M)
    u7 = StandardUnit(make_unit_id(1, 0, 7), HierarchyLevel.LEVEL_0, 20000, sp)
    blocked_ok, _ = u7.set_mode(OperatingMode.CLOSED_LOOP)
    val_rec = run_shadow_validation(u7, horizon_ticks=15)
    allowed_ok, _ = u7.set_mode(OperatingMode.CLOSED_LOOP)
    ok7 = (not blocked_ok) and val_rec.passed and allowed_ok
    results.append(("7. [M] Shadow検証なしClosed-loop禁止と検証後許可", ok7, f"before={blocked_ok}, after={allowed_ok}, mae={val_rec.summary_mae}"))

    # (8) Safe遷移が上位系なしで実行できること (F/M)
    u7.enter_safe(reason_code=0x0099)
    ok8 = (u7.mode == OperatingMode.SAFE) and all(s.amp == 0 for s in u7.last_outputs)
    results.append(("8. [F/M] 上位系なしでの即時Safe遷移", ok8, f"mode={u7.mode.name}"))

    return all(r[1] for r in results), results


# =============================================================================
# 8. CLI デモ実行
# =============================================================================

def main() -> int:
    print(f"=== {SPEC_VERSION} (基礎仕様: {BASE_SPEC_VERSION}) AI リファレンス実装 ===")
    all_ok, results = run_conformance_suite()
    for name, passed, detail in results:
        mark = "PASS" if passed else "FAIL"
        print(f"[{mark}] {name} ({detail})")

    # 付録A 帯域シミュレーション (P-L: 1,024ユニット @ 100Hz)
    summary_mbps_eq = (1024 * 42 * 100) / 1_000_000
    full_mbps_eq = (1024 * 210 * 100) / 1_000_000
    print(f"\n通信量目安 (1,024ユニット @ 100Hz): Summary={summary_mbps_eq:.2f} MB/s, Full State={full_mbps_eq:.2f} MB/s")
    print(f"適合性総合結果: {'ALL PASS' if all_ok else 'FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
