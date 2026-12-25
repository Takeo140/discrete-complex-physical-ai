# DCP-PHYS-LARGE-0.1 実装・シミュレーション一式

`DCP-PHYS-LARGE-0.1`（離散型複素数物理 AI 大型物理 AI プロファイル仕様書 / 基礎仕様: `DCP-SPEC-0.1`）のリファレンス実装と、1軸 / 64台（P-M） / 1,024台（P-L・付録B）のシミュレーション一式です。

## 含まれるファイル
- `dcp_phys_large_ai.py` : コア実装・第15章 適合性検証 8 項目（標準ライブラリのみ）
- `run_sim.py` : 1軸サーボ制御シミュレーション（外部学習・Shadow検証・外乱・GPU停止・Safe）
- `run_sim_pm64.py` : P-M クラス（64台: L0=48, L1=12, L2=3, L3=1）階層協調シミュレーション
- `run_sim_pl1024.py` : P-L クラス（1,024台: L0=768, L1=192, L2=56, L3=8）階層協調シミュレーション
- `dcp_simulation.png` / `dcp_simulation_pm64.png` / `dcp_simulation_pl1024.png` : 実行済み結果グラフ

## 実行方法
```bash
# コア実装・適合性検証（外部ライブラリ不要）
python3 dcp_phys_large_ai.py

# 各シミュレーション（matplotlib / numpy が必要）
python3 run_sim.py
python3 run_sim_pm64.py
python3 run_sim_pl1024.py
```
