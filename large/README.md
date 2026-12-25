# DCP-PHYS-LARGE-0.1 Implementation and Simulation Package

Reference implementation of `DCP-PHYS-LARGE-0.1` (Discrete Complex Physical AI large physical AI profile specification / base specification: `DCP-SPEC-0.1`), with simulations for a single axis, 64 units (P-M), and 1,024 units (P-L, Appendix B).

## Files included
- `dcp_phys_large_ai.py`: core implementation and the 8 conformance checks of Chapter 15 (standard library only)
- `run_sim.py`: single-axis servo control simulation (external learning, Shadow verification, disturbance, GPU stop, Safe)
- `run_sim_pm64.py`: P-M class (64 units: L0=48, L1=12, L2=3, L3=1) hierarchical coordination simulation
- `run_sim_pl1024.py`: P-L class (1,024 units: L0=768, L1=192, L2=56, L3=8) hierarchical coordination simulation
- `dcp_simulation.png` / `dcp_simulation_pm64.png` / `dcp_simulation_pl1024.png`: result graphs from executed runs

## How to run
```bash
# Core implementation and conformance checks (no external libraries needed)
python3 dcp_phys_large_ai.py

# Simulations (matplotlib / numpy required)
python3 run_sim.py
python3 run_sim_pm64.py
python3 run_sim_pl1024.py
```
