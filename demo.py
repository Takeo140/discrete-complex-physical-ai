"""Run the bundled example for 32 ticks."""

from pathlib import Path

from make_example_params import demo_inputs, initial_state
from model import DiscreteComplexPhysicalAI


def main() -> None:
    root = Path(__file__).resolve().parent
    model = DiscreteComplexPhysicalAI.load(root / "params" / "example.dcp")
    model.reset()
    print("tick  output_phases(first8)  active  mean_amplitude  effective_connections")
    for tick in range(32):
        outputs = model.step(demo_inputs(tick))
        state = model.state
        active = sum(1 for symbol in state if symbol.amplitude > 0)
        mean_amplitude = sum(symbol.amplitude for symbol in state) / len(state)
        phases = " ".join(f"{symbol.phase:2d}" for symbol in outputs[:8])
        eff = model.last_activity["effective_connections"]
        print(f"{tick:4d}  {phases}  {active:6d}  {mean_amplitude:.3f}  {eff}")


if __name__ == "__main__":
    main()
