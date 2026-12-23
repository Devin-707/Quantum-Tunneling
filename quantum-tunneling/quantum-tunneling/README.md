# Quantum Tunneling Visualizer

Simulates a Gaussian wave packet hitting a potential barrier by solving the
time-dependent Schrödinger equation numerically (split-step Fourier method), and
compares the result with the exact analytic transmission coefficient.

Natural units are used (ħ = m = 1), so E = k₀²/2.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py                                  # live animation with defaults
python main.py animate --energy 0.4 --width 2   # change the physics
python main.py animate --save tunnel.gif        # render to a GIF (.mp4 needs ffmpeg)
python main.py animate --barrier gaussian       # smooth barrier
python main.py animate --barrier double --width 1 --gap 4 --energy 0.3   # resonant tunneling
python main.py curve                            # T vs energy: simulation vs theory
python main.py width                            # T vs barrier width (log scale)
python main.py animate --help                   # all options
python -m pytest                                # run the tests
```

## What you see

* **Top panel:** |ψ|² (blue), Re ψ (green, shows the oscillating wave), the
  barrier (red) and the particle energy E (dashed). Since E < V₀ the particle
  is classically forbidden to cross, yet part of the packet appears on the right.
* **Bottom panel:** probability found left / right of the barrier over time,
  with the analytic T as dotted lines.

## How it works

| File | Role |
|---|---|
| `tunneling/solver.py` | Split-step FFT solver, barrier shapes, absorbing boundaries |
| `tunneling/physics.py` | Exact T(E) for a rectangular barrier, decay constant κ |
| `tunneling/visualize.py` | Animation and parameter-scan plots |
| `main.py` | Command-line interface |
| `tests/` | Sanity checks (norm conservation, simulation vs. theory) |

Each time step applies exp(-iVΔt/2) · exp(-iT̂Δt) · exp(-iVΔt/2), with the kinetic
part applied in momentum space via FFT. Complex absorbing layers at the grid
edges stop waves from wrapping around the periodic domain.

## Notes

* A wave packet contains a spread of momenta Δk ≈ 1/(2σ), and tunneling is
  exponentially sensitive to energy, so simulated T is slightly higher than the
  single-energy analytic T, especially for thick barriers or low energies.
  Increase `--sigma` (and make `--x0` more negative) to narrow the spread.
* Keep the grid fine enough to resolve the wavelength 2π/k₀ and the barrier edges.

## Ideas to extend

Add a sliders UI, a 2D version, a time-dependent barrier, or a Coulomb barrier
(alpha decay).
