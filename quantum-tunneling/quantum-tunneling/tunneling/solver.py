"""Time-dependent Schroedinger solver using the split-step Fourier method.

Natural units: hbar = m = 1, so  i dpsi/dt = -1/2 d^2psi/dx^2 + V(x) psi.
The wave packet has energy E ~ k0^2 / 2.

Absorbing (complex) potential layers at both ends of the grid swallow outgoing
waves so they don't wrap around the periodic FFT domain.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Config:
    # --- grid / time step ---
    x_min: float = -250.0
    x_max: float = 250.0
    n: int = 8192
    dt: float = 0.05
    # --- initial Gaussian wave packet ---
    x0: float = -80.0      # start position
    k0: float = 1.0        # mean wave number (momentum); E = k0^2 / 2
    sigma: float = 10.0    # position-space width
    # --- potential barrier ---
    barrier: str = "rect"  # "rect" | "gaussian" | "double"
    v0: float = 1.0        # barrier height
    width: float = 1.5     # barrier width (each barrier for "double")
    gap: float = 3.0       # well width between the two barriers ("double")
    # --- boundaries / run length ---
    absorb_width: float = 40.0
    absorb_strength: float = 0.3
    run_past: float = 60.0  # keep running until packet centre is this far past x=0

    @property
    def energy(self) -> float:
        return 0.5 * self.k0**2

    @property
    def t_end(self) -> float:
        return (abs(self.x0) + self.run_past) / self.k0


def make_potential(x: np.ndarray, cfg: Config) -> np.ndarray:
    a, v0 = cfg.width, cfg.v0
    if cfg.barrier == "rect":
        return np.where(np.abs(x) <= a / 2, v0, 0.0)
    if cfg.barrier == "gaussian":
        return v0 * np.exp(-0.5 * (x / (a / 2)) ** 2)
    if cfg.barrier == "double":
        g = cfg.gap / 2
        return np.where((np.abs(x) >= g) & (np.abs(x) <= g + a), v0, 0.0)
    raise ValueError(f"unknown barrier type: {cfg.barrier!r}")


def make_absorber(x: np.ndarray, cfg: Config) -> np.ndarray:
    w = cfg.absorb_width
    left = np.clip((cfg.x_min + w - x) / w, 0.0, 1.0)
    right = np.clip((x - (cfg.x_max - w)) / w, 0.0, 1.0)
    return cfg.absorb_strength * (left**2 + right**2)


class TunnelingSimulation:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        c = self.cfg
        self.x = np.linspace(c.x_min, c.x_max, c.n, endpoint=False)
        self.dx = self.x[1] - self.x[0]
        self.k = 2 * np.pi * np.fft.fftfreq(c.n, d=self.dx)

        self.V = make_potential(self.x, c)
        self.W = make_absorber(self.x, c)

        # Strang splitting: half potential step, full kinetic step, half potential step
        self._half_pot = np.exp(-1j * self.V * c.dt / 2) * np.exp(-self.W * c.dt / 2)
        self._kinetic = np.exp(-1j * 0.5 * self.k**2 * c.dt)

        psi = np.exp(-((self.x - c.x0) ** 2) / (4 * c.sigma**2)) * np.exp(1j * c.k0 * self.x)
        psi = psi.astype(complex)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2) * self.dx)
        self.psi = psi

        self.n_steps = 0
        self._left = self.x < 0
        self._right = self.x >= 0

    # ---- time evolution ----
    @property
    def t(self) -> float:
        return self.n_steps * self.cfg.dt

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self.psi *= self._half_pot
            self.psi = np.fft.ifft(self._kinetic * np.fft.fft(self.psi))
            self.psi *= self._half_pot
        self.n_steps += n

    def step_to(self, target_steps: int) -> None:
        """Advance until ``n_steps == target_steps`` (no-op if already there)."""
        if target_steps > self.n_steps:
            self.step(target_steps - self.n_steps)

    # ---- observables ----
    def density(self) -> np.ndarray:
        return np.abs(self.psi) ** 2

    def prob_left(self) -> float:
        return float(np.sum(self.density()[self._left]) * self.dx)

    def prob_right(self) -> float:
        return float(np.sum(self.density()[self._right]) * self.dx)

    def transmission(self) -> float:
        pl, pr = self.prob_left(), self.prob_right()
        return pr / (pl + pr)


def simulate_transmission(cfg: Config) -> tuple[float, float]:
    """Run a full scattering event and return (T, R) from the final state."""
    sim = TunnelingSimulation(cfg)
    sim.step(int(np.ceil(cfg.t_end / cfg.dt)))
    T = sim.transmission()
    return T, 1.0 - T
