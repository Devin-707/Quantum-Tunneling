import numpy as np

from tunneling import Config, TunnelingSimulation, simulate_transmission, transmission_rect


def test_analytic_limits():
    E = np.linspace(0.05, 20, 400)
    T = transmission_rect(E, V0=1.0, a=1.5)
    assert np.all((T >= 0) & (T <= 1.0 + 1e-12))
    assert transmission_rect(1e4, 1.0, 1.5) > 0.99      # very fast particle passes
    assert transmission_rect(0.01, 1.0, 8.0) < 1e-6     # slow + thick barrier blocked
    # continuity across E = V0
    assert abs(transmission_rect(1.0, 1.0, 1.5) - transmission_rect(1.0 + 1e-6, 1.0, 1.5)) < 1e-4


def test_norm_conserved_before_hitting_absorbers():
    sim = TunnelingSimulation(Config())
    sim.step(200)
    assert abs(np.sum(sim.density()) * sim.dx - 1.0) < 1e-6


def test_simulation_matches_theory():
    cfg = Config()  # E=0.5, V0=1, a=1.5
    T_sim, R_sim = simulate_transmission(cfg)
    T_an = float(transmission_rect(cfg.energy, cfg.v0, cfg.width))
    assert abs(T_sim + R_sim - 1.0) < 1e-12
    assert abs(T_sim - T_an) < 0.03
