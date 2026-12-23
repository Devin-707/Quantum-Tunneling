"""Quantum tunneling visualizer: solver, analytic theory and plotting."""
from .physics import decay_constant, transmission_rect
from .solver import Config, TunnelingSimulation, simulate_transmission

__all__ = [
    "Config",
    "TunnelingSimulation",
    "simulate_transmission",
    "transmission_rect",
    "decay_constant",
]
