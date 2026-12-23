"""Matplotlib visualisations: live animation and parameter-scan plots."""
from __future__ import annotations

import dataclasses
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

from .physics import transmission_rect
from .solver import Config, TunnelingSimulation, simulate_transmission

BLUE, RED, GREEN, ORANGE, GREY = "#1f77b4", "#c0392b", "#2ca02c", "#e67e22", "#7f8c8d"


def _finish(fig, save):
    if save:
        fig.savefig(save, dpi=150)
        print(f"saved {save}")
        plt.close(fig)
    else:
        plt.show()


# --------------------------------------------------------------------------- #
# Animation
# --------------------------------------------------------------------------- #
def animate(cfg: Config, steps_per_frame: int = 10, view: float = 100.0,
            save: str | None = None, fps: int = 30, show_wave: bool = True):
    sim = TunnelingSimulation(cfg)
    x = sim.x
    n_frames = int(np.ceil(cfg.t_end / (cfg.dt * steps_per_frame))) + 1

    dens0 = sim.density()
    ymax = 1.3 * dens0.max()
    vmax = sim.V.max()
    vscale = 0.85 * ymax / vmax if vmax > 0 else 0.0
    wave_scale = 0.9 * ymax / np.abs(sim.psi).max()

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(11, 7.5), gridspec_kw={"height_ratios": [3, 1.4]},
        constrained_layout=True)

    # --- top: wave function + barrier ---
    ax.fill_between(x, 0, sim.V * vscale, step="mid", color=RED, alpha=0.30,
                    label="barrier V(x) (scaled)")
    if vscale > 0:
        ax.axhline(cfg.energy * vscale, color=GREY, ls="--", lw=1,
                   label=f"particle energy E = {cfg.energy:.2f}  (V0 = {cfg.v0:.2f})")
    wave_line = None
    if show_wave:
        (wave_line,) = ax.plot(x, sim.psi.real * wave_scale, color=GREEN, lw=0.8,
                               alpha=0.65, label="Re ψ (scaled)")
    (dens_line,) = ax.plot(x, dens0, color=BLUE, lw=2, label="|ψ|²")
    fill = ax.fill_between(x, dens0, color=BLUE, alpha=0.25)
    ax.set_xlim(-view, view)
    ax.set_ylim(-ymax * 0.95 if show_wave else -0.02 * ymax, ymax * 1.05)
    ax.set_xlabel("position x")
    ax.set_ylabel("probability density")
    ax.set_title(f"Quantum tunneling – {cfg.barrier} barrier, width {cfg.width}")
    ax.legend(loc="upper right", fontsize=9)
    info = ax.text(0.015, 0.96, "", transform=ax.transAxes, va="top", family="monospace",
                   bbox=dict(boxstyle="round", fc="white", ec=GREY, alpha=0.85))

    # --- bottom: probability on each side of the barrier ---
    t_hist, pl_hist, pr_hist, steps_hist = [0.0], [sim.prob_left()], [sim.prob_right()], [0]
    (left_line,) = ax2.plot(t_hist, pl_hist, color=ORANGE, lw=2, label="left of barrier (reflected)")
    (right_line,) = ax2.plot(t_hist, pr_hist, color=BLUE, lw=2, label="right of barrier (transmitted)")
    if cfg.barrier == "rect":
        T_an = float(transmission_rect(cfg.energy, cfg.v0, cfg.width))
        ax2.axhline(T_an, color=BLUE, ls=":", lw=1.2, label=f"analytic T = {T_an:.3f}")
        ax2.axhline(1 - T_an, color=ORANGE, ls=":", lw=1.2)
    ax2.set_xlim(0, cfg.t_end)
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("time t")
    ax2.set_ylabel("probability")
    ax2.legend(loc="center right", fontsize=9)

    def update(frame):
        nonlocal fill
        sim.step_to(frame * steps_per_frame)
        if sim.n_steps != steps_hist[-1]:
            steps_hist.append(sim.n_steps)
            t_hist.append(sim.t)
            pl_hist.append(sim.prob_left())
            pr_hist.append(sim.prob_right())
        d = sim.density()
        dens_line.set_ydata(d)
        fill.remove()
        fill = ax.fill_between(x, d, color=BLUE, alpha=0.25)
        if wave_line is not None:
            wave_line.set_ydata(sim.psi.real * wave_scale)
        left_line.set_data(t_hist, pl_hist)
        right_line.set_data(t_hist, pr_hist)
        info.set_text(f"t        = {sim.t:6.1f}\nP(x<0)   = {pl_hist[-1]:.3f}\nP(x>0)   = {pr_hist[-1]:.3f}")
        return dens_line, left_line, right_line, info

    ani = FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps, blit=False, repeat=False)

    if save:
        ext = os.path.splitext(save)[1].lower()
        writer = PillowWriter(fps=fps) if ext == ".gif" else FFMpegWriter(fps=fps, bitrate=2400)
        print(f"rendering {n_frames} frames to {save} ...")
        ani.save(save, writer=writer, dpi=110)
        print("done")
        plt.close(fig)
    else:
        plt.show()
    return ani


# --------------------------------------------------------------------------- #
# Parameter scans
# --------------------------------------------------------------------------- #
def plot_transmission_curve(cfg: Config, n_points: int = 15, save: str | None = None):
    """T versus particle energy: simulation dots vs. exact theory."""
    E_num = np.linspace(0.1 * cfg.v0, 3.0 * cfg.v0, n_points)
    T_num = []
    for i, E in enumerate(E_num, 1):
        T, _ = simulate_transmission(dataclasses.replace(cfg, k0=float(np.sqrt(2 * E))))
        T_num.append(T)
        print(f"  [{i:2d}/{n_points}] E/V0 = {E / cfg.v0:5.2f}   T = {T:.4f}", flush=True)

    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    if cfg.barrier == "rect":
        E_an = np.linspace(0.02 * cfg.v0, 3.0 * cfg.v0, 800)
        ax.plot(E_an / cfg.v0, transmission_rect(E_an, cfg.v0, cfg.width), color=BLUE, lw=2,
                label="analytic (plane wave)")
    ax.plot(E_num / cfg.v0, T_num, "o", color=RED, label="simulation (wave packet)")
    ax.axvline(1.0, color=GREY, ls="--", lw=1)
    ax.text(1.02, 0.03, "classically allowed →", color=GREY, fontsize=9)
    ax.set_xlabel("E / V0")
    ax.set_ylabel("transmission probability T")
    ax.set_title(f"Transmission vs energy  (V0={cfg.v0}, width={cfg.width}, {cfg.barrier})")
    ax.set_ylim(0, 1.05)
    ax.legend()
    _finish(fig, save)


def plot_width_scan(cfg: Config, n_points: int = 10, max_width: float = 6.0, save: str | None = None):
    """T versus barrier width: the exponential suppression exp(-2*kappa*a)."""
    widths = np.linspace(0.5, max_width, n_points)
    T_num = []
    for i, w in enumerate(widths, 1):
        T, _ = simulate_transmission(dataclasses.replace(cfg, width=float(w)))
        T_num.append(T)
        print(f"  [{i:2d}/{n_points}] width = {w:5.2f}   T = {T:.3e}", flush=True)

    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    if cfg.barrier == "rect":
        w_an = np.linspace(0.5, max_width, 300)
        ax.semilogy(w_an, transmission_rect(cfg.energy, cfg.v0, w_an), color=BLUE, lw=2,
                    label="analytic (plane wave)")
    ax.semilogy(widths, T_num, "o", color=RED, label="simulation (wave packet)")
    ax.set_xlabel("barrier width a")
    ax.set_ylabel("transmission probability T (log scale)")
    ax.set_title(f"Tunneling is exponentially sensitive to width  (E={cfg.energy:.2f}, V0={cfg.v0})")
    ax.legend()
    _finish(fig, save)
