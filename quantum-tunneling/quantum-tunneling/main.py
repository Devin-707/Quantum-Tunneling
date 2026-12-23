#!/usr/bin/env python3
"""Quantum tunneling visualizer.

    python main.py animate                       # live animation (default)
    python main.py animate --save tunnel.gif     # render to a file
    python main.py curve                         # T vs energy
    python main.py width                         # T vs barrier width
    python main.py animate --barrier double --width 1 --gap 4 --energy 0.3
"""
import argparse
import math
import sys

from tunneling import Config, decay_constant, transmission_rect


def add_common(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("physics")
    g.add_argument("--barrier", choices=["rect", "gaussian", "double"], default=Config.barrier)
    g.add_argument("--v0", type=float, default=Config.v0, help="barrier height")
    g.add_argument("--width", type=float, default=Config.width, help="barrier width")
    g.add_argument("--gap", type=float, default=Config.gap, help="well width (double barrier)")
    g.add_argument("--k0", type=float, default=Config.k0, help="packet wave number (E = k0^2/2)")
    g.add_argument("--energy", type=float, default=None, help="particle energy (overrides --k0)")
    g.add_argument("--sigma", type=float, default=Config.sigma, help="packet width")
    g.add_argument("--x0", type=float, default=Config.x0, help="packet start position")
    n = p.add_argument_group("numerics")
    n.add_argument("--dt", type=float, default=Config.dt)
    n.add_argument("--n", type=int, default=Config.n, help="grid points (power of 2 is fastest)")


def build_config(a: argparse.Namespace) -> Config:
    k0 = math.sqrt(2 * a.energy) if a.energy is not None else a.k0
    return Config(barrier=a.barrier, v0=a.v0, width=a.width, gap=a.gap, k0=k0,
                  sigma=a.sigma, x0=a.x0, dt=a.dt, n=a.n)


def print_summary(cfg: Config) -> None:
    print(f"E = {cfg.energy:.3f}, V0 = {cfg.v0:.3f}, width = {cfg.width:.3f}, barrier = {cfg.barrier}")
    if cfg.barrier == "rect":
        T = float(transmission_rect(cfg.energy, cfg.v0, cfg.width))
        print(f"analytic transmission T = {T:.4f}")
        kappa = decay_constant(cfg.energy, cfg.v0)
        if kappa > 0:
            print(f"kappa = {kappa:.3f}  (penetration depth 1/kappa = {1 / kappa:.3f})")


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv) or ["animate"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("animate", help="animate a wave packet hitting a barrier")
    add_common(pa)
    pa.add_argument("--steps-per-frame", type=int, default=10)
    pa.add_argument("--view", type=float, default=100.0, help="half-width of the plotted x range")
    pa.add_argument("--fps", type=int, default=30)
    pa.add_argument("--no-wave", action="store_true", help="hide the Re(psi) oscillations")
    pa.add_argument("--save", help="output file (.gif, or .mp4 if ffmpeg is installed)")

    pc = sub.add_parser("curve", help="transmission vs energy")
    add_common(pc)
    pc.add_argument("--points", type=int, default=15)
    pc.add_argument("--save", help="output image file (.png)")

    pw = sub.add_parser("width", help="transmission vs barrier width")
    add_common(pw)
    pw.add_argument("--points", type=int, default=10)
    pw.add_argument("--max-width", type=float, default=6.0)
    pw.add_argument("--save", help="output image file (.png)")

    args = parser.parse_args(argv)
    cfg = build_config(args)

    from tunneling import visualize as viz  # imported late so --help is instant

    print_summary(cfg)
    if args.cmd == "animate":
        viz.animate(cfg, steps_per_frame=args.steps_per_frame, view=args.view, save=args.save,
                    fps=args.fps, show_wave=not args.no_wave)
    elif args.cmd == "curve":
        viz.plot_transmission_curve(cfg, n_points=args.points, save=args.save)
    elif args.cmd == "width":
        viz.plot_width_scan(cfg, n_points=args.points, max_width=args.max_width, save=args.save)


if __name__ == "__main__":
    main()
