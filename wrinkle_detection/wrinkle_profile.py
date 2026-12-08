#!/usr/bin/env python3
"""Automatically fit a depth-averaged wrinkle using reference-frame atom IDs.

Run --help for options. Reference x must order the sheet before it folds.
Wrapped coordinates are aligned across neighboring material strips.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `from <stage> import ...`

from wrinkle_detection.geometry import COORD_COLUMNS, DumpTrajectory, DumpError


def align_periodic_strips(reference_x, positions, cell, origin, pbc, bins):
    """Nearest-image continuity, assuming each material strip is locally compact.

    Fractional coordinates support tilted cells. Adjacent strip centers must be
    separated by less than half a cell in each periodic fractional direction.
    """
    width = np.ptp(reference_x)
    if bins < 3 or width <= 0:
        raise ValueError("Need bins >= 3 and a nonzero reference x span.")
    labels = np.minimum(((reference_x - reference_x.min()) / width * bins).astype(int), bins - 1)
    frac = (positions - origin) @ np.linalg.inv(cell)
    periodic = np.asarray(pbc, dtype=bool)
    # y is depth: do not try to compact a strip spanning the entire y cell.
    # Align only lattice directions contributing to the XZ projection.
    periodic &= np.any(np.abs(cell[:, [0, 2]]) > 1e-12, axis=1)
    previous = None
    for label in np.unique(labels):
        mask = labels == label
        group = frac[mask].copy()
        group[:, periodic] += np.round(group[0, periodic] - group[:, periodic])
        center = group.mean(axis=0)
        if previous is not None:
            shift = np.zeros(3)
            shift[periodic] = np.round(previous[periodic] - center[periodic])
            group += shift
            center += shift
        frac[mask] = group
        previous = center
    return origin + frac @ cell


def fit_profile(reference_x, current_xz, bins=300, smooth=1.5, samples=1000):
    """Average material strips, smooth in strip order, resample by XZ arc length."""
    reference_x = np.asarray(reference_x, dtype=float)
    current_xz = np.asarray(current_xz, dtype=float)
    if (reference_x.ndim != 1 or current_xz.shape != (len(reference_x), 2)
            or len(reference_x) < 3 or not np.isfinite(reference_x).all()
            or not np.isfinite(current_xz).all()):
        raise ValueError("Need at least three finite, matched reference/current atoms.")
    if bins < 3 or samples < 2 or not np.isfinite(smooth) or smooth < 0:
        raise ValueError("Require bins >= 3, samples >= 2, and finite smoothing >= 0.")
    width = np.ptp(reference_x)
    if width <= 0:
        raise ValueError("Reference atoms must span x.")
    labels = np.minimum(((reference_x - reference_x.min()) / width * bins).astype(int), bins - 1)
    counts = np.bincount(labels, minlength=bins)
    occupied = counts > 0
    if occupied.sum() < 3:
        raise ValueError("Need at least three occupied reference-x strips.")
    # Interior missing strips can join disconnected patches: fail instead of bridging.
    active = np.flatnonzero(occupied)
    if np.any(np.diff(active) != 1):
        raise ValueError("Empty interior strips: reduce --bins or select a continuous region.")
    means = np.column_stack([
        np.bincount(labels, weights=axis, minlength=bins)[occupied] / counts[occupied]
        for axis in current_xz.T
    ])
    curve = gaussian_filter1d(means, smooth, axis=0, mode="nearest") if smooth else means.copy()
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    keep = np.r_[True, np.diff(s) > 0]
    if s[-1] <= 0:
        raise ValueError("The fitted curve has zero length.")
    distance = np.linspace(0., s[-1], samples)
    xz = np.column_stack([np.interp(distance, s[keep], axis[keep]) for axis in curve.T])
    return distance / s[-1], distance, xz, means


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filename", help="Completed LAMMPS text trajectory")
    parser.add_argument("--frame", type=int, default=-1)
    parser.add_argument("--reference-frame", type=int, default=0, help="Approximately flat frame with monotonic material x")
    parser.add_argument("--atom-type", type=int, default=1, help="1 = graphene in this repository")
    parser.add_argument("--x-range", nargs=2, type=float, metavar=("MIN", "MAX"), help="Reference-frame x interval, angstrom")
    parser.add_argument("--y-range", nargs=2, type=float, metavar=("MIN", "MAX"), help="Optional reference-frame depth strip, angstrom")
    parser.add_argument("--bins", type=int, default=300, help="Number of reference-x strips")
    parser.add_argument("--smooth", type=float, default=1.5, help="Gaussian sigma in strips; 0 disables smoothing")
    parser.add_argument("--coords", choices=["auto", *COORD_COLUMNS], default="auto")
    parser.add_argument("--length-scale", type=float)
    parser.add_argument("--no-unwrap", action="store_true", help="Disable nearest-image alignment of wrapped coordinates")
    parser.add_argument("--output", default="wrinkle_profile", help="Prefix for PNG, CSV, and provenance JSON (replaced on each run)")
    parser.add_argument("--no-gui", action="store_true", help="Save files for viewing directly in VS Code")
    args = parser.parse_args(argv)
    try:
        trajectory = DumpTrajectory(args.filename)
        reference = trajectory.read(args.reference_frame, coords=args.coords, length_scale=args.length_scale)
        current = trajectory.read(args.frame, coords=args.coords, length_scale=args.length_scale)
        mask = reference.types == args.atom_type
        for axis, bounds in [(0, args.x_range), (1, args.y_range)]:
            if bounds is not None:
                if not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
                    raise ValueError("Range bounds must be finite and increasing.")
                mask &= (reference.positions[:, axis] >= bounds[0]) & (reference.positions[:, axis] <= bounds[1])
        ids = reference.ids[mask]
        if len(ids) < 3:
            raise ValueError("Fewer than three atoms selected; check type and ranges.")
        indices = np.searchsorted(current.ids, ids)
        if np.any(indices >= len(current.ids)) or not np.array_equal(current.ids[indices], ids):
            raise ValueError("Selected reference atom IDs are missing in the target frame.")
        if np.any(current.types[indices] != args.atom_type):
            raise ValueError("Selected atom types changed between reference and target.")
        ref_x = reference.positions[mask, 0]
        positions = current.positions[indices]
        unwrap = not args.no_unwrap and current.coordinate_kind in ("x", "xs") and current.pbc is not None
        if unwrap:
            positions = align_periodic_strips(ref_x, positions, current.cell, current.origin, current.pbc, args.bins)
        points = positions[:, [0, 2]]
        import matplotlib
        if args.no_gui:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider, Button

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.subplots_adjust(bottom=.25, wspace=.3)
        axes[0].scatter(*points.T, s=2, alpha=.15, color="gray", rasterized=True, label="Atoms (y projected out)")
        fitted, = axes[0].plot([], [], color="tab:red", lw=2, label="Fitted curve")
        start, = axes[0].plot([], [], "o", color="tab:green", label="t = 0")
        axes[0].set(xlabel="x (Å)", ylabel="z (Å)", title="Depth-averaged XZ profile")
        axes[0].set_title("Depth-averaged XZ (axes scaled independently)", fontsize=10)
        axes[0].legend(fontsize=8)
        xline, = axes[1].plot([], [], color="tab:blue")
        zline, = axes[2].plot([], [], color="tab:orange")
        for ax, name in zip(axes[1:], "xz"):
            ax.set(xlabel="t = s / L", ylabel=f"{name} (Å)", title=f"{name}(t)")
            ax.grid(alpha=.2)
        state = {}

        def update(sigma):
            t, s, xz, means = fit_profile(ref_x, points, args.bins, sigma)
            state.update(t=t, s=s, xz=xz, sigma=float(sigma))
            fitted.set_data(*xz.T)
            start.set_data([xz[0, 0]], [xz[0, 1]])
            xline.set_data(t, xz[:, 0]); zline.set_data(t, xz[:, 1])
            for ax in axes[1:]:
                ax.relim(); ax.autoscale_view()
            fig.suptitle(f"Frame {current.index} · step {current.timestep} · projected arc length L = {s[-1]:.2f} Å")
            fig.canvas.draw_idle()

        def save(event=None):
            prefix = Path(args.output).expanduser()
            prefix.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(str(prefix) + ".csv", np.column_stack([state["t"], state["s"], state["xz"]]),
                       delimiter=",", header="t,s_angstrom,x_angstrom,z_angstrom", comments="")
            metadata = dict(source=str(trajectory.path), frame=current.index, timestep=current.timestep,
                            reference_frame=reference.index, atom_type=args.atom_type,
                            x_range=args.x_range, y_range=args.y_range, bins=args.bins,
                            smooth=state["sigma"], coordinate_kind=current.coordinate_kind,
                            length_scale=current.length_scale, input_units=current.units,
                            periodic_strip_alignment=unwrap,
                            selected_ids=ids.tolist(), length_angstrom=float(state["s"][-1]),
                            method="Reference-x strip means; Gaussian smoothing; normalized XZ arc length",
                            assumptions="Reference x orders the sheet; adjacent strips within half a periodic cell; depth-averaged curve")
            Path(str(prefix) + ".json").write_text(json.dumps(metadata, indent=2) + "\n")
            fig.savefig(str(prefix) + ".png", dpi=170)
            print(f"Saved {prefix}.png, .csv, .json", flush=True)

        update(args.smooth)
        if not args.no_gui:
            slider = Slider(fig.add_axes([.2, .09, .5, .035]), "Smoothing", 0., max(8., args.smooth), valinit=args.smooth)
            slider.on_changed(update)
            button = Button(fig.add_axes([.78, .07, .15, .07]), "Save PNG + CSV")
            button.on_clicked(save)
        save()
        print("t is normalized projected arc length, not simulation time. Reference x must order the sheet.")
        if current.units is None:
            print(f"No dump unit tag: assuming {current.length_scale:g} Å per input unit.")
        if not args.no_gui:
            plt.show()
        plt.close(fig)
        return 0
    except (OSError, ValueError, DumpError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
