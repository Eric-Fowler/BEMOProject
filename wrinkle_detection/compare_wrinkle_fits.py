#!/usr/bin/env python3
"""Compare polynomial, Fourier, spline and wavelet fits of one wrinkle -> PNG, HTML viewer, CSV, JSON.

    python wrinkle_detection/compare_wrinkle_fits.py TRAJ --output data/wrinkles/analysis/fit_comparison
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import make_lsq_spline
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `from <stage> import ...`

from wrinkle_detection.geometry import DumpTrajectory
from wrinkle_detection.wrinkle_profile import align_periodic_strips, fit_profile

METHODS = ("Polynomial", "Fourier", "Cubic spline", "Wavelet db4", "Wavelet sym4", "Wavelet sym8")
BUDGETS = (10, 18, 34, 66, 98)


def write_viewer(packet, destination, bond_profiles=None):
    """Embed optional bond results only when their geometry agrees exactly."""
    payload = dict(packet)
    if bond_profiles is not None:
        for bond in bond_profiles["cases"]:
            matches = [c for c in packet["cases"] if c["frame"] == bond["frame"] and c["label"] == bond["label"]]
            if (len(matches) != 1 or matches[0]["t"] != bond["geometry_t"]
                    or matches[0]["centers"] != bond["geometry"]):
                raise ValueError("Bond profile geometry does not match this comparison; regenerate bond_profile.py.")
        payload["bond_profiles"] = bond_profiles
    template = Path(__file__).with_name("fit_viewer_template.html").read_text()
    encoded = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    Path(destination).write_text(template.replace("__COMPARISON_DATA__", encoded))


def parameterize(points):
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if distance[-1] <= 0 or np.any(np.diff(distance) <= 0):
        raise ValueError("Strip centers must be distinct and ordered along a nonzero curve.")
    return distance / distance[-1]


def interpolate(t, points, query):
    return np.column_stack([np.interp(query, t, axis) for axis in points.T])


def approximate(t, points, query, method, budget, grid_size=512):
    """Return prediction, scalar amplitude count, and a reconstruction record.

    FFT/DWT operate on a linearly resampled training polyline. DWT support
    locations are additional metadata, not included in amplitude counts.
    """
    channels = points.shape[1]
    if len(t) <= budget // channels:
        raise ValueError("Too few training strips for this coefficient budget.")
    if method == "Polynomial":
        degree = budget // channels - 1
        coef = np.polynomial.chebyshev.chebfit(2*t-1, points, degree)
        prediction = np.polynomial.chebyshev.chebvander(2*query-1, degree) @ coef
        return prediction, coef.size, dict(degree=degree, coefficients=coef.tolist())
    if method == "Cubic spline":
        count = budget // channels
        knots = np.r_[np.zeros(4), np.quantile(t, np.linspace(0, 1, count-2)[1:-1]), np.ones(4)]
        spline = make_lsq_spline(t, points, knots, k=3)
        return spline(query), spline.c.size, dict(knots=knots.tolist(), coefficients=spline.c.tolist(), degree=3)

    endpoints = points[[0, -1]]
    baseline = lambda q: (1-q[:, None])*endpoints[0] + q[:, None]*endpoints[1]
    # Exclude t=1 from the periodic transform grid. The residual is zero at both endpoints.
    grid = np.arange(grid_size) / grid_size
    residual = interpolate(t, points, grid) - baseline(grid)
    record = dict(endpoints=endpoints.tolist(), grid_size=grid_size)
    if method == "Fourier":
        modes = (budget-3*channels)//(2*channels)
        coef = np.fft.rfft(residual, axis=0) / grid_size
        prediction = np.broadcast_to(coef[0].real, (len(query), channels)).copy()
        for k in range(1, modes+1):
            prediction += 2*np.real(np.exp(2j*np.pi*k*query[:, None])*coef[k])
        record.update(modes=modes, real=coef[:modes+1].real.tolist(), imag=coef[:modes+1].imag.tolist())
        return baseline(query)+prediction, channels*(3+2*modes), record
    if method.startswith("Wavelet "):
        import pywt
        family = method.split()[1]
        coeffs = pywt.wavedec(residual, family, mode="periodization", axis=0)
        sizes = [len(c) for c in coeffs]
        packed = np.concatenate(coeffs)
        retain = (budget-2*channels)//channels
        # Retain x/z coefficient pairs together so both use the same supports.
        chosen = np.argsort(np.linalg.norm(packed, axis=1), kind="stable")[-retain:]
        sparse = np.zeros_like(packed)
        sparse[chosen] = packed[chosen]
        restored = pywt.waverec(np.split(sparse, np.cumsum(sizes)[:-1]), family,
                               mode="periodization", axis=0)[:grid_size]
        prediction = interpolate(np.r_[grid, 1.], np.vstack([restored, restored[0]]), query)
        record.update(family=family, sizes=sizes, indices=chosen.tolist(), coefficients=packed[chosen].tolist())
        return baseline(query)+prediction, channels*(2+retain), record
    raise ValueError(f"Unknown method: {method}")


def measures(prediction, truth, centers, predicted_centers):
    error = np.linalg.norm(prediction-truth, axis=1)
    reference_length = np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()
    length = np.linalg.norm(np.diff(prediction, axis=0), axis=1).sum()
    return dict(rms_A=float(np.sqrt(np.mean(error**2))), max_A=float(error.max()),
                crest_error_A=float(prediction[:, 1].max()-centers[:, 1].max()),
                length_error_pct=float(100*(length/reference_length-1)),
                endpoint_error_A=float(np.linalg.norm(prediction[[0, -1]]-centers[[0, -1]], axis=1).max()),
                strip_rms_A=float(np.sqrt(np.mean(np.sum((predicted_centers-centers)**2, axis=1)))))


def extract(reference, current, bounds, y_range, atom_type, bin_width):
    mask = (reference.types == atom_type)
    mask &= (reference.positions[:, 0] >= bounds[0]) & (reference.positions[:, 0] <= bounds[1])
    if y_range is not None:
        mask &= (reference.positions[:, 1] >= y_range[0]) & (reference.positions[:, 1] <= y_range[1])
    ids = reference.ids[mask]
    if len(ids) < 8:
        raise ValueError("Too few atoms in crop.")
    indices = np.searchsorted(current.ids, ids)
    if np.any(indices >= len(current.ids)) or not np.array_equal(current.ids[indices], ids):
        raise ValueError("Reference IDs missing from target frame.")
    if np.any(current.types[indices] != atom_type):
        raise ValueError("Selected atom types changed.")
    ref_x = reference.positions[mask, 0]
    bins = max(3, int(np.ceil(np.ptp(ref_x)/bin_width)))
    positions = current.positions[indices]
    if current.coordinate_kind in ("x", "xs"):
        if current.pbc is None:
            raise ValueError("Wrapped coordinates need boundary flags for periodic alignment.")
        positions = align_periodic_strips(ref_x, positions, current.cell, current.origin, current.pbc, bins)
    _, _, _, centers = fit_profile(ref_x, positions[:, [0, 2]], bins=bins, smooth=0)
    return centers, positions[:, [0, 2]], ids, bins


def study_case(reference, current, bounds, args):
    centers, atoms, ids, bins = extract(reference, current, bounds, args.y_range, args.atom_type, args.bin_width)
    t = parameterize(centers)
    query = np.linspace(0, 1, 1025)
    truth = interpolate(t, centers, query)
    # Interior interleaved holdout; endpoints always remain available.
    holdout = np.arange(len(t)) % 4 == 2
    holdout[[0, -1]] = False
    train = ~holdout
    fits = []
    for method in METHODS:
        for budget in BUDGETS:
            if train.sum() <= budget//2:
                continue
            prediction, count, record = approximate(t, centers, query, method, budget)
            at_centers, _, _ = approximate(t, centers, t, method, budget)
            test, _, _ = approximate(t[train], centers[train], t[holdout], method, budget)
            metrics = measures(prediction, truth, centers, at_centers)
            metrics["holdout_rms_A"] = float(np.sqrt(np.mean(np.sum((test-centers[holdout])**2, axis=1))))
            # A physical translation should change position without changing shape.
            offset = np.array([123.4, -7.8])
            shifted, _, _ = approximate(t, centers+offset, query, method, budget)
            metrics["translation_residual_A"] = float(np.abs(shifted-prediction-offset).max())
            independent = []
            for axis in range(2):
                scalar = centers[:, axis:axis+1]
                curve, scalar_count, scalar_model = approximate(t, scalar, query, method, budget//2)
                tested, _, _ = approximate(t[train], scalar[train], t[holdout], method, budget//2)
                independent.append(dict(curve=curve[:, 0].tolist(), amplitudes=scalar_count, model=scalar_model,
                    holdout_errors=(tested[:, 0]-scalar[holdout, 0]).tolist()))
            fits.append(dict(method=method, budget=count, metrics=metrics, model=record, independent=independent,
                             curve=np.round(prediction, 7).tolist()))
    if not fits:
        raise ValueError("Too few occupied strips for comparison; widen the crop or reduce --bin-width.")
    return dict(frame=current.index, timestep=current.timestep, reference_x=list(bounds),
                label=f"frame {current.index}, reference x {bounds[0]:g}–{bounds[1]:g} Å",
                bins=bins, atom_ids=ids.tolist(), t=t.tolist(), centers=centers.tolist(),
                atoms=atoms[::max(1, len(atoms)//5000)].tolist(), query=query.tolist(),
                truth=truth.tolist(), fits=fits)


def save_plots(cases, output, filename="comparison.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(zip(METHODS, plt.get_cmap("tab10").colors))
    fig, axes = plt.subplots(len(cases), 2, figsize=(12, 3.4*len(cases)), squeeze=False, layout="constrained")
    for case, (ax, err) in zip(cases, axes):
        centers = np.asarray(case["centers"])
        ax.plot(*centers.T, ".-", color="black", ms=2, lw=1, label="Unsmoothed strip means")
        for method in METHODS:
            entries = [f for f in case["fits"] if f["method"] == method]
            chosen = min(entries, key=lambda f: abs(f["budget"]-34))
            ax.plot(*np.asarray(chosen["curve"]).T, color=colors[method], lw=1.2, label=f"{method} ({chosen['budget']})")
            err.semilogy([f["budget"] for f in entries], [f["metrics"]["holdout_rms_A"] for f in entries],
                         "o-", ms=3, color=colors[method], label=method)
        ax.set(xlabel="x (Å)", ylabel="z (Å)", title=case["label"]+"; independent axis scales")
        err.set(xlabel="Scalar amplitudes (support/knot metadata extra)", ylabel="Held-out strip RMS (Å)", title="Interpolation diagnostic, not independent validation")
        err.grid(alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, ncol=4, loc="outside upper center")
    fig.savefig(output / filename, dpi=160)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("filename")
    p.add_argument("--frames", type=int, nargs="+", default=[-1])
    p.add_argument("--reference-frame", type=int, default=0)
    p.add_argument("--crops", nargs="+", default=["180:340", "210:310", "230:295"], help="Reference x intervals MIN:MAX (Å)")
    p.add_argument("--y-range", nargs=2, type=float)
    p.add_argument("--atom-type", type=int, default=1)
    p.add_argument("--bin-width", type=float, default=1.3, help="Common reference-x strip width, Å")
    p.add_argument("--coords", choices=["auto", "x", "xs", "xu", "xsu"], default="auto")
    p.add_argument("--length-scale", type=float)
    p.add_argument("--output", type=Path, default=Path("data/wrinkles/fit_comparison"))
    args = p.parse_args(argv)
    try:
        import pywt
        if not np.isfinite(args.bin_width) or args.bin_width <= 0:
            raise ValueError("--bin-width must be finite and positive.")
        crops = [tuple(map(float, value.split(":"))) for value in args.crops]
        for bounds in crops + ([args.y_range] if args.y_range is not None else []):
            if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
                raise ValueError("Crop/range bounds must be finite and increasing.")
        trajectory = DumpTrajectory(args.filename)
        reference = trajectory.read(args.reference_frame, coords=args.coords, length_scale=args.length_scale)
        cases = []
        for index in args.frames:
            current = trajectory.read(index, coords=args.coords, length_scale=args.length_scale)
            for bounds in crops:
                print(f"Fitting frame {current.index}, reference x {bounds}...", flush=True)
                cases.append(study_case(reference, current, bounds, args))
        args.output.mkdir(parents=True, exist_ok=True)
        packet = dict(source=str(trajectory.path), source_fingerprint=trajectory.fingerprint,
                      reference_frame=reference.index, atom_type=args.atom_type, y_range=args.y_range,
                      coordinate_kind=current.coordinate_kind, length_scale=current.length_scale,
                      input_units=current.units, bin_width=args.bin_width, pywavelets_version=pywt.__version__,
                      notes="No Gaussian smoothing. t is full-curve normalized XZ arc length. Holdout is every fourth interior strip; parameter locations use all centers. FFT/DWT linearly resample training data onto 512 points. Polynomial/spline least squares weight strips equally. Counts include four endpoint scalars for FFT/DWT, exclude wavelet support indices and spline quantile knot positions. Periodic residual extension; endpoint slopes may mismatch. Errors are approximation diagnostics, not uncertainty or independent physical validation.",
                      cases=cases)
        (args.output / "comparison.json").write_text(json.dumps(packet, allow_nan=False))
        rows = [dict(frame=c["frame"], xmin=c["reference_x"][0], xmax=c["reference_x"][1],
                     method=f["method"], amplitudes=f["budget"], **f["metrics"])
                for c in cases for f in c["fits"]]
        with (args.output / "metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        summary = ["WRINKLE FIT EXPLORATION", packet["notes"], "",
                   "Comparison at 34 scalar amplitudes:",
                   "Polynomial degree 16; Fourier 7 modes plus DC/endpoints; cubic spline 17 coefficients per coordinate; wavelets 15 x/z coefficient pairs plus endpoints.", ""]
        for case in cases:
            summary.append(case["label"])
            summary.append("method           RMS_A     heldout_A  max_A     crest_delta_A  length_delta_pct")
            for fit in case["fits"]:
                if fit["budget"] == 34:
                    m = fit["metrics"]
                    summary.append(f"{fit['method']:16s} {m['rms_A']:9.4f} {m['holdout_rms_A']:10.4f} {m['max_A']:9.4f} {m['crest_error_A']:14.4f} {m['length_error_pct']:17.4f}")
            summary.append("")
        (args.output / "results.txt").write_text("\n".join(summary)+"\n")
        save_plots(cases, args.output)
        save_plots([c for c in cases if c["frame"] == cases[-1]["frame"]], args.output, "final_frame.png")
        write_viewer(packet, args.output / "viewer.html")
        print(f"Saved comparison.png, final_frame.png, viewer.html, metrics.csv, comparison.json, results.txt in {args.output}")
        return 0
    except ImportError as exc:
        p.exit(2, f"Missing dependency: {exc}. Install numpy scipy matplotlib PyWavelets.\n")
    except (ValueError, OSError) as exc:
        p.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
