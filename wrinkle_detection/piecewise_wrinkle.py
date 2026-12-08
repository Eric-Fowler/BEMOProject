#!/usr/bin/env python3
"""Fit a detected wrinkle core separately from locally straight shoulders.

Input: comparison.json from compare_wrinkle_fits.py. Outputs a focused figure,
CSV metrics and JSON coefficients. Core joins are C1 by construction.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `from <stage> import ...`

from wrinkle_detection.compare_wrinkle_fits import approximate, interpolate


def detect_core(t, points, height_fraction=.05, tangent_limit=.25):
    """Find a peak bracketed by two quiet strips on each side.

    Detection alone uses mild smoothing. Fits use original strip means.
    Height baseline is the median of the lowest quartile, suitable for a
    mostly horizontal sheet with one upward wrinkle in the supplied region.
    """
    if not 0 < height_fraction < .5:
        raise ValueError("Height fraction must lie between 0 and 0.5.")
    smooth = gaussian_filter1d(points, 1, axis=0)
    z = smooth[:, 1]
    baseline = np.median(np.sort(z)[:max(3, len(z)//4)])
    peak = int(np.argmax(z))
    height = z[peak]-baseline
    if height <= 1e-8:
        raise ValueError("No upward wrinkle detected.")
    tangent = np.gradient(smooth, t, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-12)
    quiet = ((z-baseline <= height_fraction*height)
             & (np.abs(tangent[:, 1]) < tangent_limit) & (tangent[:, 0] > .8))
    left = next((i for i in range(peak-1, 1, -1) if quiet[i] and quiet[i-1]), None)
    right = next((i for i in range(peak+1, len(z)-1) if quiet[i] and quiet[i+1]), None)
    if left is None or right is None or right-left < 8:
        raise ValueError("Cannot bracket a wrinkle with quiet shoulders; use a wider input crop or --core-t.")
    return (float(t[left]), float(t[right])), dict(baseline_A=float(baseline),
              height_A=float(height), height_fraction=height_fraction,
              tangent_limit=tangent_limit, detection_smoothing_sigma_strips=1.)


def design(t, core, terms, family):
    """Hermite core + endpoint-flat residual, continued as tangent lines."""
    a, b = core
    if not 0 <= a < b <= 1 or terms < 1:
        raise ValueError("Require 0 <= core start < end <= 1 and positive terms.")
    u = (np.asarray(t)-a)/(b-a)
    inside = (u >= 0) & (u <= 1)
    v = np.clip(u, 0, 1)
    base = np.column_stack([2*v**3-3*v**2+1, v**3-2*v**2+v,
                            -2*v**3+3*v**2, v**3-v**2])
    base[u < 0] = np.column_stack([np.ones((u < 0).sum()), u[u < 0],
                                   np.zeros((u < 0).sum()), np.zeros((u < 0).sum())])
    base[u > 1] = np.column_stack([np.zeros((u > 1).sum()), np.zeros((u > 1).sum()),
                                   np.ones((u > 1).sum()), u[u > 1]-1])
    if family == "polynomial":
        residual = np.polynomial.chebyshev.chebvander(2*v-1, terms-1)
    elif family == "harmonic":
        if terms % 2 != 1:
            raise ValueError("Harmonic term count must be odd (constant + sine/cosine pairs).")
        residual = np.column_stack([np.ones(len(v))]+[
            f(2*np.pi*k*v) for k in range(1, (terms+1)//2) for f in (np.sin, np.cos)])
    else:
        raise ValueError("Unknown core basis.")
    # Value and first derivative vanish at both ends, ensuring C1 joins.
    residual *= (16*v**2*(1-v)**2*inside)[:, None]
    return np.column_stack([base, residual])


def fit_piecewise(t, points, core, terms, family, shoulder_fraction=.12, shoulder_weight=.1):
    a, b = core
    groups = [(t >= a) & (t <= b), (t < a) & (t >= a-shoulder_fraction),
              (t > b) & (t <= b+shoulder_fraction)]
    if any(g.sum() < 2 for g in groups):
        raise ValueError("Need at least two samples in the core and each shoulder.")
    # Approximate arc-length quadrature, normalized separately per region.
    spacing = np.gradient(t)
    weight = np.zeros(len(t))
    for group, total in zip(groups, [1., shoulder_weight, shoulder_weight]):
        weight[group] = total*spacing[group]/spacing[group].sum()
    matrix = design(t, core, terms, family)
    selected = weight > 0
    if selected.sum() <= matrix.shape[1]:
        raise ValueError("Not enough fitting samples for requested model size.")
    root = np.sqrt(weight[selected])
    coefficients, _, rank, singular = np.linalg.lstsq(matrix[selected]*root[:, None],
                                                    points[selected]*root[:, None], rcond=None)
    if rank != matrix.shape[1]:
        raise ValueError("Rank-deficient local model; reduce term count.")
    return coefficients, float(singular[0]/singular[-1])


def evaluate_case(case, fraction, manual_core=None):
    t = np.asarray(case["t"])
    points = np.asarray(case["centers"])
    core, detection = detect_core(t, points, fraction) if manual_core is None else (tuple(manual_core), {"manual": True})
    query = np.linspace(0, 1, 2049)
    truth = interpolate(t, points, query)
    active = (query >= core[0]) & (query <= core[1])
    hold = (np.arange(len(t)) % 4 == 2)
    hold[[0, -1]] = False
    test_core = hold & (t >= core[0]) & (t <= core[1])
    results = []
    for terms in (3, 5, 7, 9, 13, 17):
        for family in ("polynomial", "harmonic"):
            coef, condition = fit_piecewise(t, points, core, terms, family)
            pred = design(query, core, terms, family) @ coef
            held_coef, _ = fit_piecewise(t[~hold], points[~hold], core, terms, family)
            held = design(t[test_core], core, terms, family) @ held_coef
            delta = np.linalg.norm(pred-truth, axis=1)
            length = np.linalg.norm(np.diff(pred[active], axis=0), axis=1).sum()
            ref_length = np.linalg.norm(np.diff(truth[active], axis=0), axis=1).sum()
            metrics = dict(core_rms_A=float(np.sqrt(np.mean(delta[active]**2))),
                           core_max_A=float(delta[active].max()),
                           core_holdout_rms_A=float(np.sqrt(np.mean(np.sum((held-points[test_core])**2, axis=1)))),
                           core_length_error_pct=float(100*(length/ref_length-1)),
                           crest_error_A=float(pred[active, 1].max()-points[:, 1].max()),
                           outside_rms_A=float(np.sqrt(np.mean(delta[~active]**2))),
                           condition_number=condition)
            results.append(dict(method="Local "+family, terms=terms, amplitudes=int(coef.size),
                                coefficients=coef.tolist(), metrics=metrics, curve=pred.tolist()))
        # Compare against the same amplitude budget spent over the full input crop.
        for method in ("Polynomial", "Fourier", "Cubic spline"):
            budget = 2*(terms+4)
            pred, count, _ = approximate(t, points, query, method, budget)
            held, _, _ = approximate(t[~hold], points[~hold], t[test_core], method, budget)
            delta = np.linalg.norm(pred-truth, axis=1)
            results.append(dict(method="Global "+method, terms=terms, amplitudes=count,
                metrics=dict(core_rms_A=float(np.sqrt(np.mean(delta[active]**2))),
                             core_max_A=float(delta[active].max()),
                             core_holdout_rms_A=float(np.sqrt(np.mean(np.sum((held-points[test_core])**2, axis=1))))),
                curve=pred.tolist()))
    return dict(label=case["label"], frame=case["frame"], core_t=list(core), detection=detection,
                query=query.tolist(), truth=truth.tolist(), t=t.tolist(), centers=points.tolist(),
                results=results)


def plot_case(case, output, terms=5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    q, truth = np.asarray(case["query"]), np.asarray(case["truth"])
    core = case["core_t"]
    active = (q >= core[0]) & (q <= core[1])
    selected = [r for r in case["results"] if r["terms"] == terms and r["method"].startswith("Local")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    ax = axes[0, 0]
    ax.plot(*truth.T, color=".65", lw=2, label="Original outer sections")
    ax.plot(*truth[active].T, color="black", lw=2, label="Detected wrinkle")
    joints = interpolate(q, truth, np.array(core))
    ax.scatter(*joints.T, marker="|", s=150, color="black", zorder=5)
    for r in selected:
        curve = np.asarray(r["curve"])
        ax.plot(*curve[active].T, lw=1.5, label=f"{r['method']} ({r['amplitudes']} amplitudes)")
    ax.set(xlabel="x (Å)", ylabel="z (Å)", title="Automatic core; matching positions and slopes at joins")
    ax.legend(fontsize=8)
    for j, coord in enumerate("xz"):
        ax = axes[1, j]
        ax.axvspan(*core, color="green", alpha=.08)
        ax.plot(q, truth[:, j], color="black", lw=2, label="Unsmoothed strip curve")
        for r in selected:
            ax.plot(q, np.array(r["curve"])[:, j], lw=1.2, label=r["method"])
        for boundary in core:
            ax.axvline(boundary, color=".5", ls=":", lw=1)
        ax.set(xlabel="t (original normalized arc length)", ylabel=f"{coord} (Å)", title=f"{coord}(t): straight outer sections + local core")
    ax = axes[0, 1]
    for method in dict.fromkeys(r["method"] for r in case["results"]):
        rows = [r for r in case["results"] if r["method"] == method]
        ax.semilogy([r["amplitudes"] for r in rows], [r["metrics"]["core_holdout_rms_A"] for r in rows], "o-", ms=3, label=method)
    ax.set(xlabel="Scalar amplitudes (two detected boundaries extra)", ylabel="Core held-out RMS (Å)", title="Accuracy inside the wrinkle only")
    ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.suptitle(case["label"]+" · focused piecewise fit")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("comparison", type=Path)
    p.add_argument("--height-fraction", type=float, default=.05)
    p.add_argument("--core-t", nargs=2, type=float, help="Override automatic joins in original t")
    p.add_argument("--plot-terms", type=int, choices=[3, 5, 7, 9, 13, 17], default=9)
    p.add_argument("--output", type=Path, default=Path("data/wrinkles/piecewise_wrinkle"))
    args = p.parse_args()
    try:
        source = json.loads(args.comparison.read_text())
        # Pick widest available crop for each frame, retaining enough shoulders.
        frames = sorted(set(c["frame"] for c in source["cases"]))
        cases = [max((c for c in source["cases"] if c["frame"] == f),
                     key=lambda c: c["reference_x"][1]-c["reference_x"][0]) for f in frames]
        results = [evaluate_case(c, args.height_fraction, args.core_t) for c in cases]
        args.output.mkdir(parents=True, exist_ok=True)
        packet = dict(source=str(args.comparison),
                      notes="C1 Hermite core plus endpoint-flat polynomial/harmonic corrections. Linear outer sections. Core weight 1; each adjacent shoulder weight 0.1 over 0.12 of full t; distant edges excluded. No smoothing in fit; detection uses sigma=1 strip. Boundaries and t use full data, so held-out error is an interpolation diagnostic, not independent validation. Counts exclude two detected boundary parameters. Global models use their original fitting objectives.", cases=results)
        (args.output/"piecewise.json").write_text(json.dumps(packet, allow_nan=False))
        rows = [dict(frame=c["frame"], core_start=c["core_t"][0], core_end=c["core_t"][1],
                     method=r["method"], amplitudes=r["amplitudes"], **r["metrics"])
                for c in results for r in c["results"]]
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with (args.output/"metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader(); writer.writerows(rows)
        if args.core_t is None:
            sensitivity = []
            for c in cases:
                t, points = np.asarray(c["t"]), np.asarray(c["centers"])
                hold = np.arange(len(t)) % 4 == 2
                hold[[0, -1]] = False
                for fraction in (.02, .05, .1):
                    core, _ = detect_core(t, points, fraction)
                    test = hold & (t >= core[0]) & (t <= core[1])
                    coef, _ = fit_piecewise(t[~hold], points[~hold], core, 9, "harmonic")
                    error = design(t[test], core, 9, "harmonic") @ coef - points[test]
                    sensitivity.append(dict(frame=c["frame"], height_fraction=fraction,
                        core_start=core[0], core_end=core[1],
                        core_holdout_rms_A=float(np.sqrt(np.mean(np.sum(error**2, axis=1))))))
            with (args.output/"boundary_sensitivity.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(sensitivity[0]))
                writer.writeheader(); writer.writerows(sensitivity)
        for c in results:
            plot_case(c, args.output/f"frame_{c['frame']}.png", args.plot_terms)
            print(c["label"], "core t", c["core_t"])
            for r in c["results"]:
                if r["terms"] == args.plot_terms:
                    print(r["method"], r["amplitudes"], "core held-out RMS", round(r["metrics"]["core_holdout_rms_A"], 4))
        print(f"Saved plots, metrics.csv and piecewise.json to {args.output}")
    except (ValueError, OSError) as exc:
        p.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
