#!/usr/bin/env python3
"""Fit full-3D reference-neighbor distances against the wrinkle's existing t.

Consumes comparison.json. Requires an orthogonal simulation cell. Reference
neighbors are geometric candidates, not a chemical bond-order classification.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `from <stage> import ...`

from wrinkle_detection.geometry import DumpTrajectory
from wrinkle_detection.piecewise_wrinkle import design, detect_core, fit_piecewise
from wrinkle_detection.compare_wrinkle_fits import approximate, METHODS


def fit_bond_mean(t, values, query, core, method, budget):
    """Fit one scalar response, returning samples and model metadata."""
    if method == "Constant":
        inside = (t >= core[0]) & (t <= core[1])
        mean = float(values[inside].mean())
        return np.full(len(query), mean), 1, dict(mean=mean)
    if method.startswith("Local "):
        family = method.split()[1].lower()
        coef, condition = fit_piecewise(t, values[:, None], core, budget-4, family)
        return (design(query, core, budget-4, family) @ coef)[:, 0], coef.size, dict(coefficients=coef[:, 0].tolist(), condition=condition)
    # Global transforms require a [0,1] domain. Constant extension outside the
    # observed bin centers avoids inventing endpoint samples or extrapolating.
    scaled = (t-t[0])/(t[-1]-t[0])
    at = np.clip((query-t[0])/(t[-1]-t[0]), 0, 1)
    predicted, count, model = approximate(scaled, values[:, None], at, method, budget)
    model["observed_t_domain"] = [float(t[0]), float(t[-1])]
    return predicted[:, 0], count, model


def bond_vectors(positions, pairs, cell, pbc):
    if not np.allclose(cell, np.diag(np.diag(cell))):
        raise ValueError("This bond analysis currently supports orthogonal cells only.")
    delta = positions[pairs[:, 1]]-positions[pairs[:, 0]]
    periodic = np.asarray(pbc, dtype=bool)
    lengths = np.diag(cell)
    delta[:, periodic] -= np.round(delta[:, periodic]/lengths[periodic])*lengths[periodic]
    return delta


def reference_pairs(positions, cell, pbc, cutoff):
    bond_vectors(positions, np.array([[0, 0]]), cell, pbc)  # Validate the cell.
    if cutoff <= 0 or not np.isfinite(cutoff):
        raise ValueError("Neighbor cutoff must be positive and finite.")
    if any(periodic and cutoff >= cell[j, j]/2 for j, periodic in enumerate(pbc)):
        raise ValueError("Neighbor cutoff must be smaller than half each periodic cell length.")
    # Wrap first so a one-cell image expansion also handles unwrapped dumps.
    wrapped = positions.copy()
    for j, periodic in enumerate(pbc):
        if periodic:
            wrapped[:, j] %= cell[j, j]
    shifts = np.array(list(itertools.product(*[(-1, 0, 1) if b else (0,) for b in pbc]))) @ cell
    cloud = np.concatenate([wrapped+shift for shift in shifts])
    mapping = np.tile(np.arange(len(positions)), len(shifts))
    neighbors = cKDTree(cloud).query_ball_point(wrapped, cutoff)
    pairs = sorted({tuple(sorted((i, int(mapping[j]))))
                    for i, hits in enumerate(neighbors) for j in hits if i != mapping[j]})
    if not pairs:
        raise ValueError("No reference neighbors found.")
    return np.asarray(pairs, dtype=int)


def bond_parameter(reference_x, strip_t, pairs):
    """Same material-strip assignment as the original x/z extraction."""
    labels = np.minimum(((reference_x-reference_x.min())/np.ptp(reference_x)*len(strip_t)).astype(int), len(strip_t)-1)
    atom_t = strip_t[labels]
    return atom_t[pairs].mean(axis=1)


def aggregate(t, values, bins):
    if bins < 12:
        raise ValueError("Use at least 12 bins.")
    labels = np.minimum((t*bins).astype(int), bins-1)
    rows = []
    for label in range(bins):
        mask = labels == label
        if mask.sum() >= 3:
            v = values[mask]
            rows.append([float(t[mask].mean()), float(v.mean()), float(v.std()),
                         float(np.quantile(v, .05)), float(np.quantile(v, .95)), int(mask.sum())])
    if len(rows) < 12:
        raise ValueError("Too few populated bond bins; use fewer bins or a wider/deeper region.")
    return np.asarray(rows)


def analyze(case, reference, current, all_ids, pairs, reference_vectors, args):
    selected_ids = np.asarray(case["atom_ids"], dtype=np.int64)
    selected = np.isin(all_ids, selected_ids)
    keep = selected[pairs].all(axis=1)
    region_pairs = pairs[keep]
    if len(region_pairs) == 0:
        raise ValueError("No reference pairs lie entirely in the selected region.")
    mapping = np.full(len(all_ids), -1, dtype=int)
    region_ids = all_ids[selected]
    if not np.array_equal(region_ids, np.sort(selected_ids)):
        raise ValueError("Comparison IDs do not match the reference carbon IDs.")
    mapping[selected] = np.arange(selected.sum())
    ridx = np.searchsorted(reference.ids, region_ids)
    local_pairs = mapping[region_pairs]
    t = bond_parameter(reference.positions[ridx, 0], np.asarray(case["t"]), local_pairs)
    cidx = np.searchsorted(current.ids, all_ids)
    if np.any(cidx >= len(current.ids)) or not np.array_equal(current.ids[cidx], all_ids):
        raise ValueError("Reference atoms are missing in the target frame.")
    if np.any(current.types[cidx] != args.atom_type):
        raise ValueError("Atom types changed between reference and target frames.")
    vectors = bond_vectors(current.positions[cidx], region_pairs, current.cell, current.pbc)
    lengths = np.linalg.norm(vectors, axis=1)
    refvec = reference_vectors[keep]
    # Undirected bond orientation, classified in the flat reference sheet.
    transverse = np.abs(refvec[:, 0]) < .2*np.linalg.norm(refvec, axis=1)
    same_sign = refvec[:, 0]*refvec[:, 1] >= 0
    groups = {"All orientations": np.ones(len(t), dtype=bool), "Reference y-oriented": transverse,
              "Reference diagonal +": ~transverse & same_sign,
              "Reference diagonal -": ~transverse & ~same_sign}
    core, _ = detect_core(np.asarray(case["t"]), np.asarray(case["centers"]))
    q = np.linspace(0, 1, 1001)
    profiles = []
    for name, mask in groups.items():
        summary = aggregate(t[mask], lengths[mask], args.bins)
        coef, condition = fit_piecewise(summary[:, 0], summary[:, 1, None], core, args.terms, "harmonic")
        fitted = (design(q, core, args.terms, "harmonic") @ coef)[:, 0]
        core_bins = (summary[:, 0] >= core[0]) & (summary[:, 0] <= core[1])
        residual = (design(summary[:, 0], core, args.terms, "harmonic") @ coef)[:, 0]-summary[:, 1]
        core_bonds = mask & (t >= core[0]) & (t <= core[1])
        individual = (design(t[core_bonds], core, args.terms, "harmonic") @ coef)[:, 0]-lengths[core_bonds]
        profiles.append(dict(name=name, bond_count=int(mask.sum()), summary=summary.tolist(),
            coefficients=coef[:, 0].tolist(), curve=fitted.tolist(),
            core_mean_fit_rms_A=float(np.sqrt(np.mean(residual[core_bins]**2))),
            core_constant_mean_rms_A=float(np.std(summary[core_bins, 1])),
            core_individual_rms_A=float(np.sqrt(np.mean(individual**2))), condition_number=condition,
            raw_t=t[mask].tolist(), raw_length_A=lengths[mask].tolist()))
        fits = []
        for budget in sorted({5, 9, 13, args.terms+4}):
            for method in ("Constant", "Local harmonic", "Local polynomial", *METHODS):
                requests = np.r_[q, summary[:, 0], t[core_bonds]]
                predictions, count, model = fit_bond_mean(summary[:, 0], summary[:, 1], requests, core, method, budget)
                dense = predictions[:len(q)]
                mean_errors = predictions[len(q):len(q)+len(summary)]-summary[:, 1]
                individual_errors = predictions[len(q)+len(summary):]-lengths[core_bonds]
                fits.append(dict(method=method, budget=budget, amplitudes=int(count), model=model,
                    curve=dense.tolist(),
                    core_mean_fit_rms_A=float(np.sqrt(np.mean(mean_errors[core_bins]**2))),
                    core_individual_rms_A=float(np.sqrt(np.mean(individual_errors**2)))))
        profiles[-1]["fits"] = fits
    return dict(frame=current.index, timestep=current.timestep, label=case["label"], core_t=list(core),
                query=q.tolist(), geometry_t=case["t"], geometry=case["centers"],
                pair_ids=all_ids[region_pairs].tolist(), bond_t=t.tolist(), lengths_A=lengths.tolist(),
                profiles=profiles)


def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    points = np.asarray(result["geometry"])
    t = np.asarray(result["geometry_t"])
    core = result["core_t"]
    mask = (t >= core[0]) & (t <= core[1])
    axes[0, 0].plot(*points.T, color=".7")
    axes[0, 0].plot(*points[mask].T, color="black", lw=2)
    axes[0, 0].set(xlabel="x (Å)", ylabel="z (Å)", title="Wrinkle core in black; independent axis scales")
    axes[0, 1].plot(t, points[:, 1], color="black")
    axes[0, 1].axvspan(*core, color="green", alpha=.08)
    axes[0, 1].set(xlabel="t", ylabel="z (Å)", title="Same t as the geometric profile")
    for ax, profile in zip(axes[1:].ravel(), result["profiles"]):
        s = np.asarray(profile["summary"])
        ax.scatter(profile["raw_t"], profile["raw_length_A"], s=3, alpha=.15, color="gray")
        ax.fill_between(s[:, 0], s[:, 3], s[:, 4], alpha=.2, color="tab:blue", label="5th–95th percentile of bonds")
        ax.plot(s[:, 0], s[:, 1], ".", color="black", ms=4, label="Bin mean")
        ax.plot(result["query"], profile["curve"], color="tab:red", lw=1.7, label="Piecewise mean fit")
        ax.axvspan(*core, color="green", alpha=.08)
        ax.set(xlabel="t", ylabel="3D neighbor distance (Å)",
               title=f"{profile['name']} · mean-fit RMS {profile['core_mean_fit_rms_A']:.4f} Å")
    axes[1, 0].legend(fontsize=7)
    fig.suptitle(result["label"]+" · bond length along the wrinkle")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("comparison", type=Path)
    p.add_argument("--output", type=Path, default=Path("data/wrinkles/bond_profile"))
    p.add_argument("--cutoff", type=float, default=1.8, help="Reference neighbor cutoff, Å")
    p.add_argument("--bins", type=int, default=36)
    p.add_argument("--terms", type=int, choices=[3, 5, 7, 9], default=5)
    args = p.parse_args()
    try:
        data = json.loads(args.comparison.read_text())
        args.atom_type = data["atom_type"]
        trajectory = DumpTrajectory(data["source"])
        if tuple(data["source_fingerprint"]) != trajectory.fingerprint:
            raise ValueError("Trajectory changed since the geometry comparison; regenerate comparison.json.")
        reference = trajectory.read(data["reference_frame"], coords=data["coordinate_kind"], length_scale=data["length_scale"])
        if reference.pbc is None:
            raise ValueError("Boundary flags required for bond distances.")
        ids = reference.ids[reference.types == args.atom_type]
        positions = reference.positions[reference.types == args.atom_type]
        pairs = reference_pairs(positions, reference.cell, reference.pbc, args.cutoff)
        vectors = bond_vectors(positions, pairs, reference.cell, reference.pbc)
        degree = np.bincount(pairs.ravel(), minlength=len(ids))
        if not np.all(degree == 3):
            raise ValueError("Reference neighbor graph is not three-coordinate graphene; inspect cutoff and structure.")
        args.output.mkdir(parents=True, exist_ok=True)
        results = []
        for frame in sorted(set(c["frame"] for c in data["cases"])):
            case = max((c for c in data["cases"] if c["frame"] == frame), key=lambda c: c["reference_x"][1]-c["reference_x"][0])
            current = trajectory.read(frame, coords=data["coordinate_kind"], length_scale=data["length_scale"])
            if current.pbc is None:
                raise ValueError("Boundary flags required in every target frame.")
            result = analyze(case, reference, current, ids, pairs, vectors, args)
            results.append(result)
            plot(result, args.output/f"frame_{frame}.png")
            with (args.output/f"bonds_{frame}.csv").open("w", newline="") as f:
                writer = csv.writer(f); writer.writerow(["atom_i", "atom_j", "t", "distance_A"])
                writer.writerows([*pair, t, length] for pair, t, length in zip(result["pair_ids"], result["bond_t"], result["lengths_A"]))
            print(frame, [(v["name"], round(v["core_mean_fit_rms_A"], 5), round(v["core_individual_rms_A"], 5)) for v in result["profiles"]])
        packet = dict(source_comparison=str(args.comparison), cutoff_A=args.cutoff, terms=args.terms,
            bins=args.bins, amplitudes_per_profile=args.terms+4,
            notes="Pairs selected in reference frame by 3D periodic distance; every reference atom has three neighbors. Same IDs tracked, not recomputed nearest neighbors in a fold. Both endpoints must lie in the original selected region. Bond t is the average of endpoint strip t values, not projected nearest-curve position. Fits describe binned conditional means, not individual bonds; bands describe bond population spread, not confidence intervals. Group labels use initial bond orientation. Core and shoulder weighting follow piecewise_wrinkle.py; far edges are extrapolations. RMS values are in-sample descriptive errors, not validation. Scalar distances use all three coordinates.", cases=results)
        (args.output/"bond_profile.json").write_text(json.dumps(packet, allow_nan=False))
        from wrinkle_detection.compare_wrinkle_fits import write_viewer
        viewer = args.comparison.parent/"viewer.html"
        write_viewer(data, viewer, packet)
        print(f"Updated HTML viewer with bond profiles: {viewer}")
    except (ValueError, OSError) as exc:
        p.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
