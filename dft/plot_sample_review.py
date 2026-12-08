#!/usr/bin/env python3
"""Coverage and gallery of a sampled set of MD cells, with a DFT cost estimate, before running DFT on it.

    python dft/plot_sample_review.py <manifest.json> --cells <cells> --catalog <catalog.json> --bundle data/wrinkle_dft --out <stem>
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `from <stage> import ...`

from dataset import export_pinn as ep
from wrinkle_detection import shape_features as sf

# workstation cost fit on the 76 labelled cells (8 ranks, i9-13900K): t ~ 2.9 min * (natoms / 100)^1.12 at k6 (md cells)
COST_MIN = lambda n: 2.9 * (n / 100) ** 1.12                                                  # noqa: E731


def box_x(traj):
    with open(traj) as f:
        for line in f:
            if line.startswith("ITEM: BOX BOUNDS"):
                lo, hi = map(float, next(f).split()[:2]); return hi - lo


def thin(man, gap):
    keep, used = [], {}
    for e in sorted(man, key=lambda e: (e["track"], e["frame"])):
        if all(abs(e["frame"] - f) >= gap for f in used.get(e["track"], [])):
            keep.append(e); used.setdefault(e["track"], []).append(e["frame"])
    return keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", nargs="+"); ap.add_argument("--cells"); ap.add_argument("--catalog", nargs="+", required=True)
    ap.add_argument("--zmax", type=float, default=46.0)
    ap.add_argument("--bundle", help="share bundle folder: plot the existing training cells for comparison")
    ap.add_argument("--out", required=True); ap.add_argument("--gap", type=int, default=0)
    a = ap.parse_args()
    man, tid = [], {}
    for m in a.manifest:
        for e in json.load(open(m)):                      # tracks are per run: renumber (run, track) to one id
            e["track"] = tid.setdefault((e.get("md_run", ""), e["track"]), len(tid))
            e["cells"] = a.cells or str(Path(m).parent / "cells"); man.append(e)
    if a.gap:
        man = thin(man, a.gap)
    cells = {e["name"]: read(Path(e["cells"]) / f"{e['name']}.extxyz") for e in man}
    curves, alpha = {}, {}
    for n, at in cells.items():
        c, _ = sf.closed_curve(at.positions, at.cell.lengths()); curves[n] = c
        alpha[n] = ep.make_alpha(c[:-1, 0], c[:-1, 1])
    tr = sorted({e["track"] for e in man}); cmap = plt.get_cmap("tab10")
    col = {t: cmap(i % 10) for i, t in enumerate(tr)}

    pool = []
    for c in a.catalog:
        cat = json.load(open(c)); lx = box_x(cat["trajectory"])
        pool += [(f["frame"], w["height"]) for f in cat["frames"] for w in f["wrinkles"] if w["isolation"] > 75 and 100 < w["x"] < lx - 100]
    pool = np.array(pool)
    old = []
    if a.bundle:
        old = [r for r in csv.DictReader(open(Path(a.bundle).expanduser() / "manifest.csv")) if r["training"] == "True"]

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    ax[0].scatter(pool[:, 0], pool[:, 1], s=4, color="0.8", label="all catalog wrinkles")
    for t in tr:
        es = [e for e in man if e["track"] == t]
        xs = np.mean([e["x"] for e in es])
        ax[0].scatter([e["frame"] for e in es], [e["height"] for e in es], s=14, color=col[t],
                      label=f"track {t} (x≈{xs:.0f} Å): {len(es)}" if len(tr) <= 20 else None)
    ax[0].set(xlabel="MD frame", ylabel="wrinkle height (Å)", title=f"Sampled MD cells: {len(man)} (by physical wrinkle)")
    ax[0].legend(fontsize=7, ncol=2 if len(tr) <= 20 else 1)
    for i, (j, lab) in enumerate(((1, "width (Å)"), (2, "area (Å²)"))):
        A = ax[1 + i]
        if old:
            for src, mk, c in (("md", "s", "k"), ("synthetic", "^", "0.5")):
                o = [r for r in old if r["origin"] == src]
                A.scatter([float(r["alpha_height_A"]) for r in o], [float(r[["", "alpha_width_A", "alpha_area_A2"][j]]) for r in o],
                          s=18, marker=mk, facecolor="none", edgecolor=c, label=f"existing {src} ({len(o)})")
        A.scatter([alpha[e["name"]][0] for e in man], [alpha[e["name"]][j] for e in man], s=10,
                  c=[col[e["track"]] for e in man], label=f"new MD sample ({len(man)})")
        A.set(xlabel="alpha height (Å)", ylabel=f"alpha {lab}", title=f"alpha: height vs {lab.split()[0]}")
        A.legend(fontsize=7)
    fig.tight_layout()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(f"{out}_coverage.{ext}", dpi=140)

    order = sorted(man, key=lambda e: (e["track"], e["frame"]))
    nc = 12; nr = int(np.ceil(len(order) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(nc * 1.6, nr * 1.25 * (a.zmax + 2) / 48), sharex=True, sharey=True)
    for A in axs.ravel():
        A.axis("off")
    for A, e in zip(axs.ravel(), order):
        c = curves[e["name"]]
        A.plot(c[:, 0], c[:, 1], "-", lw=0.6, color=col[e["track"]]); A.plot(c[:-1, 0], c[:-1, 1], ".", ms=1.2, color="k")
        A.set_aspect("equal"); A.set_xlim(-32, 32); A.set_ylim(-2, a.zmax)
        A.set_title(f"{e['name']} t{e['track']} f{e['frame']} h{e['height']:.0f}", fontsize=5.5, pad=1)
    fig.suptitle(f"All {len(order)} sampled cells, x–z cross-section in the PINN frame (same scale: x −32..32 Å, z 0..{a.zmax:g} Å)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    for ext in ("png", "svg"):
        fig.savefig(f"{out}_gallery.{ext}", dpi=150)

    nat = np.array([len(at) for at in cells.values()]); t = COST_MIN(nat)
    print(f"{len(man)} cells, {nat.min()}-{nat.max()} atoms (median {np.median(nat):.0f}); tracks "
          f"{len(tr)} ({len(a.manifest)} runs)")
    print(f"DFT estimate: workstation {t.sum() / 60:.1f} h (median {np.median(t):.1f} min/cell) on 8 cores")
    print(f"wrote {out}_coverage.png/.svg and {out}_gallery.png/.svg")


if __name__ == "__main__":
    main()
