#!/usr/bin/env python3
"""Apex potential step dV3 (3 A outside minus 3 A inside) and apex curvature of every labelled cell, plotted against each other.

    python dft/synthetic_validation.py --synthetic data/dft/synthetic --md data/dft/dataset --out data/dft/figures/synthetic_validation.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EPS0_SI = 8.854e-12
T_LAYER = 3.4                                 # A, the paper's layer thickness
F_EFF = EPS0_SI * 1e12 / T_LAYER              # pC/m per (V / (1/A)): f_eff = F_EFF * dV3 / kappa


def _wrap(dx, lx):
    return dx if lx is None else dx - lx * np.round(dx / lx)          # minimum image along periodic x


def circle_kappa(pos, apex_i, rad=5.0, lx=None):
    """1/R of a circle fitted to atoms within `rad` of the apex (x periodic with period lx if given); 0 if flat or R >= 60 A."""
    dx = _wrap(pos[:, 0] - pos[apex_i, 0], lx); d = np.hypot(dx, pos[:, 2] - pos[apex_i, 2]); m = d < rad
    x, z = dx[m], pos[m, 2]
    if len(np.unique(np.round(x, 2))) < 4: return 0.0
    # collinear points (flat sheet): the circle fit is degenerate and returns an arbitrary R (flat controls got 0.04-0.17 /A).
    # 0.02 A RMS off the best line is well below the ~0.06 A of an R = 60 A arc over this window (the cutoff below).
    xz = np.c_[x - x.mean(), z - z.mean()]
    if np.linalg.svd(xz, compute_uv=False)[-1] / np.sqrt(len(x)) < 0.02: return 0.0
    M =np.c_[2 * x, 2 * z, np.ones(len(x))]; b = x ** 2 + z ** 2
    c, *_ = np.linalg.lstsq(M, b, rcond=None); R2 = c[2] + c[0] ** 2 + c[1] ** 2
    R = np.sqrt(max(R2, 1e-9)); return float(1.0 / R) if R < 60 else 0.0


def step(f, h=3.0):
    """dV3 = V(apex + h) - V(apex - h) (eV) on the y-averaged column within 0.5 A of the highest atom; returns (dV3, apex index)."""
    v = f["v"].astype(float).mean(axis=1); cell = np.asarray(f["cell"], float); pos = f["positions"]; n = v.shape
    x = np.arange(n[0]) * cell[0] / n[0]; z = np.arange(n[1]) * cell[2] / n[1]
    top = int(pos[:, 2].argmax()); x0, z0 = pos[top, 0], pos[top, 2]
    col = v[np.abs(_wrap(x - x0, cell[0])) < 0.5].mean(axis=0)
    return float(np.interp(z0 + h, z, col) - np.interp(z0 - h, z, col)), top


def apex_metrics(f):
    """(dV3 in eV, apex curvature 1/A, apex atom index) of one fields3d.npz, periodic in x."""
    dv, top = step(f)
    return dv, circle_kappa(f["positions"], top, lx=float(np.asarray(f["cell"], float)[0])), top


def collect(labels, tag):
    rows = []
    for d in sorted(Path(labels).glob("*_k[0-9]*")):
        if not (d / "result.json").exists() or not (d / "fields3d.npz").exists(): continue
        f = np.load(d / "fields3d.npz"); r = json.load(open(d / "result.json")); dv, kappa, _ = apex_metrics(f)
        rows.append(dict(name=d.name.rsplit("_k", 1)[0], src=tag, dv=dv, kappa=kappa, pz=r["dipole_eA"][2], pz_step=-r["p_z_from_step_eA"],
                         n=r["natoms"], zmax=float(f["positions"][:, 2].max()), rms=float(np.sqrt((np.load(d / "forces.npz")["forces"] ** 2).sum(1).mean()))))
    return rows


def main():
    p = argparse.ArgumentParser(); p.add_argument("--synthetic", default="data/dft/synthetic"); p.add_argument("--md", default="data/dft/dataset"); p.add_argument("--out", default="data/dft/figures/synthetic_validation.png")
    a = p.parse_args()
    syn = collect(Path(a.synthetic) / "labels", "syn"); md = collect(Path(a.md) / "labels", "md") if (Path(a.md) / "labels").exists() else []
    print(f"{'structure':<18}{'src':>4}{'kappa 1/A':>10}{'dV3 (meV)':>11}{'p_z (e*A)':>11}{'p_z step':>10}{'f_eff pC/m':>11}{'RMS|F|':>8}")
    for r in syn + md:
        feff = F_EFF * (r["dv"]) / r["kappa"] if r["kappa"] > 0.02 else float("nan")
        print(f"{r['name']:<18}{r['src']:>4}{r['kappa']:>10.3f}{1000*r['dv']:>11.1f}{r['pz']:>11.4f}{r['pz_step']:>10.4f}{feff:>11.2f}{r['rms']:>8.3f}")
    fig, ax = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    groups = {"synthetic loops": [r for r in syn if r["name"].startswith(("syn_curv", "syn_H", "paper_curv")) and "noise" not in r["name"]], "synthetic arches": [r for r in syn if "arch" in r["name"]],
              "MD cells": md, "flat": [r for r in syn if r["name"] == "syn_flat"]}
    cols = {"synthetic loops": "C0", "synthetic arches": "C1", "MD cells": "C2", "flat": "k"}
    allp = [r for k in ("synthetic loops", "synthetic arches", "MD cells") for r in groups[k] if r["kappa"] > 0]
    for k, rr in groups.items():
        ax[0].scatter([r["kappa"] for r in rr], [1000 * r["dv"] for r in rr], c=cols[k], label=k, s=40); ax[1].scatter([r["kappa"] for r in rr], [r["pz"] for r in rr], c=cols[k], s=40)
    if len(allp) >= 3:
        kx = np.array([r["kappa"] for r in allp]); dy = np.array([r["dv"] for r in allp]); c = (kx * dy).sum() / (kx ** 2).sum(); r2 = 1 - ((dy - c * kx) ** 2).sum() / ((dy - dy.mean()) ** 2).sum()
        xs = np.linspace(0, kx.max() * 1.05, 50); ax[0].plot(xs, 1000 * c * xs, "k--", lw=1, label=f"fit through 0: {1000*c:.0f} meV·Å (R²={r2:.2f})")
        print(f"\nlinear fit dV3 = c*kappa through the origin over {len(allp)} curved structures: c = {1000*c:.1f} meV*A, R^2 = {r2:.2f}; implied f_eff = {F_EFF*c:.2f} pC/m (paper's literature f ~ 2000 pC/m)")
    ax[0].set_xlabel("apex curvature κ = 1/R (1/Å)"); ax[0].set_ylabel("V(outer) − V(inner) at 3 Å (meV)"); ax[0].set_title("local potential step across the sheet vs curvature"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[1].set_xlabel("apex curvature κ (1/Å)"); ax[1].set_ylabel("total p_z of the cell (e·Å)"); ax[1].set_title("total dipole vs curvature (cell-dependent)"); ax[1].grid(alpha=.3)
    base = [r for r in syn if r["name"] in ("syn_H28_R4.8", "syn_noise0.04", "syn_noise0.08", "syn_tilt0.12")]
    if base:
        nm = [r["name"].replace("syn_", "") for r in base]; xx = np.arange(len(base)); ax[2].bar(xx - 0.2, [1000 * r["dv"] for r in base], 0.4, label="dV3 (meV)"); ax2 = ax[2].twinx(); ax2.bar(xx + 0.2, [r["pz"] for r in base], 0.4, color="C3", label="p_z (e·Å)")
        ax[2].set_xticks(xx); ax[2].set_xticklabels(nm, rotation=20); ax[2].set_ylabel("dV3 (meV)"); ax2.set_ylabel("p_z (e·Å)", color="C3"); ax[2].set_title("sensitivity to thermal-scale noise / tilt (same loop)")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=110); fig.savefig(out.with_suffix(".svg")); print("wrote", out)


if __name__ == "__main__":
    main()
