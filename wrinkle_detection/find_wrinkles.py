#!/usr/bin/env python3
"""Find the wrinkles in every frame of a LAMMPS dump: carbon lifted more than 5 A off the local Mo plane.

    python wrinkle_detection/find_wrinkles.py TRAJ --out <catalog.json> [--stride 1]
"""
import argparse
import json

import numpy as np
from ase.io import read

LIFT_MIN = 5.0    # A above the flat C-Mo gap
BIN_A = 4.0       # x-bin of the Mo plane profile (Mo rows are ~2.7 A apart in x)


def mo_plane(M, lx, bin_a=BIN_A):
    """Mo plane z per x-bin (periodic), empty bins filled by periodic interpolation. Returns (profile, bin width)."""
    nb = max(1, int(lx // bin_a)); w = lx / nb
    b = np.floor((M[:, 0] % lx) / w).astype(int) % nb
    n = np.bincount(b, minlength=nb); s = np.bincount(b, weights=M[:, 2], minlength=nb)
    have = n > 0; prof = np.empty(nb); prof[have] = s[have] / n[have]
    if not have.all():
        c = np.flatnonzero(have)
        prof[~have] = np.interp(np.flatnonzero(~have), c, prof[have], period=nb)
    return prof, w


def substrate_lift(C, M, lx):
    """Per-carbon lift-off from the substrate (A), the Mo plane under each carbon, and the median Mo plane."""
    prof, w = mo_plane(M, lx)
    under = prof[np.floor((C[:, 0] % lx) / w).astype(int) % len(prof)]
    gap = C[:, 2] - under
    return gap - np.median(gap), under, float(np.median(prof))


def wrinkles(frame):
    P = frame.positions; C = P[frame.numbers == 1]; M = P[frame.numbers == 2]; zmed = float(np.median(C[:, 2]))
    if len(M):
        lift, under, mo_med = substrate_lift(C, M, float(frame.cell[0, 0]))
    else:
        lift, under, mo_med = C[:, 2] - zmed, np.full(len(C), np.nan), np.nan
    tall = C[lift > LIFT_MIN]
    if len(tall) == 0:
        return []
    xs = np.sort(tall[:, 0]); groups = np.split(xs, np.where(np.diff(xs) > 30)[0] + 1); out = []
    for g in groups:
        m = (C[:, 0] >= g.min() - 3) & (C[:, 0] <= g.max() + 3); it = np.argmax(C[m, 2]); top = C[m][it]
        M_ = C[m]; h = float(top[2] - zmed); gaps = []
        for z0 in np.arange(zmed + 6.0, zmed + h - 6.0, 1.0):
            sl = np.sort(M_[(M_[:, 2] >= z0) & (M_[:, 2] < z0 + 1.0), 0])
            if len(sl) < 4: continue
            br = np.where(np.diff(sl) > 2.0)[0]                      # gaps >2 A separate the two walls
            if len(br): gaps.append(float(np.diff(sl)[br].min()))     # inter-wall gap (edge to edge) in this height slice
        neck = float(min(gaps)) if gaps else float("nan"); head = float(max(gaps)) if gaps else float("nan")
        out.append(dict(x=float(top[0]), height=h, lift=float(lift[m].max()), mo_rise=float(under[m][it] - mo_med),
                        width=float(np.ptp(g)), neck=neck, head=head))
    for k, w in enumerate(out):
        others = [abs(w["x"] - o["x"]) for j, o in enumerate(out) if j != k]; w["isolation"] = float(min(others)) if others else 1e9
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument("trajectory"); p.add_argument("--stride", type=int, default=1); p.add_argument("--out", required=True)
    a = p.parse_args()
    frames = read(a.trajectory, index=f"::{a.stride}", format="lammps-dump-text")
    cat = [dict(frame=i * a.stride, wrinkles=wrinkles(f)) for i, f in enumerate(frames)]
    json.dump(dict(trajectory=a.trajectory, stride=a.stride, lift_min=LIFT_MIN, frames=cat), open(a.out, "w"))
    hs = [w["height"] for c in cat for w in c["wrinkles"]]
    print("closed collapsed loops (inter-wall gap < 5 A) by height bin:", {f"{lo}-{lo+5}": sum(lo <= w["height"] < lo + 5 and w["neck"] < 5 for c in cat for w in c["wrinkles"]) for lo in range(5, 45, 5)})
    if not hs:
        print(f"{len(cat)} frames, no wrinkles"); return
    print(f"{len(cat)} frames, {len(hs)} wrinkle instances, heights {min(hs):.1f}-{max(hs):.1f} A; histogram (5 A bins):")
    for lo in range(5, 45, 5):
        print(f"  {lo:2d}-{lo+5:2d} A: {sum(lo <= h < lo + 5 for h in hs)}")


if __name__ == "__main__":
    main()
