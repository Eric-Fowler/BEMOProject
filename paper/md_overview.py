"""Paper figure: side view of the graphene in the last MD frame of one run, true scale, in two rows.

    python paper/md_overview.py data/pinn/figures/MD_full_geometry            # -> .svg and .png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def last_frame(path):
    """Atom types, positions (A) and box of the last frame of a LAMMPS dump (id type x y z ...)."""
    tail = 1 << 22
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        while True:                                   # read back from the end until a whole frame is in view
            f.seek(max(0, size - tail))
            chunk = f.read()
            if b"ITEM: TIMESTEP" in chunk or tail >= size:
                break
            tail *= 2
    lines = chunk[chunk.rindex(b"ITEM: TIMESTEP"):].decode().splitlines()
    a = np.loadtxt(lines[9:9 + int(lines[3])])
    return a[:, 1].astype(int), a[:, 2:5], np.array([[float(v) for v in ln.split()[:2]] for ln in lines[5:8]])


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out", help="output path without extension")
ap.add_argument("--traj", default="data/md/paper/D_s15_z0p3_r0/all.lammpstrj")
ap.add_argument("--shift", type=float, default=-488.732902563439, help="A, moves the periodic box edge off the wrinkles")
a = ap.parse_args()

types, xyz, box = last_frame(a.traj)
lx, carbon = box[0, 1] - box[0, 0], xyz[types == 1]
x, z = (carbon[:, 0] + a.shift) % lx, carbon[:, 2] - xyz[:, 2].min()      # height above the lowest MoS2 atom
fig, axes = plt.subplots(2, 1, figsize=(6.0, 1.75))
for r, ax in enumerate(axes):
    m = (x >= r * lx / 2) & (x < (r + 1) * lx / 2)
    ax.scatter(x[m], z[m], s=0.4, c="#1c3b65", linewidths=0, rasterized=True)
    ax.set(xlim=(r * lx / 2, (r + 1) * lx / 2), ylim=(0, np.ceil(z.max() / 10) * 10), aspect="equal")
    ax.set_ylabel(r"$y$ (Å)", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
axes[-1].set_xlabel(r"$x$ (Å)", fontsize=9)
fig.tight_layout(h_pad=0.4)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
for ext in ("svg", "png"):
    fig.savefig(f"{a.out}.{ext}", dpi=300)
print(f"wrote {a.out}.svg/.png: {len(carbon)} C atoms, box {lx:.0f} A")
