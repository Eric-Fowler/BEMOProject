#!/usr/bin/env python3
"""Curvature description of wrinkle cross-sections + 16 x 16 atom map (exploratory: data for a geometry-only model).

    python wrinkle_detection/alpha_generator.py --extxyz data/all_wrinkle_extxyz --out data/wrinkles/geom_dataset.h5
    # --split rows: the first version's split; rows of one wrinkle land in train and test, so its scores are optimistic
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import legfit, legval
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import splev, splprep
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]      # repo root
N_SLABS, MIN_ATOMS, N_GRID, DEGREE = 20, 20, 16, 10
FEATURES = ["W", "H", "x_center", "L", "z_center", "theta0"] + [f"c{i}" for i in range(DEGREE + 1)]


def slabs(positions, n_slabs=N_SLABS):
    """Upper y edges of the n_slabs slabs along y (the notebook's np.arange(dy, y_max + dy, dy))."""
    y_max = positions[:, 1].max()
    dy = y_max / n_slabs
    return np.arange(dy, y_max + dy, dy), dy


def slab_points(positions, y_end, dy):
    """x, z of the atoms with y_end - dy <= y <= y_end, sorted by x."""
    ys = positions[:, 1]
    i = np.where((y_end - dy <= ys) & (ys <= y_end))[0]
    xs, zs = positions[i, 0], positions[i, 2]
    o = np.argsort(xs)
    return xs[o], zs[o]


def order_along_curve(xs, zs):
    """Order the points along the curve (approximate shortest open path), running left to right."""
    import networkx as nx
    points = np.column_stack((xs, zs))
    G = nx.from_numpy_array(cdist(points, points))
    order = nx.approximation.traveling_salesman_problem(G, weight="weight", cycle=False)
    if xs[order[0]] >= xs[order[-1]]:
        order = order[::-1]
    order = np.asarray(order)
    return xs[order], zs[order]


def curve_features(xs, zs, degree=DEGREE, smoothing=2, n_eval=1000):
    """geom_parameter (17,) of one cross-section, plus the intermediate curves (for plots).

    xs, zs must already be ordered along the curve (order_along_curve)."""
    tck, _ = splprep([xs, zs], s=smoothing, k=3)
    t = np.linspace(0, 1, n_eval)
    dx, dz = splev(t, tck, der=1)
    ddx, ddz = splev(t, tck, der=2)
    speed = np.sqrt(dx**2 + dz**2)
    s = cumulative_trapezoid(speed, t, initial=0)               # arclength
    L = s[-1]
    kappa = (dx * ddz - dz * ddx) / speed**3
    s_norm, kappa_norm = s / L, kappa * L                       # curvature per unit normalised arclength
    theta0 = np.arctan2(dz[0], dx[0])
    coeffs = legfit(2 * s_norm - 1, kappa_norm, deg=degree)
    W, H = xs.max() - xs.min(), zs.max() - zs.min()
    geom = np.concatenate([[W, H, W / 2, L, H / 2, theta0], coeffs])
    extra = dict(tck=tck, s=s, s_norm=s_norm, kappa_norm=kappa_norm,
                 kappa_fit=legval(2 * s_norm - 1, coeffs), smooth=np.array(splev(t, tck)))
    return geom, extra


def reconstruct(theta0, kappa_norm, s_norm, s):
    """Curve (n, 2) from its curvature: integrate the tangent angle, then the tangent."""
    theta = theta0 + cumulative_trapezoid(kappa_norm, s_norm, initial=0)
    tangent = np.column_stack([np.cos(theta), np.sin(theta)])
    return cumulative_trapezoid(tangent, s, axis=0, initial=0)


def atom_grid(xs, zs, n=N_GRID):
    """n x n label: 1 in each box cell that holds an atom (indexed [x, z])."""
    W, H = xs.max() - xs.min(), zs.max() - zs.min()
    ix = np.round((xs - xs.min()) / W * (n - 1)).astype(np.int32)
    iz = np.round((zs - zs.min()) / H * (n - 1)).astype(np.int32)
    grid = np.zeros([n, n])
    grid[ix, iz] = 1
    return grid


def grid_inputs(geom, n=N_GRID):
    """(n*n, 2 + len(geom)) network inputs: the grid coordinates, then geom_parameter on every row."""
    c = (np.arange(n) - n / 2) / (n / 2)
    xg, zg = np.meshgrid(c, c)
    return np.concatenate([np.stack([xg, zg], axis=2).reshape(n * n, -1), np.repeat([geom], n * n, axis=0)], axis=1)


def slice_rows(xs, zs, n=N_GRID):
    """(n*n, 1 + 19) rows [label, inputs] of one cross-section (xs, zs sorted by x)."""
    xs, zs = order_along_curve(xs, zs)
    geom, _ = curve_features(xs, zs)
    return np.concatenate([atom_grid(xs, zs, n).reshape(n * n, -1), grid_inputs(geom, n)], axis=1)


def build_dataset(files, seed=0):
    """Rows of one random slab per wrinkle file, and the wrinkle index of every row."""
    from ase.io import read
    from tqdm import tqdm
    np.random.seed(seed)                        # the notebook drew the slab with the unseeded global np.random
    rows, groups = [], []
    for k, f in enumerate(tqdm(files)):
        pos = read(f).arrays["positions"]
        ends, dy = slabs(pos)
        xs, zs = slab_points(pos, np.random.choice(ends), dy)
        if len(xs) <= MIN_ATOMS:
            continue
        r = slice_rows(xs, zs)
        rows.append(r)
        groups.append(np.full(len(r), k))
    return np.vstack(rows), np.concatenate(groups)


def split(data, groups, how="wrinkle", test_size=0.5, seed=42):
    """train / test index arrays over rows; "wrinkle" keeps every wrinkle's rows together, "rows" is the notebook's."""
    idx = np.arange(len(data))
    if how == "rows":
        from sklearn.model_selection import train_test_split
        return train_test_split(idx, test_size=test_size, random_state=seed)
    from sklearn.model_selection import GroupShuffleSplit
    return next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(idx, groups=groups))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extxyz", default=str(ROOT / "data" / "all_wrinkle_extxyz"), help="folder of per-wrinkle .extxyz")
    ap.add_argument("--out", default=str(ROOT / "data" / "wrinkles" / "geom_dataset.h5"))
    ap.add_argument("--split", choices=["wrinkle", "rows"], default="wrinkle")
    ap.add_argument("--test-size", type=float, default=0.5, help="held-out fraction (notebook: 0.5)")
    ap.add_argument("--seed", type=int, default=0, help="slab choice")
    ap.add_argument("--limit", type=int, default=0, help="only the first N files (quick check)")
    a = ap.parse_args()
    import h5py
    files = sorted(f for f in Path(a.extxyz).rglob("*") if f.is_file())
    if a.limit:
        files = files[:a.limit]
    if not files:
        sys.exit(f"no files under {a.extxyz}")
    data, groups = build_dataset(files, seed=a.seed)
    tr, te = split(data, groups, a.split, a.test_size)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        f.create_dataset("X_train", data=data[tr, 1:]); f.create_dataset("y_train", data=data[tr, :1])
        f.create_dataset("X_test", data=data[te, 1:]); f.create_dataset("y_test", data=data[te, :1])
        f.create_dataset("group_train", data=groups[tr]); f.create_dataset("group_test", data=groups[te])
        f.attrs.update(split=a.split, test_size=a.test_size, seed=a.seed, features=json.dumps(["x_grid", "z_grid"] + FEATURES),
                       files=json.dumps([str(p) for p in files]))
    print(f"{len(files)} files -> {len(np.unique(groups))} wrinkles, {len(data):,} rows "
          f"(train {len(tr):,}, test {len(te):,}, split by {a.split}) -> {out}")


if __name__ == "__main__":
    main()
