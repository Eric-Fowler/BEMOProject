"""Load the wrinkle DFT bundle. Shipped inside the bundle as load.py; needs numpy + pandas (+ ase for cell geometries).

    import sys; sys.path.insert(0, "data/wrinkle_dft")      # wherever you unpacked the bundle
    from load import manifest, pinn_table, wrinkle_features, cell, version

    version()                          # which bundle you have (date, git commit)
    m = manifest()                     # one row per DFT cell (pandas DataFrame); training cells: m[m.training]
    df = pinn_table()                  # PINN training table: x, z, wrinkle, height, width, area, pot, Ex, Ey, g, ...
    tr = pinn_table("train")           # only the rows of one split ("train" or "val"); groups never straddle splits
    f = wrinkle_features()             # per wrinkle: split, tags, alpha, kappa_apex_per_A, dV3, dipole
    c = cell("bat_arch_00")            # dict: atoms (ase.Atoms), result (dict), forces (N x 3, eV/A), fields (if present)
    p = dipole_from_pot(df)            # cell dipole p_z (e*A) per wrinkle from the potential step; works on PINN output too
    w = md_wrinkles()                  # every identified MD wrinkle (no DFT): one row each, run/frame/track/alpha/flags + curve

Run `python load.py` for a quick self-check of the bundle.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def version() -> str:
    return (ROOT / "VERSION").read_text().strip()


def manifest() -> pd.DataFrame:
    return pd.read_csv(ROOT / "manifest.csv")


def wrinkle_features() -> pd.DataFrame:
    """One row per PINN wrinkle (training cells), indexed by `wrinkle`: split, tags, alpha, apex curvature, dV3, dipole."""
    m = manifest()
    m = m[m.pinn_wrinkle.notna()].copy()
    m["wrinkle"] = m.pinn_wrinkle.astype(int)
    keep = ["cell", "split", "split_group", "origin", "geometry_state", "noise_A", "label_recipe", "alpha_height_A",
            "alpha_width_A", "alpha_area_A2", "kappa_apex_per_A", "dV3_meV", "dipole_z_eA"]
    return m.set_index("wrinkle")[keep].sort_index()


def pinn_table(split: str | None = None) -> pd.DataFrame:
    """The PINN table; with split="train" or "val" only the rows of the wrinkles in that split."""
    df = pd.read_csv(ROOT / "pinn" / "pinn_dataset.csv.gz")
    if split is None:
        return df
    w = wrinkle_features()
    return df[df.wrinkle.isin(w.index[w.split == split])].reset_index(drop=True)


def pinn_info() -> dict:
    """Units, per-cell checks and frame shifts (x_apex_A, z_base_A) of the PINN table."""
    return json.loads((ROOT / "pinn" / "pinn_dataset.json").read_text())


EPS0 = 0.0055263494          # vacuum permittivity in e / (V * A)


def dipole_from_pot(df: pd.DataFrame, pot: str = "pot") -> pd.Series:
    """Cell dipole p_z (e*A, GPAW sign) per wrinkle: eps0 * Lx * Ly * (phi at the top row - phi at the bottom row).

    Matches the GPAW dipole to 1e-4 e*A on all training cells. Use it on DFT `pot` or on a model's predicted potential
    (put it in a column and pass its name). Do not integrate z * rho_net over the table: rows inside atoms and the far
    vacuum are left out, so that sum is meaningless.
    """
    cells = {c["wrinkle"]: c["cell"] for c in pinn_info()["cells"]}
    out = {}
    for w, d in df[df.g == 0].groupby("wrinkle"):
        top, bot = d[d.z == d.z.max()][pot].mean(), d[d.z == d.z.min()][pot].mean()
        out[w] = EPS0 * cells[w][0] * cells[w][1] * (top - bot)
    return pd.Series(out, name="p_z_eA")


def cell(name: str, set_name: str | None = None) -> dict:
    """Geometry, DFT result, forces and (if exported with --fields) the 3D fields of one cell."""
    m = manifest()
    rows = m[(m.cell == name) & ((m.set == set_name) if set_name else True)]
    if len(rows) != 1:
        raise KeyError(f"{name!r}: {len(rows)} matches in manifest.csv (sets {sorted(rows.set)}); pass set_name")
    r = rows.iloc[0]
    d = ROOT / r.dft_dir
    out = {"row": r, "result": json.loads((d / "result.json").read_text()), "atoms": None, "forces": None, "fields": None}
    if isinstance(r.geometry, str) and r.geometry:
        from ase.io import read
        out["atoms"] = read(ROOT / r.geometry)
    if (d / "forces.npz").exists():
        out["forces"] = np.load(d / "forces.npz")["forces"]      # total (GPAW + D3); the npz also has the parts
    if (d / "fields3d.npz").exists():
        out["fields"] = np.load(d / "fields3d.npz")
    return out


def md_wrinkles(runs=None, curves: bool = True) -> pd.DataFrame:
    """Every identified wrinkle of the MD runs (md/wrinkles/<run>.npz; geometry only, no DFT): one row per wrinkle
    per frame with run, strain, frame, time_ps, track, alpha (height_A, width_A, area_A2), detector values and flags;
    `curve` holds the ordered x-z cross-section ((n, 2) array, A, PINN frame). Split by (run, track), never by frame."""
    rows = []
    for f in sorted((ROOT / "md" / "wrinkles").glob("*.npz")):
        if runs and f.stem not in runs:
            continue
        d = np.load(f); n = len(d["frame"])
        t = pd.DataFrame({"run": str(d["run"]), "strain": float(d["strain"]), "frame": d["frame"], "time_ps": d["time_ps"],
                          "track": d["track"], "height_A": d["alpha"][:, 0], "width_A": d["alpha"][:, 1], "area_A2": d["alpha"][:, 2],
                          "x_md": d["x_md"], "height_md": d["height_md"], "neck_md": d["neck_md"], "isolation_md": d["isolation_md"],
                          "cell_lx": d["cell_lx"], "natoms": d["natoms"], "closed_dz": d["closed_dz"], "bonds_ok": d["bonds_ok"],
                          "kept": d["kept"], "walk_ok": d["walk_ok"], "walk_max_step": d["walk_max_step"],
                          "box_x": float(d["box_x"]), "box_y": float(d["box_y"]),
                          "lift_md": d["lift_md"] if "lift_md" in d else np.full(n, np.nan),
                          "mo_rise_md": d["mo_rise_md"] if "mo_rise_md" in d else np.full(n, np.nan)})
        if curves:
            o = d["offset"]; c = d["curve"]; t["curve"] = [c[o[i]:o[i + 1]] for i in range(n)]
        rows.append(t)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


if __name__ == "__main__":
    print(version())
    m = manifest()
    print(f"manifest: {len(m)} cells; by set: {m.groupby('set').size().to_dict()}; training {int(m.training.sum())}")
    f = wrinkle_features()
    print("splits:", m.groupby(["split", "origin"]).size().to_dict())
    print(f"wrinkle features: {len(f)} wrinkles x {f.shape[1]} columns; val groups {sorted(f[f.split == 'val'].split_group.unique())}")
    df = pinn_table()
    print(f"pinn table: {len(df):,} rows, {df.wrinkle.nunique()} wrinkles, columns {list(df.columns)}")
    p = dipole_from_pot(df); ref = m.dropna(subset=["pinn_wrinkle"]).set_index("pinn_wrinkle").dipole_z_eA
    print(f"dipole from pot vs GPAW: max |diff| {(p - ref.reindex(p.index)).abs().max():.1e} e*A over {len(p)} cells")
    w = md_wrinkles(curves=False)
    if len(w):
        print(f"md wrinkles: {len(w):,} from {w.run.nunique()} runs, {w.groupby('run').track.nunique().sum()} tracks; "
              f"height {w.height_A.min():.0f}-{w.height_A.max():.0f} A; walk_ok & kept & bonds_ok {int((w.walk_ok & w.kept & w.bonds_ok).sum()):,}, "
              f"and lifted off the substrate (lift_md > 5) {int((w.walk_ok & w.kept & w.bonds_ok & (w.lift_md > 5)).sum()):,}")
    c = cell(m[m.training].cell.iloc[0])
    print(f"cell {c['row'].cell}: {len(c['atoms']) if c['atoms'] is not None else '?'} atoms, "
          f"forces {None if c['forces'] is None else c['forces'].shape}, dV3 {c['row'].dV3_meV} meV")
