"""Table 1 of the paper: RMS error on the held-out MD frames, curvature baseline (P = f/R) against BEMO.

    python paper/table1.py <label>      # needs data/pinn/*_<label>_cv0..4, scored with eval_polarization.py --arc-steps
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinn.sheet import atom_curvature, merge_close  # noqa: E402
from pinn.train_val_test_split import BUNDLE, load_split  # noqa: E402

sys.path.insert(0, str(BUNDLE))
import load  # noqa: E402

SPECS = [f"diffuse=data/pinn/fidelity/{t}_diffuse.csv.gz" for t in ("small76", "pilot", "tall")]
SMOOTH = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)          # A along the sheet
K = [f"k{s:g}" for s in SMOOTH]


def rms(e):
    return float(np.sqrt(np.mean(np.square(e))))


def add_curvature(apex, sites):
    """|curvature| at every SMOOTH length, at the apex atom (apex table) and at every step site (sites table)."""
    atoms = pd.concat(load_split(extra_labels=SPECS, only_recipe="diffuse"))
    atoms = atoms[atoms.g == 1]
    lx = {c["wrinkle"]: c["cell"][0] for c in load.pinn_info()["cells"]}
    for w, at in atoms[atoms.wrinkle.isin(apex.wrinkle)].groupby("wrinkle"):
        a = merge_close(at[["x", "z"]].to_numpy(np.float64), lx[w % 10000], 0.45)
        k = np.abs([atom_curvature(a, lx[w % 10000], s) for s in SMOOTH]).T
        apex.loc[apex.wrinkle == w, K] = k[a[:, 1].argmax()]
        m = sites.wrinkle == w
        near = np.hypot(*(sites.loc[m, ["x", "z"]].to_numpy()[:, None] - a[None]).transpose(2, 0, 1)).argmin(1)
        sites.loc[m, K] = k[near]


def baseline(d, true, fit):
    """Out-of-fold RMS error of fit(train, held_out) -> prediction."""
    return rms(np.concatenate([fit(d[d.fold != f], h) - h[true] for f, h in d.groupby("fold")]))


def lines(d, true):
    """RMS error of a straight line in |curvature|, per smoothing length; the table quotes the best one."""
    return {k: baseline(d, true, lambda t, h: np.polyval(np.polyfit(t[k], t[true], 1), h[k])) for k in K}


def main(label):
    runs = sorted(glob.glob(f"data/pinn/*_{label}_cv?"))
    if [r[-1] for r in runs] != list("01234"):
        sys.exit(f"need one run per fold, data/pinn/*_{label}_cv0..4; found {runs}")
    read = lambda f: pd.concat([pd.read_csv(f"{r}/{f}").assign(fold=r[-1]) for r in runs], ignore_index=True)  # noqa: E731
    apex, sites = read("polarization_held_out.csv"), read("arcsteps_held_out.csv")
    apex = apex[apex.source.str.startswith("MD tall")].reset_index(drop=True)
    sites = sites[sites.source.str.startswith("MD tall")].reset_index(drop=True)
    add_curvature(apex, sites)
    la, ls = lines(apex, "dv3_true"), lines(sites, "dv_true")
    gbm = baseline(sites, "dv_true", lambda t, h: HistGradientBoostingRegressor(max_iter=300, random_state=0)
                   .fit(t[K], t.dv_true).predict(h[K]))
    far = 1000 * apex["phi_rmse_2.5-inf"]
    best = lambda d: f"{min(d.values()):.1f} (line, {min(d, key=d.get)[1:]} A)"  # noqa: E731
    print(f"{label}: {len(apex)} held-out MD frames, {len(sites)} step sites, errors in mV")
    print(f"1 step at the apex      f/R {best(la):22s}                  BEMO {rms(apex.dv3_pred - apex.dv3_true):.1f}")
    print(f"2 step at every atom    f/R {best(ls):22s} {gbm:.1f} (boosting)  BEMO {rms(sites.dv_pred - sites.dv_true):.1f}")
    print(f"3 phi >= 2.5 A away     f/R ---{'':38s}  BEMO {far.mean():.1f} (mean of per-frame RMS; RMS over frames {rms(far):.1f})")


if __name__ == "__main__":
    main(*sys.argv[1:])
