"""Score a trained run on its held-out wrinkles: the potential step at the apex (dV3), the cell dipole and phi per wrinkle.

    python pinn/eval_polarization.py data/pinn/<run> --arc-steps    # -> polarization_held_out.csv, arcsteps_held_out.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinn.sheet import measured_steps, merge_close  # noqa: E402
from pinn.train_val_test_split import BUNDLE, RECIPES, base_wrinkle, extra_cells, wrinkle_sources  # noqa: E402
from pinn.training import MERGE_A, load_run, model_at, tee_log  # noqa: E402

sys.path.insert(0, str(BUNDLE))
import load  # noqa: E402

BANDS = ((0.7, 1.0), (1.0, 2.5), (2.5, np.inf))   # distance to the nearest atom (A)
H = 3.0                                           # A: the steps are phi(r - H) - phi(r + H) across the sheet


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def score_wrinkle(pot, d, lx, ly):
    """One wrinkle's row: pot(x, z) is the model, d its table rows. Table frame: the apex is the highest atom, at x = 0."""
    gr, z0 = d[d.g == 0], d.z[d.g == 1].max()
    top, bot = gr[gr.z == gr.z.max()], gr[gr.z == gr.z.min()]           # cell dipole = eps0 * area * step between the vacua
    p_true = load.EPS0 * lx * ly * (top.pot.mean() - bot.pot.mean())
    p_pred = load.EPS0 * lx * ly * (pot(top.x, top.z).mean() - pot(bot.x, bot.z).mean())
    xs = np.linspace(-0.5, 0.5, 11)                                     # the labels' dV3 averages |x| < 0.5 A too
    dv3 = pot(xs, np.full(11, z0 - H)).mean() - pot(xs, np.full(11, z0 + H)).mean()
    err, da = pot(gr.x, gr.z) - gr.pot.to_numpy(), gr.d_atom.to_numpy()
    return dict(p_true=p_true, p_pred=p_pred, dv3_pred=1000 * dv3, phi_rmse=rms(err),
                **{f"phi_rmse_{lo}-{hi}": rms(err[(da >= lo) & (da < hi)]) for lo, hi in BANDS})


def score_steps(pot, d, lx):
    """The step across the sheet at every atom that has room for it (sheet.measured_steps), in meV."""
    a = merge_close(d.loc[d.g == 1, ["x", "z"]].to_numpy(np.float64), lx, MERGE_A)
    near = d[(d.g == 0) & (d.d_atom < H + 2.5)]
    i, inner, outer, step, kappa = measured_steps(a, lx, near[["x", "z"]].to_numpy(), near.pot.to_numpy(), H)
    return dict(x=a[i, 0], z=a[i, 1], kappa=kappa, dv_true=1000 * step, dv_pred=1000 * (pot(*inner.T) - pot(*outer.T))) if len(i) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--arc-steps", action="store_true", help="also the step across the sheet at every atom")
    ap.add_argument("--on-train", action="store_true", help="score the training wrinkles instead (-> *_train.csv)")
    args = ap.parse_args()
    part = "train" if args.on_train else "held_out"
    tee_log(f"{args.run}/eval{'_train' if args.on_train else ''}.log")
    model, data, tr, te, cfg = load_run(args.run)
    if args.on_train:
        te, data.te = tr, data.tr                          # model_at reads the wrinkle's inputs from data.te
    twin = {w: c for spec in cfg.get("extra_labels") or () for w, c in extra_cells(spec)[0].items()}
    feat, src, cell = load.wrinkle_features(), wrinkle_sources(), {c["wrinkle"]: c["cell"] for c in load.pinn_info()["cells"]}
    ids, rows, steps = torch.as_tensor(te.wrinkle.to_numpy().copy()), [], []
    for wid, d in te.groupby("wrinkle"):
        base, recipe = base_wrinkle(wid)
        sel, (lx, ly) = ids == wid, cell[base][:2]
        pot = lambda x, z: model_at(model, data, sel, np.asarray(x), np.asarray(z))["pot"]  # noqa: E731,B023
        rows.append(dict(wrinkle=wid, cell=src.cell[base], source=src.source[base] + (f" [{RECIPES[recipe]}]" if recipe else ""),
                         recipe=RECIPES[recipe], kappa=feat.loc[base, "kappa_apex_per_A"], origin=feat.loc[base, "origin"],
                         dv3_true=1000 * twin[wid]["dV3_eV"] if recipe else feat.loc[wid, "dV3_meV"], **score_wrinkle(pot, d, lx, ly)))
        s = score_steps(pot, d, lx) if args.arc_steps else None
        if s:
            steps.append(pd.DataFrame(dict(wrinkle=wid, source=src.source[base], **s)))
    r = pd.DataFrame(rows)
    r.to_csv(f"{args.run}/polarization_{part}.csv", index=False)
    print(f"{len(r)} {part} wrinkles")
    for q, unit in (("p", "e*A"), ("dv3", "meV")):
        t, p = r[f"{q}_true"], r[f"{q}_pred"]
        print(f"{q}: RMSE {rms(p - t):.4g} {unit} (predicting the mean: {t.std(ddof=0):.4g}), corr {np.corrcoef(t, p)[0, 1]:.3f}")
    for o, g in r.groupby("source"):
        print(f"  {o:35s} n={len(g):3d} | dV3 RMSE {rms(g.dv3_pred - g.dv3_true):5.1f} meV | median phi RMSE {g.phi_rmse.median():.3f} V, "
              f"{1000 * g['phi_rmse_2.5-inf'].median():.1f} mV beyond 2.5 A")
    if steps:
        A = pd.concat(steps, ignore_index=True)
        A.to_csv(f"{args.run}/arcsteps_{part}.csv", index=False)
        print(f"arc steps: RMSE {rms(A.dv_pred - A.dv_true):.1f} meV at {len(A)} atoms of {A.wrinkle.nunique()} wrinkles")
        for o, g in A.groupby("source"):
            print(f"  {o:35s} n={len(g):5d} RMSE {rms(g.dv_pred - g.dv_true):5.1f} meV")


if __name__ == "__main__":
    main()
