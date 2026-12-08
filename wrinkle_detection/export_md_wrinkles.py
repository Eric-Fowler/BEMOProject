#!/usr/bin/env python3
"""Every catalogued wrinkle of an MD run as an ordered cross-section curve (.npz); checks are stored as flags, nothing is dropped.

    python wrinkle_detection/export_md_wrinkles.py data/md/paper/<run>/catalog.json --run <run> --out data/dft/md_wrinkles/<run>.npz
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from ase.io import read

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `from <stage> import ...`
from dataset import export_pinn as ep  # noqa: E402
from dft import sample_dataset as sd  # noqa: E402
from wrinkle_detection import shape_features as sf  # noqa: E402

PS_PER_FRAME = 0.5     # the runs dump every 500 steps of 1 fs


def one(traj, frame, x, td):
    f0, _ = sd.centred(sd.frame_bytes(traj, 0), x); f1, xc = sd.centred(sd.frame_bytes(traj, frame), x)
    sub = Path(td) / "two.lammpstrj"; sub.write_bytes(f0 + f1)
    # a cut that does not fit Lz 100 (~2 % of wrinkles) is a fold lying on the substrate; its walk fails, so it is skipped
    r = subprocess.run([sys.executable, "-I", str(HERE.parent / "dft" / "make_periodic_wrinkle.py"), str(sub), "--frame", "1", "--wrinkle-x",
                        str(round(xc)), "--target-lx", "60", "--ny", "1", "--lz", "100", "--arm-z", "10", "--tag", "w", "--out", td],
                       capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    if r.returncode:
        return None
    info = json.load(open(Path(td) / "w_periodic.json"))[0]
    at = read(Path(td) / f"{info['name']}.extxyz")
    c, _ = sf.closed_curve(at.positions, at.cell.lengths())
    return c, ep.make_alpha(c[:-1, 0], c[:-1, 1]), info, float(np.ptp(at.positions[:, 2]))


def walk_step(c):
    """Largest step along the curve (A): a clean walk along the sheet has <= ~1.5, a failed one jumps across."""
    return float(np.linalg.norm(np.diff(c, axis=0), axis=1).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("catalog"); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--strain", type=float, help="default: from the run name (B_s12_... -> 0.12)")
    a = ap.parse_args()
    if a.strain is None:
        import re; m = re.search(r"_s(\d+)_", a.run); a.strain = int(m.group(1)) / 100 if m else float("nan")
    cat = json.load(open(a.catalog)); traj = cat["trajectory"]; lx = sd.box_x(traj)
    W = []
    for f in cat["frames"]:            # a wrinkle across the periodic x edge is catalogued at both ends: keep the taller entry
        ws = sorted(f["wrinkles"], key=lambda w: -w["height"]); keep = []
        for w in ws:
            if all(abs((w["x"] - k["x"] + lx / 2) % lx - lx / 2) > sd.TRACK_GAP_A for k in keep): keep.append(w)
        W += [(f["frame"], w) for w in sorted(keep, key=lambda w: w["x"])]
    tid = sd.tracks([(fr, w["x"]) for fr, w in W], lx)
    curves, rows = [], []
    with tempfile.TemporaryDirectory() as td:
        for i, (fr, w) in enumerate(W):
            got = one(traj, fr, w["x"], td)
            if got is None:
                print(f"frame {fr} x={w['x']:.0f}: make_periodic_wrinkle failed", flush=True); continue
            c, al, info, zr = got
            curves.append(c.astype(np.float32))
            rows.append((fr, fr * PS_PER_FRAME, w["x"], w["height"], w["neck"] if w["neck"] == w["neck"] else np.nan, w["isolation"],
                         tid[w["x"]], *al, info["cell"][0], info["natoms"], info["closed_dz"], info["bonds_3coord"] == info["natoms"],
                         zr >= sd.MIN_HEIGHT_KEPT * w["height"], w.get("lift", np.nan), w.get("mo_rise", np.nan)))
            if i % 200 == 0:
                print(f"{a.run}: {i + 1}/{len(W)}", flush=True)
    R = np.array(rows, dtype=float)
    with open(traj) as f:
        for line in f:
            if line.startswith("ITEM: BOX BOUNDS"):
                next(f); ylo, yhi = map(float, next(f).split()[:2]); break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, curve=np.concatenate(curves), offset=np.r_[0, np.cumsum([len(c) for c in curves])],
                        frame=R[:, 0].astype(int), time_ps=R[:, 1], x_md=R[:, 2], height_md=R[:, 3], neck_md=R[:, 4],
                        isolation_md=R[:, 5], track=R[:, 6].astype(int), alpha=R[:, 7:10], cell_lx=R[:, 10],
                        natoms=R[:, 11].astype(int), closed_dz=R[:, 12], bonds_ok=R[:, 13].astype(bool), kept=R[:, 14].astype(bool),
                        lift_md=R[:, 15], mo_rise_md=R[:, 16], walk_max_step=np.array([walk_step(c) for c in curves]),
                        walk_ok=np.array([walk_step(c) < 2.0 for c in curves]) & (R[:, 8] < 0.8 * R[:, 10]),
                        run=a.run, strain=a.strain, box_x=lx, box_y=yhi - ylo)
    print(f"{a.run}: {len(curves)} of {len(W)} wrinkles -> {a.out}")


if __name__ == "__main__":
    main()
