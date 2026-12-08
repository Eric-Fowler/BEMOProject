#!/usr/bin/env python3
"""Pick MD wrinkles from a catalog and cut them into periodic DFT cells + manifest.

    python dft/sample_dataset.py <catalog.json> --per-wrinkle-gap 10 --out <cells>     # frames >= 10 apart of every wrinkle
    python dft/sample_dataset.py <catalog.json> --n-per-bin 2 --out <cells>            # or a few per height bin
"""
import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


MIN_HEIGHT_KEPT = 0.7   # a cell must keep this fraction of the catalog height: a broad low wrinkle does not fit the
                        # 60 A period, and the builder then keeps only its cap, a near-flat cell (md200: 26 of 151)


_OFFSETS = {}


def frame_bytes(traj: str, frame: int) -> bytes:
    """One frame of a LAMMPS dump, by byte offset (indexed once per file): ase's index= read parses every earlier frame,
    ~2 min per cell on the 750 MB trajectories."""
    if traj not in _OFFSETS:
        offs, pos = [], 0
        with open(traj, "rb") as f:
            for line in f:
                if line.startswith(b"ITEM: TIMESTEP"): offs.append(pos)
                pos += len(line)
        _OFFSETS[traj] = offs + [pos]
    o = _OFFSETS[traj]
    with open(traj, "rb") as f:
        f.seek(o[frame]); return f.read(o[frame + 1] - o[frame])


def centred(fb: bytes, x: float) -> tuple[bytes, float]:
    """Frame text with every atom shifted periodically in x so that x lands mid-box (wrinkles near the box edge are
    otherwise cut by make_periodic_wrinkle, which does not unwrap). Returns the frame and the new wrinkle x."""
    lines = fb.decode().splitlines(); lo, hi = map(float, lines[5].split()[:2]); lx = hi - lo
    head, rows = lines[:9], np.array([l.split() for l in lines[9:]], dtype=float)
    dx = lo + lx / 2 - x; rows[:, 2] = lo + np.mod(rows[:, 2] - lo + dx, lx)
    body = "\n".join(f"{int(r[0])} {int(r[1])} {r[2]:.5f} {r[3]:.5f} {r[4]:.5f}" for r in rows)
    return ("\n".join(head) + "\n" + body + "\n").encode(), lo + lx / 2


def build(traj, frame, x, name, out, max_closure, height=0.0, lz=60.0, lx=60.0):
    with tempfile.TemporaryDirectory() as td:
        f0, _ = centred(frame_bytes(traj, 0), x); f1, xc = centred(frame_bytes(traj, frame), x)   # frame 0 = reference
        sub = Path(td) / "two.lammpstrj"; sub.write_bytes(f0 + f1)
        r = subprocess.run(["nice", "-n", "19", sys.executable, "-I", str(HERE / "make_periodic_wrinkle.py"), str(sub), "--frame", "1", "--wrinkle-x", str(round(xc)),
                            "--target-lx", f"{lx:g}", "--ny", "1", "--lz", f"{lz:g}", "--arm-z", "10", "--tag", name, "--out", td], capture_output=True, text=True)
        if r.returncode: return None
        info = json.load(open(Path(td) / f"{name}_periodic.json"))[0]
        if abs(info["closed_dz"]) > max_closure or info["bonds_3coord"] != info["natoms"]: return None
        if height > 0:
            from ase.io import read
            zr = float(np.ptp(read(Path(td) / f"{info['name']}.extxyz").positions[:, 2]))
            if zr < MIN_HEIGHT_KEPT * height: return None
            info["cell_z_range"] = round(zr, 2)
        (Path(out_dir := out) / f"{info['name']}.extxyz").write_bytes((Path(td) / f"{info['name']}.extxyz").read_bytes())
        return info


TRACK_GAP_A = 25.0   # catalog x positions closer than this (sorted, chained) belong to one physical wrinkle


def tracks(cands, lx=None):
    """Map each candidate's x to a track id by chaining sorted x with gaps < TRACK_GAP_A (periodic in x when lx given)."""
    xs = sorted({c[1] for c in cands}); tid, cur, prev = {}, -1, None
    for x in xs:
        if prev is None or x - prev > TRACK_GAP_A: cur += 1
        tid[x] = cur; prev = x
    if lx and cur > 0 and xs[0] + lx - xs[-1] <= TRACK_GAP_A:          # the last track wraps onto the first
        tid = {x: (0 if t == cur else t) for x, t in tid.items()}
    return tid


def box_x(traj: str) -> float:
    """Box length in x from the first frame header of a LAMMPS dump."""
    with open(traj) as f:
        for line in f:
            if line.startswith("ITEM: BOX BOUNDS"):
                lo, hi = map(float, next(f).split()[:2]); return hi - lo
    raise ValueError(f"no box in {traj}")


def per_wrinkle(a, cands, traj, out):
    tid = tracks(cands, box_x(traj)); used = {}
    for m in a.exclude:
        for e in json.load(open(m)):
            if e.get("kind") == "wrinkle":
                t = min(tid.items(), key=lambda kv: abs(kv[0] - e["x"]))
                if abs(t[0] - e["x"]) <= TRACK_GAP_A: used.setdefault(t[1], []).append(e["frame"])
    manifest = []
    for fr, x, h, neck, iso in sorted(cands, key=lambda c: (tid[c[1]], c[0])):
        t = tid[x]
        if any(abs(fr - f) < a.per_wrinkle_gap for f in used.get(t, [])): continue
        name = f"{a.prefix}{len(manifest):03d}"; info = build(traj, fr, x, name, out, a.max_closure, h, a.lz, a.lx)
        if info is None: continue
        info.update(frame=fr, x=x, height=h, neck=None if neck != neck else neck, isolation=iso, kind="wrinkle", track=t, **({"md_run": a.md_run} if a.md_run else {}))
        manifest.append(info); used.setdefault(t, []).append(fr)
        print(f"  track {t}: {info['name']} frame {fr} x={x:.0f} h={h:.1f} closure {info['closed_dz']:+.2f} atoms {info['natoms']}", flush=True)
    return manifest


def main():
    global out
    p = argparse.ArgumentParser(); p.add_argument("catalog"); p.add_argument("--n-per-bin", type=int, default=2); p.add_argument("--flat", type=int, default=2)
    p.add_argument("--out", default="data/dft/dataset/cells"); p.add_argument("--seed", type=int, default=0); p.add_argument("--max-closure", type=float, default=1.5)
    p.add_argument("--min-frame-gap", type=int, default=8)
    p.add_argument("--per-wrinkle-gap", type=int, default=0, help="per-wrinkle mode: frame gap within each track (see top)")
    p.add_argument("--prefix", default="d"); p.add_argument("--min-height", type=float, default=0.0); p.add_argument("--max-height", type=float, default=1e9)
    p.add_argument("--lz", type=float, default=60.0, help="cell height (A); 60 holds wrinkles up to ~40 A, 100 up to ~80 A")
    p.add_argument("--lx", type=float, default=60.0, help="cell period along the sheet (A)")
    p.add_argument("--md-run", default="", help="MD run name, recorded per cell (split groups)"); p.add_argument("--exclude", nargs="*", default=[], help="manifests of cells already made")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rng = random.Random(a.seed)
    cat = json.load(open(a.catalog)); traj = cat["trajectory"]
    cands = [(f["frame"], w["x"], w["height"], w["neck"], w["isolation"]) for f in cat["frames"] for w in f["wrinkles"] if w["isolation"] > 75
             and a.min_height <= w["height"] < a.max_height]
    if a.per_wrinkle_gap:
        manifest = per_wrinkle(a, cands, traj, out)
        json.dump(manifest, open(out.parent / "manifest.json", "w"), indent=1)
        print(f"{len(manifest)} cells in {out}; manifest -> {out.parent/'manifest.json'}")
        return
    manifest = []; used = []
    for lo in range(5, 40, 5):
        pool = [c for c in cands if lo <= c[2] < lo + 5]; rng.shuffle(pool); got = 0
        for fr, x, h, neck, iso in pool:
            if got >= a.n_per_bin: break
            if any(abs(fr - f) < a.min_frame_gap for f in used): continue
            name = f"d{len(manifest):03d}"; info = build(traj, fr, x, name, out, a.max_closure, h, a.lz, a.lx)
            if info is None: continue
            info.update(frame=fr, x=x, height=h, neck=None if neck != neck else neck, isolation=iso, kind="wrinkle"); manifest.append(info); used.append(fr); got += 1
            print(f"  bin {lo}-{lo+5}: {info['name']} frame {fr} x={x:.0f} h={h:.1f} neck={neck:.1f} closure {info['closed_dz']:+.2f} atoms {info['natoms']}")
    for k in range(a.flat):                                    # flat-sheet controls (no wrinkle): crest search lands on the highest ripple
        fr, x = [(0, 400), (320, 150), (200, 1150)][k]; name = f"d{len(manifest):03d}"; info = build(traj, fr, x, name, out, 5.0)
        if info: info.update(frame=fr, x=x, height=0.0, neck=None, isolation=None, kind="flat"); manifest.append(info); print(f"  flat: {info['name']} frame {fr} x={x} atoms {info['natoms']}")
    json.dump(manifest, open(out.parent / "manifest.json", "w"), indent=1)
    print(f"{len(manifest)} cells in {out}; manifest -> {out.parent/'manifest.json'}")


if __name__ == "__main__":
    main()
