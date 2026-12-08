#!/usr/bin/env python3
"""Synthetic wrinkles (lollipop, arch, flat): the graphene lattice mapped onto a planar curve by arc length.

    python dft/make_synthetic_wrinkle.py --family lollipop --H 28 --Rh 4.8 --gap 3.5 --name syn_H28_R4.8 --out data/dft/synthetic/cells
    python dft/make_synthetic_wrinkle.py --spec data/dft/synthetic/specs.json --out data/dft/synthetic/cells    # many at once
"""
import argparse
import json
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write
from ase.neighborlist import neighbor_list

A = 2.466                    # PBE graphene lattice constant
YC = np.sqrt(3) * A          # rectangular cell height 4.271 A
BASIS = [(0.0, 0.0), (0.0, 2 / 3), (0.5, 1 / 6), (0.5, 0.5)]   # same lattice orientation as the MD builder (bonds along y exist)
# "paper" orientation (SI of the flexoelectricity paper: z-period 2.459 A): wrinkle axis along ZIGZAG, bending across ARMCHAIR.
# (u, y) = (0,0), (2/3*sqrt3*a, 0), (1/6*sqrt3*a, a/2), (1/2*sqrt3*a, a/2); columns repeat every sqrt3*a along u.
A_PAPER = 2.459


class Curve:
    """Planar path built from straight segments and circular arcs (angle > 0 = counter-clockwise / left turn), sampled by arc length."""

    def __init__(self):
        self.segs = []; self.pos = np.zeros(2); self.th = 0.0; self.s = 0.0

    def line(self, L):
        if L <= 0: return
        self.segs.append(("line", self.s, L, self.pos.copy(), self.th)); self.pos = self.pos + L * np.array([np.cos(self.th), np.sin(self.th)]); self.s += L

    def arc(self, R, deg):
        if abs(deg) < 1e-9: return
        ang = np.radians(deg); L = R * abs(ang); sgn = np.sign(ang)
        center = self.pos + R * sgn * np.array([-np.sin(self.th), np.cos(self.th)])
        self.segs.append(("arc", self.s, L, self.pos.copy(), self.th, R, sgn, center))
        self.th += ang; self.pos = center - R * sgn * np.array([-np.sin(self.th), np.cos(self.th)]); self.s += L

    def sample(self, u):
        u = np.asarray(u, float); out = np.zeros((len(u), 2)); starts = np.array([sg[1] for sg in self.segs])
        idx = np.clip(np.searchsorted(starts, u, side="right") - 1, 0, len(self.segs) - 1)
        for k, sg in enumerate(self.segs):
            m = idx == k
            if not m.any(): continue
            d = u[m] - sg[1]
            if sg[0] == "line":
                out[m] = sg[3] + np.outer(d, [np.cos(sg[4]), np.sin(sg[4])])
            else:
                _, _, _, p0, th0, R, sgn, c = sg; th = th0 + sgn * d / R
                out[m] = c + R * sgn * np.stack([np.sin(th), -np.cos(th)], axis=1)
        return out


def loop_half(p, H, Rh, gap, gamma, Rf, R1):
    """Left half of a lollipop from the start of the flat arm (heading +x) to the apex (heading +x, on the symmetry axis x=0)."""
    g = np.radians(gamma); Lf = (Rh * np.cos(g) - gap / 2 - R1 * (1 - np.cos(g))) / np.sin(g)
    if Lf < 0:
        raise ValueError(f"head radius {Rh} too small for gap {gap}/flare: need Rh >= {(gap/2 + R1*(1-np.cos(g)))/np.cos(g):.2f}")
    Ln = H - Rh * (1 + np.sin(g)) - Rf - R1 * np.sin(g) - Lf * np.cos(g)
    if Ln < 0:
        Hmin = H - Ln
        raise ValueError(f"height {H} too small for Rh={Rh}, gap={gap}: minimum H = {Hmin:.1f} A")
    return [("arc", Rf, 90), ("line", Ln), ("arc", R1, gamma), ("line", Lf), ("arc", Rh, -(90 + gamma))]


def build(spec):
    s = dict(orientation="md", family="lollipop", H=28.0, Rh=4.8, gap=3.5, gamma=30.0, Rf=5.0, R1=6.0, Rb=8.0, Rc=6.0, lx=60.0, ny=1, noise=0.0, seed=0, shear=0.0,
             strain_y=0.0, lz=60.0, arm_z=10.0, layer=0.0, layer_cols=0, layer_gap=3.4, name="syn"); s.update(spec)
    ny = int(s["ny"]); p = Curve(); fam = s["family"]
    paper = s["orientation"] == "paper"
    a_ = A_PAPER if paper else A; col = np.sqrt(3) * a_ if paper else a_       # column step along the path
    ycell = a_ if paper else np.sqrt(3) * a_                                    # period along the wrinkle axis
    if fam == "lollipop":
        half = loop_half(p, s["H"], s["Rh"], s["gap"], s["gamma"], s["Rf"], s["R1"])
        L_loop = None
        halves = half
    elif fam == "arch":
        th = np.degrees(np.arccos(1 - s["H"] / (s["Rb"] + s["Rc"])))
        halves = [("arc", s["Rb"], th), ("arc", s["Rc"], -th)]               # left half up to the crest; mirrored below
    elif fam == "flat":
        halves = []
    else:
        raise ValueError(fam)
    # loop path length -> choose the arm length so that the total path is a whole number of lattice columns and the period is ~lx
    def run(arm):
        q = Curve(); q.line(arm)
        for h in halves: (q.line(h[1]) if h[0] == "line" else q.arc(h[1], h[2]))
        for h in reversed(halves):                                           # mirror image: same turning sense, reversed order
            (q.line(h[1]) if h[0] == "line" else q.arc(h[1], h[2]))
        q.line(arm); return q
    probe = run(0.0); loop_len = probe.s
    horiz = float(probe.pos[0])                                              # horizontal extent of the loop part
    arm0 = max(0.0, (s["lx"] - horiz) / 2); nx = int(round((2 * arm0 + loop_len) / col)); arm = (nx * col - loop_len) / 2
    if arm < 0: raise ValueError("loop longer than the requested cell; increase lx")
    q = run(arm); S = q.s; assert abs(S - nx * col) < 1e-6; Lx = float(q.pos[0]); zlev0 = 0.0
    u, y = [], []
    basis = [(0.0, 0.0), (2 / 3, 0.0), (1 / 6, 0.5), (0.5, 0.5)] if paper else None
    for ix in range(nx):
        if paper:
            for fu, fy in basis:
                for iy in range(ny): u.append((ix + fu) * col); y.append((iy + fy) * ycell * (1 + s["strain_y"]))
        else:
            for fx, fy in BASIS:
                for iy in range(ny): u.append((ix + fx) * A); y.append((iy + fy) * YC * (1 + s["strain_y"]))
    u = np.array(u); y = np.array(y); xz = q.sample(u)
    x, z = xz[:, 0], xz[:, 1]
    x = x - x.min() if False else x - q.sample([0.0])[0, 0]
    z = z + s["arm_z"]
    if s["shear"]:
        x = x + s["shear"] * (z - s["arm_z"])
    pos = np.c_[x, y, z]
    if s["noise"] > 0:
        pos = pos + np.random.default_rng(int(s["seed"])).normal(0, s["noise"], pos.shape)
    Ly = ny * ycell * (1 + s["strain_y"]); is_layer = np.zeros(len(pos), int)
    if s["layer"]:      # flat graphene layer (the paper's "flat rigid layer ... to mimic a substrate") on the side opposite the loop, spanning the whole period
        nl = int(s['layer_cols']) or int(round(Lx / col)); f = (Lx / (nl * col)) if not s['layer_cols'] else 1.0; lp = []
        for ix in range(nl):
            for fu, fy in ([(0.0, 0.0), (2 / 3, 0.0), (1 / 6, 0.5), (0.5, 0.5)] if paper else [(fx, fy2) for fx, fy2 in BASIS]):
                for iy in range(ny):
                    ux = ((ix + fu) * col * f + 0.5 * col * 0.0 + 1.42 * (1 if paper else 0)) % Lx
                    yy = (iy + fy) * ycell * (1 + s["strain_y"]) if paper else (iy + fy) * YC * (1 + s["strain_y"])
                    lp.append((ux, yy, s["arm_z"] - s["layer_gap"]))
        pos = np.vstack([pos, np.array(lp)]); is_layer = np.r_[is_layer, np.ones(len(lp), int)]
    at = Atoms("C" * len(pos), positions=pos, cell=[Lx, Ly, s["lz"]], pbc=[True, True, False]); at.set_array("layer", is_layer)
    at.positions[:, 1] = np.mod(at.positions[:, 1], Ly)
    assert at.positions[:, 2].max() + 6 < s["lz"], f"does not fit in lz={s['lz']} (apex z={at.positions[:,2].max():.1f})"
    ii, jj, dd = neighbor_list("ijd", at, 1.9); cnt = np.bincount(ii, minlength=len(at))
    info = dict(spec=s, natoms=len(at), cell=[float(Lx), float(Ly), float(s["lz"])], bonds_3coord=int((cnt == 3).sum()), bond_min=float(dd.min()), bond_max=float(dd.max()),
                height=float(s["H"]) if fam != "flat" else 0.0, kappa_apex=float(1 / s["Rh"]) if fam == "lollipop" else (float(1 / s["Rc"]) if fam == "arch" else 0.0),
                arm_length=float(arm), nx=nx)
    return at, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", help="JSON list of parameter dicts"); ap.add_argument("--out", default="data/dft/synthetic/cells")
    ap.add_argument("--family", default="lollipop"); ap.add_argument("--orientation", default=None, choices=["md", "paper"]); ap.add_argument("--layer", type=float, default=None, help="1 = add a flat substrate-like graphene layer below the sheet")
    for k, t in dict(H=float, Rh=float, gap=float, gamma=float, Rf=float, R1=float, Rb=float, Rc=float, lx=float, ny=int, noise=float, seed=int, shear=float, strain_y=float, lz=float, arm_z=float, layer_gap=float, layer_cols=int).items():
        ap.add_argument(f"--{k.replace('_','-')}", type=t, default=None)
    ap.add_argument("--name", default=None); a = ap.parse_args()
    specs = json.load(open(a.spec)) if a.spec else [{k: v for k, v in vars(a).items() if v is not None and k not in ("spec", "out")}]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); manifest = []
    print(f"{'name':<22}{'atoms':>6}{'cell x y z':>22}{'3-coord':>9}{'bond min/max':>14}{'kappa 1/A':>10}")
    for sp in specs:
        sp = {k.replace("-", "_"): v for k, v in sp.items()}
        try: at, info = build(sp)
        except ValueError as e: print(f"  {sp.get('name')}: SKIPPED - {e}"); continue
        name = info["spec"]["name"]; at.info["synthetic"] = json.dumps(info["spec"])
        write(out / f"{name}.extxyz", at, format="extxyz"); info["name"] = name; info["kind"] = "synthetic"; manifest.append(info)
        c = info["cell"]; print(f"{name:<22}{info['natoms']:>6}{c[0]:>9.1f}{c[1]:>6.2f}{c[2]:>7.1f}{info['bonds_3coord']:>6}/{info['natoms']:<3}{info['bond_min']:>7.2f}/{info['bond_max']:<5.2f}{info['kappa_apex']:>9.3f}")
    json.dump(manifest, open(out.parent / "manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
