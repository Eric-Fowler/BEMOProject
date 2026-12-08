#!/usr/bin/env python3
"""Build and run one of the paper's MD runs. Its name sets the box, compression, initial ripple and random seeds.

    python molecular_dynamics/run_paper_md.py B_s10_z0p3_r0      # box B, 10 % compression, 0.3 A ripple, replica 0

Continues from the newest restart file when called again. -> data/md/paper/<run>/all.lammpstrj when finished
"""
import argparse
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# box: MoS2 cells along x, along y, graphene rows along y. S is a small one for the demo (152 x 22 A), not in the paper.
BOXES = {"A": (412, 4, 5), "B": (824, 4, 5), "C": (412, 7, 9), "D": (824, 7, 9), "S": (48, 4, 5)}


def seed(name, salt):
    return int(hashlib.md5(f"{name}/{salt}".encode()).hexdigest()[:7], 16) + 1


def step(path):
    return int(path.name.split(".")[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="<box A-D or S>_s<compression, %%>_z<ripple, A>_r<replica>")
    ap.add_argument("--ps", type=float, default=160.0, help="run length (time step 1 fs)")
    ap.add_argument("--ranks", type=int, default=8)
    ap.add_argument("--tlimit", default="off", help="stop cleanly after hh:mm:ss; call again to continue")
    ap.add_argument("--out", default="data/md/paper", help="parent folder")
    a = ap.parse_args()
    m = re.fullmatch(r"([A-DS])_s(\d+)_z([\dp]+)_r\d+", a.run) or ap.error(f"not a run name: {a.run}")
    (nx, ny, nyg), out = BOXES[m[1]], (ROOT / a.out / a.run).resolve()
    if (out / "all.lammpstrj").exists():
        sys.exit(f"{a.run}: done already ({out / 'all.lammpstrj'})")
    out.mkdir(parents=True, exist_ok=True)
    data = out / "structures" / f"{a.run}.data"
    if not data.exists():
        subprocess.run([sys.executable, "molecular_dynamics/geometry_initialization.py", "--strain", str(int(m[2]) / 100),
                        "--nx-mos2", str(nx), "--ny-mos2", str(ny), "--ny-graphene", str(nyg), "--seed", str(seed(a.run, "structure")),
                        "--z-perturb", m[3].replace("p", "."), "--name", a.run, "--outdir", str(data.parent)], cwd=ROOT, check=True)
    if not (out / "restart.final").exists():
        var = dict(data=data, vseed=seed(a.run, "velocity"), nsteps=round(a.ps * 1000), out=out, tlimit=a.tlimit)
        restarts = sorted(out.glob("restart.[0-9]*"), key=step)
        if restarts:
            var["restart"] = restarts[-1]
        log = out / f"log.{step(restarts[-1]) if restarts else 0}"
        subprocess.run(["mpiexec", "-n", str(a.ranks), "lmp", "-sf", "omp", "-pk", "omp", "1", "-in", "molecular_dynamics/inputs/in.wrinkle.chunked", "-log", str(log)]
                       + [str(v) for k, x in var.items() for v in ("-var", k, x)], cwd=ROOT, check=True)
    if not (out / "restart.final").exists():
        sys.exit(f"{a.run}: stopped at the time limit; run the same command again to continue")
    with open(out / "all.lammpstrj", "wb") as f:
        for part in sorted(out.glob("traj.*.lammpstrj"), key=step):
            with open(part, "rb") as p:
                shutil.copyfileobj(p, f)
    print(f"{a.run}: done -> {out / 'all.lammpstrj'}")


if __name__ == "__main__":
    main()
