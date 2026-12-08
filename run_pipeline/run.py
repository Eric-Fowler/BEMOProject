#!/usr/bin/env python3
"""Run one pipeline stage and record how it was run (run.json: command, config, git commit, exit code).

    python run_pipeline/run.py --list                                                     # stages and their scripts
    python run_pipeline/run.py <stage> --config run_pipeline/configs/<name>.toml [--out OUT] [-- extra script args]

Config (TOML): `out`, optional `positional` (list), and [args], passed on as --key value (true = bare flag, list = several).
`train` writes to a new folder <YYYY-MM-DD_HHMMSS>_<name of out>; the other stages write to `out` itself, so they can resume.
"""
import argparse
import json
import os
import platform
import runpy
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# stage: (script, flag that receives `out` (None: none), out is a "dir" or a "file")
TIMESTAMPED = {"train"}            # stages whose runs go to <timestamp>_<name>/
STAGES = {
    "geometries": ("molecular_dynamics/geometry_initialization.py", "--outdir", "dir"),
    "md": ("molecular_dynamics/run_lammps.sh", None, "dir"),
    "detect": ("wrinkle_detection/find_wrinkles.py", "--out", "file"),
    "alpha": ("wrinkle_detection/alpha_generator.py", "--out", "file"),
    "dft": ("dft/single_point.py", "--out", "dir"),
    "dataset": ("dataset/export_pinn.py", "--out", "file"),
    "train": ("pinn/training.py", "--out", "dir"),
}


def to_argv(positional, args):
    argv = [str(p) for p in positional]
    for k, v in args.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            argv.append(flag)
        elif v is False or v is None:
            continue
        elif isinstance(v, list):
            argv += [flag] + [str(x) for x in v]
        else:
            argv += [flag, str(v)]
    return argv


def git_state(src):
    try:
        commit = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(src), "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True).stdout.strip())
        return {"commit": commit, "uncommitted_changes": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "uncommitted_changes": None}


def mpi_rank():
    for k in ("PMI_RANK", "OMPI_COMM_WORLD_RANK", "PMIX_RANK"):
        if k in os.environ:
            return int(os.environ[k])
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="?", choices=sorted(STAGES))
    ap.add_argument("--config", help="TOML file (run_pipeline/configs/)")
    ap.add_argument("--out", help="output folder or file (overrides the config's `out`)")
    ap.add_argument("--list", action="store_true", help="print the stages and exit")
    argv_in = sys.argv[1:]
    cut = argv_in.index("--") if "--" in argv_in else len(argv_in)
    a, extra = ap.parse_args(argv_in[:cut]), argv_in[cut + 1:]          # everything after -- goes to the script
    if a.list or not a.stage:
        for s, (script, flag, kind) in STAGES.items():
            print(f"{s:11s} {script:45s} out = {kind}" + (f" ({flag})" if flag else ""))
        return
    os.chdir(ROOT)
    cfg = tomllib.loads(Path(a.config).read_text()) if a.config else {}
    if cfg.get("stage", a.stage) != a.stage:
        sys.exit(f"{a.config} is a config for stage {cfg['stage']!r}, not {a.stage!r}")
    script, flag, kind = STAGES[a.stage]
    out = a.out or cfg.get("out")
    if not out:
        sys.exit("no output: give --out or `out` in the config")
    out = Path(out)
    if a.stage in TIMESTAMPED:
        out = out.parent / f"{time.strftime('%Y-%m-%d_%H%M%S')}_{out.name}"
    argv = to_argv(cfg.get("positional", []), cfg.get("args", {})) + ([flag, str(out)] if flag else []) + extra

    record = out / "run.json" if kind == "dir" else Path(f"{out}.run.json")
    info = {"stage": a.stage, "script": script, "argv": argv, "out": str(out), "config_file": a.config, "config": cfg,
            **git_state(ROOT), "python": platform.python_version(), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    rank0 = mpi_rank() == 0
    if rank0:
        record.parent.mkdir(parents=True, exist_ok=True)
        if kind == "dir":
            out.mkdir(parents=True, exist_ok=True)
            if a.config:
                shutil.copyfile(a.config, out / "config.toml")
        record.write_text(json.dumps(info, indent=1))
        print(f"[run.py] {a.stage}: {script} {' '.join(argv)}\n[run.py] record -> {record}", flush=True)

    t0, code = time.time(), 0
    try:
        if script.endswith(".sh"):
            env = dict(os.environ, RUN_DIR=str(out))
            code = subprocess.run(["bash", script, *argv], env=env).returncode
        else:
            sys.argv = [script, *argv]
            sys.path.insert(0, str(ROOT / Path(script).parent))     # as `python <script>` would
            runpy.run_path(script, run_name="__main__")
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:
        code = 1
        raise
    finally:
        if rank0:
            info.update(exit_code=code, seconds=round(time.time() - t0, 1))
            record.write_text(json.dumps(info, indent=1))
    sys.exit(code)


if __name__ == "__main__":
    main()
