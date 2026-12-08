# Molecular dynamics (LAMMPS)

Run from the repo root in the `lammps` env ([envs/README.md](../envs/README.md), which also downloads the potentials).

```bash
python molecular_dynamics/geometry_initialization.py --strain 0.10                     # -> data/geometries/gnwr_130nm_s10p15.data
molecular_dynamics/run_lammps.sh molecular_dynamics/inputs/in.wrinkle.130nm            # -> data/md/<timestamp>/ (THREADS=16)
ase gui data/md/<timestamp>/wrinkle_130nm.lammpstrj
```
Structure options: `--nx-mos2 824` (2x longer box), `--ny-mos2 7 --ny-graphene 9` (38 A wide), `--seed`, `--z-perturb`
(initial ripple, A), `--name` (file stem).

`tests/` holds a check of each potential on a small flat sheet (seconds; the temperature should settle near 100 K):
```bash
(cd molecular_dynamics/tests/graphene && lmp -in in.graphene)
(cd molecular_dynamics/tests/mos2 && lmp -in in.mos2)
```

## The paper's runs

```bash
for r in A_s10_z0p3_r0 {B,D}_s{10,12,15}_z0p3_r{0,1}; do python molecular_dynamics/run_paper_md.py $r; done
```
That is 13 runs of 160 ps. One takes about 1.6 h (box A), 2.7 h (B) or 5 h (D) on 8 cores. The run name sets
the box (A 1302 x 22 Å, B 2604 x 22 Å, C 1302 x 38 Å, D 2604 x 38 Å), the compression in %, the initial ripple (0.3 Å) and the
random seeds. Box S (152 x 22 Å) is the small one used in [reproduce.ipynb](../reproduce.ipynb). With `--tlimit hh:mm:ss` a run stops cleanly; the same command continues it.
`inputs/in.wrinkle.chunked` is the same physics as `in.wrinkle.130nm`, made restartable.

Next: [wrinkle detection](../wrinkle_detection/README.md), then [DFT](../dft/README.md).
