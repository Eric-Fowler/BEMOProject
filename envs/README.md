# Environments

LAMMPS, GPAW and PyTorch do not share one environment well, so each has its own. [reproduce.ipynb](../reproduce.ipynb) needs the first three
and finds `lammps` and `gpaw` by name. Run these commands from the root of the repository.

**If you already have an environment called `lammps`, `gpaw` or `analysis`, rename it first** (`conda rename -n gpaw gpaw-old`): `conda create -y` deletes an
existing environment of the same name without asking.

The whole notebook is tested on Linux (x86-64). On an Apple Silicon Mac, we have tested the DFT step on one cell with GPAW 26.7.0. On Windows, use WSL2. The macOS shell (zsh) does not
accept pasted `#` comments by default: run `setopt interactive_comments` before pasting commands from the other READMEs.

| env | for |
| --- | --- |
| `pinn-cpu` or `pinn-gpu` | the notebook; training and scoring the model |
| `lammps` | MD |
| `gpaw` | DFT and the `dataset/` exports |
| `analysis` | optional: the scripts in `wrinkle_detection/` other than `find_wrinkles.py` |

## pinn-cpu or pinn-gpu
```bash
conda env create -f envs/pinn-cpu.yml
```
Or, with an NVIDIA GPU, set `cuda-version` in `envs/pinn-gpu.yml` to what `nvidia-smi` shows, then:
```bash
conda env create -f envs/pinn-gpu.yml
```

## lammps
The second command downloads the interatomic potentials.
```bash
conda create -n lammps -c conda-forge "lammps=*=cpu*_mpi_*" ase numpy -y
for p in CH.airebo-m MoS.rebomos; do
  curl -fL -o molecular_dynamics/potentials/$p https://raw.githubusercontent.com/lammps/lammps/stable/potentials/$p
done
```

## gpaw
On an Apple Silicon Mac (M1 and later), change `25.7.0` to `26.7.0`, the first version with a native build.
```bash
conda create -n gpaw -c conda-forge --override-channels "gpaw=25.7.0=*mpi_openmpi*" ase simple-dftd3 dftd3-python \
    openmpi mpi4py scalapack fftw libxc numpy scipy pandas matplotlib -y
conda activate gpaw
yes | gpaw install-data --gpaw "$CONDA_PREFIX/share/gpaw-data"
mpiexec -n 4 gpaw info
```
The last command should report MPI and scalapack enabled.

## analysis (optional)
```bash
conda create -n analysis -c conda-forge --override-channels python=3.12 pytorch numpy scipy pandas scikit-learn \
    matplotlib seaborn ase h5py tqdm pywavelets imageio-ffmpeg jupyterlab ipykernel -y
```
