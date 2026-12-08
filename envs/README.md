# Environments

LAMMPS, GPAW and PyTorch do not share one environment well, so each has its own. [reproduce.ipynb](../reproduce.ipynb) needs the first three
and finds `lammps` and `gpaw` by name. Run these commands from the root of the repository.

| env | for |
| --- | --- |
| `pinn-cpu` or `pinn-gpu` | the notebook; training and scoring the model |
| `lammps` | MD |
| `gpaw` | DFT and the `dataset/` exports |
| `analysis` | optional: the scripts in `wrinkle_detection/` other than `find_wrinkles.py` |

## pinn-cpu or pinn-gpu
```bash
conda env create -f envs/pinn-cpu.yml
conda env create -f envs/pinn-gpu.yml   # instead, with an NVIDIA GPU: first set cuda-version in the file to what nvidia-smi shows
```

## lammps
```bash
conda create -n lammps -c conda-forge lammps ase numpy -y
for p in CH.airebo-m MoS.rebomos; do    # the interatomic potentials
  curl -fL -o molecular_dynamics/potentials/$p https://raw.githubusercontent.com/lammps/lammps/stable/potentials/$p
done
```

## gpaw
```bash
# Apple Silicon only (no native build; runs under Rosetta): softwareupdate --install-rosetta --agree-to-license
#   and put CONDA_SUBDIR=osx-64 in front of `conda create`
conda create -n gpaw -c conda-forge --override-channels "gpaw=25.7.0=*mpi_openmpi*" ase simple-dftd3 dftd3-python \
    openmpi mpi4py scalapack fftw libxc numpy scipy pandas matplotlib -y
conda activate gpaw                     # Apple Silicon: then  conda config --env --set subdir osx-64
yes | gpaw install-data --gpaw "$CONDA_PREFIX/share/gpaw-data"
mpiexec -n 4 gpaw info                  # should report MPI and scalapack enabled
```

## analysis (optional)
```bash
conda create -n analysis -c conda-forge --override-channels python=3.12 pytorch numpy scipy pandas scikit-learn \
    matplotlib seaborn ase h5py tqdm pywavelets imageio-ffmpeg jupyterlab ipykernel -y
```
