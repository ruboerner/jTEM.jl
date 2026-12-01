[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24720874.svg)](https://doi.org/10.5281/zenodo.24720874)

# jTEM

**jTEM** is a proof-of-concept implementation of a 3D time-domain electromagnetic (TEM) inversion framework in Julia.

The code combines:
- finite element discretization (via Gridap)
- rational approximation (RBA) for time-domain responses
- MPI-distributed sparse direct solves with MUMPS
- adjoint-based inversion operators

The focus is on **algorithmic structure and scalability**, not production robustness.

---

## Repository Layout

- `Project.toml` defines the Julia environment. `src/jTEM.jl` loads the package modules and exports the functions used by the driver.
- `src/FE/` sets up the 3D Nedelec/Hcurl space and assembles the forward, observation, and regularization operators.
- `src/RBA/` loads the poles and coefficients for the rational approximation. `src/VAR/` defines the model and data types, and `src/UTIL/` provides model, data, and Jacobian helpers.
- `src/MPI/` assigns poles to MPI ranks, manages rank-local MUMPS factorizations, and runs the Gauss-Newton inversion. `src/VIZ/` writes VTU snapshots.
- `example/ex_inv_3d.jl` is the example entry point. Its YAML configuration, synthetic data, and mesh live under `example/`.

---

## Prerequisites

- MPI (working installation)
- MUMPS (via MUMPS.jl)
- Julia 1.12 or later, subject to the compatibility bounds in `Project.toml` (the 3D driver has been run with Julia 1.12.7)

## Installation

Clone the repository:

```bash
git clone https://github.com/ruboerner/jTEM.jl.git
cd jTEM.jl
```

From the clone root, instantiate the project:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Usage

Load the package:

```julia
using jTEM
```

## Example Driver

This example inverts synthetic transient electromagnetic data from a fracture zone embedded in a uniform halfspace.

**Memory requirement.** Peak memory usage exceeds 600 GB. Run the example on
a machine with at least 1 TB of RAM.

Run the driver from the example directory:

```bash
cd example
mkdir -p results vtk
julia --project=.. ex_inv_3d.jl
```

For a 16-rank run, `example/start.sh` shows how to place four MPI ranks per
NUMA node and pin each rank to a separate physical core. From the repository root:

```bash
cd example
mkdir -p results vtk
./start.sh
```

The launcher uses Open MPI and Linux `taskset`. Its CPU mapping assumes a
single host with four NUMA nodes and a specific CPU numbering scheme. Check the
NUMA node and physical core IDs with `lscpu -e=CPU,CORE,SOCKET,NODE` and adapt the
mapping if needed to avoid placing ranks on sibling hardware threads. The
script sets Julia, OpenMP, and OpenBLAS to one thread per rank.

From the `example/` directory, run `julia --project=.. ex_fwd_3d.jl` to compute
and print a synthetic transient response at one receiver over a uniform
halfspace. The forward example uses the mesh and model settings from
`config/config_3d_frac.yaml`.

## Production Run Folder

Keep the jTEM clone as the Julia project and create a separate folder for each inversion. For example:

```text
/work/software/jTEM/                    # clone containing Project.toml
/work/runs/survey01/
├── ex_inv_3d_copy.jl                   # copy of example/ex_inv_3d.jl
├── config/config_3d_frac.yaml          # start with the example YAML
├── meshes/survey.msh
├── data/observations.jld2
├── results/                           # create before running
└── vtk/                               # create before running
```

In the YAML, set `mesh.filename` to `meshes/survey.msh`,
`data.filename` to `data/observations.jld2`,
`output.results_filename` to `results/inversion.jld2`, and
`output.vtk_filename` to a prefix such as `vtk/model`.
Keep the example config filename or update the `YAML.load_file` call in your driver copy.

```bash
cd /work/runs/survey01
julia --project=/work/software/jTEM ex_inv_3d_copy.jl
```

Run from the survey folder so relative config, data, and output paths resolve there.
The driver resolves the mesh path relative to the script directory.
The command above starts one MPI rank. For multiple ranks, launch the same command
with an MPI launcher compatible with the MPI.jl configuration, for example
`mpiexec -n 4 julia --project=/work/software/jTEM ex_inv_3d_copy.jl`.
The launcher sets the rank count.

## Status

This is a research prototype:

* interfaces may change
* limited error handling
* performance tuning is ongoing
* documentation is minimal

## Author
Ralph-Uwe Börner<br>
TU Bergakademie Freiberg
