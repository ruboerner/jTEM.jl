#!/bin/bash

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export JULIA_NUM_THREADS=1

mpiexec -np 16 \
    --map-by ppr:4:numa \
    --bind-to none \
    bash -c '
        rank=${OMPI_COMM_WORLD_RANK:?MPI rank variable missing}
        numa=$((rank / 4))
        local_rank=$((rank % 4))
        cpu=$((4 * local_rank + numa))

        echo "Rank $rank -> NUMA $numa -> CPU $cpu"

        exec taskset -c "$cpu" julia --project=.. ex_inv_3d.jl
    '
