module jTEM

using JLD2: load
export load

using Gridap
using Gridap.Geometry: DiscreteModelFromFile
using Gridap.FESpaces
using GridapGmsh: GmshDiscreteModel

export GmshDiscreteModel

using LinearAlgebra: cholesky, norm, dot, Diagonal, Symmetric
export cholesky, norm, dot, Diagonal, Symmetric
using SparseArrays: sparse, SparseMatrixCSC, spdiagm
export sparse, SparseMatrixCSC, spdiagm

using LinearMaps: LinearMap
export LinearMap

using IterativeSolvers: lsqr
export lsqr

using Statistics: mean
export mean

include("RBA/RBA.jl")
include("VAR/VAR.jl")
include("FE/FE.jl")
include("UTIL/UTIL.jl")
include("VIZ/VIZ.jl")
include("MPI/MPI_MUMPS_Solver.jl")

macro publish(mod,name)
  quote
    using jTEM.$mod: $name; export $name
  end
end

@publish RBA get_poles
@publish RBA get_new_poles
@publish RBA get_poles_zolo

@publish FE FEMproblem
@publish FE FE_setup
@publish FE materialize_cell_matrices

@publish FE find_active_tets_indices
@publish FE find_active_tets_indices_inner

@publish FE assemble_M
@publish FE assemble_curl_curl
@publish FE assemble_rhs

@publish FE get_element_mass_matrix_times_vector

@publish FE get_matrices_RT0
@publish FE lumped_inverse_frobenius_sparse
@publish FE get_Wm

@publish FE getQcurl

@publish VAR parametrization
@publish VAR data
@publish VAR RBACoefficients

@publish UTIL residual
@publish UTIL get_G
@publish UTIL get_B
@publish UTIL update_active_model
@publish UTIL make_model
@publish UTIL get_data_from_jld2
@publish UTIL get_error_model

@publish VIZ write_vtu_snapshot

@publish MPI_MUMPS_Solver CreatePoleBackend
@publish MPI_MUMPS_Solver build_gn_state
@publish MPI_MUMPS_Solver run_gauss_newton!
@publish MPI_MUMPS_Solver Jv!
@publish MPI_MUMPS_Solver JTw_batched!
@publish MPI_MUMPS_Solver factorize_poles!
@publish MPI_MUMPS_Solver solve_all_local!
@publish MPI_MUMPS_Solver destroy!

# using .MPI_MUMPS_Solver: CreatePoleBackend, build_gn_state, run_gauss_newton!,
#     Jv!, JTw_batched!, factorize_poles!, solve_all_local!, destroy!
# export CreatePoleBackend, build_gn_state, run_gauss_newton!,
#     Jv!, JTw_batched!, factorize_poles!, solve_all_local!, destroy!



end # module jTEM
