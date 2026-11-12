using MPI
using JLD2
using YAML
using jTEM
using jTEM.MPI_MUMPS_Solver: PoleBackend
using Printf
using LinearAlgebra
BLAS.set_num_threads(1)

function suppress_c_stdio(f::Function)
    return redirect_stdio(stdout=devnull, stderr=devnull) do
        f()
    end
end

function get_solution(backend::PoleBackend{T}, K, M, f, Q, rba) where {T<:Union{Float64,ComplexF64}}

    if backend.rank == 0
        t1 = time()
    end

    factorize_poles!(backend, K, M)

    if backend.rank == 0
        t2 = time()
        @printf("Time to factorize the system on rank 0: %.2f seconds\n", t2 - t1)
    end

    S_local = zeros(T, length(f), length(rba.xi))
    S = similar(S_local)


    if backend.rank == 0
        t1 = time()
    end

    solve_all_local!(S_local, backend, f)

    if backend.rank == 0
        t2 = time()
        @printf("Time to solve the system on rank 0: %.2f seconds\n", t2 - t1)
    end

    MPI.Allreduce!(S_local, S, +, backend.comm)

    u = 2.0 .* Q * real(S * rba.R)

    return u
end

MPI.Init()
const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)
const nprocs = MPI.Comm_size(comm)

cfg = YAML.load_file("config/config_3d_frac.yaml")

# rba = RBACoefficients(;m=32, scaling=1e-3)
rba = RBACoefficients(; m=cfg["rba"]["m"], w=cfg["rba"]["w"], scaling=cfg["rba"]["scaling"])

backend = CreatePoleBackend(comm, rba.xi)
mesh = suppress_c_stdio() do
    GmshDiscreteModel(joinpath(@__DIR__, cfg["mesh"]["filename"]))
end

if rank == 0
    @printf("Assembling the system...\n")
end
MPI.Barrier(comm)

fem = FE_setup(mesh; order=cfg["fe"]["order"])
K = assemble_curl_curl(fem)
f = assemble_rhs(fem, mesh)

active_halfspace = find_active_tets_indices(fem.Ω)

m0 = make_model(fem, active_halfspace; air=cfg["mref"]["air"], halfspace=cfg["mref"]["background"])
mod0 = parametrization(m0, active_halfspace)
M = assemble_M(exp.(m0), fem)


pts = [[0.0, 0.0, 0.01]]

Q = getQcurl(fem, mesh, pts)

if rank == 0
    @printf("Solving the forward problem...\n")
    t1 = time()
end
MPI.Barrier(comm)

u = get_solution(backend, K, M, f, Q, rba)

if rank == 0
    t2 = time()
    @printf("Time to solve the forward problem: %.2f seconds\n", t2 - t1)
end

if rank == 0
    @printf("Solution: \n")
    @show u
end

MPI.Barrier(comm)
destroy!(backend)
MPI.Barrier(comm)
MPI.Finalize()
