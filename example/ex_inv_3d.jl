##
using MPI
using YAML
using JLD2
using LinearAlgebra
using SparseArrays
using LinearMaps
using IterativeSolvers
using Statistics
using Printf

#using CairoMakie

# using BenchmarkTools

#include("MPI_MUMPS_Solver_real.jl")

#using .MPI_MUMPS_Solver
using jTEM


function suppress_c_stdio(f::Function)
    return redirect_stdio(stdout=devnull, stderr=devnull) do
        f()
    end
end

MPI.Init()
const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)
const nprocs = MPI.Comm_size(comm)

if rank == 0
    @printf("| Initializing and loading data...\n")
end

cfg = YAML.load_file("config/config_3d_frac.yaml")

rba = RBACoefficients(; m=cfg["rba"]["m"], w=cfg["rba"]["w"], scaling=cfg["rba"]["scaling"])

backend = CreatePoleBackend(comm, rba.xi)


mesh = suppress_c_stdio() do
    GmshDiscreteModel(joinpath(@__DIR__, cfg["mesh"]["filename"]))
end

fem = FE_setup(mesh; order=cfg["fe"]["order"])
K = assemble_curl_curl(fem)
f = assemble_rhs(fem, mesh)

active_halfspace = find_active_tets_indices(fem.Ω)
active = find_active_tets_indices_inner(fem.Ω;
    x=[-160.0, 160.0],
    y=[-160.0, 160.0],
    z=[0.0, 160.0])
n_active = length(active)

m0 = make_model(fem, active_halfspace; air=cfg["mref"]["air"], halfspace=cfg["mref"]["background"])
mref = make_model(fem, active_halfspace; air=cfg["mref"]["air"], halfspace=cfg["mref"]["background"])
mod0 = parametrization(m0, active)
modref = parametrization(mref, active)
M = assemble_M(exp.(m0), fem)

# times, pts, transients = get_data_from_jld2(cfg["data"]["filename"])

dataf = JLD2.load(cfg["data"]["filename"])
times = dataf["times"]
pts = dataf["poi"]
transients = dataf["transients"]
transients = Array(hcat(transients...)')


Q = getQcurl(fem, mesh, pts)
ndata = length(times) * size(pts, 1)

# if cfg["inversion"]["sanity_checks"] == true
if get(cfg["inversion"], "sanity_checks", false)

    if rank == 0
        @printf("| Factorizing poles...\n")
    end

    # MPI_MUMPS_Solver.factorize_poles!(backend, K, M)
    # S_local = zeros(ComplexF64, length(f), length(rba.xi))
    # S = similar(S_local)
    # MPI_MUMPS_Solver.solve_all_local!(S_local, backend, f)
    # MPI.Allreduce!(S_local, S, +, comm)

    test_state = build_gn_state(
        fem,
        K,
        f,
        Q,
        mod0,
        rba,
        backend,
        comm,
    )

    # G = get_G(fem, S, mod0)
    # cache = MPI_MUMPS_Solver.JacobianCache(backend, Q, G, rba)

    # u0 = 2 * Q * real(S * rba.R)
    cache = test_state.cache
    u0 = test_state.u

    v_active = ones(length(mod0))
    v_active ./= norm(v_active)
    v_full = zeros(length(mod0.m))
    v_full[mod0.active] .= v_active

    ##
    jv = Jv!(cache, backend, v_active)

    W = zeros(Float64, size(cache.Q, 1), size(rba.R, 2))
    if rank == 0
        W = rand(Float64, size(cache.Q, 1), size(rba.R, 2))
    end
    MPI.Bcast!(W, 0, comm)

    jtw = JTw_batched!(cache, backend, W)


    if rank == 0
        @assert length(jtw) == length(v_active)
        lhs = dot(v_active, jtw)
        rhs = dot(jv, vec(W))
        relerr = abs(lhs - rhs) / max(abs(lhs), abs(rhs), eps())
        @printf("adjoint test lhs    = %.16e\n", lhs)
        @printf("adjoint test rhs    = %.16e\n", rhs)
        @printf("adjoint test relerr = %.3e\n", relerr)
    end

    ##
    h = exp10.(range(-4, 3, 8))
    e = zeros(length(h))

    for (i, h_i) in enumerate(h)
        mod_i = update_active_model(mod0, h_i * v_active)
        M_i = assemble_M(exp.(mod_i.m), fem)
        factorize_poles!(backend, K, M_i)
        MPI.Barrier(comm)
        S_i_local = zeros(ComplexF64, length(f), length(rba.xi))
        S_i = similar(S_i_local)
        solve_all_local!(S_i_local, backend, f)
        MPI.Allreduce!(S_i_local, S_i, +, comm)
        # MPI.Barrier(comm)
        u_i = 2 * Q * real(S_i * rba.R)
        if rank == 0
            e[i] = norm(vec(u_i) - vec(u0) - h_i * jv)
            @printf("h, e: %e %e\n", h_i, e[i])
        end
    end

    test_state = nothing
    cache = nothing
    u0 = nothing
    jv = nothing
    jtw = nothing
    W = nothing

    GC.gc()
    MPI.Barrier(comm)

    if rank == 0
        @printf("Done.\n")
    end

end

#------------------------------------------------------------------
# Inversion loop
#------------------------------------------------------------------

WTW, W = get_Wm(mesh, active)
nreg = size(W, 1)

error_model, noise, error_weighting = get_error_model(;
    eps_r=cfg["data"]["rel_error"],
    eps_a=cfg["data"]["abs_error"])

transients .+= noise.(transients)
d_obs = data(times, pts, transients)

Wd = error_weighting.(d_obs.transients);
WdTWd = Wd .* Wd;

if rank == 0
    @printf("| Building initial state\n")
end

state = build_gn_state(
    fem,
    K,
    f,
    Q,
    mod0,
    rba,
    backend,
    comm,
);

λ = cfg["inversion"]["lambda"];
gniter = cfg["inversion"]["max_GN_iterations"];
vtu_filename = cfg["output"]["vtk_filename"];

if rank == 0
    @printf("| Starting GN loop\n")
end

mod0, λ, obj_history, obj_trial_history, chi2_history, u, times_per_it, iter_hist =
    run_gauss_newton!(
        mod0,
        modref,
        state,
        backend,
        Q,
        K,
        f,
        fem,
        rba,
        d_obs,
        WTW,
        W,
        Wd,
        WdTWd,
        λ;
        gniter=gniter,
        ndata=ndata,
        nreg=nreg,
        cfg=cfg,
        comm=comm,
        rank=rank,
        make_plots=false,
        vtu_filename=vtu_filename,
    )

if rank == 0
    jldsave(cfg["output"]["results_filename"];
        mod0.m, u, chi2_history, obj_history, obj_trial_history, λ, times_per_it, iter_hist)
end

#------------------------------------------------------------------
# Cleanup and exit
#------------------------------------------------------------------

MPI.Barrier(comm)
destroy!(backend)
MPI.Barrier(comm)
MPI.Finalize()
