module MPI_MUMPS_Solver

using MUMPS
using MPI
using SparseArrays
using LinearAlgebra
using Printf
using LinearMaps: LinearMap
using IterativeSolvers: lsqr
using Statistics: mean

using ..FE: assemble_M
using ..UTIL: get_G, residual, update_active_model
using ..VIZ: write_vtu_snapshot

export owned_indices, owner_rank, PoleOwnership
export LocalPoleFactor, CreatePoleBackend, PoleBackend
export build_mumps_solver, factorize_poles!, solve_all_local!, solve_local_rhs_map!, destroy!
export Jv!, JTw_batched!
export GNState, build_gn_state, update_gn_state!, run_gauss_newton!

"""
    owner_rank(i::Int, nprocs::Int)

Return the zero-based MPI rank owning one-based item `i` under round-robin
assignment across `nprocs` processes. Requires `i ≥ 1` and `nprocs > 0`.
"""
function owner_rank(i::Int, nprocs::Int)
    return mod1(i, nprocs) - 1
end

"""
    owned_indices(rank::Int, nprocs::Int, nitems::Int)

Return the one-based indices in `1:nitems` assigned to the zero-based `rank`
by [`owner_rank`](@ref), in increasing order.
"""
function owned_indices(rank::Int, nprocs::Int, nitems::Int)
    return [i for i in 1:nitems if owner_rank(i, nprocs) == rank]
end

"""
    PoleOwnership(rank::Int, nprocs::Int, npoles::Int)

Describe round-robin pole ownership for an MPI rank. `owners[i]` gives the
zero-based rank owning pole `i`; `local_ids` lists the one-based pole indices
owned by `rank`. Construction performs no MPI communication.
"""
struct PoleOwnership
    owners::Vector{Int}
    local_ids::Vector{Int}
end

function PoleOwnership(rank::Int, nprocs::Int, npoles::Int)
    owners = zeros(Int, npoles)
    for r in 0:(nprocs-1)
        for i in owned_indices(r, nprocs, npoles)
            owners[i] = r
        end
    end
    local_ids = owned_indices(rank, nprocs, npoles)
    return PoleOwnership(owners, local_ids)
end

"""
    LocalPoleFactor{T}(pole_id, xi, solver, rhs_work, sol_work)

Store the MUMPS factorization of `K - xi * M` for one locally owned pole.
`pole_id` is its one-based index, and `rhs_work` and `sol_work` are reusable
solve buffers of element type `T` (`Float64` or `ComplexF64`). The solver's
resources are released by [`destroy!`](@ref) or replaced by [`factorize_poles!`](@ref).
"""
mutable struct LocalPoleFactor{T<:Union{Float64,ComplexF64}}
    pole_id::Int
    xi::T
    solver::MUMPS.Mumps{T}
    rhs_work::Vector{T}
    sol_work::Vector{T}
end

"""
    PoleBackend{T}

Hold the communicator, rank information, pole values, ownership, and local
MUMPS factors for distributed pole solves. `local_factors` is indexed by global
pole index; entries without a local factor are `nothing`. Construct with
[`CreatePoleBackend`](@ref) and release factors with [`destroy!`](@ref).
"""
mutable struct PoleBackend{T<:Union{Float64,ComplexF64}}
    comm::MPI.Comm
    rank::Int
    nprocs::Int
    poles::Vector{T}
    ownership::PoleOwnership
    local_factors::Vector{Union{Nothing,LocalPoleFactor{T}}}
end

"""
    CreatePoleBackend(comm::MPI.Comm, poles::AbstractVector{<:Real}; complex_poles=false)
    CreatePoleBackend(comm::MPI.Comm, poles::AbstractVector{<:Complex})

Create a pole backend with round-robin ownership across `comm`, initially
without factorizations. MPI must already be initialized.

Real poles are converted to `Float64`, or to `ComplexF64` when
`complex_poles=true`; complex poles are converted to `ComplexF64`. Use the same
ordered poles on all ranks, then call [`factorize_poles!`](@ref) before solving.
Each local factor uses `MPI.COMM_SELF`.
"""
function CreatePoleBackend(
    comm::MPI.Comm,
    poles::AbstractVector{<:Real};
    complex_poles::Bool=false,
)
    rank = MPI.Comm_rank(comm)
    nprocs = MPI.Comm_size(comm)

    poles_backend = complex_poles ? ComplexF64.(poles) : Float64.(poles)
    T = eltype(poles_backend)

    ownership = PoleOwnership(rank, nprocs, length(poles_backend))

    return PoleBackend{T}(
        comm,
        rank,
        nprocs,
        poles_backend,
        ownership,
        Vector{Union{Nothing,LocalPoleFactor{T}}}(fill(nothing, length(poles_backend))),
    )
end

function CreatePoleBackend(
    comm::MPI.Comm,
    poles::AbstractVector{<:Complex},
)
    rank = MPI.Comm_rank(comm)
    nprocs = MPI.Comm_size(comm)

    poles_backend = ComplexF64.(poles)
    ownership = PoleOwnership(rank, nprocs, length(poles_backend))

    return PoleBackend{ComplexF64}(
        comm,
        rank,
        nprocs,
        poles_backend,
        ownership,
        Vector{Union{Nothing,LocalPoleFactor{ComplexF64}}}(
            fill(nothing, length(poles_backend)),
        ),
    )
end

"""
    pole_sum_scale(T)

Return the pole-sum multiplier: `1.0` for `Float64` and `2.0` for `ComplexF64`.
The complex convention represents conjugate-pair contributions as twice the
real part of the stored pole sum.
"""
pole_sum_scale(::Type{Float64}) = 1.0
pole_sum_scale(::Type{ComplexF64}) = 2.0

"""
    real_data_product(S, R)

Multiply pole solutions `S` by residue weights `R`. Return `S * R`
for real `Float64` matrices and `real(S * R)` for `ComplexF64` solutions.
The conjugate-pair multiplier is applied separately by [`pole_sum_scale`](@ref).
"""
real_data_product(S::AbstractMatrix{Float64}, R::AbstractMatrix{Float64}) = S * R
real_data_product(S::AbstractMatrix{ComplexF64}, R) = real(S * R)

# ------------------------------------------------------------
# Cache for J'*W and J'*W*J operations
# ------------------------------------------------------------

"""
    JacobianCache(backend::PoleBackend{T}, Q, G, rba)

Allocate reusable buffers for [`Jv!`](@ref) and [`JTw_batched!`](@ref).
`Q` maps field degrees of freedom to observations; `G[i]` maps active model
increments to the field right-hand side for pole `i`. `rba.xi` gives the pole
count and `rba.R` contains pole-by-time residue weights in backend order.

Store `XiR[i, k] = backend.poles[i] * rba.R[i, k]`. Buffer sizes follow the
observation, field, pole, time, and active-parameter dimensions of these inputs.
The forward output buffer `jv` exists only on rank 0. Returned product arrays
are reused by subsequent calls; a cache must not be used concurrently.
"""
mutable struct JacobianCache{T<:Union{Float64,ComplexF64}}
    Q
    G
    XiR::Matrix{T}

    Bv::Matrix{T}
    U_local::Matrix{T}
    AinvGiv_local::Matrix{T}
    AinvGiv::Matrix{T}

    Btw::Matrix{T}
    Xi::Matrix{T}
    Xi_vec::Vector{T}
    zi::Vector{T}
    jtw_local::Vector{Float64}

    jv::Union{Nothing,Vector{Float64}}
    jtw::Vector{Float64}
    t::Vector{T}
    v_work::Vector{T}
end

function JacobianCache(
    backend::PoleBackend{T},
    Q,
    G,
    rba,
) where {T<:Union{Float64,ComplexF64}}
    ndofs = size(Q, 2)
    nobs = size(Q, 1)
    npoles = length(rba.xi)
    nt = size(rba.R, 2)
    npar = size(G[1], 2)

    XiR = Matrix{T}(undef, npoles, nt)

    @inbounds for i in 1:npoles
        for k in 1:nt
            XiR[i, k] = backend.poles[i] * rba.R[i, k]
        end
    end

    Bv = zeros(T, ndofs, npoles)
    U_local = zeros(T, ndofs, npoles)
    AinvGiv_local = zeros(T, nobs, npoles)
    AinvGiv = zeros(T, nobs, npoles)

    Btw = zeros(T, ndofs, nt)
    Xi = zeros(T, ndofs, nt)
    Xi_vec = zeros(T, ndofs * nt)
    zi = zeros(T, ndofs)
    jtw_local = zeros(Float64, npar)

    jv = backend.rank == 0 ? zeros(Float64, nobs * nt) : nothing
    jtw = zeros(Float64, npar)
    t = zeros(T, npar)
    v_work = zeros(T, npar)

    return JacobianCache{T}(
        Q,
        G,
        XiR,
        Bv,
        U_local,
        AinvGiv_local,
        AinvGiv,
        Btw,
        Xi,
        Xi_vec,
        zi,
        jtw_local,
        jv,
        jtw,
        t,
        v_work,
    )
end

"""
    fill_Bv!(cache::JacobianCache{T}, v)

Convert the active-parameter vector `v` to `T`, fill column `i` of `cache.Bv`
with `cache.G[i] * v`, and return `cache.Bv`. Performs no MPI communication.
"""
function fill_Bv!(cache::JacobianCache{T}, v) where {T<:Union{Float64,ComplexF64}}
    copyto!(cache.v_work, T.(v))

    for i in eachindex(cache.G)
        mul!(view(cache.Bv, :, i), cache.G[i], cache.v_work)
    end

    return cache.Bv
end

# ------------------------------------------------------------
# MUMPS wrapper
# ------------------------------------------------------------

"""
    build_mumps_solver(T=ComplexF64)

Initialize and return a quiet, unsymmetric MUMPS solver of type `T`, either
`Float64` or `ComplexF64`, on `MPI.COMM_SELF`. Requires initialized MPI.
No matrix is associated or factorized. The caller must eventually release
the solver with `MUMPS.finalize!`, directly or through [`destroy!`](@ref).
"""
function build_mumps_solver(
    ::Type{T}=ComplexF64,
) where {T<:Union{Float64,ComplexF64}}
    icntl = MUMPS.get_icntl(verbose=false)
    mumps = MUMPS.Mumps{T}(
        MUMPS.mumps_unsymmetric,
        icntl,
        MUMPS.default_cntl64,
    )

    mumps.comm_fortran = MPI.API.MPI_Comm_c2f(MPI.COMM_SELF.val)
    MUMPS.set_icntl!(mumps, 4, 0; displaylevel=0)
    MUMPS.initialize!(mumps)

    return mumps
end

"""
    factorize_poles!(backend, K::SparseMatrixCSC{Float64,Int}, M::SparseMatrixCSC{Float64,Int})

Factorize `K - backend.poles[i] * M` for each pole owned by this rank.
`K` and `M` must be compatible square matrices. Finalize any existing local
solvers before replacing them, and allocate new right-hand-side and solution
buffers. Return `backend`.

Each factorization runs on `MPI.COMM_SELF`; this function performs no collective
communication over `backend.comm`.
"""
function factorize_poles!(
    backend::PoleBackend{T},
    K::SparseMatrixCSC{Float64,Int},
    M::SparseMatrixCSC{Float64,Int},
) where {T<:Union{Float64,ComplexF64}}
    for i in backend.ownership.local_ids
        old = backend.local_factors[i]
        if old !== nothing
            MUMPS.finalize!(old.solver)
            backend.local_factors[i] = nothing
        end

        xi = backend.poles[i]
        Ai = K - xi * M

        solver = build_mumps_solver(T)
        MUMPS.set_icntl!(solver, 4, 0; displaylevel=0)
        MUMPS.associate_matrix!(solver, Ai)
        MUMPS.factorize!(solver)

        rhs_work = zeros(T, size(K, 1))
        sol_work = zeros(T, size(K, 1))

        backend.local_factors[i] = LocalPoleFactor{T}(
            i,
            xi,
            solver,
            rhs_work,
            sol_work,
        )

        MUMPS.set_job!(solver, 4)
    end

    return backend
end

"""
    solve_all_local!(X, backend, rhs)

Solve `(K - xi[i] * M) * X[:, i] = rhs` for each locally owned pole using
previously computed factors. `X` must have size `(length(rhs), length(backend.poles))`
and the backend's element type. Convert `rhs` to that type before solving.

Overwrite and return `X`, leaving nonlocal columns zero. No MPI reduction is
performed; sum rank-local outputs to obtain solutions for all poles.
"""
function solve_all_local!(
    X::AbstractMatrix{TB},
    backend::PoleBackend{TB},
    rhs::AbstractVector{TR},
) where {TB<:Union{Float64,ComplexF64},TR<:Union{Float64,ComplexF64}}

    n = length(rhs)
    npoles = length(backend.poles)
    @assert size(X, 1) == n
    @assert size(X, 2) == npoles

    fill!(X, zero(TB))

    rhs_cast = TB.(rhs)

    for i in backend.ownership.local_ids
        lf = backend.local_factors[i]
        @assert lf !== nothing

        solver = lf.solver

        copyto!(lf.rhs_work, rhs_cast)

        MUMPS.associate_rhs!(solver, lf.rhs_work)
        MUMPS.solve!(solver)

        MUMPS.get_sol!(lf.sol_work, solver)
        copyto!(view(X, :, i), lf.sol_work)

        MUMPS.set_job!(solver, 4)
    end

    return X
end

"""
    solve_local_rhs_map!(X, backend, rhs_mat)

Solve each locally owned pole system with its own right-hand side
`rhs_mat[:, i]`, using previously computed factors. Both matrices must have
size `(ndofs, length(backend.poles))`; `X` has the backend's element type.
Right-hand sides are converted to that type.

Overwrite and return `X`, with nonlocal columns zero. Performs no MPI reduction.
"""
function solve_local_rhs_map!(
    X::AbstractMatrix{TB},
    backend::PoleBackend{TB},
    rhs_mat::AbstractMatrix{TR},
) where {TB<:Union{Float64,ComplexF64},TR<:Union{Float64,ComplexF64}}

    n, npoles = size(rhs_mat)
    @assert npoles == length(backend.poles)
    @assert size(X, 1) == n
    @assert size(X, 2) == npoles

    fill!(X, zero(TB))

    for i in backend.ownership.local_ids
        lf = backend.local_factors[i]
        @assert lf !== nothing

        solver = lf.solver

        copyto!(lf.rhs_work, TB.(@view(rhs_mat[:, i])))

        MUMPS.associate_rhs!(solver, lf.rhs_work)
        MUMPS.solve!(solver)

        MUMPS.get_sol!(lf.sol_work, solver)
        copyto!(view(X, :, i), lf.sol_work)

        MUMPS.set_job!(solver, 4)
    end

    return X
end

"""
    destroy!(backend::PoleBackend)

Finalize every allocated local MUMPS solver and reset its entry to `nothing`.
Return `nothing`. Call before finalizing MPI; repeated calls are allowed.
The communicator itself is neither freed nor finalized.
"""
function destroy!(backend::PoleBackend)
    for i in eachindex(backend.local_factors)
        lf = backend.local_factors[i]
        if lf !== nothing
            MUMPS.finalize!(lf.solver)
            backend.local_factors[i] = nothing
        end
    end

    return nothing
end

# ------------------------------------------------------------
# Jv and J'*w implementations
# ------------------------------------------------------------

"""
    Jv!(cache::JacobianCache, backend::PoleBackend, v)

Apply the model-to-data Jacobian to the active-parameter vector `v`. 
All ranks in `backend.comm` must call this function with consistent inputs; 
pole responses are summed by `MPI.Allreduce!`.

Return the real vector `cache.jv` on rank 0 and `nothing` elsewhere. Data are
ordered by observation within each time sample, as in `vec` of an
observation-by-time matrix. Complex poles use twice the real pole sum.
The returned buffer is overwritten by subsequent calls.
"""
function Jv!(
    cache::JacobianCache{T},
    backend::PoleBackend{T},
    v,
) where {T<:Union{Float64,ComplexF64}}

    fill_Bv!(cache, v)

    MPI_MUMPS_Solver.solve_local_rhs_map!(
        cache.U_local,
        backend,
        cache.Bv,
    )

    mul!(cache.AinvGiv_local, cache.Q, cache.U_local)

    MPI.Allreduce!(
        cache.AinvGiv_local,
        cache.AinvGiv,
        +,
        backend.comm,
    )

    if backend.rank != 0
        return nothing
    end

    fill!(cache.jv, 0.0)

    scale = pole_sum_scale(T)
    nobs = size(cache.Q, 1)
    npoles, nt = size(cache.XiR)

    if T === Float64
        @inbounds for i in 1:npoles
            for k in 1:nt
                c = cache.XiR[i, k]
                offset = (k - 1) * nobs

                for q in 1:nobs
                    cache.jv[offset+q] += c * cache.AinvGiv[q, i]
                end
            end
        end
    else
        @inbounds for i in 1:npoles
            for k in 1:nt
                c = cache.XiR[i, k]
                offset = (k - 1) * nobs

                for q in 1:nobs
                    cache.jv[offset+q] += real(c * cache.AinvGiv[q, i])
                end
            end
        end
    end

    cache.jv .*= scale

    return cache.jv
end

"""
    JTw_batched!(cache::JacobianCache, backend::PoleBackend, W)

Apply the transpose Jacobian to an observation-by-time data matrix `W`,
solving all time right-hand sides together for each local pole. `W` must have
size `(size(cache.Q, 1), size(cache.XiR, 2))`.

All ranks in `backend.comm` must call with consistent inputs. Contributions
are summed by `MPI.Allreduce!`; return the real active-parameter vector
`cache.jtw` on rank 0 and `nothing` elsewhere. The returned buffer is reused.
This implementation uses ordinary transposes and forward pole solves, requiring
symmetric pole systems for the transpose-Jacobian interpretation. Complex poles
use twice the real contribution.
"""
function JTw_batched!(
    cache::JacobianCache{T},
    backend::PoleBackend{T},
    W,
) where {T<:Union{Float64,ComplexF64}}

    scale = pole_sum_scale(T)
    npoles, nt = size(cache.XiR)

    @assert size(W, 1) == size(cache.Q, 1)
    @assert size(W, 2) == nt

    fill!(cache.jtw_local, 0.0)
    fill!(cache.jtw, 0.0)

    mul!(cache.Btw, transpose(cache.Q), W)

    for i in backend.ownership.local_ids
        lf = backend.local_factors[i]
        @assert lf !== nothing

        solver = lf.solver

        copyto!(cache.Xi, cache.Btw)

        MUMPS.associate_rhs!(solver, cache.Xi)
        MUMPS.solve!(solver)

        MUMPS.get_sol!(cache.Xi_vec, solver)
        copyto!(cache.Xi, reshape(cache.Xi_vec, size(cache.Xi)))
        MUMPS.set_job!(solver, 4)

        mul!(cache.zi, cache.Xi, view(cache.XiR, i, :))

        mul!(
            cache.t,
            transpose(cache.G[i]),
            cache.zi,
            one(T),
            zero(T),
        )

        if T === Float64
            @inbounds for p in eachindex(cache.jtw_local)
                cache.jtw_local[p] += scale * cache.t[p]
            end
        else
            @inbounds for p in eachindex(cache.jtw_local)
                cache.jtw_local[p] += scale * real(cache.t[p])
            end
        end
    end

    MPI.Allreduce!(
        cache.jtw_local,
        cache.jtw,
        +,
        backend.comm,
    )

    if backend.rank == 0
        return cache.jtw
    else
        return nothing
    end
end

# ------------------------------------------------------------
# Gauss-Newton state and updates
# ------------------------------------------------------------

"""
    GNState{T}

Store the current model `mod0`, conductivity mass matrix `M`, rank-local and
globally summed pole solutions `S_local` and `S`, matrices `G`,
Jacobian `cache`, and real observation-by-time predictions `u`. Construct with
[`build_gn_state`](@ref) and refresh with [`update_gn_state!`](@ref).
"""
mutable struct GNState{T<:Union{Float64,ComplexF64}}
    mod0
    M::SparseMatrixCSC{Float64,Int}
    S_local::Matrix{T}
    S::Matrix{T}
    G
    cache::MPI_MUMPS_Solver.JacobianCache{T}
    u::Matrix{Float64}
end

"""
    build_gn_state(fem, K, f, Q, mod0, rba, backend::PoleBackend, comm)

Build and return a Gauss–Newton state for the log-conductivity model `mod0`.
Assemble `M` from `exp.(mod0.m)`, factorize the pole systems, solve with source
vector `f`, sum solutions across `comm`, and build active-model sensitivities
and Jacobian buffers. `Q` maps field solutions to observations; `rba.xi` and
the pole-by-time weights `rba.R` must match the backend's pole ordering.

All ranks must call collectively with consistent inputs and a `comm` matching
the backend communicator. Existing backend factors are replaced. Predictions
`u` are stored on every rank, using twice the real reconstruction for complex
poles. MPI must already be initialized.
"""
function build_gn_state(
    fem,
    K,
    f,
    Q,
    mod0,
    rba,
    backend::PoleBackend{T},
    comm,
) where {T<:Union{Float64,ComplexF64}}

    if backend.rank == 0
        @printf("| DOFS: %d\n", size(K, 1))
    end

    M = assemble_M(exp.(mod0.m), fem)

    MPI_MUMPS_Solver.factorize_poles!(backend, K, M)

    S_local = zeros(T, length(f), length(rba.xi))
    S = similar(S_local)

    MPI_MUMPS_Solver.solve_all_local!(S_local, backend, f)
    MPI.Allreduce!(S_local, S, +, comm)

    G = get_G(fem, S, mod0)

    cache = MPI_MUMPS_Solver.JacobianCache(
        backend,
        Q,
        G,
        rba,
    )

    u = pole_sum_scale(T) .* (Q * real_data_product(S, rba.R))

    return GNState{T}(
        mod0,
        M,
        S_local,
        S,
        G,
        cache,
        u,
    )
end

"""
    update_gn_state!(state, fem, K, f, Q, mod_new, rba, backend, comm)

Refresh and return `state` for log-conductivity model `mod_new`. Replace the
mass matrix, backend factorizations, and Jacobian cache; refill
pole solutions and predictions. Input dimensions and pole ordering must remain
compatible with the allocated state.

All ranks must call collectively with consistent inputs, using `comm` matching
`backend.comm`, as for [`build_gn_state`](@ref).
"""
function update_gn_state!(
    state::GNState{T},
    fem,
    K,
    f,
    Q,
    mod_new,
    rba,
    backend::PoleBackend{T},
    comm,
) where {T<:Union{Float64,ComplexF64}}

    state.mod0 = mod_new
    state.M = assemble_M(exp.(mod_new.m), fem)

    MPI_MUMPS_Solver.factorize_poles!(backend, K, state.M)

    fill!(state.S_local, zero(T))
    fill!(state.S, zero(T))

    MPI_MUMPS_Solver.solve_all_local!(state.S_local, backend, f)
    MPI.Allreduce!(state.S_local, state.S, +, comm)

    state.G = get_G(fem, state.S, mod_new)

    state.cache = MPI_MUMPS_Solver.JacobianCache(
        backend,
        Q,
        state.G,
        rba,
    )

    state.u .= pole_sum_scale(T) .* (Q * real_data_product(state.S, rba.R))

    return state
end

"""
    run_gauss_newton!(mod0, modref, state, backend, Q, K, f, fem, rba,
                      d_obs, WTW, Wreg, Wd, WdTWd, λ;
                      gniter, ndata, nreg, cfg, comm, rank,
                      vtu_filename=nothing, make_plots=false)

Run regularized Gauss–Newton inversion with LSQR steps and Armijo backtracking.
`mod0` is the initial log-conductivity parametrization and `modref` the reference
model in active-parameter coordinates. `state` and `backend` must already match
`mod0`; both are refreshed during line search and retain the final accepted model.

`d_obs.transients` and `state.u` are observation-by-time matrices, and
`d_obs.times` contains the time samples. `Wd` supplies elementwise data weights
and `WdTWd` their squares. `Wreg` maps active parameters to `nreg` regularization
residuals, with `WTW = Wreg' * Wreg`; `ndata` is the number of data entries.
`λ` is the initial regularization weight, and `gniter` limits the iterations.
The forward inputs `fem`, `K`, `f`, `Q`, and `rba` follow [`build_gn_state`](@ref).

All ranks must call with consistent inputs and configuration; `comm` and its
zero-based `rank` must match the backend. `cfg["inversion"]` requires `atol`,
`btol`, `alpha_min`, and `lambda_threshold`. Optional settings are `lambda_reduce`
(default `0.5`), `stall_tol_chi2` (`1e-2`), `stall_tol_obj` (`1e-3`), and
`stall_patience` (`2`). LSQR is always used; `solver` and `make_plots` currently
have no effect. Stop on line-search failure, mean squared weighted residual
below one, stalled objective or misfit, or the iteration limit. Rank 0 writes
accepted-model VTU snapshots when `vtu_filename` is supplied.

Return `(model, λ_hist, obj_history, obj_trial_history, chi2_history, u,
times_per_it, iter_hist)`. Histories record regularization weights, objectives
before each attempted step, accepted trial objectives, accepted weighted misfits,
rank-0 iteration durations, and accepted-step LSQR iteration counts, respectively.
`times_per_it` is empty on other ranks, and `u` aliases `state.u`. A failed line
search can leave `obj_history` one entry longer than the accepted-step histories.
"""
function run_gauss_newton!(
    mod0,
    modref,
    state::GNState,
    backend,
    Q,
    K,
    f,
    fem,
    rba,
    d_obs,
    WTW,
    Wreg,
    Wd,
    WdTWd,
    λ;
    gniter,
    ndata,
    nreg,
    cfg,
    comm,
    rank,
    vtu_filename=nothing,
    make_plots=false,
)
    obj_history = Float64[]
    obj_trial_history = Float64[]
    chi2_history = Float64[]
    times_per_it = Float64[]
    iter_hist = Int[]
    λ_hist = Float64[]

    lreduce = get(cfg["inversion"], "lambda_reduce", 0.5)
    ls_solver = get(cfg["inversion"], "solver", "lsqr")

    stall_tol_chi2 = get(cfg["inversion"], "stall_tol_chi2", 1e-2)
    stall_tol_obj = get(cfg["inversion"], "stall_tol_obj", 1e-3)
    stall_patience = get(cfg["inversion"], "stall_patience", 2)
    chi2_stall_count = 0
    obj_stall_count = 0

    atol = cfg["inversion"]["atol"]
    btol = cfg["inversion"]["btol"]

    for iter in 1:gniter
        if rank == 0
            t1 = time()
        end

        r = residual(d_obs.transients, state.u)

        function apply_J(v)
            y_root = MPI_MUMPS_Solver.Jv!(state.cache, backend, v)
            y = zeros(Float64, size(state.cache.Q, 1), length(d_obs.times))

            if rank == 0
                copyto!(vec(y), y_root)
            end

            MPI.Bcast!(y, 0, comm)
            return y
        end

        function apply_Jt(w)
            z_root = MPI_MUMPS_Solver.JTw_batched!(state.cache, backend, w)
            z = zeros(Float64, length(mod0))

            if rank == 0
                copyto!(z, z_root)
            end

            MPI.Bcast!(z, 0, comm)
            return z
        end

        wtwv(v) = WTW * v

        obj =
            0.5 * dot(r, WdTWd .* r) +
            0.5 * λ * dot((modref .- mod0), wtwv(modref .- mod0))

        push!(obj_history, obj)

        g = apply_Jt(WdTWd .* r) +
            λ * wtwv(modref .- mod0)

        A = LinearMap(
            v -> vcat(
                vec(Wd .* apply_J(v)),
                sqrt(λ) .* (Wreg * v),
            ),
            w -> begin
                wd = reshape(@view(w[1:ndata]), size(r))
                wr = @view(w[ndata+1:end])

                apply_Jt(Wd .* wd) +
                sqrt(λ) .* (Wreg' * wr)
            end,
            ndata + nreg,
            length(mod0);
            ismutating=false,
        )

        b = vcat(
            vec(Wd .* r),
            sqrt(λ) .* (Wreg * (modref .- mod0)),
        )

        if rank == 0
            @printf("| Starting LSQR\n")
        end

        dm, hist = lsqr(
            A,
            b;
            atol=atol, # cfg["inversion"]["atol"],
            btol=btol, #cfg["inversion"]["btol"],
            conlim=1e8,
            maxiter=100,
            log=true,
        )

        α = 1.0
        α_min = cfg["inversion"]["alpha_min"]
        c = 1e-4
        ρ = 0.5

        if rank == 0
            @printf(
                "| GN Iteration %d | LSQR iterations: %3d | λ = %e\n",
                iter,
                hist.iters,
                λ,
            )
        end

        descent = dot(g, dm)

        if descent <= 0.0
            if rank == 0
                @printf(
                    "| Warning: non-descent direction (g⋅dm = %e), flipping sign\n",
                    descent,
                )
            end
            dm .= -dm
            descent = -descent
        end

        accepted = false
        mod_trial = mod0
        obj_trial = obj
        u_trial = copy(state.u)

        while α >= α_min
            mod_trial = update_active_model(mod0, α .* dm)

            update_gn_state!(
                state,
                fem,
                K,
                f,
                Q,
                mod_trial,
                rba,
                backend,
                comm,
            )

            u_trial .= state.u
            r_trial = residual(d_obs.transients, u_trial)

            obj_trial =
                0.5 * dot(r_trial, WdTWd .* r_trial) +
                0.5 * λ * dot(
                    (modref .- mod_trial),
                    wtwv(modref .- mod_trial),
                )

            if obj_trial <= obj - c * α * descent
                accepted = true
                break
            end

            if rank == 0
                @printf(
                    "|   backtracking: α = %e rejected, Φ_trial = %e\n",
                    α,
                    obj_trial,
                )
            end

            α *= ρ
        end

        if !accepted
            if rank == 0
                @printf("|   line search failed (α < α_min)\n")
            end

            update_gn_state!(
                state,
                fem,
                K,
                f,
                Q,
                mod0,
                rba,
                backend,
                comm,
            )

            break
        end

        mod0 = mod_trial
        state.u .= u_trial

        weighted_residual = Wd .* residual(d_obs.transients, state.u)
        chi2 = mean(weighted_residual .^ 2)

        prev_obj_trial = isempty(obj_trial_history) ? Inf : obj_trial_history[end]
        prev_chi2 = isempty(chi2_history) ? Inf : chi2_history[end]

        push!(obj_trial_history, obj_trial)
        push!(chi2_history, chi2)
        push!(iter_hist, hist.iters)
        push!(λ_hist, λ)

        if rank == 0
            t2 = time()
            push!(times_per_it, t2 - t1)
            @printf("| Iteration time: %.2f seconds\n", t2 - t1)
        end

        rel_obj_drop =
            isfinite(prev_obj_trial) ?
            (prev_obj_trial - obj_trial) / max(abs(prev_obj_trial), eps()) :
            Inf

        rel_chi2_drop =
            isfinite(prev_chi2) ?
            (prev_chi2 - chi2) / max(abs(prev_chi2), eps()) :
            Inf

        obj_stall_count = rel_obj_drop < stall_tol_obj ? obj_stall_count + 1 : 0
        chi2_stall_count = rel_chi2_drop < stall_tol_chi2 ? chi2_stall_count + 1 : 0

        if rank == 0
            @printf(
                "|  accepted α = %e | Φ_trial = %e | χ² = %e | rel ΔΦ = %e | rel Δχ² = %e\n",
                α,
                obj_trial,
                chi2,
                rel_obj_drop,
                rel_chi2_drop,
            )
        end

        if rank == 0 && vtu_filename !== nothing
            write_vtu_snapshot(
                fem,
                mod0.m,
                vtu_filename;
                time_index=iter,
            )
        end

        if chi2 < 1.0
            if rank == 0
                @printf("| Inversion stopped after %d iterations: χ² < 1.0\n", iter)
            end
            break
        end

        if chi2_stall_count >= stall_patience
            if rank == 0
                @printf("| Inversion stopped after %d iterations: χ² stalled\n", iter)
            end
            break
        end

        if obj_stall_count >= stall_patience
            if rank == 0
                @printf("| Inversion stopped after %d iterations: Φ stalled\n", iter)
            end
            break
        end

        if (obj - obj_trial) / obj < cfg["inversion"]["lambda_threshold"]
            λ *= lreduce
        end
    end

    return mod0, λ_hist, obj_history, obj_trial_history,
        chi2_history, state.u, times_per_it, iter_hist
end

end # module
