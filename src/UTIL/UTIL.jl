"""
Utilities for loading transient data, constructing error and conductivity
models, updating active parameters, and forming sensitivity right-hand sides.
"""
module UTIL

using Random
using SparseArrays
using LinearAlgebra: ⋅
using JLD2: load

using Gridap: CellField, Measure, ReferenceFE, lagrangian, ∫
using Gridap.CellData: get_cell_quadrature, get_data
using Gridap.FESpaces: FEFunction, TestFESpace, assemble_matrix

using ..VAR: parametrization
using ..FE: get_element_mass_matrix_times_vector

"""
    get_data_from_jld2(file="")

Load observation times, receiver coordinates, and transient data from a JLD2
file. A nonempty filename is required. The file must contain `"times"`,
`"transients"`, and either `"pts"` or `"poi"` for receiver coordinates;
`"pts"` takes precedence when both coordinate keys exist.

Return `(times, pts, d)`. For stored transients consisting of one time-series
vector per receiver, `d` is a dense receiver-by-time matrix formed as
`Array(hcat(transients...)')`. This uses an adjoint, so complex values are
conjugated. Times and coordinates retain their loaded representations.
"""
function get_data_from_jld2(file="")
    @assert file != "" "Must provide a filename"
    data = load(file)
    times = data["times"]

    pts_key = haskey(data, "pts") ? "pts" :
              haskey(data, "poi") ? "poi" :
              error("JLD2 file must contain either key \"pts\" or \"poi\"")

    pts = data[pts_key]
    transients = data["transients"]
    d = Array(hcat(transients...)')
    return times, pts, d
end

"""
    get_error_model(; eps_r=0.01, eps_a=1e-8)

Return `(error_model, noise, error_weighting)` closures for a relative-plus-absolute
data error model. For a scalar datum `v`, the standard deviation is
`error_model(v) = abs(v) * eps_r + eps_a`, and its reciprocal is
`error_weighting(v)`. Choose parameters that give a positive standard deviation.
`noise(v)` scales a standard-normal draw by this standard deviation.

Broadcast the closures over data arrays, for example `noise.(data)` and
`error_weighting.(data)`. Each call to `get_error_model` creates a private
`MersenneTwister(42)` generator: successive noise calls advance its state,
while constructing new closures restarts the reproducible sequence.
"""
function get_error_model(; eps_r=0.01, eps_a=1e-8)
    rng = MersenneTwister(42)
    error_model(v) = abs(v) * eps_r + eps_a
    noise(v) = error_model(v) .* randn(rng, size(v))
    error_weighting(v) = 1 / error_model(v)
    return error_model, noise, error_weighting
end

"""
    update_active_model(mod::parametrization, dm::AbstractVector, α::Real=1)

Return a new parametrization with `α .* dm` added to the active entries of
`mod.m`. `dm` must match `mod.active` in length and ordering; entries outside
the active set remain unchanged.

Copy the model values without modifying `mod`, and reuse its `active` index
vector. For log-conductivity models, increments are applied in log space.
"""
function update_active_model(mod::parametrization, dm::AbstractVector, α::Real=1)
    mnew = copy(mod.m)
    mnew[mod.active] .+= α .* dm
    return parametrization(mnew, mod.active)
end

"""
    make_model(fem, active; air=1e-8, halfspace=1e-2)

Create a cellwise log-conductivity vector of length `fem.n_cells`. Initialize
all cells to `log(air)`, then set the cells indexed by `active` to
`log(halfspace)`. Both conductivity values must be positive.

Return the full model vector in finite-element cell order.
"""
function make_model(fem, active; air=1e-8, halfspace=1e-2)
    m = log(air) .* ones(fem.n_cells)
    m[active] .= log(halfspace)
    return m
end

"""
    get_G(fem, S, m::parametrization)

Build sensitivity right-hand-side matrices for the pole solutions in the
columns of `S`. Each solution has length `fem.n_dofs`, and `m.m` contains
cellwise log conductivities with active cell indices `m.active`.

Return a vector of sparse matrices, one per column of `S`, each of size
`(fem.n_dofs, length(m.active))`. Column `j` of matrix `G[i]` is the active
cell's element mass-matrix action on `S[:, i]`, scaled by
`exp(m.m[m.active[j]])` to differentiate with respect to log conductivity.
Pole factors and reconstruction weights are applied separately by the solver.
"""
function get_G(fem, S, m::parametrization)
    D = spdiagm(exp.(m.m[m.active]))
    G = [get_element_mass_matrix_times_vector(u, fem, m.active) * D
         for u in eachcol(S)]
    return G
end

"""
    get_B(fem, S, m::parametrization)

Assemble the log-conductivity sensitivity matrices for the pole solutions in
the columns of `S` using the weak form on the active cells. The scalar
perturbation space has one degree of freedom per active cell.

Return a vector of sparse `ComplexF64` matrices, one per pole, with size
`(fem.n_dofs, length(m.active))` and columns ordered by `m.active`.
The real and imaginary parts are assembled separately. The matrices represent
the same sensitivity right-hand sides as [`get_G`](@ref).
"""
function get_B(fem, S, m::parametrization)
    active = unique(m.active)
    Ωactive = view(fem.Ω, active)
    reffe_m = ReferenceFE(lagrangian, Float64, 0)
    Qh = TestFESpace(Ωactive, reffe_m; conformity=:L2)
    quadrature = get_data(get_cell_quadrature(fem.dΩ))
    dΩactive = Measure(Ωactive, view(quadrature, active))
    σ = CellField(exp.(m.m), fem.Ω)

    B = Vector{SparseMatrixCSC{ComplexF64,Int}}(undef, size(S, 2))
    for (pole, solution) in enumerate(eachcol(S))
        gr = FEFunction(fem.U, real.(solution))
        gi = FEFunction(fem.U, imag.(solution))

        br(δm, w) = ∫(σ * δm * (gr ⋅ w)) * dΩactive
        bi(δm, w) = ∫(σ * δm * (gi ⋅ w)) * dΩactive

        Br = assemble_matrix(br, Qh, fem.V)
        Bi = assemble_matrix(bi, Qh, fem.V)
        B[pole] = complex.(Br, Bi)
    end
    if length(active) != length(m.active)
        columns = Int.(indexin(m.active, active))
        return [matrix[:, columns] for matrix in B]
    end
    return B
end

"""
    residual(d, u)

Return the observed-minus-predicted residual `d .- u`, using Julia's broadcast
rules for compatible input shapes. Neither input is modified.
"""
residual(d, u) = d .- u

end
