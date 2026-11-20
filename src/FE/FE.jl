"""
Finite-element spaces, matrix assembly, and observation operators for jTEM.

Use [`FE_setup`](@ref) to construct an H(curl)-conforming Nédélec problem with
cached element mass matrices. Assembly routines provide source vectors,
curl-curl and conductivity-weighted mass matrices, curl observations, and
Raviart–Thomas regularization. Cell-selection and element-matrix helpers
support active-cell inversion and sensitivity calculations.
"""
module FE

using Gridap
using Gridap.Arrays: array_cache, getindex!
using Gridap.Geometry
using Gridap.FESpaces

using SparseArrays
using LinearAlgebra


"""
    FEMproblem(U, V, Ω, dΩ, n_dofs, n_cells, du, dv,
               cell_mats, l2g, free_local_dofs, free_global_dofs)

Store the finite-element spaces and cached cell data built by [`FE_setup`](@ref).

`U` and `V` are the trial and test spaces, `Ω` is their triangulation, and
`dΩ` is the integration measure. `n_dofs` counts free degrees of freedom and
`n_cells` counts cells. `du` and `dv` are the trial and test bases.

`cell_mats[ci]` is the unweighted element mass matrix for cell `ci`, and
`l2g[ci]` maps its local degrees of freedom to global indices. The paired
vectors `free_local_dofs[ci]` and `free_global_dofs[ci]` retain only free
degrees of freedom, whose global indices are positive. Cell-indexed fields
share the ordering of `Ω`.

The positional constructor stores its arguments directly without validation.
Prefer `FE_setup` to populate consistent spaces, matrices, and index maps.
"""
mutable struct FEMproblem{TU,TV,TΩ,TDΩ,TDU,TDV,TCM,TL2G,TFL,TFG}
    U::TU
    V::TV
    Ω::TΩ
    dΩ::TDΩ
    n_dofs::Int
    n_cells::Int
    du::TDU
    dv::TDV
    cell_mats::TCM
    l2g::TL2G
    free_local_dofs::TFL
    free_global_dofs::TFG
end

"""
    FE_setup(mesh; order=1, precompute_cell_matrices=false)

Construct a [`FEMproblem`](@ref) on a 3D Gridap mesh using a Float64 Nédélec
reference element of the supplied `order` and H(curl) conformity.

The mesh must provide the boundary tags `"dirichlet_edges"` and `"dirichlet"`.
Impose homogeneous tangential Dirichlet conditions on both tags. Integrate
with quadrature degree `2 * (order + 1)` over the mesh triangulation.

Return the trial and test spaces together with their bases, cell and free-DOF
counts, unweighted element mass matrices for `∫ v ⋅ u`, local-to-global
maps, and per-cell lists of free local and global degrees of freedom.
These caches are used by [`get_element_mass_matrix_times_vector`](@ref).

Set `precompute_cell_matrices=true` to evaluate and store each element mass
matrix during setup for reuse across poles and conductivity models. By default
the element mass matrices are evaluated on demand.
"""
function FE_setup(mesh; order=1, precompute_cell_matrices::Bool=false)
    reffe = ReferenceFE(nedelec, Float64, order)
    V = TestFESpace(
        mesh, reffe,
        vector_type=Vector{Float64},
        conformity=:Hcurl,
        dirichlet_tags=["dirichlet_edges", "dirichlet"],
    )
    n_dofs = num_free_dofs(V)

    h(x) = VectorValue(0.0, 0.0, 0.0)
    U = TrialFESpace(V, [h, h])

    degree = 2 * (order + 1)
    Ω = Triangulation(mesh)
    dΩ = Measure(Ω, degree)
    n_cells = num_cells(Ω)

    du = get_trial_fe_basis(U)
    dv = get_fe_basis(V)

    data = collect_cell_matrix(U, V, ∫(dv ⋅ du) * dΩ)
    cell_mats = data[1][1]
    l2g = data[2][1]

    free_local_dofs = Vector{Vector{Int}}(undef, n_cells)
    free_global_dofs = Vector{Vector{Int}}(undef, n_cells)
    for ci in 1:n_cells
        free_local_dofs[ci], free_global_dofs[ci] = get_l2g(ci, l2g)
    end

    fem = FEMproblem(
        U, V, Ω, dΩ, n_dofs, n_cells, du, dv,
        cell_mats, l2g, free_local_dofs, free_global_dofs)
    return precompute_cell_matrices ? materialize_cell_matrices(fem) : fem
end

"""
    materialize_cell_matrices(fem::FEMproblem)

Return a finite-element problem with a stored copy of each unweighted element
mass matrix. The returned problem shares the spaces, quadrature, and DOF
maps with `fem`. Use it with `get_G` to reuse the matrices across poles and
conductivity models on the same mesh.
"""
function materialize_cell_matrices(fem::FEMproblem)
    cache = array_cache(fem.cell_mats)
    # Copy each matrix because getindex! can reuse its working buffer.
    cell_mats = [copy(getindex!(cache, fem.cell_mats, i))
                 for i in eachindex(fem.cell_mats)]

    return FEMproblem(
        fem.U, fem.V, fem.Ω, fem.dΩ, fem.n_dofs, fem.n_cells,
        fem.du, fem.dv, cell_mats, fem.l2g,
        fem.free_local_dofs, fem.free_global_dofs,
    )
end

include("assemble.jl")
include("tensor.jl")


end
