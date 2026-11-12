
#--------------------------------------------------------------------------
# Tensor-times-vector operations for the element mass matrix
#--------------------------------------------------------------------------

"""
    get_l2g(cellid, l2g_map)

Return `(free_local, free_global)` for the cell indexed by `cellid` in a
Gridap local-to-global DOF map. Keep only positive global indices, excluding
constrained degrees of freedom. The paired integer vectors preserve local
ordering: `l2g_map[cellid][free_local[i]] == free_global[i]`.
"""
function get_l2g(cellid, l2g_map)
    dofs = l2g_map[cellid]

    free_local = Int[]
    free_global = Int[]
    sizehint!(free_local, length(dofs))
    sizehint!(free_global, length(dofs))

    for a in eachindex(dofs)
        ga = dofs[a]
        if ga > 0
            push!(free_local, a)
            push!(free_global, ga)
        end
    end

    return free_local, free_global
end

"""
    get_element_mass_matrix_times_vector(v, fem, active) -> SparseMatrixCSC

For each active cell, compute the local action `M_i * v_i` of the cached element
mass matrix on `v` restricted to that cell's free degrees of freedom. Scatter
the result to global free-DOF rows, omitting constrained rows and columns.

The result is returned as a sparse matrix of size `(fem.n_dofs, length(active))`,
where column `j` corresponds to cell `active[j]` in the ordering of `fem.Ω`.
`v` must have length `fem.n_dofs`, and `active` must contain valid cell indices.
An empty active set returns a sparse matrix with zero columns. Neither `v`
nor the cached matrices are modified.
"""
function get_element_mass_matrix_times_vector(
    v::AbstractVector{T},
    fem::FEMproblem,
    active::AbstractVector{<:Integer}) where {T}
    n_dofs = fem.n_dofs
    @assert length(v) == n_dofs

    isempty(active) && return spzeros(eltype(v), n_dofs, 0)

    estimated_nnz = sum(length(fem.free_global_dofs[ci]) for ci in active)

    cell_mats = fem.cell_mats
    free_local_dofs = fem.free_local_dofs
    free_global_dofs = fem.free_global_dofs
    # l2g_map = fem.l2g

    Ti = Int
    Tv = promote_type(T, eltype(cell_mats[first(active)]))

    I = Ti[]
    J = Ti[]
    M = Tv[]

    sizehint!(I, estimated_nnz)
    sizehint!(J, estimated_nnz)
    sizehint!(M, estimated_nnz)

    for (jcol, ci) in enumerate(active)
        cell_mat = cell_mats[ci]
        free_local = free_local_dofs[ci]
        free_global = free_global_dofs[ci]
        isempty(free_local) && continue

        nfree = length(free_local)

        @inbounds for ia in 1:nfree
            a = free_local[ia]
            ga = free_global[ia]

            val = zero(Tv)
            for ib in 1:nfree
                b = free_local[ib]
                gb = free_global[ib]
                val += cell_mat[a, b] * v[gb]
            end

            if !iszero(val)
                push!(I, ga)
                push!(J, jcol)
                push!(M, val)
            end
        end
    end

    return sparse(I, J, M, n_dofs, length(active))
end
