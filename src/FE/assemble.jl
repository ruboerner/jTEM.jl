#--------------------------------------------------------------------------
# Matrix assembly
#--------------------------------------------------------------------------

"""
    assemble_rhs(fem, mesh; degree=2)

Assemble the right-hand-side vector for a four-segment source loop in 3D.

`fem.V` is the test finite-element space, and `mesh` must contain the tagged
one-dimensional entities `"source_1"` through `"source_4"`. Their unit source
directions are respectively +x, -y, -x, and +y. The keyword `degree` sets the
quadrature degree used by the corresponding `DiracDelta{1}` functionals.

Return the load vector assembled in `fem.V` from the sum of the four source
functionals applied to the test field.
"""
function assemble_rhs(fem, mesh; degree=2)
    δ₁ = DiracDelta{1}(mesh, degree, tags="source_1")
    δ₂ = DiracDelta{1}(mesh, degree, tags="source_2")
    δ₃ = DiracDelta{1}(mesh, degree, tags="source_3")
    δ₄ = DiracDelta{1}(mesh, degree, tags="source_4")
    f_1(x) = VectorValue(1.0, 0.0, 0.0)
    f_2(x) = VectorValue(0.0, -1.0, 0.0)
    f_3(x) = VectorValue(-1.0, 0.0, 0.0)
    f_4(x) = VectorValue(0.0, 1.0, 0.0)
    l(v) = (δ₁(f_1 ⋅ v)
            + δ₂(f_2 ⋅ v)
            + δ₃(f_3 ⋅ v)
            + δ₄(f_4 ⋅ v))
    f = assemble_vector(l, fem.V)
    return f
end


"""
    assemble_curl_curl(fem)

Assemble the curl-curl matrix with vacuum permeability `μ₀ = 4π × 10⁻⁷`.

Use the trial space `fem.U`, test space `fem.V`, and integration measure
`fem.dΩ` to assemble the bilinear form `∫ curl(v) ⋅ curl(u) / μ₀`.
Return the assembled matrix.
"""
function assemble_curl_curl(fem)
    mu0 = pi * 4e-7
    k(u, v) = ∫(curl(v) ⋅ curl(u) / mu0) * fem.dΩ
    K = assemble_matrix(k, fem.U, fem.V)
    return K
end

"""
    assemble_M(m::Vector{Float64}, fem::FEMproblem; return_cellfield=false)

Assemble the weighted mass matrix for the cellwise coefficients `m` on `fem.Ω`.

Entries of `m` must follow the cell ordering of `fem.Ω`. Assemble the bilinear
form `∫ (cf * v) ⋅ u` using `fem.U`, `fem.V`, and `fem.dΩ`, where
`cf = CellField(m, fem.Ω)`.

Return the matrix, or `(matrix, cf)` when `return_cellfield=true`.
"""
function assemble_M(m::Vector{Float64}, fem::FEMproblem; return_cellfield=false)
    cf = CellField(m, fem.Ω)
    if return_cellfield
        return assemble_matrix((u, v) -> ∫((cf * v) ⋅ u) * fem.dΩ, fem.U, fem.V), cf
    else
        return assemble_matrix((u, v) -> ∫((cf * v) ⋅ u) * fem.dΩ, fem.U, fem.V)
    end
end

#--------------------------------------------------------------------------
# Observation operators
#--------------------------------------------------------------------------

"""
    getQcurl(fem, model, points::Vector{Vector{Float64}}; comp="z")

Assemble a sparse observation matrix that evaluates a component of the curl
of a finite-element field at the supplied 3D `points` in `model`.

Each point contains its x, y, and z coordinates. Set `comp` to `"x"`, `"y"`,
or `"z"` to select the curl component. Rows correspond to points and columns
to free degrees of freedom in `fem.V`; the matrix has size
`(length(points), num_free_dofs(fem.V))`.
"""
function getQcurl(fem, model, points::Vector{Vector{Float64}}; comp="z")
    n_obs = length(points)
    Q = zeros(n_obs, num_free_dofs(fem.V))

    ex = VectorValue(1.0, 0.0, 0.0)
    ey = VectorValue(0.0, 1.0, 0.0)
    ez = VectorValue(0.0, 0.0, 1.0)

    if comp == "x"
        dir = ex
    elseif comp == "y"
        dir = ey
    elseif comp == "z"
        dir = ez
    end

    for i in 1:n_obs
        δ = DiracDelta(model, Gridap.Point(points[i][1], points[i][2], points[i][3]))
        ll(v) = δ(dir ⋅ curl(v))

        Q[i, :] = assemble_vector(ll, fem.V)
    end
    return sparse(Q)
end

#--------------------------------------------------------------------------
# RT0 assembly for regularization
#--------------------------------------------------------------------------

"""
    find_active_tets_indices(Ω)

Return the indices of cells in `Ω` whose mean vertex z coordinate is strictly
positive. For tetrahedra, this is the centroid z coordinate. Cells centered
on `z = 0` are excluded; indices follow the cell ordering of `Ω`.
"""
function find_active_tets_indices(Ω)
    coords = get_cell_coordinates(Ω)
    indices = findall(v -> mean(p -> p[3], v) > 0, coords)
    return indices
end

"""
    find_active_tets_indices_inner(Ω; x=[-100.0, 100.0],
                                  y=[-100.0, 100.0], z=[1.0, 100.0])

Return the indices of cells whose mean vertex coordinates lie strictly
inside the axis-aligned box defined by the two-entry bounds `x`, `y`, and `z`.
For tetrahedra, these coordinates are the cell centroids. A centroid on any
box boundary is excluded, even if part of the cell lies inside the box.
Indices follow the cell ordering of `Ω`.
"""
function find_active_tets_indices_inner(Ω;
    x=[-100.0, 100.0],
    y=[-100.0, 100.0],
    z=[1.0, 100.0],
)
    coords = get_cell_coordinates(Ω)
    indices = findall(v ->
            (x[1] < mean(p -> p[1], v) < x[2]) &&
                (y[1] < mean(p -> p[2], v) < y[2]) &&
                (z[1] < mean(p -> p[3], v) < z[2]),
        coords)
    return indices
end

"""
    get_matrices_RT0(model)

Assemble the lowest-order Raviart–Thomas mass matrix and its coupling to
cellwise constant scalar functions on `model`.

Construct the scalar L2 space `V0` and the H(div)-conforming Raviart–Thomas
space `VR`, with Dirichlet conditions on the mesh tag `"dirichlet"`. Use
quadrature degree 2 on the triangulation `Ω` with measure `dΩ`.

Return `(M, D, (V0, VR, Ω, dΩ))`, where `M` represents `∫ u ⋅ v` on `VR`
and `D` represents `∫ (∇ ⋅ v) * u` with scalar trial functions in `V0`
and vector test functions in `VR`. Thus, rows of `D` correspond to `VR`
degrees of freedom and columns to `V0` degrees of freedom.
"""
function get_matrices_RT0(model)
    degree = 0
    cell_reffe = ReferenceFE(lagrangian, Float64, degree)
    V0 = FESpace(model, cell_reffe, conformity=:L2)

    rt_reffe = ReferenceFE(raviart_thomas, Float64, degree) # vector_type=Vector{Float64}, 0)
    VR = FESpace(model, rt_reffe, conformity=:HDiv, dirichlet_tags="dirichlet")

    Ω = Triangulation(model)
    dΩ = Measure(Ω, 2)

    m(u, v) = ∫(u ⋅ v)dΩ
    d(u, v) = ∫((∇ ⋅ v) ⋅ u)dΩ

    M = assemble_matrix(m, VR, VR)

    D = assemble_matrix(d, V0, VR)

    return M, D, (V0, VR, Ω, dΩ)
end

"""
    lumped_inverse_frobenius_sparse(M::SparseMatrixCSC)

Return `(Diagonal(d), d)`, a diagonal approximation to the inverse of a real
square sparse matrix `M`. Each entry is
`d[i] = M[i, i] / sum(abs2, M[i, :])`, minimizing the Frobenius norm of
`Diagonal(d) * M - I` over real diagonal matrices.

Throw an `ArgumentError` if `M` is not square or any row has zero norm.
Use a floating-point element type to represent the computed ratios.
"""
function lumped_inverse_frobenius_sparse(M::SparseMatrixCSC)
    n, m = size(M)
    n == m || throw(ArgumentError("Matrix must be square"))

    rowsq = zeros(eltype(M), n)

    # Accumulate row-wise sum of squares from CSC storage
    @inbounds for col in 1:m
        for p in nzrange(M, col)
            row = rowvals(M)[p]
            val = nonzeros(M)[p]
            rowsq[row] += abs2(val)
        end
    end

    diagM = diag(M)
    d = similar(diagM)

    @inbounds for i in 1:n
        if rowsq[i] == 0
            throw(ArgumentError("Row $i has zero norm; cannot form diagonal approximation"))
        end
        d[i] = diagM[i] / rowsq[i]
    end

    return Diagonal(d), d
end

"""
    get_Wm(mesh, active)

Assemble the regularization matrix restricted to the active cells of `mesh`.

`active` selects columns of the cellwise constant space returned by
[`get_matrices_RT0`](@ref). Form `WTW = Dactive' * M0 * Dactive`, where
`M0` is the Frobenius-optimal diagonal approximation to the inverse of the
Raviart–Thomas mass matrix.

Return `(WTW, W)`, with `W = sparse(cholesky(Symmetric(WTW)))`. The restricted
matrix must be positive definite for the Cholesky factorization to succeed.
"""
function get_Wm(mesh, active)
    M0_f, D0 = get_matrices_RT0(mesh)
    M0, _ = lumped_inverse_frobenius_sparse(M0_f)
    WTW = D0[:, active]' * M0 * D0[:, active]
    # W = sparse(Matrix(cholesky(Symmetric(WTW)).U))
    Freg = cholesky(Symmetric(WTW))
    W = sparse(Freg)
    return WTW, W
end
