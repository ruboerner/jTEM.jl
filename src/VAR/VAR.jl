"""
Model, observation, and rational-approximation containers used by jTEM.

`parametrization` stores a full cellwise model while exposing its active entries
as an `AbstractVector`. `data` groups observation times, receiver coordinates,
and transients. `RBACoefficients` stores pole locations and reconstruction
coefficients, either supplied directly or loaded from the RBA coefficient files.
"""
module VAR

using jTEM.RBA: get_poles, get_poles_zolo

"""
    parametrization(m::AbstractVector, active::AbstractVector{<:Integer})

Store the full cellwise model vector `m` and its active cell indices `active`.
In inversion workflows, `m` contains log conductivities. Active indices must
be valid indices into `m` and define the ordering of inversion parameters.

The container behaves as a one-dimensional vector of length `length(active)`:
`p[i]` reads `p.m[p.active[i]]`, and `p[i] = value` modifies that entry in the
underlying model. Both input vectors are retained without copying, so these
updates also affect the supplied `m` vector.
"""
struct parametrization{T,TM<:AbstractVector{T},TA<:AbstractVector{<:Integer}} <: AbstractVector{T}
    m::TM
    active::TA
end

Base.IndexStyle(::Type{<:parametrization}) = IndexLinear()
Base.size(p::parametrization) = (length(p.active),)
Base.length(p::parametrization) = length(p.active)
Base.axes(p::parametrization) = (Base.OneTo(length(p.active)),)
Base.getindex(p::parametrization, i::Int) = p.m[p.active[i]]

function Base.setindex!(p::parametrization, val, i::Int)
    p.m[p.active[i]] = val
    return p
end


"""
    data(times::AbstractVector, pts::Vector{Vector{Float64}}, transients::AbstractArray)

Group observation times, receiver coordinate vectors, and transient data.
For the forward and inversion solvers, `transients` is a receiver-by-time
matrix of size `(length(pts), length(times))`, with rows ordered as `pts` and
columns ordered as `times`.

Inputs are stored without copying or checking their dimensional consistency.
"""
struct data{TT<:AbstractVector, TP<:Vector{Vector{Float64}}, TD<:AbstractArray}
    times::TT
    pts::TP
    transients::TD
end

"""
    RBACoefficients(xi, R)
    RBACoefficients(; scaling=1e-3, w=52, m=32, zolo=false)

Store rational-approximation pole locations `xi` and residue coefficients
`R`. Solver workflows use a pole vector and a pole-by-time coefficient matrix,
with matching pole ordering. `length(rba)` returns `length(rba.xi)`.
The positional constructor stores its inputs directly without validation.

The keyword constructor loads coefficients using `get_poles` when `zolo=false`,
or `get_poles_zolo` otherwise. For the default family, `m` must be one of
`24`, `32`, `34`, `36`, `38`, `40`, or `42`, and the selected `rat{m}w{w}.jld2`
file must exist. For the Zolo family, `m` must be one of `16`, `24`, `32`, `36`,
or `48`, and `w` is unused. The default family retains alternating poles and
residue rows; the Zolo family retains all stored entries.

Stored coefficients cover times in `[1e-3, 1]`. A positive `scaling = s`
divides poles and residues by `s`, shifting the time window to `[s * 1e-3, s]`.
The default `scaling=1e-3` therefore gives the window `[1e-6, 1e-3]`.
"""
mutable struct RBACoefficients{TX, TR}
    xi::TX
    R::TR
end

function RBACoefficients(; scaling=1e-3, w=52, m=32, zolo=false)
    
    if isequal(zolo, false)
        xi, R = get_poles(; scaling=scaling, w=w, m=m)
    else
        xi, R = get_poles_zolo(; m=m, scaling=scaling)
    end

    return RBACoefficients(xi, R)
end

Base.length(p::RBACoefficients) = length(p.xi)

end
