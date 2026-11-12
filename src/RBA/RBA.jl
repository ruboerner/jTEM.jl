
module RBA

using JLD2

"""
    get_poles(; scaling=1e-3, w=52, m=32)

Load rational-approximation poles and residues from `rat{m}w{w}.jld2` in
the module's source directory.

`m` selects the stored approximation and must be one of `24`, `32`, `34`,
`36`, `38`, `40`, or `42`. `w` selects the coefficient-file variant; the
corresponding file must exist.

The stored poles and residues correspond to times in `[1e-3, 1]`. A positive
`scaling = s` maps this window to `[s * 1e-3, s]`, dividing both poles and
residues by `s`. Thus, the default `scaling=1e-3` shifts the time window to
`[1e-6, 1e-3]`, while `scaling=1` preserves the original window. Smaller
scaling factors move the approximation to earlier times.

Return `(xi, res)`, retaining only odd-indexed poles and the corresponding
rows of the residue matrix (`1:2:end`). The remaining residue columns keep
their stored ordering. For conjugate-pair reconstruction, these retained
contributions are combined as twice the real part of their sum.
"""
function get_poles(; scaling=1e-3, w=52, m=32)
    @assert m in [24, 32, 34, 36, 38, 40, 42] "m must be either 24, 32, 34, 36, 38, 40, or 42"
    fn = joinpath(@__DIR__, "rat" * string(m) * "w" * string(w) * ".jld2")

    ratw = load(fn)
    res = ratw["res"]
    xi = ratw["xi"]

    res = res[1:2:end, :]
    xi = xi[1:2:end]

    # Rescaling
    scl = scaling
    xi ./= scl
    res ./= scl

    return xi, res
end

"""
    get_poles_zolo(; m=32, scaling=1e-3)

Load poles and residues from `zolo{m}.jld2` in the module's source directory.

`m` selects the stored approximation and must be one of `16`, `24`, `32`,
`36`, or `48`.

The stored poles and residues correspond to times in `[1e-3, 1]`. A positive
`scaling = s` maps this window to `[s * 1e-3, s]`, dividing both poles and
residues by `s`. Thus, the default `scaling=1e-3` shifts the time window to
`[1e-6, 1e-3]`, while `scaling=1` preserves the original window. Smaller
scaling factors move the approximation to earlier times.

Return `(xi, res)`, with the stored poles flattened to a vector and the
residue array retaining its stored shape. All poles and residues are kept;
no alternating-entry selection is performed.
"""
function get_poles_zolo(; m=32, scaling=1e-3)
    @assert m in [16, 24, 32, 36, 48] "m must be either 16, 24, 32, 36, or 48"
    fn = joinpath(@__DIR__, "zolo" * string(m) * ".jld2")
    zolo = load(fn)
    xi = zolo["xi"][:]
    res = zolo["res"]
    return xi ./ scaling, res ./ scaling
end

end
