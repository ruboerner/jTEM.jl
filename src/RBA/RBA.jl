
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
    get_new_poles(; m=32, w=52, scaling=1e-3, ndec=3)

Load rational-approximation poles and residues from `poles/rat_d{ndec}_m{m}_w{w}.jld2`,
with `m` padded to two digits. Select an available combination of total pole
count `m`, weight `w`, and number of decades `ndec`.

Return `(xi, res)` as a pole vector and a pole-by-time residue matrix. The
files already contain one pole per conjugate pair and its corresponding
residue row. A positive `scaling = s` divides both arrays by `s` and maps the
stored time window `[10^(-ndec), 1]` to `[s * 10^(-ndec), s]`.
"""
function get_new_poles(; m=32, w=52, scaling=1e-3, ndec=3)
    scaling isa Real && isfinite(scaling) && scaling > 0 ||
        throw(ArgumentError("scaling must be a positive finite real number"))

    pole_count = lpad(string(m), 2, '0')
    filename = "rat_d$(ndec)_m$(pole_count)_w$(w).jld2"
    path = joinpath(@__DIR__, "poles", filename)
    isfile(path) || throw(ArgumentError("No RBA coefficient file found for $filename"))

    coefficients = load(path)
    return coefficients["xi"] ./ scaling, coefficients["res"] ./ scaling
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
