module VIZ

using Gridap: CellField
using Gridap.Visualization: writevtk

"""
    write_vtu_snapshot(fem, m, filename; time_index=nothing)

Write a single ParaView `.vtu` file containing a snapshot of the current model.

The function exports the cell-wise conductivity field

    sigma = exp.(m)

defined on the finite element mesh `fem.Ω`.

# Arguments
- `fem`: Finite element problem (`FEMproblem`) providing mesh and FE space.
- `m`: Model vector defined on cells (typically log-conductivity).
- `filename`: Base filename (without extension).
- `time_index`: Optional index appended to the filename (e.g. iteration or time step).

# Behavior
- If `time_index === nothing`, the file is written as:
  
  `filename.vtu`

- Otherwise, the file is written as:
  
  `filename_\$(time_index).vtu`

# Notes
- The exported field is `sigma = exp.(m)`, consistent with conductivity-based formulations.
- This function writes **only a single snapshot** and does not create a `.pvd` file.
- Typically used inside a Gauss–Newton loop to store model iterates.

# Example
```julia
# inside GN loop
for k in 1:maxiter
    write_vtu_snapshot(fem, m, "output/model_iter"; time_index=k)
end
```
"""
function write_vtu_snapshot(fem, m, filename; time_index=nothing)
    cellfields = Pair{String,Any}[
        "sigma"=>CellField(exp.(m), fem.Ω),
        "log(sigma)"=>CellField(m ./ log(10.0), fem.Ω),
    ]

    if isnothing(time_index)
        writevtk(fem.Ω, filename * ".vtu", cellfields=cellfields)
    else
        writevtk(fem.Ω, filename * "_" * lpad(time_index, 2, "0") * ".vtu", cellfields=cellfields)
    end
    nothing
end

end
