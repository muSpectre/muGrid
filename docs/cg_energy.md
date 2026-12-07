# Energy-error stopping test for CG

`conjugate_gradients_energy` stops the preconditioned conjugate gradients on an estimate of the
energy norm of the error, ‖x − x_k‖_A, relative to the energy of the solution, instead of on the
residual. In homogenization this is the error that enters the effective stiffness, so the solve stops
when the quantity of interest is accurate, typically much earlier than a residual test of the same
tolerance. The estimator follows muFFTTO's implementation, with which iterates and iteration counts
agree exactly for the start x₀ = 0. For a warm start the reference energy differs (see below).

## What it computes

CG minimises the energy norm of the error, and its steps are A-orthogonal, so

    ‖x − x_k‖²_A = Σ_{j ≥ k} Δ_j,      Δ_j = α_j (r_j, z_j) = ‖x_{j+1} − x_j‖²_A.

- Truncating the sum after `d` terms gives a **lower** estimate of the error at iteration k, available
  at iteration k + d (Strakoš & Tichý 2002). It costs nothing: α_j and (r_j, z_j) are CG's own scalars.
- The delay `d` is chosen adaptively (Meurant, Papež & Tichý 2021): the estimate for iteration ℓ is
  accepted at iteration k when `S · Δ_k / Σ_{j=ℓ}^{k−1} Δ_j ≤ τ`, with the safety factor S of the paper
  (`findS` in muFFTTO) and τ = 0.25. The rule aims at an estimate of at least 1 − τ times the true
  squared error. That is a heuristic; only "never above the true error" is certain.
  `d_min` is a lower limit on the delay.
- Stop when `estimate < rtol² · E`, where E is the squared energy norm ‖x‖²_A of the solution x of
  A x = b, for any start vector. With r₀ = b − A x₀ = A (x − x₀),

      ‖x‖²_A = (x₀, A x₀) + 2 (x₀, r₀) + ‖x − x₀‖²_A,

  and the last term is the sum Σ_{j ≥ 0} Δ_j the estimator accumulates anyway. E is this expression
  with the sum as far as it is known: a lower estimate of ‖x‖²_A that grows towards it, so the test is
  never looser than stated. The product A x₀ is needed for r₀ anyway; the cost is two dot products at
  the start.
  - cold start (x₀ = 0): both dot products vanish and E = Σ_{j ≥ 0} Δ_j, as in muFFTTO.
  - warm start: muFFTTO's `energy_stop_kwargs` takes E = (x₀, A x₀) instead. That is the energy of the
    start vector, not of the solution. With x₀ = 100 x the solve stopped at a true relative error of
    3.7e-5 for rtol 1e-6, and with a start vector of negligible energy it ran to an error of 1e-14.
  - Round-off: the first two terms cancel against the third when ‖x₀‖_A ≫ ‖x‖_A, which leaves E with
    a relative error of about ε ‖x₀‖²_A / ‖x‖²_A (ε: round-off of the working precision). Start from
    zero rather than from a vector many orders of magnitude too large.
  - b = 0 with x₀ ≠ 0: the solution has no energy, a relative tolerance cannot be met and the solve
    ends with `ConvergenceError` at `maxiter`.

## API

Two pieces in `muGrid/Solvers.py`:

```python
class EnergyErrorEstimate:
    """Adaptive-delay lower estimate of the squared energy error of CG. Scalars only."""
    def __init__(self, tau=0.25, d_min=0): ...
    def update(self, alpha, rz): ...   # call once per iteration with α_k and (r_k, z_k)
    error_sq                            # latest accepted estimate of ‖x − x_ℓ‖²_A, or None
    iteration                           # the ℓ it belongs to
    initial_error_sq                    # Σ_j Δ_j, the estimate of ‖x − x₀‖²_A

def conjugate_gradients_energy(comm, fc, b, x, hessp, prec=None, rtol=1e-6, d_min=0,
                               tau=0.25, maxiter=1000, callback=None, timer=None,
                               verify=False):
    """PCG, stopped when the estimated energy error is below rtol · ‖x‖_A. Returns x."""
```

- Same calling convention as `conjugate_gradients`: fields, `hessp(x, y)`, `prec(r, z)`, work fields
  from `_WorkFields`, dtype taken from `b`, `ConvergenceError` at `maxiter` or for a non-positive
  `pᵀAp` or `rᵀz`. A negative start energy `(x₀, A x₀)` raises as well: it shows an indefinite
  operator that the curvature along the search directions may not reveal before the solve stops.
- `callback(iteration, state)` gets `x, r, p, z, rz` and the new entries `energy_error_sq` (the
  estimate or None), `energy_error_iteration` (the iterate it belongs to, numbered like `iteration`
  also after a restart from the true residual) and `energy_sq` (the squared energy it is compared
  with).

**Why a separate function and not an argument of `conjugate_gradients`.** The residual test is woven
into that loop: `|r|²` is fused into the residual update, and convergence is confirmed on the true
residual `b − Ax` with a restart if it fails. The energy test needs none of that, and it needs the
start energy and different callback entries. An argument `criterion="energy"` would branch in four
places of one loop. Two short loops that share the helpers (`_WorkFields`, the guards) are easier to
read. The estimator is its own class, so it is tested alone and can later serve
`conjugate_gradients_pipelined` or a residual-stopped solve that only wants to report the error.

Alternatives considered:
- `conjugate_gradients(..., criterion="energy")`: one entry point, but a cluttered loop (above).
- a stopping-criterion object passed to `conjugate_gradients`: the most general, but the object would
  have to dictate which reductions the loop performs. Too much machinery for two criteria.

## Cost per solve, compared with `conjugate_gradients`

- One operator product less: no true-residual check at the end.
- One reduction less per iteration: `|r|²` is not computed. Each iteration has two reductions,
  `pᵀAp` and `rᵀz`.
- No `bᵀb`; two extra dot products, `(x₀, A x₀)` and `(x₀, r₀)`, at the start.
- No temporaries: `linalg.copy / axpy / axpby / vecdot` on the work fields (3 without, 4 with a
  preconditioner).

Apart from the dot product `(x₀, r₀)`, this is the operation count of muFFTTO's reference
implementation `cg_energy.py`.

## Details that follow the reference

- The scalar arithmetic of the estimator (order of the sums, `findS`) is kept as in muFFTTO, so the
  iteration counts are identical and not only close.
- The estimator works on Python floats, identical on every rank, so MPI needs no further reductions.
- Differences in behaviour, all on the side of muGrid's conventions: `maxiter` raises
  `ConvergenceError` (the reference returns silently), and non-finite scalars raise.
- Difference in the stopping test: for a warm start the tolerance is relative to the energy of the
  solution, not of the start vector (above). Iteration counts of warm starts therefore differ from
  the reference unless the start vector has the energy of the solution.
- float32: the scalars are accumulated in double. Past the attainable accuracy of float32 the
  recursive scalars no longer describe the true error. With `verify=True` (default: off, see
  Limitations) the solve is checked before it returns: when the estimate meets the tolerance, the
  true residual is computed. If its `r^T M r` is what the recursive residuals led to expect, the solve
  returns (one operator product more, same result). Otherwise CG restarts from the true residual
  with a fresh estimate, whose first value is an estimate of the error at the restart; the solve
  returns if that meets the tolerance, carries on if not, and raises `ConvergenceError` when the
  verified error does not decrease from one check to the next. `rtol` below
  `FLOAT32_ENERGY_RTOL_FLOOR` (1e-5) gives a `RuntimeWarning`. This floor is separate from
  `FLOAT32_RTOL_FLOOR` (1e-6) of the residual-based solvers.

## Details of the implementation

- The reference keeps a counter `delay` next to the index of the iterate being estimated. It is
  equivalent to requiring at least two steps in the denominator of the rule, which is how the muGrid
  code states it. The test `test_estimator_accepts_as_the_reference` checks the equivalence bit for
  bit on four kinds of step sequences.
- The start test is `rᵀz = 0` (the reference reduces `rᵀr` for it), which saves one reduction.
- If `rᵀz` becomes exactly zero during the iteration, the residual vanished and the solve ends.
  With `verify` this exit goes through the check against the true residual like any other.
- `rᵀz = 0` shows `r = 0` only for a positive definite preconditioner. On these exits, and only
  there, `|r|²` is reduced as well; if it is not zero the solve raises `ConvergenceError`, as
  `conjugate_gradients` does for `rᵀz ≤ 0` with a residual above its tolerance.

## Validation and speed

**Against muFFTTO** (heterogeneous scalar problem, 24³, contrast 1e4, energy rtol 1e-6). Iterations of
muGrid / `cg_energy.py` / `conjugate_gradients_mugrid_experimental`:

| preconditioner | start | `d_min` 0 | `d_min` 10 |
|---|---|---|---|
| none | cold | 424 / 424 / 424 | 424 / 424 / 424 |
| none | warm | 375 / 375 / 375 | 375 / 375 / 375 |
| Jacobi | cold | 187 / 187 / 187 | 187 / 187 / 187 |
| Jacobi | warm | 163 / 163 / 163 | 164 / 164 / 164 |

The warm rows were measured with the reference energy (x₀, A x₀) of muFFTTO, before the tolerance
was made relative to the energy of the solution; they have not been measured again and no longer
describe the present stopping test. The cold rows are unaffected: a cold start gives bitwise the
same iterates and scalars as before.

At the time of the measurement the
solution was bitwise equal to that of `cg_energy.py` in all eight cases. It differed from the
experimental solver's by 1e-15 with Jacobi and up to 1.5e-7 without (that solver uses numpy
arithmetic for its updates; the unpreconditioned runs take about 400 iterations at contrast 1e4).

**Tests** (`tests/python_cg_energy_tests.py`):
- the estimator equals the reference bookkeeping bit for bit;
- the estimate never exceeds the true energy error; on a well-conditioned system it is at least half
  of it;
- iterates, iteration counts and estimates equal a dense reference CG, cold and warm, with and
  without Jacobi, `d_min` 0 and 10; one operator and one preconditioner product per iteration plus
  one each at the start;
- the true energy error of the result, from a direct solve, is between 0.01 and 1.5 · rtol · ‖x‖_A
  for the starts x₀ = 0, 100 x, a vector of negligible energy, a perturbed solution and a vector
  A-orthogonal to the solution;
- float32: a warning below `FLOAT32_ENERGY_RTOL_FLOOR` and none at it; at the floor the true error
  meets the tolerance for the condition number 1e2;
- float32 check: one product and a bitwise identical result where nothing drifted; a restart that
  returns after a few more products (condition 1e6, rtol 1e-3); at the floor with condition 1e6
  the unchecked solve is more than 10 times over the tolerance and the checked one raises, as it
  does beyond the attainable accuracy (condition 1e4 from the floor down); the exit on a vanished
  recursive residual is checked as well; both precisions are unchecked by default; on a grid (1,
  2 and 4 ranks, CPU and GPU) the checked solve returns the solution;
- 1, 2 and 4 MPI ranks, CPU and GPU: the same iteration count as a serial numpy solve of the whole
  grid in float64; within 2 iterations in float32 (rtol 1e-4);
- error paths: `maxiter` (also 0), indefinite operator (through the curvature and through the start
  energy), indefinite preconditioner (also `rᵀz = 0` for a nonzero residual), bad parameters.

**Speed** (GPU, 128³ scalar screened Poisson, Jacobi, best of 3):

| | products | time s | ms per product |
|---|---|---|---|
| muGrid, float64 | 234 | 0.531 | 2.27 |
| `cg_energy.py`, float64 | 234 | 0.616 | 2.63 |
| muGrid, float32 | 153 | 0.211 | 1.380 |
| `cg_energy.py`, float32 | 153 | 0.212 | 1.383 |

Same products and reductions per iteration as `cg_energy.py`, and one reduction less at the start.

## Limitations

- **Soft modes that CG has not found yet.** The estimate and the reference energy E are both sums
  of the steps taken so far. If CG first converges on the stiff part of the spectrum and stagnates
  before it finds a few soft modes, both miss the energy of those modes, the rule sees a converged
  sum and the solve stops far above the tolerance, without a warning. `verify=True` does not catch
  this, because it rests on the same estimate. The cases at risk are a weak preconditioner (none,
  Jacobi) together with a high contrast: soft layers, cracks, nearly detached parts.
  - Measured on a dense system (n = 300, eigenvalues between 1 and 10 and three around 1e-6, x₀ = 0,
    rtol 1e-2; the problem of `test_soft_modes_need_a_minimal_delay`): iterations and true error
    over tolerance.

    | | iterations | error / tolerance |
    |---|---|---|
    | `d_min` 0 (default) | 15 | 84 |
    | `d_min` 0, `verify=True` | 25 | 70 |
    | `d_min` 10 | 80 | < 0.01 |
    | `d_min` 50 | 97 | < 0.01 |
    | `conjugate_gradients`, residual rtol 1e-2 | 53 | 0.8 |

  - On fused 2D elasticity (16², a stiff slab between two soft layers, contrast 1e6, Jacobi, rtol
    1e-2) the default stopped 46 times above the tolerance after 15 iterations and `d_min` 10 after
    23; `d_min` 50 met it after 135. With the heterogeneous multigrid as preconditioner the same
    materials met the tolerance in all 48 runs tried (rtol 1e-2 to 1e-6, cold and warm).
  - What to do: use a preconditioner that resolves the soft modes (the multigrid), or set `d_min`
    to more iterations than CG stagnates for, or use the residual test.
- `conjugate_gradients_pipelined` has no energy test. `EnergyErrorEstimate` could be fed there too.
- The check against the true residual (`verify=True`) is off by default, in both precisions. It
  is no certificate, because it rests on a lower estimate of the error like the stopping test,
  and in float32 it raises close to the attainable accuracy also where the unchecked result meets
  the tolerance.
  Measured on dense float32 systems (n = 200, eigenvalues spread logarithmically, x₀ = 0, the
  problem of the tests, operator product in float32): true relative energy error of the result and
  operator products, without and with the check.

  | condition number | rtol | error, unchecked | error, checked | products, unchecked | products, checked |
  |---|---|---|---|---|---|
  | 1e2 | 1e-4 | 2.8e-5 | 2.8e-5 | 52 | 53 |
  | 1e2 | 1e-5 | 2.9e-6 | 2.9e-6 | 63 | 64 |
  | 1e2 | 1e-6 | 9.1e-7 | raises (9.2e-7) | 74 | 100 |
  | 1e4 | 1e-4 | 3.8e-5 | 3.8e-5 | 423 | 424 |
  | 1e4 | 1e-5 | 1.3e-5 | raises (5.4e-5) | 514 | 735 |
  | 1e4 | 1e-6 | 1.6e-5 | raises (4.8e-5) | 599 | 919 |
  | 1e6 | 1e-3 | 5.2e-4 | 4.8e-4 | 2796 | 2800 |
  | 1e6 | 1e-4 | 3.8e-4 | raises (3.5e-3) | 3645 | 5267 |
  | 1e6 | 1e-5 | 7.4e-4 | raises (3.3e-3) | 4251 | 9137 |
  | 1e6 | 1e-6 | 7.9e-4 | raises (4.0e-3) | 4981 | 24911 |

  Below the attainable accuracy the checked solve may take several rounds before it raises (last
  row); a `RuntimeWarning` is issued below `FLOAT32_ENERGY_RTOL_FLOOR` = 1e-5. A restarted
  iteration drifts as the first one did, so the iterate left with the exception is no better than
  the unchecked result (in brackets; about 4 times further from the solution), and the check also
  raises where the unchecked result is within the tolerance (first group, last row). The outcome
  close to the attainable accuracy depends on the order in which the operator sums: at condition
  1e3 and rtol 1e-5 the checked solve returned for two of five summation orders and raised for
  three, with an unchecked error of half the tolerance in all five.

  The level of stagnation grows with the condition number; at 1e4 it is already at the floor. A
  check would need the true residual, i.e. the operator product this solver saves, and the residual
  bounds the energy error only up to the conditioning.
