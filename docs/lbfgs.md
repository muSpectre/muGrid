# L-BFGS in the free subspace on fields

`muGrid.Optimize.l_bfgs_subspace` minimises a function of muGrid fields under box constraints and,
optionally, one linear equality. This note describes the method, the API, the kernels it adds to
`muGrid.linalg`, and how it was validated against NuMPI, the reference implementation of the same
algorithm.

## 1. What it is

Minimise f(x) subject to lower ≤ x ≤ upper and, optionally, ⟨a, x⟩ = V (`LinearConstraint(a, V)`
with a field `a` of non-negative weights, e.g. a prescribed volume). f and its gradient are given by
one callable.

- **Method:** L-BFGS in the subspace of the free variables, with a backtracking line search on the
  projected step. The specification is NuMPI's `l_bfgs_subspace`; the iterates must be the same.
- **Preconditioned initial inverse Hessian:** H₀ = γ P M P.
  - M is the user's symmetric positive definite preconditioner, for topology optimisation a Helmholtz
    smoother applied with muGrid's FFT.
  - P is the 0/1 mask of the free variables.
  - γ = ⟨s, y⟩ / ⟨y, P M P y⟩ for the newest curvature pair (s, y) whose free part has positive
    curvature.
- **Why in muGrid:** all vectors are muGrid fields, so they live on the GPU and are distributed under
  MPI like the solver's. Only scalars reach the host. The memory is fixed: every vector is allocated
  once.

## 2. API

`muGrid/Optimize.py` (capitalised like `Solvers` and `Preconditioners`):

```python
from muGrid.Optimize import LinearConstraint, l_bfgs_subspace

result = l_bfgs_subspace(
    comm, fc,                 # communicator and field collection, as in conjugate_gradients
    fun,                      # fun(x, gradient) -> float: writes the gradient field, returns the
                              # objective summed over all ranks
    x,                        # muGrid real field: start, overwritten with the solution
    lower=0.0, upper=1.0,     # scalars, fields of the shape of x, or None for no bound
    linear_constraint=None,   # LinearConstraint(a, V): <a, x> = V
    precond=None,             # precond(v, Mv): writes M v, like `prec` of conjugate_gradients
    maxcor=20,                # number of curvature pairs kept
    gtol=1e-5, xtol=0.0, ftol=0.0, maxiter=500,
    c1=1e-4, max_halvings=40, # Armijo constant and maximal number of step halvings
    callback=None,            # callback(iteration, state) -> True stops the run
    timer=None,
    pair_store="device")      # "host": the curvature pairs in page-locked host memory (§4)
result.success, result.message, result.fun, result.nit, result.nfev, result.max_grad
```

- The conventions are those of `muGrid.Solvers`: fields in and out, callables that write into their
  second argument, work fields registered in `fc` under names starting with `lbfgs-subspace-work`,
  and the dtype of `x`.
- `result` is a small dataclass. The solution is in `x`; the gradient at the solution is the field
  `result.gradient` (one of the work fields, valid until the next call).
- `callback(iteration, state)` gets `x`, `gradient`, `fun` and `step` (the accepted α).
- Differences from NuMPI's signature, on purpose:
  - no `zero_mask` (pinned indices). A bound pair lower = upper on those nodes does the same.
  - `fun` writes the gradient into a field and returns no array, so no gradient is copied.
  - reaching `maxiter` returns `success=False` with a message, as in NuMPI. It does not raise: an
    optimisation stopped at `maxiter` is a usable result, unlike a linear solve.
- A start with a non-finite objective raises `ValueError`; an equality that cannot be met within the
  bounds raises `RuntimeError`.

## 3. The algorithm

A variable on a bound with the projected gradient pushing it out of the box is *pinned*; all others
are *free*. Per iteration, with x the iterate and g its gradient:

1. **Free set and residual.** r = P (g − μ a), with μ the multiplier of the equality (0 without
   one). Stop when ‖r‖_∞ ≤ gtol. With the equality the variables are pinned with the multiplier of
   the variables strictly inside the box, while μ is that of the free set: before stopping, pinned
   variables that μ pushes into the box by more than gtol are freed, and r is formed again.
2. **Direction in the free subspace.** d = −H r by the two-loop recursion over the stored pairs,
   newest first, which sees only the free parts of the residual and of the pairs; the initial
   matrix is γ I, or γ P M P with a preconditioner. d is zero on the pinned variables. A free
   variable on a bound whose direction points out of the box is pinned as well. With the equality,
   d is made tangent to it.
3. If ⟨g, d⟩ ≥ 0 the pairs are stale: drop them and take the steepest descent.
4. **Line search on the step taken.** x_t = clip(x + α d), with the equality restored if clipping
   broke it. Start with α = 1 (1 / ‖d‖ for a steepest-descent step without a preconditioner) and
   halve until f(x_t) ≤ f(x) + c₁⟨g, x_t − x⟩. If the quasi-Newton direction fails, the search is
   repeated once along the steepest descent.
5. **An Armijo test that survives round-off.** Once the decrease of the objective is below its
   round-off, the gradient-based condition of Hager & Zhang is used, so a tight `gtol` is reached.
6. **Pairs from the raw gradient.** s = x_t − x, y = g_t − g; they are restricted to the free
   variables only when they are used, so they stay valid when a variable changes status.
7. **Stopping tests:** ‖s‖_∞ ≤ xtol (not on a step made without pairs), relative decrease of f
   below ftol, the callback.

A trial point with a non-finite objective is never accepted. With the equality, the projection that
restores it after a step moves only the variables the step moves, so pinned variables stay put.

## 4. Vector operations and memory

| operation | how |
|---|---|
| inner products, axpy, axpby, copy, scale | existing `muGrid.linalg` kernels: no temporaries, host and device |
| projection clip(x + α d), P v from (g, x, bounds), ‖·‖_∞ | `axpy_clip`, `mask_bound_active`, `norm_inf` |
| updates and inner products restricted to the free set | `masked_axpy`, `masked_pair_dots`, `block_outward` |
| global sums and maxima | `comm.sum`, `comm.max` of host scalars: one allreduce each, never a device buffer |

The `linalg` kernels of the minimiser, each one pass over the fields, host and device, float32 and
float64:

- `norm_inf(x)`: the largest absolute value, NaN if an entry is NaN;
- `axpy_clip(alpha, d, x, lower, upper, out)`: out = clip(x + α d);
- `mask_bound_active(g, x, lower, upper, v, out)`: out = v on the free variables and 0 on the
  variables that sit on a bound (within 1e-12, as in NuMPI) with g pointing into it;
- `masked_axpy(alpha, mask, x, y)`: y += α mask x;
- `masked_pair_dots(mask, s, y, q)`: Σ m s y, Σ m s s, Σ m y y and Σ s q in one pass;
- `block_outward(x, lower, upper, d, mask)`: zeroes d and the mask where a free variable sits on a
  bound with d pointing out of the box.

The free set is a 0/1 field, because it depends on the direction and on the multiplier of the
equality and so cannot be recomputed from x and g alone. Per stored pair an iteration makes four
passes over 12 field streams: one fused reduction over (mask, s, y, q), one inner product and two
masked updates.

The equality needs no kernel of its own. The multiplier ν of the projection
x = clip(y − ν a_m) is found by safeguarded Newton steps on the residual ⟨a, x⟩ − V, each of which
is one `axpy_clip`, one `vecdot` and one `mask_bound_active`. Here a_m are the weights of the
variables the step moves. It runs only when clipping the trial point broke the equality by more than
`rtol · max(|V|, ‖a‖)`.

**Memory:** 2 · (`maxcor` + 1) pair fields and 6 work fields; 2 more with a preconditioner, 3 more
with the equality; plus the caller's `x`. Pair fields are allocated when first needed and recycled
when a pair drops out.

**Pairs in host memory** (`pair_store="host"`), for grids where 2 · maxcor fields do not fit on the
GPU: the candidate pair is the only pair of fields on the device and stages the stored pairs, one at a
time, for the two-loop recursion. Copies move the whole buffer of a field (ghosts included,
contiguous), so no device temporary is needed. The iterates are those of `pair_store="device"` bit
for bit. On the CPU "host" is the same as "device".

## 5. Reproducing NuMPI exactly

The fast kernels round differently from NuMPI's array expressions (fused multiply-add, the order of
the sums). Near a tie in the Armijo test that changes a decision, and the runs then drift apart. For
the validation there is therefore a private check mode, `_arithmetic="numpy"`, that performs every
operation with the numpy expression NuMPI uses. In this mode the iterates must be bitwise NuMPI's on
one process. With the equality the multiplier is found by other arithmetic than NuMPI's, so there
the two agree in the minimum, not in the path.

## 6. Known limitations

- **The first step after a (re)start with a preconditioner.** With an empty memory the first step is
  α = 1 along −P M P r. When M is not scaled to the problem (a smoother of norm 1 against a gradient
  that scales with the cell volume), that step can be orders of magnitude too small; its curvature
  pair is then noise and the following directions overshoot. A caller that knows a sensible size of
  the first step can scale M once, at its first application: later quasi-Newton directions do not
  depend on that scale, since γ divides it out.
- With float32 fields the objective must be evaluated in double, operator product included: the line
  search compares objectives of nearby points.
- The host `mask_bound_active` runs at about 7 ns per value, three times the memory-bandwidth limit
  (`axpy_clip`: 1.8 ns).

## 7. Validation

`tests/python_lbfgs_subspace_tests.py` (120 tests) and the kernel tests in
`tests/python_optimize_tests.py` (24), on 1, 2 and 3 ranks, CPU and GPU. The comparisons with NuMPI
call its `l_bfgs_subspace` and are skipped when the installed NuMPI does not have it.

- the six kernels against numpy expressions, with ghosts filled with large values, scalar and field
  bounds, both precisions;
- box constraints, check arithmetic (`_arithmetic="numpy"`): bitwise NuMPI's solution, with the same
  `nit`, `nfev` and objective, on a dense quadratic, a Laplacian and a non-convex double well, without
  and with a preconditioner;
- kernel arithmetic: the same minimum, within 3 iterations of NuMPI's count;
- with the equality: NuMPI's minimiser and objective on the convex problems;
- at most 1.5 evaluations per iteration on problems where half of the variables sit on a bound, and
  convergence to `gtol = 1e-10`;
- float32 fields, non-finite objectives, the stopping tests, the callback, the caller's field, the
  number of work fields;
- host pair store: the iterates of the device store, serial and on a decomposed grid, and one pair of
  fields on the device;
- an obstacle problem on a decomposed grid with ghosts, with and without the equality and a
  preconditioner, float64 and float32, against NuMPI on the whole grid.

`benchmarks/lbfgs/cross_check_numpi.py` runs 12 box-constrained problems (quadratics, ill-conditioned
with scalar and array bounds, a Laplacian without and with FFT Helmholtz preconditioners, many active
bounds, stops by `xtol` and `ftol`) against NuMPI: in check arithmetic the solution is bitwise
NuMPI's on all 12, with the same `nit`, `nfev`, objective and message; in kernel
arithmetic the counts are the same on 9 of the 12, and on the other three (both ill-conditioned
problems and the Laplacian without preconditioner) the runs take paths of a few iterations more or
less to the same minimum (objectives equal to 1e-10 relative).

## 8. Speed: vector work per iteration

`benchmarks/lbfgs/vector_work.py`: separable quadratic in a box, maxcor 20, time outside the
objective, on a laptop (Radeon 860M, ROCm, 16 cores); "arrays" is NuMPI's `l_bfgs_subspace` on NumPy
or CuPy arrays. Both make one evaluation per iteration.

| values | device | arrays | muGrid |
|---|---|---|---|
| 4.0 M | CPU | 1772 ms | 230 ms |
| 4.0 M | GPU | 878 ms | 141 ms |
| 16.8 M | GPU | 4812 ms | 571 ms |

With the pairs on the host, 16.8 M values on the GPU take 859 ms per iteration in 9 fields of device
memory instead of 49.

## 9. History

The first minimiser of this module, `l_bfgs_bounded`, was a port of NuMPI's projected L-BFGS of the
same name. It was removed in favour of `l_bfgs_subspace` before a release contained it. It
differenced projected gradients, which jump when a variable changes status, and tested the Armijo
condition on the unprojected step; on the benchmark of section 8 it needed 1.5 to 3.8 evaluations per
iteration where the present method needs one, at 0.6 to 0.7 of the vector work per iteration (8
against 12 field streams per pair).

One measurement made with it carries over in substance. In muFFTTO's 3D topology-optimisation driver
at 64³ (fused operator, multigrid in single precision, energy objective, Helmholtz preconditioner by
FFT, GPU, 30 iterations) it reproduced the objective of the driver's own optimiser at all 33
evaluations, and the optimiser's vector work was 0.2 s of 80.6 s wall time: in such a run the cost
of the minimiser is the number of evaluations it needs, not its vector work.
