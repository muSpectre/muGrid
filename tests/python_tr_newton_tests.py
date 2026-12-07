"""
Tests for muGrid.Optimize.tr_newton_bounded, the trust-region Newton-CG on
fields. The reference is NuMPI's tr_newton_bounded itself (not a
transcription), so the two cannot drift apart unnoticed.
"""

import muGrid
import numpy as np
import pytest
from conftest import (
    create_device,
    get_array_module,
    get_test_devices,
    skip_if_gpu_unavailable,
)
from muGrid import Communicator, GlobalFieldCollection
from muGrid.Optimize import tr_newton_bounded

numpi = pytest.importorskip("NuMPI.Optimization")

serial_only = pytest.mark.skipif(
    Communicator().size > 1, reason="Test only works in serial"
)

N = 600
COUPLING = 0.3


def to_host(array):
    return array.get() if hasattr(array, "get") else np.asarray(array)


def make_problem(name, xp):
    """``(fun_grad(x) -> (f, g), hessp(x, v) -> Hv)`` on arrays of `xp`, with
    a periodic 1D Laplacian coupling the unknowns."""
    rng = np.random.default_rng(3)
    y = xp.asarray(rng.normal(size=N) * 0.6 + 0.3)
    w = xp.asarray(10.0 ** rng.uniform(-2, 0, N))

    def lap(v):
        return 2 * v - xp.roll(v, 1, axis=-1) - xp.roll(v, -1, axis=-1)

    if name == "convex":
        def fun_grad(x):
            d = x - y
            return (0.5 * float(xp.sum(w * d * d))
                    + 0.5 * COUPLING * float(xp.sum(x * lap(x))),
                    w * d + COUPLING * lap(x))

        def hessp(x, v):
            return w * v + COUPLING * lap(v)
    else:
        # A double well x^2 (1 - x)^2: negative curvature around x = 1/2,
        # where the iteration starts
        def fun_grad(x):
            return (float(xp.sum(x * x * (1 - x) * (1 - x)))
                    + 0.5 * 0.05 * float(xp.sum(x * lap(x)))
                    + 0.5 * 0.02 * float(xp.sum((x - y) ** 2)),
                    2 * x * (1 - x) * (1 - 2 * x) + 0.05 * lap(x)
                    + 0.02 * (x - y))

        def hessp(x, v):
            return (2 - 12 * x + 12 * x * x) * v + 0.05 * lap(v) + 0.02 * v
    return fun_grad, hessp


def reference(name, lower, upper, **options):
    fun_grad, hessp = make_problem(name, np)
    return numpi.tr_newton_bounded(
        fun_grad, np.full(N, 0.5), hessp, bounds_lo=lower, bounds_hi=upper,
        **options)


def on_fields(name, device, lower=0.0, upper=1.0, arithmetic="kernels",
              bound_fields=False, **options):
    xp = get_array_module(device)
    kwargs = {} if device == "cpu" else {"device": create_device(device)}
    fc = GlobalFieldCollection((N,), **kwargs)
    fun_grad, hess = make_problem(name, xp)
    x = fc.real_field("x")
    x.s[...] = 0.5
    if bound_fields:
        lo, hi = fc.real_field("lo"), fc.real_field("hi")
        lo.s[...] = lower
        hi.s[...] = upper
        lower, upper = lo, hi

    def fun(point, gradient):
        f, g = fun_grad(point.s.reshape(-1))
        gradient.s[...] = g.reshape(gradient.s.shape)
        return f

    def hessp(point, v, out):
        out.s[...] = hess(point.s.reshape(-1),
                          v.s.reshape(-1)).reshape(out.s.shape)

    result = tr_newton_bounded(Communicator(), fc, fun, x, hessp,
                               lower=lower, upper=upper,
                               _arithmetic=arithmetic, **options)
    return result, to_host(x.s).ravel()


@serial_only
@pytest.mark.parametrize("name", ["convex", "double-well"])
def test_numpy_arithmetic_is_numpi(name):
    """With NuMPI's arithmetic the iteration is NuMPI's: same iterations,
    same radii, and the same solution to the last bit or two (the model
    along a negative-curvature direction is formed from inner products here,
    from trial vectors there). NuMPI up to 0.18 spends one more
    Hessian-vector product on every step, clipped at the box or not; from
    0.19 on the counts are equal."""
    expected = reference(name, 0.0, 1.0, gtol=1e-9)
    result, x = on_fields(name, "cpu", arithmetic="numpy", gtol=1e-9)
    assert expected.success and result.success, result.message
    assert result.nit == expected.nit
    assert 0 <= expected.nb_hessp - result.nb_hessp <= result.nit
    np.testing.assert_allclose(result.delta_history, expected.delta_history,
                               rtol=1e-12)
    np.testing.assert_allclose(x, expected.x, rtol=0, atol=1e-13)


@serial_only
@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("name", ["convex", "double-well"])
@pytest.mark.parametrize("bound_fields", [False, True])
def test_kernels_reach_numpi_solution(name, device, bound_fields):
    skip_if_gpu_unavailable(device)
    expected = reference(name, 0.0, 1.0, gtol=1e-9)
    result, x = on_fields(name, device, bound_fields=bound_fields, gtol=1e-9)
    assert result.success, result.message
    assert result.max_grad < 1e-9
    assert abs(result.fun - expected.fun) <= 1e-12 * (1 + abs(expected.fun))
    np.testing.assert_allclose(x, expected.x, rtol=0, atol=1e-8)
    # the bounds are active, and respected exactly
    assert np.sum((x == 0.0) | (x == 1.0)) > 10
    assert x.min() >= 0.0 and x.max() <= 1.0


@serial_only
def test_double_well_meets_negative_curvature():
    """The problem really exercises the negative-curvature exit: its Hessian
    at the start is indefinite."""
    _, hessp = make_problem("double-well", np)
    v = np.ones(N)
    assert float(v @ hessp(np.full(N, 0.5), v)) < 0


@serial_only
def test_one_sided_and_no_bounds():
    for lower, upper in ((0.0, None), (None, None)):
        expected = reference("convex", lower, upper, gtol=1e-9)
        result, x = on_fields("convex", "cpu", lower=lower, upper=upper,
                              gtol=1e-9)
        assert result.success, result.message
        np.testing.assert_allclose(x, expected.x, rtol=0, atol=1e-8)


@serial_only
def test_maxiter_is_reported_not_raised():
    result, _ = on_fields("convex", "cpu", gtol=1e-12, maxiter=2)
    assert not result.success
    assert "MAXITERATIONS" in result.message
    assert result.nit == 2
    assert len(result.rho_history) == 2


@serial_only
def test_callback_can_stop():
    seen = []

    def callback(iteration, state):
        seen.append((iteration, state["fun"], state["delta"]))
        return len(seen) == 2

    result, _ = on_fields("convex", "cpu", gtol=1e-12, callback=callback)
    assert len(seen) == 2
    # as the L-BFGS: a stop the caller asked for is a success
    assert result.success and result.message == "STOPPED BY CALLBACK"
    assert seen[1][1] < seen[0][1]


@serial_only
def test_callback_can_stop_with_a_numpy_boolean():
    """A comparison of NumPy scalars is not the object True."""
    result, _ = on_fields(
        "convex", "cpu", gtol=1e-12,
        callback=lambda iteration, state: np.float64(iteration) >= 2)
    assert result.message == "STOPPED BY CALLBACK" and result.nit == 2


@serial_only
def test_step_inside_the_box_costs_no_hessian_product():
    """Without bounds no step is clipped, so with one product per subproblem
    there is one product per iteration. (x + s) - x is not s in floating
    point, so comparing the steps took every trial point for a clipped one
    and spent a second product on it."""
    result, _ = on_fields("convex", "cpu", lower=-np.inf, upper=np.inf,
                          gtol=1e-12, inner_maxiter=1, maxiter=25)
    assert result.nit == 25
    assert result.nb_hessp == len(result.delta_history) == 25


@serial_only
@pytest.mark.parametrize("when", ["always", "once"])
def test_non_finite_hessian_product_ends_the_run(when):
    """NaN from hessp: no test of the subproblem is true for it, which ran
    it to its last iteration, on every outer iteration."""
    fc = GlobalFieldCollection((50,))
    x = fc.real_field("x")
    x.s[...] = 0.5
    calls = []

    def fun(point, gradient):
        gradient.s[...] = point.s - 0.2
        return 0.5 * float(np.sum((point.s - 0.2) ** 2))

    def hessp(point, v, out):
        calls.append(None)
        out.s[...] = np.nan if when == "always" or len(calls) == 1 else v.s

    result = tr_newton_bounded(Communicator(), fc, fun, x, hessp, maxiter=7)
    assert not result.success and "not finite" in result.message
    assert len(calls) == 1 and result.nfev == 1
    assert np.isfinite(result.x.s).all()


@serial_only
def test_stationary_start_with_zero_tolerance():
    """max_grad == gtol == 0 is convergence, as for the L-BFGS."""
    fc = GlobalFieldCollection((10,))
    x = fc.real_field("x")
    x.s[...] = 0.2

    def fun(point, gradient):
        gradient.s[...] = point.s - 0.2
        return 0.5 * float(np.sum((point.s - 0.2) ** 2))

    def hessp(point, v, out):
        out.s[...] = v.s

    result = tr_newton_bounded(Communicator(), fc, fun, x, hessp, gtol=0.0)
    assert result.success and result.nit == 0


@serial_only
def test_callback_gets_max_grad_of_the_accepted_point():
    seen = []

    def callback(iteration, state):
        x, gradient = (to_host(state[key].s).ravel() for key in ("x", "gradient"))
        pinned = (((x <= 0.0) & (gradient >= 0.0))
                  | ((x >= 1.0) & (gradient <= 0.0)))
        seen.append((state["max_grad"], np.abs(gradient[~pinned]).max()))
        return len(seen) == 3

    result, _ = on_fields("convex", "cpu", gtol=1e-12, callback=callback)
    for reported, expected in seen:
        assert reported == expected
    assert result.max_grad == seen[-1][1]


def quadratic_up_to(limit, beyond):
    """``fun`` and ``hessp`` of 0.5 |x - 2|^2 on fields, with the objective
    `beyond` where an entry exceeds `limit`."""
    def fun(point, gradient):
        if float(point.s.max()) > limit:
            gradient.s[...] = 0.0
            return beyond
        gradient.s[...] = point.s - 2.0
        return 0.5 * float(np.sum((point.s - 2.0) ** 2))

    def hessp(point, v, out):
        out.s[...] = v.s

    return fun, hessp


@serial_only
@pytest.mark.parametrize("start_value", [np.nan, np.inf, -np.inf])
def test_non_finite_objective_at_the_start_is_an_error(start_value):
    fc = GlobalFieldCollection((N,))
    x = fc.real_field("x")
    x.s[...] = 0.5
    fun, hessp = quadratic_up_to(0.4, start_value)     # a zero gradient
    with pytest.raises(ValueError, match="must be finite"):
        tr_newton_bounded(Communicator(), fc, fun, x, hessp)


@serial_only
@pytest.mark.parametrize("beyond", [np.nan, -np.inf, np.inf])
def test_non_finite_trial_objective_is_rejected(beyond):
    """An objective that is not finite beyond x = 0.6: the trial point is
    rejected and the radius shrinks, until the step fits."""
    fc = GlobalFieldCollection((N,))
    x = fc.real_field("x")
    x.s[...] = 0.5
    fun, hessp = quadratic_up_to(0.6, beyond)
    result = tr_newton_bounded(Communicator(), fc, fun, x, hessp, upper=None,
                               maxiter=30)
    assert np.isfinite(result.fun)
    assert 0.59 < float(x.s.max()) <= 0.6
    rejected = [k for k, rho in enumerate(result.rho_history) if rho == -np.inf]
    assert len(rejected) > 0
    for k in rejected:
        assert result.delta_history[k] == 0.25 * result.delta_history[k - 1]


@serial_only
def test_hessp_gets_the_forcing_tolerance():
    xp = np
    fc = GlobalFieldCollection((N,))
    fun_grad, hess = make_problem("convex", xp)
    x = fc.real_field("x")
    x.s[...] = 0.5
    tolerances = []

    def fun(point, gradient):
        f, g = fun_grad(point.s.reshape(-1))
        gradient.s[...] = g.reshape(gradient.s.shape)
        return f

    def hessp(point, v, out, tol):
        tolerances.append(tol)
        out.s[...] = hess(point.s.reshape(-1),
                          v.s.reshape(-1)).reshape(out.s.shape)

    result = tr_newton_bounded(Communicator(), fc, fun, x, hessp, gtol=1e-9,
                               hessp_tol=True)
    assert result.success
    assert tolerances[0] == 0.5 and min(tolerances) < 1e-2


# ---------------------------------------------------------------------------
# Distributed, with ghosts
# ---------------------------------------------------------------------------

NB_GRID_PTS = (16, 12)


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_grid_problem_matches_serial_numpi(comm, device, dtype):
    """An obstacle-type problem, 0.5 u (I - Laplace) u - b u with
    0 <= u <= 0.5, on a decomposed grid with ghosts: the minimiser of NuMPI
    on the whole grid."""
    skip_if_gpu_unavailable(device)
    xp = get_array_module(device)
    b_global = np.random.default_rng(7).standard_normal(NB_GRID_PTS)

    def operator(v):
        u = v.reshape(NB_GRID_PTS)
        return (u + sum(2 * u - np.roll(u, 1, axis) - np.roll(u, -1, axis)
                        for axis in range(2))).ravel()

    def fun_grad(x):
        Ax = operator(x)
        return (0.5 * float(x @ Ax) - float(b_global.ravel() @ x),
                Ax - b_global.ravel())

    expected = numpi.tr_newton_bounded(
        fun_grad, np.full(b_global.size, 0.1), lambda x, v: operator(v),
        bounds_lo=0.0, bounds_hi=0.5, gtol=1e-10)
    assert expected.success

    laplace = muGrid.LaplaceOperator(2, -1.0)
    decomposition = muGrid.CartesianDecomposition(
        comm, NB_GRID_PTS, ghosts=laplace, device=create_device(device))
    location = decomposition.subdomain_locations
    size = decomposition.nb_subdomain_grid_pts
    local = tuple(slice(o, o + n) for o, n in zip(location, size))
    b = xp.asarray(b_global[local], dtype=dtype)
    x = decomposition.real_field("x", dtype=dtype)
    x.p[...] = 0.1
    Ax = decomposition.real_field("Ax", dtype=dtype)

    def fun(point, gradient):
        decomposition.communicate_ghosts(point)
        laplace.apply(point, Ax)                     # -Laplace u
        gradient.p[...] = point.p + Ax.p - b
        # the objective in double, operator product included
        u = point.pg.astype(np.float64).reshape([n + 2 for n in size])
        centre = u[1:-1, 1:-1]
        Au = (5 * centre - u[:-2, 1:-1] - u[2:, 1:-1]
              - u[1:-1, :-2] - u[1:-1, 2:])
        return comm.sum(float((0.5 * centre * Au - b * centre).sum()))

    def hessp(point, v, out):
        decomposition.communicate_ghosts(v)
        laplace.apply(v, Ax)
        out.p[...] = v.p + Ax.p

    double = dtype == np.float64
    result = tr_newton_bounded(
        comm, decomposition, fun, x, hessp, lower=0.0, upper=0.5,
        gtol=1e-8 if double else 1e-4)
    assert result.success, result.message

    solution = to_host(x.p).astype(np.float64)
    np.testing.assert_allclose(
        solution, expected.x.reshape(NB_GRID_PTS)[local],
        atol=1e-6 if double else 1e-3)
    assert result.fun == pytest.approx(expected.fun,
                                       rel=1e-12 if double else 1e-6)
    assert solution.min() >= 0.0 and solution.max() <= 0.5


@pytest.mark.parametrize("device", get_test_devices())
def test_nan_gradient_is_not_convergence(comm, device):
    """A gradient that is NaN on the last process and zero elsewhere, with
    a finite objective: reported, and without running the subproblem."""
    skip_if_gpu_unavailable(device)
    decomposition = muGrid.CartesianDecomposition(
        comm, NB_GRID_PTS, nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1),
        device=create_device(device))
    x = decomposition.real_field("x")
    x.p[...] = 0.5
    nb_hessp = 0

    def fun(point, gradient):
        gradient.p[...] = np.nan if comm.rank == comm.size - 1 else 0.0
        return 1.0

    def hessp(point, v, out):
        nonlocal nb_hessp
        nb_hessp += 1
        out.p[...] = v.p

    result = tr_newton_bounded(comm, decomposition, fun, x, hessp)
    assert not result.success and "not finite" in result.message
    assert np.isnan(result.max_grad)
    assert nb_hessp == 0
