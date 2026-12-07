"""
Tests for muGrid.Optimize.l_bfgs_subspace, the L-BFGS in the free subspace
on fields, and for the linalg kernels it adds. The reference is NuMPI's
l_bfgs_subspace itself (not a transcription), so the two cannot drift apart
unnoticed.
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
from muGrid import Communicator, GlobalFieldCollection, linalg
from muGrid.Optimize import LinearConstraint, l_bfgs_subspace

serial_only = pytest.mark.skipif(
    Communicator().size > 1, reason="Test only works in serial"
)


def to_host(array):
    return array.get() if hasattr(array, "get") else np.asarray(array)


# ---------------------------------------------------------------------------
# The kernels
# ---------------------------------------------------------------------------


class KernelSetup:
    """Fields with ghost layers, filled with random numbers in the interior
    and with large values in the ghosts, which a reduction must not see."""

    def __init__(self, comm, device, dtype, nb_components=2):
        self.xp = get_array_module(device)
        self.dtype = dtype
        self.decomposition = muGrid.CartesianDecomposition(
            comm, (8, 6), nb_ghosts_left=(1, 2), nb_ghosts_right=(2, 1),
            device=create_device(device))
        self.nb_components = nb_components
        self.rng = np.random.default_rng(comm.rank)

    def field(self, name, values=None, low=-1.0, high=1.0):
        field = self.decomposition.real_field(
            name, (self.nb_components,), dtype=self.dtype)
        field.sg[...] = 1e6
        if values is None:
            values = self.rng.uniform(low, high, field.s.shape)
        field.s[...] = self.xp.asarray(values, dtype=self.dtype)
        return field

    def mask(self, name):
        shape = self.decomposition.real_field(
            name + "-shape", (self.nb_components,), dtype=self.dtype).s.shape
        return self.field(name, self.rng.integers(0, 2, shape))


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_masked_axpy(comm, device, dtype):
    skip_if_gpu_unavailable(device)
    setup = KernelSetup(comm, device, dtype)
    mask, x, y = setup.mask("mask"), setup.field("x"), setup.field("y")
    before = to_host(y.s).copy()
    expected = before + dtype(0.7) * to_host(mask.s) * to_host(x.s)
    linalg.masked_axpy(0.7, mask, x, y)
    np.testing.assert_allclose(to_host(y.s), expected, rtol=0,
                               atol=4 * np.finfo(dtype).eps)
    # untouched where the mask is zero
    pinned = to_host(mask.s) == 0
    np.testing.assert_array_equal(to_host(y.s)[pinned], before[pinned])


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_masked_pair_dots_ignore_ghosts(comm, device, dtype):
    skip_if_gpu_unavailable(device)
    setup = KernelSetup(comm, device, dtype)
    mask = setup.mask("mask")
    s, y, q = setup.field("s"), setup.field("y"), setup.field("q")
    m, sv, yv, qv = (to_host(f.s).astype(np.float64) for f in (mask, s, y, q))
    expected = [np.sum(m * sv * yv), np.sum(m * sv * sv), np.sum(m * yv * yv),
                np.sum(sv * qv)]
    np.testing.assert_allclose(linalg.masked_pair_dots(mask, s, y, q),
                               expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("device", get_test_devices())
def test_masked_pair_dots_without_ghosts(device):
    skip_if_gpu_unavailable(device)
    xp = get_array_module(device)
    kwargs = {} if device == "cpu" else {"device": create_device(device)}
    fc = GlobalFieldCollection((37, 61), **kwargs)   # several cache blocks
    rng = np.random.default_rng(1)
    fields = [fc.real_field(name, (3,)) for name in "msyq"]
    values = [rng.standard_normal(f.s.shape) for f in fields]
    values[0] = (values[0] > 0).astype(float)
    for field, value in zip(fields, values):
        field.s[...] = xp.asarray(value)
    m, sv, yv, qv = values
    expected = [np.sum(m * sv * yv), np.sum(m * sv * sv), np.sum(m * yv * yv),
                np.sum(sv * qv)]
    np.testing.assert_allclose(linalg.masked_pair_dots(*fields), expected,
                               rtol=1e-13)


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("bounds", ["scalars", "fields"])
def test_block_outward(comm, device, dtype, bounds):
    """Free variables on a bound with the direction pointing out of the box
    are pinned; nothing else changes."""
    skip_if_gpu_unavailable(device)
    setup = KernelSetup(comm, device, dtype)
    mask, d = setup.mask("mask"), setup.field("d")
    if bounds == "scalars":
        lower, upper = -0.3, 0.4
        lower_values = np.full(d.s.shape, lower, dtype)
        upper_values = np.full(d.s.shape, upper, dtype)
    else:
        lower = setup.field("lower", low=-0.8, high=-0.1)
        upper = setup.field("upper", low=0.1, high=0.8)
        lower_values, upper_values = to_host(lower.s), to_host(upper.s)
    # a third of the entries on each bound, the rest inside
    where = setup.rng.integers(0, 3, d.s.shape)
    inside = 0.5 * (lower_values + upper_values)
    x = setup.field("x", np.where(where == 0, lower_values,
                                  np.where(where == 1, upper_values, inside)))
    m0, d0 = to_host(mask.s).copy(), to_host(d.s).copy()
    blocked = (m0 != 0) & (((where == 0) & (d0 < 0)) | ((where == 1) & (d0 > 0)))
    assert comm.sum(int(blocked.sum())) > 0

    linalg.block_outward(x, lower, upper, d, mask)
    np.testing.assert_array_equal(to_host(mask.s), np.where(blocked, 0, m0))
    np.testing.assert_array_equal(to_host(d.s), np.where(blocked, 0, d0))


NAN_POSITIONS = ["all", "first", "middle", "last"]


def with_nan(shape, dtype, where):
    """Ones, with NaN at one place of the flattened array or everywhere."""
    values = np.ones(shape, dtype)
    index = {"all": slice(None), "first": 0, "middle": values.size // 2 + 3,
             "last": -1}[where]
    values.reshape(-1)[index] = np.nan
    return values


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("where", NAN_POSITIONS)
def test_norm_inf_is_nan_for_a_nan_entry(comm, device, dtype, where):
    """A maximum by comparisons drops a NaN, or keeps it only at some
    places; norm_inf returns NaN wherever it sits."""
    skip_if_gpu_unavailable(device)
    setup = KernelSetup(comm, device, dtype)
    x = setup.field("x")
    x.s[...] = setup.xp.asarray(with_nan(x.s.shape, dtype, where))
    assert np.isnan(linalg.norm_inf(x))
    # ... but not for a NaN in the ghosts
    x.sg[...] = np.nan
    x.s[...] = 0.25
    assert linalg.norm_inf(x) == 0.25


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("where", NAN_POSITIONS)
def test_norm_inf_without_ghosts_is_nan_for_a_nan_entry(device, dtype, where):
    skip_if_gpu_unavailable(device)
    xp = get_array_module(device)
    kwargs = {} if device == "cpu" else {"device": create_device(device)}
    fc = GlobalFieldCollection((37, 61), **kwargs)   # several cache blocks
    x = fc.real_field("x", (3,), dtype=dtype)
    x.s[...] = xp.asarray(with_nan(x.s.shape, dtype, where))
    assert np.isnan(linalg.norm_inf(x))
    x.s[...] = xp.asarray(np.where(np.isnan(with_nan(x.s.shape, dtype, where)),
                                   np.inf, -0.5).astype(dtype))
    assert linalg.norm_inf(x) == np.inf


def test_subspace_kernels_reject_fields_of_another_collection():
    fc, other = GlobalFieldCollection((4, 4)), GlobalFieldCollection((4, 4))
    a, b, c = (fc.real_field(name) for name in "abc")
    foreign = other.real_field("foreign")
    with pytest.raises(RuntimeError):
        linalg.masked_axpy(1.0, foreign, a, b)
    with pytest.raises(RuntimeError):
        linalg.masked_pair_dots(a, b, c, foreign)
    with pytest.raises(RuntimeError):
        linalg.block_outward(a, 0.0, 1.0, b, foreign)


# ---------------------------------------------------------------------------
# The minimiser against NuMPI's
# ---------------------------------------------------------------------------

N = 300
VOLUME = 0.4 * N


def make_problem(name, xp, seed=0):
    """``fun_grad(x) -> (f, g)`` on arrays of `xp` and the diagonal of the
    Hessian (of its convex part). About half of the unknowns end on a bound
    of the box [0, 1]."""
    rng = np.random.default_rng(seed)
    if name == "dense":
        B = rng.normal(size=(N, N)) / np.sqrt(N)
        A = B @ B.T + 0.1 * np.eye(N)
    else:
        A = (2 + 1e-3) * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    b = rng.normal(size=N)
    diagonal = xp.asarray(np.diag(A).copy())
    A, b = xp.asarray(A), xp.asarray(b)

    if name == "double-well":
        def fun_grad(x):
            Ax = 0.05 * (A @ x)
            return (float(xp.sum(x * x * (1 - x) * (1 - x)))
                    + 0.5 * float(x @ Ax) - 0.02 * float(b @ x),
                    2 * x * (1 - x) * (1 - 2 * x) + Ax - 0.02 * b)
    else:
        def fun_grad(x):
            Ax = A @ x
            return 0.5 * float(x @ Ax) - float(b @ x), Ax - b
    return fun_grad, diagonal


def numpi_subspace():
    optimization = pytest.importorskip("NuMPI.Optimization")
    if not hasattr(optimization, "l_bfgs_subspace"):
        pytest.skip("this NuMPI has no l_bfgs_subspace")
    return optimization


def reference(name, constraint=False, preconditioned=False, seed=0,
              start=0.5, **options):
    optimization = numpi_subspace()
    fun_grad, diagonal = make_problem(name, np, seed)
    return optimization.l_bfgs_subspace(
        fun_grad, np.full(N, start), bounds_lo=0.0, bounds_hi=1.0, maxcor=20,
        linear_constraint=(optimization.LinearConstraint(np.ones(N), VOLUME)
                           if constraint else None),
        precond=(lambda v: v / diagonal) if preconditioned else None,
        **options)


def on_fields(name, device="cpu", constraint=False, preconditioned=False,
              seed=0, start=0.5, dtype=np.float64, bound_fields=False,
              arithmetic="kernels", **options):
    xp = get_array_module(device)
    kwargs = {} if device == "cpu" else {"device": create_device(device)}
    fc = GlobalFieldCollection((N,), **kwargs)
    fun_grad, diagonal = make_problem(name, xp, seed)
    x = fc.real_field("x", dtype=dtype)
    x.s[...] = start
    lower, upper = 0.0, 1.0
    if bound_fields:
        lower = fc.real_field("lower", dtype=dtype)
        upper = fc.real_field("upper", dtype=dtype)
        upper.s[...] = 1.0
    linear_constraint = None
    if constraint:
        weights = fc.real_field("weights", dtype=dtype)
        weights.s[...] = 1.0
        linear_constraint = LinearConstraint(weights, VOLUME)

    def fun(point, gradient):
        # the objective in double also for float32 fields
        f, g = fun_grad(point.s.reshape(-1).astype(np.float64))
        gradient.s[...] = g.reshape(gradient.s.shape)
        return f

    def precond(v, out):
        out.s[...] = v.s / diagonal.reshape(v.s.shape)

    result = l_bfgs_subspace(
        Communicator(), fc, fun, x, lower=lower, upper=upper,
        linear_constraint=linear_constraint,
        precond=precond if preconditioned else None, _arithmetic=arithmetic,
        **options)
    return result, to_host(x.s).ravel()


@serial_only
@pytest.mark.parametrize("preconditioned", [False, True])
@pytest.mark.parametrize("name", ["dense", "laplace", "double-well"])
def test_numpy_arithmetic_is_numpi(name, preconditioned):
    """With NuMPI's arithmetic the box-constrained iteration is NuMPI's, to
    the last bit: every sum and every update rounds as NuMPI's does."""
    expected = reference(name, preconditioned=preconditioned, gtol=1e-8)
    result, x = on_fields(name, preconditioned=preconditioned,
                          arithmetic="numpy", gtol=1e-8)
    assert expected.success and result.success, result.message
    assert (result.nit, result.nfev) == (expected.nit, expected.nfev)
    assert result.fun == expected.fun
    np.testing.assert_array_equal(x, expected.x)


@serial_only
@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("bound_fields", [False, True])
@pytest.mark.parametrize("preconditioned", [False, True])
@pytest.mark.parametrize("name", ["dense", "laplace", "double-well"])
def test_kernels_follow_numpi(name, preconditioned, bound_fields, device):
    skip_if_gpu_unavailable(device)
    expected = reference(name, preconditioned=preconditioned, gtol=1e-8)
    result, x = on_fields(name, device, preconditioned=preconditioned,
                          bound_fields=bound_fields, gtol=1e-8)
    assert result.success, result.message
    assert result.max_grad <= 1e-8
    # the kernels round differently, so the path may differ by an iteration
    assert abs(result.nit - expected.nit) <= 3
    assert abs(result.fun - expected.fun) <= 1e-12 * (1 + abs(expected.fun))
    np.testing.assert_allclose(x, expected.x, rtol=0, atol=1e-6)
    assert np.sum((x == 0.0) | (x == 1.0)) > N // 4
    assert x.min() >= 0.0 and x.max() <= 1.0


@serial_only
@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("preconditioned", [False, True])
@pytest.mark.parametrize("name", ["dense", "laplace"])
def test_linear_constraint_reaches_numpi_minimum(name, preconditioned,
                                                 device):
    """The equality is restored by other arithmetic than NuMPI's, so the
    path differs; the minimiser and the cost do not. Convex problems only:
    on another path a non-convex one may end in another local minimum."""
    skip_if_gpu_unavailable(device)
    expected = reference(name, constraint=True,
                         preconditioned=preconditioned, gtol=1e-8)
    result, x = on_fields(name, device, constraint=True,
                          preconditioned=preconditioned, gtol=1e-8)
    assert expected.success and result.success, result.message
    assert abs(result.fun - expected.fun) <= 1e-11 * (1 + abs(expected.fun))
    np.testing.assert_allclose(x, expected.x, rtol=0, atol=1e-5)
    assert abs(x.sum() - VOLUME) <= 1e-10 * VOLUME
    assert x.min() >= 0.0 and x.max() <= 1.0
    assert np.sum((x == 0.0) | (x == 1.0)) > N // 4
    assert result.nfev <= 1.5 * expected.nfev + 5


@serial_only
@pytest.mark.parametrize("constraint", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("name", ["dense", "laplace"])
def test_about_one_evaluation_per_iteration(name, seed, constraint):
    """The direction stays in the free subspace and the Armijo test is on
    the step taken: the line search accepts the first trial nearly always.
    (A direction with components on pinned variables costs 3 to 10
    evaluations per iteration here.)"""
    result, x = on_fields(name, seed=seed, constraint=constraint, gtol=1e-6)
    assert result.success, result.message
    assert np.sum((x == 0.0) | (x == 1.0)) > N // 4
    assert result.nfev <= 1.5 * result.nit + 5


@serial_only
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_tight_tolerance_is_reached(seed):
    """gtol^2 is below the round-off of the objective: the plain Armijo
    test cannot see the decrease any more, the gradient-based one can."""
    result, _ = on_fields("dense", seed=seed, gtol=1e-10)
    assert result.success, result.message
    assert result.max_grad <= 1e-10
    assert result.nfev <= 1.5 * result.nit + 5


@serial_only
@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("constraint", [False, True])
def test_float32_fields(device, constraint):
    skip_if_gpu_unavailable(device)
    expected = reference("dense", constraint=constraint, gtol=1e-9)
    result, x = on_fields("dense", device, constraint=constraint,
                          dtype=np.float32, gtol=2e-5)
    assert result.success, result.message
    assert x.dtype == np.float32
    np.testing.assert_allclose(x, expected.x, rtol=0, atol=2e-4)
    assert result.fun == pytest.approx(expected.fun, rel=1e-6)
    if constraint:
        assert abs(float(x.astype(np.float64).sum()) - VOLUME) <= 1e-4 * VOLUME


@serial_only
@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("constraint", [False, True])
@pytest.mark.parametrize("maxcor", [3, 20])
def test_host_pairs_give_the_iterates_of_device_pairs(maxcor, constraint,
                                                      device):
    skip_if_gpu_unavailable(device)
    on_device, x_device = on_fields("laplace", device, constraint=constraint,
                                    maxcor=maxcor, gtol=1e-8)
    on_host, x_host = on_fields("laplace", device, constraint=constraint,
                                maxcor=maxcor, gtol=1e-8, pair_store="host")
    assert on_device.success and on_host.success
    assert (on_host.nit, on_host.nfev) == (on_device.nit, on_device.nfev)
    np.testing.assert_array_equal(x_host, x_device)


@serial_only
@pytest.mark.parametrize("device", get_test_devices())
def test_host_pairs_keep_one_pair_of_fields(device):
    """With the pairs on the host a GPU run has the work fields and one pair
    of fields (the candidate, which also stages the stored pairs); on the
    CPU the pairs stay fields."""
    skip_if_gpu_unavailable(device)
    xp = get_array_module(device)
    kwargs = {} if device == "cpu" else {"device": create_device(device)}
    fc = GlobalFieldCollection((N,), **kwargs)
    fun_grad, _ = make_problem("laplace", xp)
    x = fc.real_field("x")
    x.s[...] = 0.5

    def fun(point, gradient):
        f, g = fun_grad(point.s.reshape(-1))
        gradient.s[...] = g.reshape(gradient.s.shape)
        return f

    maxcor = 5
    result = l_bfgs_subspace(Communicator(), fc, fun, x, maxcor=maxcor,
                             gtol=1e-8, pair_store="host")
    assert result.success, result.message
    assert result.nit > maxcor
    names = {name for name in fc.field_names
             if name.startswith("lbfgs-subspace-work")}
    expected_pairs = 1 if device == "gpu" else maxcor + 1
    assert len(names) == 6 + 2 * expected_pairs


def test_unknown_pair_store():
    fc = GlobalFieldCollection((8,))
    x = fc.real_field("x")
    with pytest.raises(ValueError, match="unknown pair store"):
        l_bfgs_subspace(Communicator(), fc, lambda point, gradient: 0.0, x,
                        pair_store="disk")


@serial_only
def test_start_outside_the_feasible_set_is_projected():
    seen = []
    result, _ = on_fields(
        "dense", constraint=True, start=3.0, gtol=1e-8,
        callback=lambda iteration, state: seen.append(
            to_host(state["x"].s).copy()))
    assert result.success
    for iterate in seen:
        assert iterate.min() >= 0.0 and iterate.max() <= 1.0
        assert abs(iterate.sum() - VOLUME) <= 1e-10 * VOLUME


@serial_only
def test_infeasible_constraint_is_an_error():
    fc = GlobalFieldCollection((N,))
    x, weights = fc.real_field("x"), fc.real_field("weights")
    weights.s[...] = 1.0
    with pytest.raises(RuntimeError, match="cannot be met"):
        l_bfgs_subspace(Communicator(), fc, lambda p, g: 0.0, x,
                        linear_constraint=LinearConstraint(weights, 2.0 * N))


@serial_only
def test_already_converged_at_start():
    fc = GlobalFieldCollection((N,))
    x = fc.real_field("x")

    def fun(point, gradient):
        gradient.s[...] = point.s + 1.0     # pushes every variable to 0
        return float(np.sum(0.5 * point.s ** 2 + point.s))

    result = l_bfgs_subspace(Communicator(), fc, fun, x)
    assert result.success and result.nit == 0 and result.nfev == 1
    assert result.max_grad == 0.0


@serial_only
@pytest.mark.parametrize("arithmetic", ["kernels", "numpy"])
def test_multiplier_releases_a_pinned_variable(arithmetic):
    """f = x0 + 2 x1 with x0 + x1 = 1, from (0, 1): no variable is inside
    the box, so x0 is pinned with the multiplier 0, while the multiplier of
    the free set, 2, pushes it into the box. The minimum is at (1, 0)."""
    fc = GlobalFieldCollection((2,))
    x, weights = fc.real_field("x"), fc.real_field("weights")
    x.s[...] = np.array([0.0, 1.0]).reshape(x.s.shape)
    weights.s[...] = 1.0

    def fun(point, gradient):
        gradient.s[...] = np.array([1.0, 2.0]).reshape(gradient.s.shape)
        return float(point.s.ravel() @ np.array([1.0, 2.0]))

    result = l_bfgs_subspace(
        Communicator(), fc, fun, x, _arithmetic=arithmetic,
        linear_constraint=LinearConstraint(weights, 1.0))
    assert result.success, result.message
    assert result.fun == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(x.s.ravel(), [1.0, 0.0], atol=1e-12)


@serial_only
@pytest.mark.parametrize("arithmetic", ["kernels", "numpy"])
def test_free_variables_without_weight_keep_their_direction(arithmetic):
    """Weights (1, 0): the only variable with a weight is pinned, and the
    direction of the other one is tangent to the equality as it is."""
    fc = GlobalFieldCollection((2,))
    x, weights = fc.real_field("x"), fc.real_field("weights")
    x.s[...] = np.array([0.0, 0.5]).reshape(x.s.shape)
    weights.s[...] = np.array([1.0, 0.0]).reshape(x.s.shape)

    def fun(point, gradient):
        gradient.s[...] = point.s
        return 0.5 * float(np.sum(point.s ** 2))

    result = l_bfgs_subspace(
        Communicator(), fc, fun, x, _arithmetic=arithmetic,
        linear_constraint=LinearConstraint(weights, 0.0))
    assert result.success, result.message
    np.testing.assert_allclose(x.s.ravel(), [0.0, 0.0], atol=1e-5)


def linear_problem(start, target=10.0, n=40, arithmetic="kernels", **options):
    """min c.x with sum(x) = target on the box [0, 1]^n, c = 1, ..., n: no
    variable of the minimiser is inside the box. Returns the result and x."""
    fc = GlobalFieldCollection((n,))
    x, weights = fc.real_field("x"), fc.real_field("weights")
    cost = np.arange(1.0, n + 1)
    x.s[...] = np.asarray(start, dtype=float).reshape(x.s.shape)
    weights.s[...] = 1.0

    def fun(point, gradient):
        gradient.s[...] = cost.reshape(gradient.s.shape)
        return float(point.s.ravel() @ cost)

    result = l_bfgs_subspace(
        Communicator(), fc, fun, x, _arithmetic=arithmetic,
        linear_constraint=LinearConstraint(weights, target), **options)
    return result, x.s.ravel().copy()


LINEAR_MINIMISER = np.where(np.arange(40) < 10, 1.0, 0.0)


@serial_only
@pytest.mark.parametrize("arithmetic", ["kernels", "numpy"])
@pytest.mark.parametrize("start", ["inside", "minimiser", "worst vertex",
                                   "other vertex"])
def test_minimiser_without_a_variable_inside_the_box(start, arithmetic):
    """The multiplier of the equality is the weighted mean of the gradient
    over the variables inside the box. Where there are none, the variables
    on the bounds define it: the minimiser is recognised as one, and any
    other vertex of the feasible set is left."""
    x0 = {"inside": np.full(40, 0.25),
          "minimiser": LINEAR_MINIMISER,
          "worst vertex": LINEAR_MINIMISER[::-1],
          "other vertex": np.roll(LINEAR_MINIMISER, 7)}[start]
    result, x = linear_problem(x0, arithmetic=arithmetic)
    assert result.success, result.message
    assert "PROJECTED_GRADIENT" in result.message
    assert result.max_grad == 0.0
    np.testing.assert_allclose(x, LINEAR_MINIMISER, atol=1e-12)
    assert result.fun == pytest.approx(55.0, abs=1e-10)
    if start == "minimiser":
        assert result.nit == 0 and result.nfev == 1


@serial_only
@pytest.mark.parametrize("arithmetic", ["kernels", "numpy"])
@pytest.mark.parametrize("target", [0.0, 40.0])
def test_equality_that_leaves_one_feasible_point(target, arithmetic):
    """sum(x) = 0 or n: the feasible set is one point, and the run ends
    there at once instead of running to maxiter. Whether it ends as
    converged depends on round-off: the projection of the start meets the
    equality within its tolerance, which may leave the variables a few
    ulps inside the box, where no step can be taken."""
    result, x = linear_problem(np.full(40, 0.3), target=target,
                               arithmetic=arithmetic, maxiter=200)
    assert result.nit <= 1 and result.nfev <= 100, result.message
    assert "MAXITERATIONS" not in result.message
    np.testing.assert_allclose(x, target / 40.0, rtol=0, atol=1e-12)


@serial_only
@pytest.mark.parametrize("arithmetic", ["kernels", "numpy"])
@pytest.mark.parametrize("seed", range(5))
def test_quadratic_with_all_weighted_variables_on_bounds(seed, arithmetic):
    """A strictly convex objective whose minimiser has every weighted
    variable on a bound, from a start on another vertex, against the
    multiplier found by bisection."""
    n, nb_upper = 30, 12
    rng = np.random.default_rng(seed)
    centre = np.where(rng.permutation(n) < nb_upper, 2.0, -1.0) \
        + 0.3 * rng.standard_normal(n)
    fc = GlobalFieldCollection((n,))
    x, weights = fc.real_field("x"), fc.real_field("weights")
    x.s[...] = (np.arange(n) < nb_upper).astype(float).reshape(x.s.shape)
    weights.s[...] = 1.0

    def fun(point, gradient):
        gradient.s[...] = point.s - centre.reshape(point.s.shape)
        return 0.5 * float(np.sum((point.s.ravel() - centre) ** 2))

    result = l_bfgs_subspace(
        Communicator(), fc, fun, x, _arithmetic=arithmetic, gtol=1e-9,
        linear_constraint=LinearConstraint(weights, float(nb_upper)))
    low, high = -10.0, 10.0
    for _ in range(200):
        nu = 0.5 * (low + high)
        if np.clip(centre - nu, 0.0, 1.0).sum() > nb_upper:
            low = nu
        else:
            high = nu
    assert result.success, result.message
    np.testing.assert_allclose(x.s.ravel(), np.clip(centre - nu, 0.0, 1.0),
                               atol=1e-7)


@serial_only
@pytest.mark.parametrize("arithmetic", ["kernels", "numpy"])
def test_variables_as_small_as_round_off_are_not_on_the_bound(arithmetic):
    """A variable is on a bound when it equals it. Within an absolute
    distance of 1e-12, a problem in units that make its variables that small
    was converged wherever it started."""
    fc = GlobalFieldCollection((4,))
    x = fc.real_field("x")
    x.s[...] = 1e-12

    def fun(point, gradient):
        gradient.s[...] = 1e24 * (point.s - 3e-13)
        return 0.5e24 * float(np.sum((point.s - 3e-13) ** 2))

    result = l_bfgs_subspace(Communicator(), fc, fun, x, lower=0.0,
                             upper=1.0, gtol=1e-3, _arithmetic=arithmetic)
    assert result.success and result.nit > 0, result.message
    np.testing.assert_allclose(x.s.ravel(), 3e-13, rtol=1e-9)


@serial_only
def test_callback_can_stop_with_a_numpy_boolean():
    """A comparison of NumPy scalars is not the object True."""
    result, _ = on_fields(
        "laplace", gtol=1e-12,
        callback=lambda iteration, state: np.float64(iteration) >= 5)
    assert result.message == "STOPPED BY CALLBACK" and result.nit == 5


@serial_only
def test_maxiter_is_reported_not_raised():
    result, _ = on_fields("laplace", gtol=1e-12, maxiter=3)
    assert not result.success
    assert result.nit == 3
    assert "MAXITERATIONS" in result.message


@serial_only
@pytest.mark.parametrize("maxiter", [1, 2, 3, 4])
def test_solution_is_in_the_callers_field(maxiter):
    """The iterate alternates between the caller's field and a work field;
    the result is in the caller's field either way."""
    seen = {}

    def callback(iteration, state):
        seen[iteration] = to_host(state["x"].s).ravel().copy()

    result, x = on_fields("laplace", gtol=1e-12, maxiter=maxiter,
                          callback=callback)
    assert result.nit == maxiter
    np.testing.assert_array_equal(x, seen[maxiter])
    np.testing.assert_array_equal(to_host(result.x.s).ravel(), x)


@serial_only
def test_callback_can_stop():
    result, _ = on_fields("laplace", gtol=1e-12,
                          callback=lambda iteration, state: iteration == 5)
    assert result.success and result.nit == 5
    assert result.message == "STOPPED BY CALLBACK"


@serial_only
def test_callback_stop_reports_max_grad_of_the_returned_point():
    result, x = on_fields("laplace", gtol=1e-12,
                          callback=lambda iteration, state: iteration == 5)
    assert result.message == "STOPPED BY CALLBACK"
    gradient = to_host(result.gradient.s).ravel()
    pinned = ((x <= 0.0) & (gradient >= 0.0)) | ((x >= 1.0) & (gradient <= 0.0))
    assert result.max_grad == np.abs(gradient[~pinned]).max()


@serial_only
@pytest.mark.parametrize("options", [{"ftol": 1e-6}, {"xtol": 1e-3}])
def test_ftol_and_xtol_return_the_point_after_the_step(options):
    seen = []
    result, x = on_fields(
        "laplace", gtol=1e-14, **options,
        callback=lambda iteration, state: seen.append(
            to_host(state["x"].s).ravel().copy()))
    assert result.success
    assert "FTOL" in result.message or "XTOL" in result.message
    assert result.nit == len(seen)
    np.testing.assert_array_equal(x, seen[-1])


@serial_only
def test_non_finite_objective_is_never_accepted():
    """An objective that is inf beyond x = 0.6: the line search shortens the
    step instead of accepting the point."""
    fc = GlobalFieldCollection((N,))
    x = fc.real_field("x")
    x.s[...] = 0.5

    def fun(point, gradient):
        if float(point.s.max()) > 0.6:
            gradient.s[...] = 0.0
            return np.inf
        gradient.s[...] = point.s - 2.0      # the minimiser is at 2
        return float(np.sum(0.5 * (point.s - 2.0) ** 2))

    result = l_bfgs_subspace(Communicator(), fc, fun, x, upper=None,
                             maxiter=20)
    assert np.isfinite(result.fun)
    assert float(x.s.max()) <= 0.6

    def always_inf(point, gradient):
        return np.inf

    with pytest.raises(ValueError, match="must be finite"):
        l_bfgs_subspace(Communicator(), fc, always_inf, x)


@serial_only
def test_memory_is_fixed():
    """A second solve on the same collection allocates no field."""
    fc = GlobalFieldCollection((N,))
    fun_grad, _ = make_problem("laplace", np)
    x = fc.real_field("x")

    def fun(point, gradient):
        f, g = fun_grad(point.s.reshape(-1))
        gradient.s[...] = g.reshape(gradient.s.shape)
        return f

    def solve():
        x.s[...] = 0.5
        return l_bfgs_subspace(Communicator(), fc, fun, x, maxcor=5,
                               gtol=1e-8)

    first = solve()
    names = set(fc.field_names)
    # 6 work fields and maxcor + 1 pairs, next to x
    assert len(names) <= 1 + 6 + 2 * (5 + 1)
    second = solve()
    assert set(fc.field_names) == names
    assert (second.nit, second.fun) == (first.nit, first.fun)


# ---------------------------------------------------------------------------
# Distributed, with ghosts
# ---------------------------------------------------------------------------

NB_GRID_PTS = (16, 12)
MEAN = 0.1


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("constraint", [False, True])
@pytest.mark.parametrize("preconditioned", [False, True])
def test_grid_problem_matches_serial_numpi(comm, device, dtype, constraint,
                                           preconditioned):
    """An obstacle-type problem, 0.5 u (I - Laplace) u - b u with
    0 <= u <= 0.5 and optionally a prescribed mean, on a decomposed grid
    with ghosts: the minimiser of NuMPI on the whole grid."""
    skip_if_gpu_unavailable(device)
    optimization = numpi_subspace()
    xp = get_array_module(device)
    b_global = np.random.default_rng(7).standard_normal(NB_GRID_PTS)
    nb_points = b_global.size

    def fun_grad(x):
        u = x.reshape(NB_GRID_PTS)
        Au = u + sum(2 * u - np.roll(u, 1, axis) - np.roll(u, -1, axis)
                     for axis in range(2))
        return (0.5 * float(np.sum(u * Au)) - float(np.sum(b_global * u)),
                (Au - b_global).ravel())

    expected = optimization.l_bfgs_subspace(
        fun_grad, np.full(nb_points, MEAN), bounds_lo=0.0, bounds_hi=0.5,
        linear_constraint=(optimization.LinearConstraint(
            np.full(nb_points, 1 / nb_points), MEAN) if constraint else None),
        precond=(lambda v: v / 5.0) if preconditioned else None, gtol=1e-10)
    assert expected.success

    laplace = muGrid.LaplaceOperator(2, -1.0)
    decomposition = muGrid.CartesianDecomposition(
        comm, NB_GRID_PTS, ghosts=laplace, device=create_device(device))
    location = decomposition.subdomain_locations
    size = decomposition.nb_subdomain_grid_pts
    local = tuple(slice(o, o + n) for o, n in zip(location, size))
    b = xp.asarray(b_global[local], dtype=dtype)
    x = decomposition.real_field("x", dtype=dtype)
    x.p[...] = MEAN
    Ax = decomposition.real_field("Ax", dtype=dtype)
    linear_constraint = None
    if constraint:
        weights = decomposition.real_field("weights", dtype=dtype)
        weights.p[...] = 1 / nb_points
        linear_constraint = LinearConstraint(weights, MEAN)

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

    def jacobi(v, out):
        out.p[...] = v.p / 5.0

    double = dtype == np.float64
    result = l_bfgs_subspace(
        comm, decomposition, fun, x, lower=0.0, upper=0.5,
        linear_constraint=linear_constraint,
        precond=jacobi if preconditioned else None,
        gtol=1e-8 if double else 1e-4)
    assert result.success, result.message

    solution = to_host(x.p).astype(np.float64)
    np.testing.assert_allclose(
        solution, expected.x.reshape(NB_GRID_PTS)[local],
        atol=1e-6 if double else 1e-3)
    assert result.fun == pytest.approx(expected.fun,
                                       rel=1e-12 if double else 1e-6)
    assert solution.min() >= 0.0 and solution.max() <= 0.5
    if constraint:
        mean = comm.sum(float(solution.sum())) / nb_points
        assert mean == pytest.approx(MEAN, rel=1e-10 if double else 1e-4)


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("constraint", [False, True])
def test_distributed_host_pairs_give_the_iterates_of_device_pairs(
        comm, device, constraint):
    """On a decomposed grid with ghosts (every rank keeps its part of the
    pairs): the same iterates with the pairs on the host. Needs no NuMPI."""
    skip_if_gpu_unavailable(device)
    xp = get_array_module(device)
    b_global = np.random.default_rng(7).standard_normal(NB_GRID_PTS)
    laplace = muGrid.LaplaceOperator(2, -1.0)
    decomposition = muGrid.CartesianDecomposition(
        comm, NB_GRID_PTS, ghosts=laplace, device=create_device(device))
    location = decomposition.subdomain_locations
    size = decomposition.nb_subdomain_grid_pts
    local = tuple(slice(o, o + n) for o, n in zip(location, size))
    b = xp.asarray(b_global[local])
    Ax = decomposition.real_field("Ax")
    linear_constraint = None
    if constraint:
        weights = decomposition.real_field("weights")
        weights.p[...] = 1 / b_global.size
        linear_constraint = LinearConstraint(weights, MEAN)

    def fun(point, gradient):
        decomposition.communicate_ghosts(point)
        laplace.apply(point, Ax)                     # -Laplace u
        gradient.p[...] = point.p + Ax.p - b
        return comm.sum(float(
            (0.5 * point.p * (point.p + Ax.p) - b * point.p).sum()))

    def jacobi(v, out):
        out.p[...] = v.p / 5.0

    solutions = {}
    for store in ("device", "host"):
        x = decomposition.real_field(f"x-{store}")
        x.p[...] = MEAN
        result = l_bfgs_subspace(
            comm, decomposition, fun, x, lower=0.0, upper=0.5,
            linear_constraint=linear_constraint, precond=jacobi, gtol=1e-6,
            maxcor=4, pair_store=store)
        assert result.success, result.message
        solution = to_host(x.p).copy()
        assert solution.min() >= 0.0 and solution.max() <= 0.5
        solutions[store] = (solution, result.fun, result.nit, result.nfev)
    np.testing.assert_array_equal(solutions["host"][0],
                                  solutions["device"][0])
    assert solutions["host"][1:] == solutions["device"][1:]
    assert solutions["host"][2] > 4


@pytest.mark.parametrize("device", get_test_devices())
def test_nan_gradient_is_not_convergence(comm, device):
    """A gradient that is NaN on the last process and zero elsewhere, with
    a finite objective: the maximum over the entries, and over the
    processes, must not lose the NaN."""
    skip_if_gpu_unavailable(device)
    decomposition = muGrid.CartesianDecomposition(
        comm, NB_GRID_PTS, nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1),
        device=create_device(device))
    x = decomposition.real_field("x")
    x.p[...] = 0.5

    def fun(point, gradient):
        gradient.p[...] = np.nan if comm.rank == comm.size - 1 else 0.0
        return 1.0

    result = l_bfgs_subspace(comm, decomposition, fun, x)
    assert not result.success
    assert np.isnan(result.max_grad)
