"""
Tests for muGrid.Solvers.conjugate_gradients_energy and EnergyErrorEstimate:
conjugate gradients stopped on the adaptive-delay lower estimate of the
energy-norm error (Strakoš & Tichý 2002; Meurant, Papež & Tichý 2021).
"""

import numpy as np
import pytest
from conftest import (
    create_device,
    get_array_module,
    get_test_devices,
    skip_if_gpu_unavailable,
)

import muGrid
from muGrid import Communicator, GlobalFieldCollection
from muGrid.Solvers import (
    ConvergenceError,
    EnergyErrorEstimate,
    conjugate_gradients_energy,
)

serial_only = pytest.mark.skipif(
    Communicator().size > 1, reason="Test only works in serial"
)


# ---------------------------------------------------------------------------
# Reference: the algorithm as it is written in the muFFTTO solver the muGrid
# one is ported from, on plain numpy vectors. It keeps the delay counter of
# that code, which muGrid replaces by an equivalent count of steps. The
# energy the estimate is compared with is that of the solution for any start
# vector, as in muGrid; the muFFTTO solver takes x_0^T A x_0 for a warm start.
# ---------------------------------------------------------------------------


def reference_safety_factor(tails, steps, first):
    tails = np.array(tails)
    larger = np.where((tails[first] / tails) <= 1e-4)[0]
    start = larger[-1] if larger.size > 0 else 0
    return np.max(tails[start:-1] / np.asarray(steps)[start:-1])


class ReferenceEstimate:
    """Accepted estimates for a sequence of steps, reference bookkeeping."""

    def __init__(self, tau=0.25, d_min=0):
        self.tau, self.d_min = tau, d_min
        self.first, self.delay = 0, 0
        self.steps, self.tails = [], []
        self.error_sq = None

    def update(self, alpha, rz):
        self.steps.append(alpha * rz)
        self.tails = [t + self.steps[-1] for t in self.tails] + [
            self.steps[-1]
        ]
        if len(self.steps) > 2:
            safety = reference_safety_factor(
                self.tails, self.steps, self.first
            )
            numerator = safety * self.steps[-1]
            denominator = float(np.sum(self.steps[self.first:-1]))
            while (
                self.delay >= 0
                and denominator > 0
                and numerator / denominator <= self.tau
                and len(self.steps) - self.first >= self.d_min
            ):
                self.error_sq = denominator + self.steps[-1]
                self.first, self.delay = self.first + 1, self.delay - 1
                denominator = float(np.sum(self.steps[self.first:-1]))
            self.delay += 1


def reference_cg(matvec, prec, b, x0, rtol, estimator, maxiter=10000):
    """Dense PCG with the energy stopping test. Returns the solution, the
    number of iterations and, per iteration, the estimator's state
    (iterate the estimate belongs to, estimate) and all iterates."""
    x = x0.copy()
    Ax = matvec(x)
    r = b - Ax
    # |x|_A^2 = x_0^T A x_0 + 2 x_0^T r_0 + |x - x_0|_A^2
    energy_offset = float(x @ Ax) + 2.0 * float(x @ r)
    z = prec(r)
    p = z.copy()
    rz = float(r @ z)
    iterates, history = [x.copy()], []
    for iteration in range(1, maxiter + 1):
        Ap = matvec(p)
        alpha = rz / float(p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        z = prec(r)
        next_rz = float(r @ z)
        p = z + next_rz / rz * p
        estimator.update(alpha, rz)
        rz = next_rz
        iterates.append(x.copy())
        history.append(estimator.error_sq)
        energy_sq = energy_offset + estimator.tails[0]
        if (
            estimator.error_sq is not None
            and estimator.error_sq < rtol**2 * energy_sq
        ):
            return x, iteration, history, iterates
    raise RuntimeError("reference CG did not converge")


def spd_matrix(n, condition, seed=0):
    """Random symmetric positive definite matrix with the given condition
    number and eigenvalues spread evenly on a logarithmic scale."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (q * np.logspace(0, np.log10(condition), n)) @ q.T


# ---------------------------------------------------------------------------
# The estimator alone
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_min", [0, 5, 10])
@pytest.mark.parametrize(
    "kind", ["linear", "stagnation", "superlinear", "noisy"]
)
def test_estimator_accepts_as_the_reference(kind, d_min):
    """Same accepted estimates, bit for bit, as the reference bookkeeping,
    for step sequences of different convergence behaviour."""
    rng = np.random.default_rng(1)
    k = np.arange(120)
    steps = {
        "linear": 0.8**k,
        "stagnation": np.where(k < 60, 0.995**k, 0.995**60 * 0.5 ** (k - 60)),
        "superlinear": np.exp(-0.002 * k**2),
        "noisy": 0.9**k * rng.uniform(0.2, 5.0, k.size),
    }[kind]
    ours = EnergyErrorEstimate(d_min=d_min)
    reference = ReferenceEstimate(d_min=d_min)
    accepted = 0
    for step in steps:
        ours.update(2.0, step / 2.0)
        reference.update(2.0, step / 2.0)
        assert ours.error_sq == reference.error_sq
        if ours.error_sq is not None:
            accepted += 1
            assert ours.iteration == reference.first - 1
        assert ours.initial_error_sq == reference.tails[0]
    assert accepted > 0


@pytest.mark.parametrize("condition", [1e2, 1e5])
def test_estimate_is_a_sharp_lower_bound(condition):
    """On a system with a known solution the estimate never exceeds the true
    squared energy error of its iterate. On the well-conditioned system,
    where CG converges steadily, it is also not far below it (the target
    1 - tau is a heuristic, so only half the error is required)."""
    n = 200
    A = spd_matrix(n, condition)
    rng = np.random.default_rng(2)
    solution = rng.standard_normal(n)
    b = A @ solution
    tau = 0.25
    estimator = EnergyErrorEstimate(tau=tau)
    x, r = np.zeros(n), b.copy()
    p, rz = r.copy(), float(r @ r)
    true_error_sq = [float(solution @ A @ solution)]
    checked = 0
    for _ in range(150):
        Ap = A @ p
        alpha = rz / float(p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        next_rz = float(r @ r)
        p = r + next_rz / rz * p
        estimator.update(alpha, rz)
        rz = next_rz
        true_error_sq.append(float((solution - x) @ A @ (solution - x)))
        if estimator.error_sq is not None:
            truth = true_error_sq[estimator.iteration]
            if truth < 1e-20 * true_error_sq[0]:
                break  # below what round-off lets the scalars describe
            assert estimator.error_sq <= truth * (1 + 1e-10)
            if condition <= 1e2:
                assert estimator.error_sq >= 0.5 * truth
            checked += 1
    assert checked > 20


def test_estimator_rejects_bad_parameters():
    with pytest.raises(ValueError):
        EnergyErrorEstimate(tau=1.0)
    with pytest.raises(ValueError):
        EnergyErrorEstimate(tau=0.0)
    with pytest.raises(ValueError):
        EnergyErrorEstimate(d_min=-1)


# ---------------------------------------------------------------------------
# The solver on a dense system
# ---------------------------------------------------------------------------


def dense_problem(A, b, x0):
    fc = GlobalFieldCollection((len(b),))
    rhs = fc.real_field("rhs")
    rhs.p[...] = b
    solution = fc.real_field("solution")
    solution.p[...] = x0
    counts = {"hessp": 0, "prec": 0}

    def hessp(x, Ax):
        counts["hessp"] += 1
        Ax.p[...] = A @ x.p

    diagonal = np.diag(A)

    def jacobi(r, z):
        counts["prec"] += 1
        z.p[...] = r.p / diagonal

    return fc, rhs, solution, hessp, jacobi, counts


@serial_only
@pytest.mark.parametrize("d_min", [0, 10])
@pytest.mark.parametrize("warm_start", [False, True])
@pytest.mark.parametrize("preconditioned", [False, True])
def test_same_iterates_as_the_reference(preconditioned, warm_start, d_min):
    """Iteration count and solution equal those of the reference algorithm,
    for cold and warm starts, with and without a preconditioner, and the
    solve costs one operator and one preconditioner product per iteration
    plus one each at the start."""
    # A sparse matrix, the screened Laplacian of a periodic 20 x 20 grid
    # with a random coefficient: its products carry little round-off, so the
    # iteration counts of two implementations can be compared exactly. (A
    # dense random matrix shifts the stopping iteration by one now and then.)
    rng = np.random.default_rng(3)
    m = 20
    n = m * m
    shift = np.roll(np.eye(m), 1, axis=0)
    laplace_1d = 2 * np.eye(m) - shift - shift.T
    A = (np.kron(laplace_1d, np.eye(m)) + np.kron(np.eye(m), laplace_1d)
         + np.diag(10.0 ** rng.uniform(-2, 1, n)))
    b = rng.standard_normal(n)
    x0 = rng.standard_normal(n) if warm_start else np.zeros(n)
    rtol = 1e-6

    def reference_prec(r):
        return r / np.diag(A) if preconditioned else r.copy()

    x_ref, iterations_ref, history_ref, _ = reference_cg(
        lambda v: A @ v, reference_prec, b, x0, rtol,
        ReferenceEstimate(d_min=d_min),
    )

    fc, rhs, solution, hessp, jacobi, counts = dense_problem(A, b, x0)
    history = []
    conjugate_gradients_energy(
        Communicator(), fc, rhs, solution, hessp,
        prec=jacobi if preconditioned else None, rtol=rtol, d_min=d_min,
        maxiter=5000,
        callback=lambda it, state: history.append(state["energy_error_sq"]),
    )
    iterations = len(history) - 1  # the callback is also called at the start

    assert iterations == iterations_ref
    # the estimates agree to round-off (numpy's and muGrid's dot products
    # sum in different orders)
    for estimate, estimate_ref in zip(history[1:], history_ref):
        assert (estimate is None) == (estimate_ref is None)
        if estimate is not None:
            assert estimate == pytest.approx(estimate_ref, rel=1e-8)
    np.testing.assert_allclose(solution.p, x_ref, rtol=1e-8, atol=1e-10)
    assert counts["hessp"] == iterations + 1
    assert counts["prec"] == (iterations + 1 if preconditioned else 0)


@serial_only
def soft_mode_problem(nb_soft=3, soft=1e-6, n=300):
    """Eigenvalues between 1 and 10, and a few around `soft`. CG first
    converges on the stiff part of the spectrum and stagnates; the soft
    modes, which hold most of the energy of the solution, come later."""
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eigenvalues = np.concatenate([soft * rng.uniform(1, 2, nb_soft),
                                  np.logspace(0, 1, n - nb_soft)])
    A = (q * eigenvalues) @ q.T
    A = 0.5 * (A + A.T)
    b = rng.standard_normal(n)
    return A, b, np.linalg.solve(A, b)


@pytest.mark.parametrize(
    "d_min", [pytest.param(0, marks=pytest.mark.xfail(
        strict=True, reason="a lower estimate cannot see the energy of "
                            "modes CG has not found yet; see the "
                            "limitations in docs/cg_energy.md")), 50])
def test_soft_modes_need_a_minimal_delay(d_min):
    """While CG stagnates before it finds the soft modes, the estimate of
    the error and the reference energy both miss their energy, and the
    adaptive delay alone stops the solve far above the tolerance. A minimal
    delay longer than the stagnation prevents that."""
    A, b, exact = soft_mode_problem()
    rtol = 1e-2
    fc, rhs, solution, hessp, _, _ = dense_problem(A, b, 0.0)
    conjugate_gradients_energy(Communicator(), fc, rhs, solution, hessp,
                               rtol=rtol, d_min=d_min, maxiter=5000)
    error = solution.p - exact
    assert np.sqrt(error @ A @ error) <= 1.5 * rtol * np.sqrt(
        exact @ A @ exact)


@pytest.mark.parametrize("warm_start", [False, True])
def test_requested_energy_accuracy_is_reached(warm_start):
    """The true energy error of the returned iterate is below rtol times the
    energy of the solution, up to the underestimation the rule allows."""
    n = 300
    A = spd_matrix(n, 1e5, seed=4)
    rng = np.random.default_rng(5)
    exact = rng.standard_normal(n)
    b = A @ exact
    # the warm start is a perturbed solution, as in a sequence of solves
    x0 = exact * (1 + 1e-2 * rng.standard_normal(n)) if warm_start else 0.0
    rtol, tau = 1e-5, 0.25
    fc, rhs, solution, hessp, _, _ = dense_problem(A, b, x0)
    conjugate_gradients_energy(
        Communicator(), fc, rhs, solution, hessp, rtol=rtol, tau=tau
    )
    error = solution.p - exact
    energy_error = np.sqrt(error @ A @ error)
    energy = np.sqrt(exact @ A @ exact)
    assert energy_error <= 1.5 * rtol * energy
    # and not wastefully far below it
    assert energy_error >= 1e-3 * rtol * energy


@serial_only
@pytest.mark.parametrize("preconditioned", [False, True])
@pytest.mark.parametrize(
    "start", ["zero", "hundredfold", "tiny", "near", "orthogonal"]
)
def test_tolerance_is_relative_to_the_solution_for_any_start(
    start, preconditioned
):
    """`rtol` refers to the energy norm of the solution, whatever the start
    vector: the true energy error of the result, from a direct solve, is
    below rtol times the true energy of the solution (up to the
    underestimation the rule allows) and not far below it, and the energy
    the solver compares with is the true one."""
    n = 200
    A = spd_matrix(n, 1e4, seed=4)
    rng = np.random.default_rng(5)
    b = rng.standard_normal(n) @ A
    exact = np.linalg.solve(A, b)
    energy = np.sqrt(exact @ A @ exact)
    noise = rng.standard_normal(n)
    x0 = {
        "zero": np.zeros(n),
        # far from the solution and a hundred times its energy norm
        "hundredfold": 100 * exact,
        # not zero, but with a negligible energy
        "tiny": 1e-8 * noise,
        # a perturbed solution, as in a sequence of similar solves
        "near": exact * (1 + 1e-3 * noise),
        # as large as the solution and A-orthogonal to it
        "orthogonal": (noise - (noise @ b) / energy**2 * exact)
        * energy / np.sqrt(noise @ A @ noise),
    }[start]
    rtol = 1e-6
    fc, rhs, solution, hessp, jacobi, _ = dense_problem(A, b, x0)
    energies_sq = []
    conjugate_gradients_energy(
        Communicator(), fc, rhs, solution, hessp,
        prec=jacobi if preconditioned else None, rtol=rtol, maxiter=2000,
        callback=lambda it, state: energies_sq.append(state["energy_sq"]),
    )
    error = solution.p - exact
    energy_error = np.sqrt(error @ A @ error)
    assert energy_error <= 1.5 * rtol * energy
    # and not wastefully far below it
    assert energy_error >= 1e-2 * rtol * energy
    # the reference energy is a lower estimate that has converged
    assert energies_sq[-1] == pytest.approx(energy**2, rel=1e-6)
    assert energies_sq[-1] <= energy**2 * (1 + 1e-8)


@serial_only
def test_cold_start_compares_with_the_sum_of_the_steps():
    """For the start x_0 = 0 the reference energy is the estimate of
    |x - x_0|_A^2 alone: nothing is added to it."""
    A = spd_matrix(100, 1e3, seed=8)
    b = np.random.default_rng(9).standard_normal(100)
    fc, rhs, solution, hessp, _, _ = dense_problem(A, b, np.zeros(100))
    energies_sq = []
    conjugate_gradients_energy(
        Communicator(), fc, rhs, solution, hessp,
        callback=lambda it, state: energies_sq.append(state["energy_sq"]),
    )
    assert energies_sq[0] == 0.0
    assert all(a < b for a, b in zip(energies_sq, energies_sq[1:]))
    exact = np.linalg.solve(A, b)
    assert energies_sq[-1] == pytest.approx(exact @ A @ exact, rel=1e-10)
    assert energies_sq[-1] <= exact @ A @ exact


@serial_only
def test_start_vector_that_solves_the_system_returns_at_once():
    A = spd_matrix(20, 10.0)
    fc, rhs, solution, hessp, _, counts = dense_problem(
        A, np.zeros(20), np.zeros(20)
    )
    conjugate_gradients_energy(Communicator(), fc, rhs, solution, hessp)
    assert counts["hessp"] == 1
    np.testing.assert_array_equal(solution.p, 0.0)


@serial_only
def test_small_system_ends_with_the_exact_solution():
    """CG on a 3x3 system terminates before any estimate can be accepted."""
    A = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 2.0]])
    b = np.array([1.0, 2.0, 3.0])
    fc, rhs, solution, hessp, _, _ = dense_problem(A, b, np.zeros(3))
    try:
        conjugate_gradients_energy(
            Communicator(), fc, rhs, solution, hessp, rtol=1e-10, maxiter=10
        )
    except ConvergenceError:
        # round-off left a residual of 1e-16 instead of exactly zero; the
        # iterate is then still the solution
        pass
    np.testing.assert_allclose(solution.p, np.linalg.solve(A, b), rtol=1e-12)


@serial_only
def test_maxiter_raises():
    A = spd_matrix(200, 1e6)
    fc, rhs, solution, hessp, _, _ = dense_problem(
        A, np.ones(200), np.zeros(200)
    )
    with pytest.raises(ConvergenceError, match="did not converge"):
        conjugate_gradients_energy(
            Communicator(), fc, rhs, solution, hessp, maxiter=5
        )


@serial_only
@pytest.mark.parametrize("warm_start", [False, True])
def test_no_iterations_allowed_raises(warm_start):
    """maxiter=0 is treated as in conjugate_gradients: a start vector that
    does not solve the system is not converged."""
    A = spd_matrix(20, 10.0)
    x0 = np.ones(20) if warm_start else np.zeros(20)
    fc, rhs, solution, hessp, _, counts = dense_problem(A, np.ones(20), x0)
    with pytest.raises(ConvergenceError, match="in 0 iterations"):
        conjugate_gradients_energy(
            Communicator(), fc, rhs, solution, hessp, maxiter=0
        )
    assert counts["hessp"] == 1
    np.testing.assert_array_equal(solution.p, x0)


@serial_only
def test_no_iterations_allowed_returns_a_start_that_solves_the_system():
    A = spd_matrix(20, 10.0)
    fc, rhs, solution, hessp, _, _ = dense_problem(
        A, np.zeros(20), np.zeros(20)
    )
    conjugate_gradients_energy(
        Communicator(), fc, rhs, solution, hessp, maxiter=0
    )
    np.testing.assert_array_equal(solution.p, 0.0)


@serial_only
def test_indefinite_operator_raises():
    A = np.diag([1.0, -1.0, 2.0, 3.0])
    fc, rhs, solution, hessp, _, _ = dense_problem(
        A, np.ones(4), np.zeros(4)
    )
    with pytest.raises(ConvergenceError, match="not positive"):
        conjugate_gradients_energy(Communicator(), fc, rhs, solution, hessp)


@serial_only
@pytest.mark.parametrize("rtol", [1e-2, 1e-4])
def test_start_vector_of_negative_energy_raises(rtol):
    """An indefinite operator is reported when the start vector shows it
    (x_0^T A x_0 < 0), also if the curvature along the search directions
    stays positive until the stopping test is met."""
    A = np.diag(np.concatenate([[-1e-6], np.linspace(1, 2, 49)]))
    b = np.concatenate([[0.0], np.ones(49)])
    x0 = np.zeros(50)
    x0[0] = 1.0
    fc, rhs, solution, hessp, _, counts = dense_problem(A, b, x0)
    with pytest.raises(ConvergenceError, match="not positive definite"):
        conjugate_gradients_energy(
            Communicator(), fc, rhs, solution, hessp, rtol=rtol
        )
    assert counts["hessp"] == 1
    np.testing.assert_array_equal(solution.p, x0)


@serial_only
def test_indefinite_preconditioner_raises():
    A = spd_matrix(50, 100.0)
    fc, rhs, solution, hessp, _, _ = dense_problem(
        A, np.ones(50), np.zeros(50)
    )

    def negative(r, z):
        z.p[...] = -r.p

    with pytest.raises(ConvergenceError, match="not positive definite"):
        conjugate_gradients_energy(
            Communicator(), fc, rhs, solution, hessp, prec=negative
        )


@serial_only
@pytest.mark.parametrize("where", ["start", "iteration", "true residual"])
def test_zero_preconditioned_product_of_a_nonzero_residual_raises(where):
    """r^T M r = 0 shows that the residual vanishes only if M is positive
    definite. With a nonzero residual the solve must not return as
    converged, at none of the three places that test for zero."""
    comm = Communicator()
    if where == "start":
        # M = diag(1, -1) on r = (1, 1)
        fc, rhs, solution, hessp, _, _ = dense_problem(
            np.eye(2), np.ones(2), np.zeros(2)
        )

        def prec(r, z):
            z.p[...] = np.array([1.0, -1.0]) * r.p

        with pytest.raises(ConvergenceError, match="not positive definite"):
            conjugate_gradients_energy(comm, fc, rhs, solution, hessp, prec)
        np.testing.assert_array_equal(solution.p, 0.0)
        return

    # A preconditioner that is the identity for its first applications and
    # zero from then on (M = 0 is not positive definite either).
    A = spd_matrix(50, 100.0)
    verify = where == "true residual"

    def solve(identity_applications):
        fc, rhs, solution, hessp, _, _ = dense_problem(
            A, np.ones(50), np.zeros(50)
        )
        applications = [0]

        def prec(r, z):
            applications[0] += 1
            z.p[...] = r.p if applications[0] <= identity_applications else 0

        conjugate_gradients_energy(
            comm, fc, rhs, solution, hessp, prec, verify=verify
        )
        return applications[0]

    if verify:
        # the last application of a verified solve is the one to the true
        # residual
        identity_applications = solve(np.inf) - 1
    else:
        identity_applications = 1
    with pytest.raises(ConvergenceError, match="not positive definite"):
        solve(identity_applications)


def single_precision_problem(n, condition):
    """A float32 system and its solution, from a float64 direct solve of the
    system as float32 stores it."""
    A32 = spd_matrix(n, condition, seed=7).astype(np.float32)
    b = np.random.default_rng(5).standard_normal(n).astype(np.float32)
    fc = GlobalFieldCollection((n,))
    rhs = fc.real_field("rhs", dtype=np.float32)
    rhs.p[...] = b
    solution = fc.real_field("solution", dtype=np.float32)

    def hessp(x, Ax):
        # the product in float32, not a float64 one rounded to float32
        Ax.p[...] = A32 @ x.p

    A = A32.astype(np.float64)
    return fc, rhs, solution, hessp, A, np.linalg.solve(A, b.astype(float))


@serial_only
@pytest.mark.parametrize("rtol, warns", [(1e-4, False), (1e-5, False),
                                         (9e-6, True), (1e-6, True)])
def test_single_precision_warns_below_the_energy_floor(rtol, warns):
    """A float32 solve warns when `rtol` is below the floor of this solver,
    FLOAT32_ENERGY_RTOL_FLOOR, and names the energy error, not the
    residual."""
    import warnings

    from muGrid.Solvers import FLOAT32_ENERGY_RTOL_FLOOR

    assert FLOAT32_ENERGY_RTOL_FLOOR == 1e-5
    fc, rhs, solution, hessp, _, _ = single_precision_problem(50, 1e2)
    comm = Communicator()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        conjugate_gradients_energy(
            comm, fc, rhs, solution, hessp, rtol=rtol
        )
    messages = [str(w.message) for w in caught
                if issubclass(w.category, RuntimeWarning)]
    if warns:
        assert len(messages) == 1
        assert "conjugate_gradients_energy" in messages[0]
        assert "energy error" in messages[0]
        assert "verify=True" in messages[0]
    else:
        assert messages == []


@serial_only
def test_double_precision_does_not_warn():
    import warnings

    A = spd_matrix(50, 1e2)
    fc, rhs, solution, hessp, _, _ = dense_problem(
        A, np.ones(50), np.zeros(50)
    )
    comm = Communicator()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        conjugate_gradients_energy(
            comm, fc, rhs, solution, hessp, rtol=1e-9
        )


@serial_only
@pytest.mark.parametrize("condition", [1e2])
def test_single_precision_reaches_the_energy_floor(condition):
    """At the float32 floor the true energy error of the result still meets
    the tolerance on a well-conditioned system (measured: 0.29 of it; 0.45
    at the condition number 1e3). At 1e4 it does not (1.3), see below."""
    from muGrid.Solvers import FLOAT32_ENERGY_RTOL_FLOOR as rtol

    fc, rhs, solution, hessp, A, exact = single_precision_problem(
        200, condition
    )
    conjugate_gradients_energy(
        Communicator(), fc, rhs, solution, hessp, rtol=rtol, maxiter=5000
    )
    error = solution.p.astype(float) - exact
    energy_error = np.sqrt(error @ A @ error)
    assert energy_error <= rtol * np.sqrt(exact @ A @ exact)


def verified_solve(condition, rtol, verify):
    """Solve a float32 system; returns the true energy error over the
    tolerance and the number of operator products, and whether the solve
    raised."""
    fc, rhs, solution, hessp, A, exact = single_precision_problem(
        200, condition
    )
    products = [0]

    def counted(x, Ax):
        products[0] += 1
        hessp(x, Ax)

    raised = None
    try:
        conjugate_gradients_energy(
            Communicator(), fc, rhs, solution, counted, rtol=rtol,
            maxiter=20000, verify=verify,
        )
    except ConvergenceError as error:
        raised = str(error)
    error = solution.p.astype(float) - exact
    over = np.sqrt(error @ A @ error) / (rtol * np.sqrt(exact @ A @ exact))
    return over, products[0], raised, solution.p.copy()


@serial_only
def test_single_precision_is_not_verified_by_default():
    """The check is opt-in in float32 too: the default solve is the
    unchecked one, product for product."""
    fc, rhs, solution, hessp, _, _ = single_precision_problem(200, 1e4)
    products = [0]

    def counted(x, Ax):
        products[0] += 1
        hessp(x, Ax)

    conjugate_gradients_energy(
        Communicator(), fc, rhs, solution, counted, rtol=1e-3
    )
    _, products_unchecked, _, x = verified_solve(1e4, 1e-3, False)
    _, products_checked, _, _ = verified_solve(1e4, 1e-3, True)
    assert products[0] == products_unchecked == products_checked - 1
    np.testing.assert_array_equal(solution.p, x)


@serial_only
@pytest.mark.parametrize("condition, rtol", [(1e2, 1e-4), (1e4, 1e-3)])
def test_single_precision_check_costs_one_product(condition, rtol):
    """Where the recursive residual has not drifted, the check of a float32
    solve is one operator product and leaves the result alone."""
    _, products, _, x = verified_solve(condition, rtol, False)
    over, products_verified, raised, x_verified = verified_solve(
        condition, rtol, True
    )
    assert raised is None
    assert over < 1.0
    assert products_verified == products + 1
    np.testing.assert_array_equal(x_verified, x)


@serial_only
def test_single_precision_check_restarts_and_returns():
    """Where the recursive residual has drifted but the tolerance is within
    reach, the check restarts from the true residual and the solve returns
    after a few more products (measured: 2800 instead of 2796, error 0.48
    of the tolerance instead of 0.52)."""
    _, products, raised, _ = verified_solve(1e6, 1e-3, False)
    assert raised is None
    over_verified, products_verified, raised, _ = verified_solve(
        1e6, 1e-3, True
    )
    assert raised is None
    # more than the one product of a check that finds no drift
    assert products + 1 < products_verified <= products + 10
    assert over_verified < 1.0


@serial_only
def test_single_precision_check_catches_drift():
    """At the float32 floor on an ill-conditioned system the recursive
    scalars stop the solve far from the tolerance (the defect, measured: 74
    times); the check finds that out and raises."""
    from muGrid.Solvers import FLOAT32_ENERGY_RTOL_FLOOR as rtol

    over, products, raised, _ = verified_solve(1e6, rtol, False)
    assert raised is None
    assert over > 10.0
    _, products_verified, raised, _ = verified_solve(1e6, rtol, True)
    assert raised is not None
    assert "stagnated" in raised and "float32" in raised
    assert products_verified > products


@serial_only
@pytest.mark.parametrize("condition, rtol",
                         [(1e4, 1e-5), (1e4, 1e-6), (1e6, 3e-6)])
def test_single_precision_check_raises_on_stagnation(condition, rtol):
    """Beyond what float32 can reach, the unchecked solve returns silently
    with an error above the tolerance (measured: 1.3, 16 and 258 times);
    the checked one raises. The iterate it leaves is no better than the
    unchecked result (measured: 5.4, 48 and 1220 times the tolerance): a
    restarted iteration drifts as well."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        over, _, raised, _ = verified_solve(condition, rtol, False)
        assert raised is None
        assert over > 1.0
        _, _, raised, _ = verified_solve(condition, rtol, True)
    assert raised is not None
    assert "stagnated" in raised and "float32" in raised


@serial_only
@pytest.mark.parametrize("verify", [False, True])
def test_single_precision_check_covers_a_vanished_recursive_residual(verify):
    """The recursive residual of a float32 solve can round to zero before
    any estimate is accepted, with the true residual above the tolerance:
    A = 1, b = 0.001, x_0 = 1 takes one step to x = fl(1 - fl(0.999)), a
    relative error of 1.3e-5. This exit is checked like any other."""
    rtol = 1e-5
    fc = GlobalFieldCollection((1,))
    rhs = fc.real_field("rhs", dtype=np.float32)
    rhs.p[...] = 0.001
    solution = fc.real_field("solution", dtype=np.float32)
    solution.p[...] = 1.0
    products = [0]

    def hessp(x, Ax):
        products[0] += 1
        Ax.p[...] = x.p

    conjugate_gradients_energy(
        Communicator(), fc, rhs, solution, hessp, rtol=rtol, verify=verify
    )
    exact = float(rhs.p[0])
    error = abs(float(solution.p[0]) - exact) / exact
    if not verify:
        assert products[0] == 2
        assert error == pytest.approx(1.292e-5, rel=1e-3)
    else:
        # start, step, check, step of the restart, check
        assert products[0] == 5
        assert error <= rtol


@serial_only
def test_callback_numbers_the_estimated_iterate_from_the_start():
    """`energy_error_iteration` counts like the callback's `iteration`, also
    after a restart from the true residual, where the estimator starts
    counting anew."""
    from muGrid.Solvers import FLOAT32_ENERGY_RTOL_FLOOR as rtol

    fc, rhs, solution, hessp, _, _ = single_precision_problem(200, 1e4)
    estimated = []

    def callback(iteration, state):
        assert iteration == len(estimated)
        assert ((state["energy_error_iteration"] is None)
                == (state["energy_error_sq"] is None))
        estimated.append(state["energy_error_iteration"])

    try:
        conjugate_gradients_energy(
            Communicator(), fc, rhs, solution, hessp, rtol=rtol,
            maxiter=5000, callback=callback, verify=True,
        )
    except ConvergenceError:
        # whether this solve reaches the floor is not the point here
        pass
    # a restart withdraws the estimate: it happened at the iteration before
    restarts = [i - 1 for i in range(1, len(estimated))
                if estimated[i - 1] is not None and estimated[i] is None]
    assert len(restarts) >= 1
    last_restart = 0
    for iteration, iterate in enumerate(estimated):
        if iteration - 1 in restarts:
            last_restart = iteration - 1
        if iterate is not None:
            # an estimate is one of an earlier iterate of the present
            # (restarted) iteration
            assert last_restart <= iterate < iteration


@serial_only
def test_double_precision_is_not_verified_by_default():
    """A float64 solve makes one product per iteration and one for the
    start; `verify=True` adds the check."""
    A = spd_matrix(100, 1e3)
    products = {}
    for verify in (False, True):
        fc, rhs, solution, hessp, _, counts = dense_problem(
            A, np.ones(100), np.zeros(100)
        )
        iterations = []
        conjugate_gradients_energy(
            Communicator(), fc, rhs, solution, hessp, verify=verify,
            callback=lambda it, state: iterations.append(it),
        )
        products[verify] = counts["hessp"] - max(iterations)
        np.testing.assert_allclose(
            solution.p, np.linalg.solve(A, np.ones(100)), rtol=1e-5
        )
    assert products[False] == 1
    assert products[True] == 2


# ---------------------------------------------------------------------------
# The solver on a grid: MPI, GPU and single precision
# ---------------------------------------------------------------------------

NB_GRID_PTS = (32, 32)
GRID_SPACING = 1 / NB_GRID_PTS[0]


def global_coefficient_and_rhs():
    """Coefficient c and right-hand side of the screened Poisson problem
    (-Laplace + c) u = f on the whole grid, the same on every rank."""
    x, y = np.meshgrid(
        *(np.arange(n) / n for n in NB_GRID_PTS), indexing="ij"
    )
    c = 1 + 1e4 * (np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)) ** 2
    rng = np.random.default_rng(6)
    return c, rng.standard_normal(NB_GRID_PTS)


def global_reference(rtol, d_min, warm_start):
    """Serial numpy solve of the whole problem with the reference algorithm,
    Jacobi preconditioned."""
    c, f = global_coefficient_and_rhs()

    def matvec(v):
        u = v.reshape(NB_GRID_PTS)
        laplace = sum(
            np.roll(u, 1, axis) + np.roll(u, -1, axis) - 2 * u
            for axis in range(2)
        )
        return (-laplace / GRID_SPACING**2 + c * u).ravel()

    diagonal = (4 / GRID_SPACING**2 + c).ravel()
    x0 = (f / c).ravel() if warm_start else np.zeros(f.size)
    x, iterations, _, _ = reference_cg(
        matvec, lambda r: r / diagonal, f.ravel(), x0, rtol,
        ReferenceEstimate(d_min=d_min),
    )
    return x.reshape(NB_GRID_PTS), iterations


def to_host(array):
    return array.get() if hasattr(array, "get") else np.asarray(array)


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("warm_start", [False, True])
@pytest.mark.parametrize("d_min", [0, 10])
def test_grid_solve_matches_serial_reference(
    comm, device, dtype, warm_start, d_min
):
    """A distributed solve, on the host or the device, makes the same number
    of iterations as the serial reference on the whole grid and returns its
    solution: the stopping test uses global scalars only."""
    skip_if_gpu_unavailable(device)
    xp = get_array_module(device)
    # single precision carries the recursion to about 1e-5 of the energy
    rtol = 1e-6 if dtype == np.float64 else 1e-4

    laplace = muGrid.LaplaceOperator(2, -1.0 / GRID_SPACING**2)
    engine = muGrid.FFTEngine(
        NB_GRID_PTS, comm, ghosts=laplace, device=create_device(device)
    )
    ox, oy = engine.subdomain_locations
    lx, ly = engine.nb_subdomain_grid_pts
    c_global, f_global = global_coefficient_and_rhs()
    local = (slice(ox, ox + lx), slice(oy, oy + ly))
    c = xp.asarray(c_global[local], dtype=dtype)
    diagonal = 4 / GRID_SPACING**2 + c

    fc = engine.real_space_collection
    rhs = fc.real_field("rhs", dtype=dtype)
    solution = fc.real_field("solution", dtype=dtype)
    rhs.p[...] = xp.asarray(f_global[local], dtype=dtype)
    if warm_start:
        solution.p[...] = xp.asarray((f_global / c_global)[local], dtype=dtype)

    def hessp(x_field, Ax_field):
        engine.communicate_ghosts(x_field)
        laplace.apply(x_field, Ax_field)
        Ax_field.p[...] += c * x_field.p

    def jacobi(r, z):
        z.p[...] = r.p / diagonal

    # The reference does not have the check of a float32 solve, which may
    # add iterations (see test_grid_solve_is_verified_in_single_precision)
    iterations = []
    conjugate_gradients_energy(
        comm, fc, rhs, solution, hessp, prec=jacobi, rtol=rtol, d_min=d_min,
        callback=lambda it, state: iterations.append(it), verify=False,
    )

    x_ref, iterations_ref = global_reference(rtol, d_min, warm_start)
    if dtype == np.float64:
        assert max(iterations) == iterations_ref
        tolerance = 1e-9
    else:
        # round-off in single precision may shift the stopping iteration
        assert abs(max(iterations) - iterations_ref) <= 2
        tolerance = 1e-3
    scale = np.abs(x_ref).max()
    np.testing.assert_allclose(
        to_host(solution.p), x_ref[local], atol=tolerance * scale
    )


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("warm_start", [False, True])
def test_grid_solve_is_verified_in_single_precision(comm, device, warm_start):
    """The check of a float32 solve on a distributed grid, host or device:
    it makes the same decisions on every rank, makes no fewer iterations
    than the unchecked solve and returns the solution."""
    skip_if_gpu_unavailable(device)
    xp = get_array_module(device)
    dtype = np.float32
    rtol = 1e-4

    laplace = muGrid.LaplaceOperator(2, -1.0 / GRID_SPACING**2)
    engine = muGrid.FFTEngine(
        NB_GRID_PTS, comm, ghosts=laplace, device=create_device(device)
    )
    ox, oy = engine.subdomain_locations
    lx, ly = engine.nb_subdomain_grid_pts
    c_global, f_global = global_coefficient_and_rhs()
    local = (slice(ox, ox + lx), slice(oy, oy + ly))
    c = xp.asarray(c_global[local], dtype=dtype)
    diagonal = 4 / GRID_SPACING**2 + c

    fc = engine.real_space_collection
    rhs = fc.real_field("rhs", dtype=dtype)
    solution = fc.real_field("solution", dtype=dtype)
    rhs.p[...] = xp.asarray(f_global[local], dtype=dtype)

    products = [0]

    def hessp(x_field, Ax_field):
        products[0] += 1
        engine.communicate_ghosts(x_field)
        laplace.apply(x_field, Ax_field)
        Ax_field.p[...] += c * x_field.p

    def jacobi(r, z):
        z.p[...] = r.p / diagonal

    counts = {}
    for verify in (False, True):
        products[0] = 0
        if warm_start:
            solution.p[...] = xp.asarray(
                (f_global / c_global)[local], dtype=dtype
            )
        else:
            solution.p[...] = 0
        iterations = []
        conjugate_gradients_energy(
            comm, fc, rhs, solution, hessp, prec=jacobi, rtol=rtol,
            callback=lambda it, state: iterations.append(it), verify=verify,
        )
        counts[verify] = (max(iterations), products[0])

    # unchecked: one product per iteration and one for the start
    assert counts[False][1] == counts[False][0] + 1
    assert counts[True][0] >= counts[False][0]
    assert counts[True][1] > counts[True][0] + 1

    x_ref, _ = global_reference(1e-10, 0, warm_start)
    scale = np.abs(x_ref).max()
    np.testing.assert_allclose(
        to_host(solution.p), x_ref[local], atol=1e-3 * scale
    )
