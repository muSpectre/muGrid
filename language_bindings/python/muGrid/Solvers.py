"""
Matrix-free, MPI-parallel Krylov solvers for symmetric positive definite
systems :math:`A x = b` on muGrid fields.

The solvers take the operator as a callable ``hessp(input, output)`` that
writes :math:`A p` and an optional preconditioner ``prec(input, output)``
that writes :math:`M r` with :math:`M \\approx A^{-1}` symmetric positive
definite. Vector updates go through :mod:`muGrid.linalg` (host or device);
global inner products are local reductions summed with ``comm.sum``.

Unless stated otherwise, convergence is declared on the true residual
:math:`r = b - A x`,

.. math::

    \\|b - A x\\|_2 \\le \\max(\\mathrm{rtol}\\,\\|b\\|_2,\\; \\mathrm{atol}),

never on the recursively updated residual alone, because the recurrence
drifts from :math:`b - A x` by rounding and in single precision that drift
reaches the order of the tolerance.

- :func:`conjugate_gradients` -- standard preconditioned CG.
- :func:`conjugate_gradients_pipelined` -- Ghysels--Vanroose pipelined CG
  with one (non-blocking) global reduction per iteration and residual
  replacement.
- :func:`conjugate_gradients_energy` -- preconditioned CG stopped on an
  estimate of the energy-norm error (:class:`EnergyErrorEstimate`) instead
  of the residual.
"""

import warnings

import numpy as np

from . import linalg


class ConvergenceError(RuntimeError):
    """
    Raised when an iterative solver fails to converge. Subclasses
    ``RuntimeError``, so handlers written for ``RuntimeError`` also catch
    it; catching it specifically avoids masking unrelated runtime errors
    (e.g. out-of-memory) as non-convergence.
    """


#: Nesting depth of the solves running now (see _WorkFields).
_work_field_depth = 0


class _WorkFields:
    """The work fields of one solver call, kept in the collection for the next.

    A field is named after the solver, its role, dtype, component shape and
    sub-point type, and the nesting depth of the call. Consecutive solves on
    one collection therefore reuse the same fields instead of allocating and
    freeing a set of full vectors per solve -- with muGrid's default device
    allocator a malloc/free pair each, which at 512^3 on MI300A cost tens to
    hundreds of milliseconds per solve. A solve nested inside another's
    ``hessp``, ``prec`` or ``callback`` runs one level deeper and so gets
    fields of its own instead of overwriting the caller's, and a float32
    solve after a float64 one gets float32 fields.

    The fields are zeroed when handed out and stay registered in the
    collection after the solve; a callback that wants to keep one beyond the
    solve must copy it.
    """

    def __init__(self, fc, solver):
        self._fc = fc
        self._solver = solver
        self._depth = None

    def __enter__(self):
        global _work_field_depth
        self._depth = _work_field_depth
        _work_field_depth += 1
        return self

    def field(self, role, like, dtype):
        """A zeroed field shaped like `like`, in `dtype`."""
        components = tuple(like.components_shape)
        shape = "x".join(str(n) for n in components) or "scalar"
        name = (f"{self._solver}-work{self._depth}-{role}-"
                f"{np.dtype(dtype).name}-{shape}-{like.sub_division}")
        field = self._fc.real_field(name, components,
                                    sub_pt=like.sub_division, dtype=dtype)
        field.set_zero()
        return field

    def __exit__(self, *exc):
        global _work_field_depth
        _work_field_depth -= 1
        return False


#: The work fields of each solver: (role, only with a preconditioner). What
#: `prepare` makes; the tests hold it against what the solvers ask for.
_WORK_ROLES = {
    "cg": (("residual", False), ("search-direction", False),
           ("preconditioned-residual", True), ("hessian-product", False)),
    "cg-energy": (("residual", False), ("search-direction", False),
                  ("preconditioned-residual", True),
                  ("hessian-product", False)),
    "pcg": tuple((role, False) for role in (
        "residual", "prec-residual", "w", "m", "n", "p", "s", "q", "z")),
}


def prepare(solver, fc, b, prec=None, depth=0):
    """
    Make the work fields of a solver, as part of the set-up.

    A solver keeps its work fields in the collection from one solve to the
    next, and its first solve makes them. ``prepare`` makes them without
    solving, so that every solve, the first included, asks for no buffer
    once ``muGrid.memory.commit()`` was called::

        prepare(conjugate_gradients, fc, b, prec=prec)
        muGrid.memory.commit()
        conjugate_gradients(comm, fc, b, x, hessp=hessp, prec=prec)

    Parameters
    ----------
    solver : callable
        :func:`conjugate_gradients`, :func:`conjugate_gradients_energy` or
        :func:`conjugate_gradients_pipelined`.
    fc : muGrid.GlobalFieldCollection, muGrid.LocalFieldCollection, or
            muGrid.CartesianDecomposition
        Collection that the solve will be given.
    b : muGrid.Field
        A field like the right-hand side: its component shape, sub-point
        type and dtype are those of the work fields. Not modified.
    prec : callable, optional
        The preconditioner that the solve will be given. Its ``prepare`` is
        called, if it has one.
    depth : int, optional
        0 (default) for a solve called directly; 1 for a solve inside the
        ``hessp``, ``prec`` or ``callback`` of another, and so on.
    """
    names = {conjugate_gradients: "cg",
             conjugate_gradients_energy: "cg-energy",
             conjugate_gradients_pipelined: "pcg"}
    if solver not in names:
        raise ValueError(
            "prepare knows the work fields of conjugate_gradients, "
            "conjugate_gradients_energy and conjugate_gradients_pipelined; "
            "for another solver, run its first solve during the set-up")
    dtype = getattr(b, "dtype", np.float64)
    work = _WorkFields(fc, names[solver])
    work._depth = depth
    fields = [work.field(role, b, dtype)
              for role, with_prec_only in _WORK_ROLES[names[solver]]
              if prec is not None or not with_prec_only]
    # On a device, a reduction works in an area that its first call makes:
    # run those of the solver once (the values do not matter)
    x, y = fields[:2]
    linalg.norm_sq(x)
    linalg.vecdot(x, y)
    if solver is conjugate_gradients:
        linalg.axpy_norm_sq(0.0, x, y)
    elif solver is conjugate_gradients_pipelined:
        linalg.pipelined_cg_dots(*fields[:3])
    if prec is not None and hasattr(prec, "prepare"):
        prec.prepare(b)


#: Relative tolerance below which a float32 solve cannot certify convergence.
#: float32 eps is 1.19e-7, so the *true* residual ``b - Ax`` stagnates around
#: here even though the recursively updated CG residual keeps shrinking.
#: Asking for less is asking for something arithmetic cannot deliver.
FLOAT32_RTOL_FLOOR = 1e-6


def _warn_unreachable_rtol(dtype, rtol, solver):
    """Warn once if a single-precision solve is given a tolerance below the
    float32 accuracy floor."""
    if (np.dtype(dtype) == np.dtype(np.float32)
            and 0.0 < rtol < FLOAT32_RTOL_FLOOR):
        warnings.warn(
            f"{solver}: rtol={rtol:.1e} is below the float32 solve accuracy "
            f"floor (~{FLOAT32_RTOL_FLOOR:.0e}). The true residual b - Ax "
            "cannot reach it -- only the recursive residual can -- so the "
            "solve will raise ConvergenceError once the true residual "
            "stagnates (or at maxiter). Use a looser rtol or a float64 "
            "right-hand side.",
            RuntimeWarning,
            stacklevel=3,
        )


#: Relative energy-norm tolerance below which a float32 solve stopped on the
#: energy-error estimate (:func:`conjugate_gradients_energy`) is unreliable.
#: The estimate is built from recursively updated scalars, which keep
#: shrinking after the true error has stagnated at the accuracy attainable in
#: float32. Measured on dense systems with logarithmically spread
#: eigenvalues, the true relative energy error stagnates at 4e-7, 2e-6 and
#: 1e-5 for the condition numbers 1e2, 1e4 and 1e6.
FLOAT32_ENERGY_RTOL_FLOOR = 1e-5


def _warn_unreliable_energy_rtol(dtype, rtol, solver):
    """Warn if a single-precision solve stopped on the energy-error estimate
    is given a tolerance below the float32 floor of that estimate."""
    if (np.dtype(dtype) == np.dtype(np.float32)
            and 0.0 < rtol < FLOAT32_ENERGY_RTOL_FLOOR):
        warnings.warn(
            f"{solver}: rtol={rtol:.1e} is below the float32 floor of the "
            f"energy error estimate (~{FLOAT32_ENERGY_RTOL_FLOOR:.0e}). The "
            "estimate is built from recursively updated scalars, which keep "
            "decreasing after the true energy error has stagnated. The "
            "solve then returns with a true energy error above the "
            "tolerance (with verify=True it raises ConvergenceError "
            "instead). Use a looser rtol or a float64 right-hand side.",
            RuntimeWarning,
            stacklevel=3,
        )


def _reject_indefinite_preconditioner(rz, rr, tol_sq, iteration,
                                      solver="conjugate_gradients"):
    """Raise if ``r^T M r`` is not positive for a residual above the
    tolerance: the preconditioner M is then not positive definite, and the
    step lengths CG derives from it are meaningless."""
    if rz <= 0.0 and rr > tol_sq:
        raise ConvergenceError(
            f"{solver}: r^T M r = {rz:.6e} is not positive at iteration "
            f"{iteration} while |r|^2 = {rr:.6e} is above the tolerance "
            f"{tol_sq:.6e}; the preconditioner is not positive definite."
        )


def _reject_zero_rz_of_nonzero_residual(comm, r, iteration, solver):
    """Raise if the residual ``r``, whose ``r^T M r`` is exactly zero, does
    not vanish itself: the preconditioner M is then not positive definite.
    This costs one global reduction, on a path taken once per solve."""
    rr = float(comm.sum(linalg.norm_sq(r)))
    if rr > 0.0:
        raise ConvergenceError(
            f"{solver}: r^T M r is zero at iteration {iteration} while "
            f"|r|^2 = {rr:.6e} is not; the preconditioner is not positive "
            "definite."
        )


def _reject_non_finite(value, what, iteration, dtype, solver):
    """Raise ConvergenceError if ``value`` is NaN or infinite.

    The two causes need different diagnoses, so they get different messages.
    An infinity here is almost always dynamic range rather than a modelling
    error: the reductions accumulate (and return) in double, so an infinite
    inner product means the *fields* themselves carry values whose squares
    leave the range of the work dtype.
    """
    if value != value:  # NaN
        raise ConvergenceError(
            f"{solver}: {what} became NaN at iteration {iteration}. Either the "
            "operator is not positive definite, or the input contains NaN, or "
            f"an intermediate field overflowed the {np.dtype(dtype).name} range "
            "and a subsequent inf - inf produced NaN. If the operator has a "
            "large norm, rescale it or use a float64 right-hand side."
        )
    if value in (float("inf"), float("-inf")):
        raise ConvergenceError(
            f"{solver}: {what} overflowed to {value} at iteration "
            f"{iteration}. The iterate has grown beyond the dynamic range of "
            f"the {np.dtype(dtype).name} work fields, which means the solve is "
            "diverging. Rescale the operator and right-hand side, improve the "
            "preconditioner, or use a float64 right-hand side."
        )


def conjugate_gradients(
        comm,
        fc,
        b,
        x,
        hessp: callable,
        prec: callable = None,
        tol: float = None,
        maxiter: int = 1000,
        callback: callable = None,
        timer=None,
        rtol: float = None,
        atol: float = 0.0,
        residual=None,
):
    """
    Preconditioned conjugate gradients (Hestenes--Stiefel) for the
    matrix-free solution of :math:`A x = b` with :math:`A` symmetric positive
    definite, given only through ``hessp``.

    Starting from :math:`r_0 = b - A x_0`, :math:`z_0 = M r_0`,
    :math:`p_0 = z_0`, each iteration computes

    .. math::

        \\alpha_k = \\frac{r_k^T z_k}{p_k^T A p_k},\\quad
        x_{k+1} = x_k + \\alpha_k p_k,\\quad
        r_{k+1} = r_k - \\alpha_k A p_k,

        z_{k+1} = M r_{k+1},\\quad
        \\beta_k = \\frac{r_{k+1}^T z_{k+1}}{r_k^T z_k},\\quad
        p_{k+1} = z_{k+1} + \\beta_k p_k .

    In exact arithmetic the iterate minimises the :math:`A`-norm of the
    error over the Krylov space
    :math:`\\mathcal{K}_k(MA, M r_0)`, and the error contracts at least as

    .. math::

        \\|x_k - x^*\\|_A \\le 2 \\left(
        \\frac{\\sqrt{\\kappa} - 1}{\\sqrt{\\kappa} + 1}\\right)^k
        \\|x_0 - x^*\\|_A, \\qquad \\kappa = \\kappa(MA).

    Each iteration costs one ``hessp``, one ``prec``, three global
    reductions (:math:`p^T A p`, :math:`r^T r` fused into the residual
    update, :math:`r^T z`) and four vector updates. Without a preconditioner
    :math:`z` is aliased to :math:`r`, so four work fields are used with
    and three without.

    When the recursive residual meets the tolerance, the true residual
    :math:`b - A x` is recomputed (one extra ``hessp``). If it meets the
    tolerance the solve returns; otherwise CG restarts from it
    (:math:`p = M(b - Ax)`), and if the true residual has not decreased since
    the previous such check, the attainable accuracy for the working
    precision has been reached and :class:`ConvergenceError` is raised.

    The work fields take the dtype of `b`, so a float32 right-hand side gives
    a single-precision solve throughout; for float32, a `rtol` below
    :data:`FLOAT32_RTOL_FLOOR` triggers a :class:`RuntimeWarning`.

    The work fields are registered in `fc` and stay there for the next
    solve, which reuses them instead of allocating new ones; a `callback`
    that wants to keep the vectors it is given must copy them.

    Parameters
    ----------
    comm : muGrid.Communicator
        Communicator for parallel processing.
    fc : muGrid.GlobalFieldCollection, muGrid.LocalFieldCollection, or
         muGrid.CartesianDecomposition
        Collection holding the work fields of the CG algorithm. They are
        named ``cg-work<depth>-<role>-...`` and stay registered in the
        collection after the solve for the next one to reuse; pass
        ``field_names`` to ``FileIONetCDF.register_field_collection`` to
        leave them out of a file.
    b : muGrid.Field
        Right-hand side vector.
    x : muGrid.Field
        Initial guess for the solution (modified in place).
    hessp : callable
        Function that computes the product of the matrix A with a vector.
        Signature: hessp(input_field, output_field) where both are muGrid.Field.
    prec : callable, optional
        Function that applies the preconditioner M to a vector r: z = M r.
        Signature: prec(input_field, output_field) where both are muGrid.Field.
        M must be symmetric positive definite. If None, no preconditioning is
        applied (M is the identity).
    tol : float, optional
        Deprecated alias for `atol`, which selects the purely absolute
        criterion ``||b - Ax|| <= tol`` (it also sets ``rtol = 0`` unless
        `rtol` is given explicitly) and emits a :class:`DeprecationWarning`.
        Use `rtol`/`atol` instead.
    maxiter : int, optional
        Maximum number of iterations. The default is 1000.
    callback : callable, optional
        Function called once before the first iteration (with iteration 0)
        and after each iteration, with signature
        ``callback(iteration, state_dict)`` where state_dict contains:

        - "x": solution field
        - "r": residual field (recursive)
        - "p": search direction field
        - "z": preconditioned residual field (the same field as "r" when
          `prec` is None)
        - "rr": global squared residual norm :math:`r^T r`
        - "rz": global inner product :math:`r^T z`
    timer : muGrid.Timer, optional
        Timer object for performance profiling. If provided, the solver will
        record timing for the individual solver operations (Hessian-vector
        products, preconditioner applications, dot products and vector
        updates).
    rtol : float, optional
        Relative tolerance: convergence when ``||b - Ax|| <= rtol * ||b||``.
        The default is 1e-6. A relative criterion is robust against the
        scale of the right-hand side and the grid size; an absolute one is
        unreachable in double precision when ``||b||`` is large.
    atol : float, optional
        Absolute tolerance: convergence when ``||b - Ax|| <= atol``,
        whichever of the two criteria is weaker. The default is 0 (purely
        relative convergence).
    residual : muGrid.Field, optional
        If given, the final residual ``r = b - Ax`` is copied into this field
        on (converged) return -- CG maintains it anyway, so this costs one
        field copy instead of an extra operator apply. Used e.g. for
        adjoint-corrected (Lagrangian) objective evaluation with truncated
        solves.

    Returns
    -------
    x : muGrid.Field
        Solution to the system Ax = b (same as input field x).

    Raises
    ------
    ConvergenceError
        If the algorithm does not converge within maxiter iterations; if the
        true residual ``b - Ax`` stagnates above the tolerance (convergence
        is only declared on it, never on the recursive residual alone, at the
        cost of one operator apply on success); if ``p^T A p`` or
        ``r^T M r`` is not positive, i.e. the operator or the preconditioner
        is not positive definite; or if the residual becomes NaN or infinite.
    """
    if tol is not None:
        warnings.warn(
            "`tol` is deprecated; use `atol` for an absolute or `rtol` for "
            "a relative convergence criterion",
            DeprecationWarning,
            stacklevel=2,
        )
        atol = tol
        if rtol is None:
            rtol = 0.0
    if rtol is None:
        rtol = 1e-6

    # Timer context manager (no-op if timer is None)
    from contextlib import nullcontext

    def timed(name):
        return timer(name) if timer is not None else nullcontext()

    # Without a preconditioner, the preconditioned residual z is identically r,
    # so alias z onto r and skip the apply instead of allocating (and copying
    # into) a fourth full work vector. This saves one value per degree of
    # freedom of memory and one vector copy per iteration.
    unpreconditioned = prec is None
    if unpreconditioned:
        def prec(src, dst):  # z is aliased to r; nothing to apply
            return None

    # Match the precision of the work fields to the right-hand side, so a
    # single-precision (float32) solve stays in single precision throughout
    # (and a default double-precision solve is unchanged).
    dtype = getattr(b, "dtype", np.float64)
    _warn_unreachable_rtol(dtype, rtol, "conjugate_gradients")

    with _WorkFields(fc, "cg") as work:
        with timed("startup"):
            # Create temporary fields with matching component shape
            # r: residual field
            # p: search direction field
            # z: preconditioned search direction field (aliased to r if no prec)
            # Ap: Hessian product field
            r = work.field("residual", b, dtype)
            p = work.field("search-direction", b, dtype)
            if unpreconditioned:
                z = r
            else:
                z = work.field("preconditioned-residual", b, dtype)
            Ap = work.field("hessian-product", b, dtype)

            # Initial residual: r = b - A*x
            hessp(x, Ap)
            # r = b (copy)
            linalg.copy(b, r)
            # r = r - Ap = b - A*x (axpy with alpha=-1)
            linalg.axpy(-1.0, Ap, r)

            # preconditioner
            with timed("prec"):
                prec(r, z)

            # Initial search direction: p = z
            linalg.copy(z, p)

            with timed("dot_rr"):
                bb = comm.sum(linalg.norm_sq(b))
                rr = comm.sum(linalg.norm_sq(r))
                rz = comm.sum(linalg.vecdot(r, z))

            # Convergence threshold on the squared residual norm:
            # ||r|| <= max(rtol * ||b||, atol)
            tol_sq = max(rtol * rtol * float(bb), atol * atol)

            if callback:
                callback(0, {"x": x, "r": r, "p": p, "z": z, "rr": rr, "rz": rz})

            rr_val = float(rr)

            if rr_val <= tol_sq:
                if residual is not None:
                    linalg.copy(r, residual)
                return x
            _reject_indefinite_preconditioner(float(rz), rr_val, tol_sq, 0)

            # True squared residual at the previous failed convergence check,
            # to tell a solve that is still converging from one that has
            # stagnated at its attainable accuracy.
            last_true_rr = None

        with timed("iteration"):
            for iteration in range(maxiter):
                # Compute Hessian product: Ap = A * p
                with timed("hessp"):
                    hessp(p, Ap)

                # Compute pAp for step size
                with timed("dot_pAp"):
                    pAp = comm.sum(linalg.vecdot(p, Ap))

                # Guard the curvature term *before* dividing by it. A non-finite
                # pAp silently gives alpha = 0, which leaves x untouched and rr
                # unchanged for every remaining iteration -- a stall that looks
                # exactly like slow convergence. p^T A p is formed directly from
                # p, so for a positive definite operator it is positive; zero or
                # negative means the operator is singular along p or indefinite.
                # CG on an indefinite operator does not converge to the solution;
                # without this check it would iterate silently up to maxiter.
                pAp_val = float(pAp)
                _reject_non_finite(pAp_val, "the curvature p^T A p", iteration,
                                   dtype, "conjugate_gradients")
                if pAp_val <= 0.0:
                    raise ConvergenceError(
                        "conjugate_gradients: the curvature p^T A p = "
                        f"{pAp_val:.6e} is not positive at iteration "
                        f"{iteration}; the operator is not positive definite "
                        "(singular along the search direction or indefinite)."
                    )

                # Compute alpha
                alpha = rz / pAp

                # A zero step on a residual that has not converged cannot make
                # progress; with pAp already checked this means rz = 0, i.e. an
                # indefinite preconditioner.
                if alpha == 0.0:
                    raise ConvergenceError(
                        "conjugate_gradients: the step length is zero at "
                        f"iteration {iteration} while |r|^2 = {rr_val:.6e} is "
                        f"above the tolerance {tol_sq:.6e}; the preconditioned "
                        "residual is orthogonal to the residual, which means the "
                        "preconditioner is not positive definite."
                    )

                # Update solution: x += alpha * p
                with timed("update_x"):
                    linalg.axpy(alpha, p, x)

                # Update residual: r -= alpha * Ap, and this rank's |r|^2
                with timed("update_r"):
                    local_rr = linalg.axpy_norm_sq(-alpha, Ap, r)

                # apply preconditioner z=P*r
                with timed("prec"):
                    prec(r, z)

                # r^T z and |r|^2 in one global reduction: nothing reads |r|^2
                # before this point, so it can wait for r^T z and share its
                # allreduce -- one global synchronisation per iteration fewer
                # (CG has three: p^T A p, |r|^2, r^T z).
                with timed("dot_rz"):
                    next_rr, next_rz = comm.sum(
                        np.array([local_rr, linalg.vecdot(r, z)]))

                next_rr_val = float(next_rr)

                if callback:
                    with timed("callback"):
                        callback(
                            iteration + 1,
                            {
                                "x": x,
                                "r": r,
                                "p": p,
                                "z": z,
                                "rr": next_rr,
                                "rz": next_rz,
                            },
                        )

                # NaN means a non-positive-definite operator; an infinity means
                # the iterate has outgrown the work fields' dynamic range.
                _reject_non_finite(next_rr_val, "the squared residual |r|^2",
                                   iteration, dtype, "conjugate_gradients")

                if next_rr_val <= tol_sq:
                    # The recursive residual says converged; only the true one
                    # may decide. The recurrence drifts from b - Ax by rounding,
                    # and in float32 the drift reaches the tolerance (measured:
                    # stopping on the recursive residual at rtol 1e-5 left a
                    # true relative residual of 1.01e-5). One
                    # operator apply; on failure CG restarts from the true
                    # residual, and raises once that stops decreasing.
                    with timed("true_residual"):
                        hessp(x, Ap)
                        linalg.copy(b, r)
                        linalg.axpy(-1.0, Ap, r)
                        true_rr = float(comm.sum(linalg.norm_sq(r)))
                    _reject_non_finite(true_rr, "the true squared residual "
                                       "|b - Ax|^2", iteration, dtype,
                                       "conjugate_gradients")
                    if true_rr <= tol_sq:
                        if residual is not None:
                            linalg.copy(r, residual)
                        return x
                    if last_true_rr is not None and true_rr >= last_true_rr:
                        raise ConvergenceError(
                            "conjugate_gradients: the true residual |b - Ax| = "
                            f"{np.sqrt(true_rr):.6e} has stagnated above the "
                            f"tolerance {np.sqrt(tol_sq):.6e} at iteration "
                            f"{iteration} (the recursive residual is "
                            f"{np.sqrt(next_rr_val):.6e}); the requested "
                            f"accuracy is not attainable in "
                            f"{np.dtype(dtype).name} for this system. Loosen "
                            "rtol or use float64."
                        )
                    last_true_rr = true_rr
                    with timed("prec"):
                        prec(r, z)
                    with timed("dot_rz"):
                        rz = comm.sum(linalg.vecdot(r, z))
                    rr_val = true_rr
                    _reject_indefinite_preconditioner(float(rz), rr_val, tol_sq,
                                                      iteration)
                    with timed("update_p"):
                        linalg.copy(z, p)
                    continue

                # r^T M r is positive for a positive definite preconditioner M
                # and r != 0; checked here, past the convergence test, where r
                # is known not to be negligible.
                _reject_indefinite_preconditioner(float(next_rz), next_rr_val,
                                                  tol_sq, iteration)

                # Compute beta
                beta = next_rz / rz
                # Carry the residual and its preconditioned inner product into the
                # next iteration (rr_val is what the guards above report).
                rz = next_rz
                rr_val = next_rr_val

                # Update search direction: p = z + beta * p
                with timed("update_p"):
                    linalg.axpby(1.0, z, beta, p)

        raise ConvergenceError(
            "Preconditioned conjugate gradient algorithm did not converge in "
            f"{maxiter} iterations (recursive |r| = {np.sqrt(rr_val):.6e}, "
            f"tolerance {np.sqrt(tol_sq):.6e})"
        )


class EnergyErrorEstimate:
    """
    Lower estimate of the energy-norm error of conjugate gradients, with an
    adaptively chosen delay.

    CG makes steps that are orthogonal in the energy (:math:`A`) inner
    product, so the squared energy error of iterate :math:`x_k` is the sum
    of the squared lengths of all steps still to come,

    .. math::

        \\|x - x_k\\|_A^2 = \\sum_{j \\ge k} \\Delta_j, \\qquad
        \\Delta_j = \\alpha_j\\, r_j^T z_j = \\|x_{j+1} - x_j\\|_A^2 .

    The :math:`\\Delta_j` are products of scalars CG computes anyway.
    Keeping only the steps made so far, :math:`j = k, \\dots, k + d - 1`,
    gives a lower estimate of the error of :math:`x_k` that is available
    :math:`d` iterations later (Strakoš & Tichý 2002). The delay :math:`d`
    must be long enough for the neglected rest of the sum to be small. The
    rule of Meurant, Papež & Tichý (2021) decides this from the scalars
    alone: the estimate for iterate :math:`\\ell` is accepted at iteration
    :math:`k` when

    .. math::

        \\frac{S\\, \\Delta_k}{\\sum_{j=\\ell}^{k-1} \\Delta_j} \\le \\tau ,

    where :math:`S\\,\\Delta_k` estimates the neglected rest (see
    :meth:`_safety_factor`). The rule aims at an estimate of at least
    :math:`1 - \\tau` times the true squared error. This is a heuristic,
    because the rest of the sum can only be guessed from the past; that the
    estimate never exceeds the true error is certain.

    The object holds scalars only, which are the same on every MPI rank. It
    is fed once per CG iteration::

        estimator = EnergyErrorEstimate()
        ...
        estimator.update(alpha, rz)      # alpha_k and r_k^T z_k
        if estimator.error_sq is not None:
            ...                          # estimate of |x - x_l|_A^2,
                                         # l = estimator.iteration

    Parameters
    ----------
    tau : float, optional
        Targeted relative underestimation of the squared error, between 0
        and 1. Smaller values give a sharper estimate and a longer delay.
        The default 0.25 is the value recommended by Meurant, Papež & Tichý.
    d_min : int, optional
        Minimal number of steps an estimate must contain. The default 0
        leaves the delay to the adaptive rule alone. A larger value guards
        against accepting an estimate too early when CG stagnates for a
        while and then converges on, which the adaptive rule cannot foresee.

    Attributes
    ----------
    error_sq : float or None
        Latest accepted estimate of :math:`\\|x - x_\\ell\\|_A^2`; None
        until the first estimate is accepted.
    iteration : int or None
        The iterate :math:`\\ell` that `error_sq` belongs to (0 is the
        start vector). Later iterates have a smaller error.
    initial_error_sq : float
        Sum of all steps so far: the estimate of
        :math:`\\|x - x_0\\|_A^2`, which grows towards the true value.

    References
    ----------
    Z. Strakoš, P. Tichý, On error estimation in the conjugate gradient
    method and why it works in finite precision computations, Electron.
    Trans. Numer. Anal. 13 (2002) 56-80.

    G. Meurant, J. Papež, P. Tichý, Accurate error estimation in CG, Numer.
    Algorithms 88 (2021) 1337-1359.
    """

    #: An earlier iterate takes part in the safety factor only while its
    #: estimated squared error is less than this factor above the one of the
    #: iterate being estimated (Meurant, Papež & Tichý use 1e4).
    SAFETY_WINDOW = 1e4

    def __init__(self, tau=0.25, d_min=0):
        if not 0.0 < tau < 1.0:
            raise ValueError(f"tau must lie between 0 and 1, got {tau}")
        if d_min < 0:
            raise ValueError(f"d_min must not be negative, got {d_min}")
        self.tau = tau
        self.d_min = d_min
        # steps[j] = Delta_j, the squared energy length of CG step j
        self._steps = []
        # tails[j] = Delta_j + ... + Delta_k with k the latest step: the
        # current lower estimate of the squared error of iterate j
        self._tails = []
        # residuals[j] = r_j^T z_j of iterate j
        self._residuals = []
        # the iterate whose error is estimated next (l in the docstring)
        self._next = 0
        self.error_sq = None
        self.iteration = None

    @property
    def initial_error_sq(self):
        return self._tails[0] if self._tails else 0.0

    def update(self, alpha, rz):
        """
        Register one CG step and accept the estimates that have become
        reliable.

        Parameters
        ----------
        alpha : float
            Step length :math:`\\alpha_k = r_k^T z_k / p_k^T A p_k`.
        rz : float
            :math:`r_k^T z_k` of the residual *before* the step.
        """
        step = float(alpha) * float(rz)
        self._steps.append(step)
        self._residuals.append(float(rz))
        # every earlier iterate is one step further from the solution than
        # was known so far
        self._tails = [tail + step for tail in self._tails] + [step]

        # An estimate is the sum of the steps next, ..., k. It is split into
        # the latest step and the steps before it (`previous`); the latest
        # step, scaled by the safety factor, stands for the neglected rest
        # of the sum.
        #
        # The loop accepts estimates for consecutive iterates as long as the
        # rule holds, so a fast phase of convergence shortens the delay
        # again. As in the reference implementation of Meurant, Papež &
        # Tichý, `previous` must contain at least two steps.
        if len(self._steps) - 1 - self._next < 2:
            return
        neglected = self._safety_factor() * step
        while len(self._steps) - 1 - self._next >= 2:
            previous = float(np.sum(self._steps[self._next:-1]))
            reliable = previous > 0.0 and neglected / previous <= self.tau
            long_enough = len(self._steps) - self._next >= self.d_min
            if not (reliable and long_enough):
                break
            self.error_sq = previous + step
            self.iteration = self._next
            self._next += 1

    def error_per_residual(self, window=5):
        """
        Largest ratio of the estimated squared error to :math:`r^T z` over
        the iterate of the latest estimate and the `window` iterates before
        it; None before the first estimate.

        Multiplied with :math:`r^T z` of another residual of the same
        solve, this gives a guess of the squared error that belongs to it.
        The guess is cautious for the true residual of an iterate whose
        recursive residual has drifted: the drift is rounding noise, which
        the inverse operator amplifies less than a late CG residual.
        """
        if self.iteration is None:
            return None
        window = slice(max(self.iteration - window, 0), self.iteration + 1)
        ratios = [tail / residual for tail, residual
                  in zip(self._tails[window], self._residuals[window])
                  if residual > 0.0]
        return max(ratios) if ratios else None

    def _safety_factor(self):
        """
        The factor :math:`S` that turns the latest step into an estimate of
        the neglected rest of the sum.

        If the error decreased from now on at the rate seen so far, the
        ratio (error of iterate j) / (step j) would stay the same, and the
        rest of the sum after step k would be that ratio times
        :math:`\\Delta_k`. :math:`S` is the largest such ratio over the
        recent iterates, which is the cautious choice. "Recent" excludes
        the iterates from the last one whose estimated error is still
        `SAFETY_WINDOW` times larger than that of the iterate being
        estimated: the convergence rate of that early phase says nothing
        about the present one.
        """
        tails = np.array(self._tails)
        steps = np.array(self._steps)
        much_larger = np.flatnonzero(
            tails[self._next] / tails <= 1.0 / self.SAFETY_WINDOW)
        start = much_larger[-1] if much_larger.size > 0 else 0
        # the latest iterate is left out: its tail is its own step
        return float(np.max(tails[start:-1] / steps[start:-1]))


def conjugate_gradients_energy(
        comm,
        fc,
        b,
        x,
        hessp: callable,
        prec: callable = None,
        rtol: float = 1e-6,
        d_min: int = 0,
        tau: float = 0.25,
        maxiter: int = 1000,
        callback: callable = None,
        timer=None,
        verify: bool = False,
):
    """
    Preconditioned conjugate gradients, stopped on an estimate of the
    energy-norm error instead of the residual.

    The iteration is the one of :func:`conjugate_gradients`. It stops when

    .. math::

        \\|x - x_\\ell\\|_A \\le \\mathrm{rtol}\\, \\|x\\|_A ,

    where :math:`x` is the solution of :math:`A x = b`, whatever the start
    vector :math:`x_0`. The left-hand side is the lower estimate of
    :class:`EnergyErrorEstimate` for an iterate :math:`\\ell` a few
    iterations back. The energy of the solution on the right follows from
    the identity (:math:`r_0 = b - A x_0 = A (x - x_0)`)

    .. math::

        \\|x\\|_A^2 = x_0^T A x_0 + 2\\, x_0^T r_0 + \\|x - x_0\\|_A^2 ,

    with the last term replaced by its estimate, the sum of all steps made
    so far. This is a lower estimate of :math:`\\|x\\|_A^2` that grows towards
    it during the solve, so the test is, if anything, stricter than stated.
    For the start :math:`x_0 = 0` it is the sum of the steps alone.

    The first two terms cancel against the third when the start vector has a
    much larger energy than the solution. The energy of the solution is then
    known to a relative accuracy of about
    :math:`\\varepsilon\\, \\|x_0\\|_A^2 / \\|x\\|_A^2` only, with
    :math:`\\varepsilon` the round-off of the working precision; start from
    zero in that case. A system with the solution :math:`x = 0` (that is
    :math:`b = 0`) cannot meet a relative tolerance from a nonzero start.

    The energy error is the quantity CG minimises, and it is what matters
    when the solution enters an energy, e.g. a homogenised stiffness or a
    compliance. The residual norm can be orders of magnitude away from it,
    by a factor that depends on the conditioning.

    The estimate uses scalars CG computes anyway. Compared with
    :func:`conjugate_gradients`, a solve needs one global reduction per
    iteration less (:math:`|r|^2` is not needed) and one ``hessp`` less (the
    true residual is not recomputed at the end). The returned iterate is the
    latest one, not :math:`x_\\ell`, so its error is smaller than the
    estimate that stopped the solve.

    Because the recursively updated scalars are trusted, the estimate is
    only meaningful above the accuracy attainable in the working precision:
    below it the scalars keep decreasing while the true error stagnates, and
    the solve would return without having reached the tolerance. In double
    precision this happens far below any tolerance in use, and nothing
    checks for it (that needs the operator product this solver saves).

    In single precision the attainable accuracy is within reach of common
    tolerances. With `verify` the estimate is checked before the solve
    returns: when it meets the tolerance, the true residual
    :math:`r = b - A x` is computed, at the cost of one operator product.

    - If :math:`r^T M r` is as small as the recursive residuals led to
      expect (:meth:`EnergyErrorEstimate.error_per_residual`), these had
      not drifted and the solve returns. This is the usual case, and the
      result is the one of an unverified solve.
    - Otherwise CG is restarted from the true residual with a fresh
      estimate. The first estimate of the restarted iteration is one of
      the error at the restart, built on the true residual. If it meets
      the tolerance (:math:`(1 - \\tau)\\, \\mathrm{rtol}^2` for the
      squares, because it is a lower estimate), the solve returns.
      Otherwise it carries on to the next such check, and raises
      :class:`ConvergenceError` if the verified error did not decrease
      from one check to the next.

    A restart that succeeds costs a few iterations (measured on a dense
    float32 system of condition 1e6 at rtol 1e-3: 4 more operator
    products). Where the tolerance is beyond the accuracy attainable in
    float32, the restarted iteration drifts as the first one did, and the
    solve raises after two or more rounds (same kind of system, condition
    1e4 and 1e6 at the floor: 43 and 115 % more operator products than the
    unverified solve, which returned 1.3 and 74 times the tolerance). The
    iterate left with the exception is no better than the unverified
    result (measured: 4 times further from the solution). The check is no
    certificate, because it rests on a lower estimate too, and it can
    raise for a solve whose unverified result meets the tolerance
    (condition 1e4 at rtol 3e-5: 0.6 times the tolerance). It is therefore
    off by default, also in single precision.

    For float32 fields keep `rtol` at or above
    :data:`FLOAT32_ENERGY_RTOL_FLOOR` (1e-5); a smaller value triggers a
    :class:`RuntimeWarning`. The level at which the error stagnates grows
    with the condition number, see :data:`FLOAT32_ENERGY_RTOL_FLOOR`.

    Parameters
    ----------
    comm : muGrid.Communicator
        Communicator for the global reductions.
    fc : muGrid.GlobalFieldCollection, muGrid.LocalFieldCollection, or
         muGrid.CartesianDecomposition
        Collection holding the work fields. They are named
        ``cg-energy-work<depth>-<role>-...`` and stay registered for the
        next solve to reuse.
    b : muGrid.Field
        Right-hand side. Its dtype sets the working precision.
    x : muGrid.Field
        Start vector, overwritten with the solution.
    hessp : callable
        ``hessp(input_field, output_field)`` writes the product with A.
    prec : callable, optional
        ``prec(input_field, output_field)`` writes :math:`z = M r` with M
        symmetric positive definite. Default: no preconditioner.
    rtol : float, optional
        Energy-norm error, relative to the energy norm of the solution, at
        which the solve stops. The default is 1e-6.
    d_min : int, optional
        Minimal number of steps in an error estimate, see
        :class:`EnergyErrorEstimate`. The default is 0. With a weak
        preconditioner and soft modes that CG finds late (high contrast),
        the default can stop the solve far above the tolerance; `d_min`
        must then exceed the number of iterations CG stagnates for.
    tau : float, optional
        Targeted relative underestimation of the squared error, see
        :class:`EnergyErrorEstimate`. The default is 0.25.
    maxiter : int, optional
        Maximum number of iterations. The default is 1000. With 0 the solve
        raises unless the start vector solves the system exactly.
    callback : callable, optional
        Called once before the first iteration (with iteration 0) and after
        each iteration as ``callback(iteration, state_dict)``, where
        state_dict contains:

        - "x", "r", "p", "z": solution, recursive residual, search
          direction and preconditioned residual fields ("z" is "r" when
          `prec` is None)
        - "rz": global inner product :math:`r^T z`
        - "energy_error_sq": latest accepted estimate of
          :math:`\\|x - x_\\ell\\|_A^2`, or None before the first one
        - "energy_error_iteration": the iterate :math:`\\ell` it belongs
          to, counted like ``iteration`` (0 is the start vector), or None.
          After a restart from the true residual (`verify`) both entries
          are None until the restarted iteration has its first estimate.
        - "energy_sq": the squared energy the estimate is compared with,
          i.e. the current lower estimate of :math:`\\|x\\|_A^2` (it can be
          negative in the first iterations of a warm start)
    timer : muGrid.Timer, optional
        Timer for the individual solver operations.
    verify : bool, optional
        Whether to verify the estimate against the true residual before
        returning, see above. Default False.

    Returns
    -------
    x : muGrid.Field
        The solution (same as the input field x).

    Raises
    ------
    ConvergenceError
        If the estimate does not fall below the tolerance within `maxiter`
        iterations; if the verified energy error stagnates above the
        tolerance (`verify`); if ``p^T A p`` or ``r^T M r`` is not positive or the
        energy ``x^T A x`` of the start vector is negative, i.e. the
        operator or the preconditioner is not positive definite; or if one
        of these scalars becomes NaN or infinite.
    """
    solver = "conjugate_gradients_energy"

    # Timer context manager (no-op if timer is None)
    from contextlib import nullcontext

    def timed(name):
        return timer(name) if timer is not None else nullcontext()

    # Without a preconditioner z is identically r: alias the two fields and
    # skip the apply, as in conjugate_gradients.
    unpreconditioned = prec is None
    if unpreconditioned:
        def prec(src, dst):
            return None

    dtype = getattr(b, "dtype", np.float64)
    _warn_unreliable_energy_rtol(dtype, rtol, solver)

    estimator = EnergyErrorEstimate(tau=tau, d_min=d_min)
    # True while the iteration restarted from the true residual has not
    # yet produced its first estimate
    verifying = False
    # Squared energy error found by the previous verification
    verified_error_sq = None
    # Iteration of the latest restart: the estimator counts its iterates
    # from there, the callback from the start of the solve
    restart_iteration = 0

    def state(rz, energy_sq):
        return {"x": x, "r": r, "p": p, "z": z, "rz": rz,
                "energy_error_sq": estimator.error_sq,
                "energy_error_iteration": (
                    None if estimator.iteration is None
                    else restart_iteration + estimator.iteration),
                "energy_sq": energy_sq}

    with _WorkFields(fc, "cg-energy") as work:
        with timed("startup"):
            r = work.field("residual", b, dtype)
            p = work.field("search-direction", b, dtype)
            if unpreconditioned:
                z = r
            else:
                z = work.field("preconditioned-residual", b, dtype)
            Ap = work.field("hessian-product", b, dtype)

            # The product A x_0 gives the initial residual and, with two
            # more dot products, what the energy of the solution x exceeds
            # that of x - x_0 by:
            #   |x|_A^2 = x_0^T A x_0 + 2 x_0^T r_0 + |x - x_0|_A^2.
            # The last term is what the estimator sums up. Both dot products
            # vanish for the start x_0 = 0.
            hessp(x, Ap)
            start_energy_sq = float(comm.sum(linalg.vecdot(x, Ap)))
            _reject_non_finite(start_energy_sq, "the start energy x^T A x",
                               0, dtype, solver)
            if start_energy_sq < 0.0:
                raise ConvergenceError(
                    f"{solver}: the energy x^T A x = {start_energy_sq:.6e} "
                    "of the start vector is negative; the operator is not "
                    "positive definite."
                )
            linalg.copy(b, r)
            linalg.axpy(-1.0, Ap, r)
            start_work = float(comm.sum(linalg.vecdot(x, r)))
            _reject_non_finite(start_work, "x^T r of the start vector", 0,
                               dtype, solver)
            energy_offset = start_energy_sq + 2.0 * start_work
            # what is known of |x|_A^2 before the first step (and all that
            # is known if maxiter allows no step)
            energy_sq = energy_offset

            with timed("prec"):
                prec(r, z)
            linalg.copy(z, p)
            with timed("dot_rz"):
                rz = float(comm.sum(linalg.vecdot(r, z)))
            _reject_non_finite(rz, "r^T M r", 0, dtype, solver)

            if callback:
                callback(0, state(rz, energy_sq))

            # r^T M r = 0 for positive definite M means r = 0: the start
            # vector is the solution.
            if rz == 0.0:
                _reject_zero_rz_of_nonzero_residual(comm, r, 0, solver)
                return x
            if rz < 0.0:
                raise ConvergenceError(
                    f"{solver}: r^T M r = {rz:.6e} is negative at iteration "
                    "0; the preconditioner is not positive definite."
                )

        with timed("iteration"):
            for iteration in range(1, maxiter + 1):
                with timed("hessp"):
                    hessp(p, Ap)

                with timed("dot_pAp"):
                    pAp = float(comm.sum(linalg.vecdot(p, Ap)))
                _reject_non_finite(pAp, "the curvature p^T A p", iteration,
                                   dtype, solver)
                if pAp <= 0.0:
                    raise ConvergenceError(
                        f"{solver}: the curvature p^T A p = {pAp:.6e} is not "
                        f"positive at iteration {iteration}; the operator is "
                        "not positive definite (singular along the search "
                        "direction or indefinite)."
                    )

                alpha = rz / pAp

                with timed("update_x"):
                    linalg.axpy(alpha, p, x)
                with timed("update_r"):
                    linalg.axpy(-alpha, Ap, r)
                with timed("prec"):
                    prec(r, z)
                with timed("dot_rz"):
                    next_rz = float(comm.sum(linalg.vecdot(r, z)))
                _reject_non_finite(next_rz, "r^T M r", iteration, dtype,
                                   solver)

                # The step just made had the squared energy length
                # alpha * rz; the estimator needs nothing else.
                estimator.update(alpha, rz)

                # Energy of the solution, with |x - x_0|_A^2 as estimated
                # so far (for the start x_0 = 0 the offset is zero).
                energy_sq = energy_offset + estimator.initial_error_sq

                if callback:
                    with timed("callback"):
                        callback(iteration, state(next_rz, energy_sq))

                # The recursive residual vanished exactly, so CG has
                # terminated and x is the solution as far as the recursion
                # can tell (this happens on small systems, before an
                # estimate is accepted). Like an estimate below the
                # tolerance, this is checked against the true residual.
                vanished = next_rz == 0.0
                if vanished:
                    _reject_zero_rz_of_nonzero_residual(
                        comm, r, iteration, solver)

                if verifying and (estimator.error_sq is not None or vanished):
                    # First estimate since the restart from the true
                    # residual. The sum of all steps since then estimates
                    # the error of the iterate at the restart, the one the
                    # recursive scalars declared converged. It is a lower
                    # estimate, hence the factor 1 - tau.
                    verifying = False
                    restart_error_sq = estimator.initial_error_sq
                    if (restart_error_sq
                            < (1.0 - tau) * rtol * rtol * energy_sq):
                        return x
                    if (verified_error_sq is not None
                            and restart_error_sq >= verified_error_sq):
                        raise ConvergenceError(
                            f"{solver}: the energy error "
                            f"{np.sqrt(restart_error_sq):.6e}, estimated "
                            "from the true residual, has stagnated above "
                            "the tolerance "
                            f"{rtol * np.sqrt(max(energy_sq, 0.0)):.6e} at "
                            f"iteration {iteration}; the requested accuracy "
                            "is not attainable in "
                            f"{np.dtype(dtype).name} for this system. "
                            "Loosen rtol or use float64."
                        )
                    verified_error_sq = restart_error_sq

                if not verifying and (
                        vanished
                        or (estimator.error_sq is not None
                            and estimator.error_sq < rtol * rtol * energy_sq)):
                    if not verify:
                        return x
                    # The recursive scalars say converged. Restart from the
                    # true residual; the estimate of the restarted
                    # iteration decides. A x also renews the energy of the
                    # solution, by the identity of the start-up.
                    with timed("true_residual"):
                        hessp(x, Ap)
                        start_energy_sq = float(
                            comm.sum(linalg.vecdot(x, Ap)))
                        linalg.copy(b, r)
                        linalg.axpy(-1.0, Ap, r)
                        start_work = float(comm.sum(linalg.vecdot(x, r)))
                    _reject_non_finite(start_energy_sq, "the energy x^T A x",
                                       iteration, dtype, solver)
                    _reject_non_finite(start_work, "x^T r of the true "
                                       "residual", iteration, dtype, solver)
                    energy_offset = start_energy_sq + 2.0 * start_work
                    with timed("prec"):
                        prec(r, z)
                    with timed("dot_rz"):
                        rz = float(comm.sum(linalg.vecdot(r, z)))
                    _reject_non_finite(rz, "r^T M r", iteration, dtype,
                                       solver)
                    if rz == 0.0:
                        _reject_zero_rz_of_nonzero_residual(
                            comm, r, iteration, solver)
                        return x
                    if rz < 0.0:
                        raise ConvergenceError(
                            f"{solver}: r^T M r = {rz:.6e} of the true "
                            f"residual is negative at iteration {iteration}; "
                            "the preconditioner is not positive definite."
                        )
                    # If the true residual is no larger than the recursive
                    # one led to expect, the recursive scalars had not
                    # drifted and the estimate stands.
                    error_per_residual = estimator.error_per_residual()
                    if (error_per_residual is not None
                            and error_per_residual * rz
                            < rtol * rtol * energy_sq):
                        return x
                    linalg.copy(z, p)
                    estimator = EnergyErrorEstimate(tau=tau, d_min=d_min)
                    restart_iteration = iteration
                    verifying = True
                    continue

                if next_rz < 0.0:
                    raise ConvergenceError(
                        f"{solver}: r^T M r = {next_rz:.6e} is negative at "
                        f"iteration {iteration}; the preconditioner is not "
                        "positive definite."
                    )

                beta = next_rz / rz
                rz = next_rz

                # p = z + beta * p
                with timed("update_p"):
                    linalg.axpby(1.0, z, beta, p)

        estimate = estimator.error_sq
        raise ConvergenceError(
            f"{solver} did not converge in {maxiter} iterations (estimated "
            "energy error "
            + ("not yet available" if estimate is None
               else f"{np.sqrt(estimate):.6e}")
            + f", tolerance {rtol * np.sqrt(max(energy_sq, 0.0)):.6e})"
        )


def conjugate_gradients_pipelined(
        comm,
        fc,
        b,
        x,
        hessp: callable,
        prec: callable = None,
        tol: float = None,
        maxiter: int = 1000,
        callback: callable = None,
        timer=None,
        rtol: float = None,
        atol: float = 0.0,
        replacement_interval: int = None,
        residual=None,
):
    """
    Pipelined preconditioned conjugate gradients (Ghysels & Vanroose, 2014).

    PROTOTYPE. Drop-in replacement for :func:`conjugate_gradients` with the same
    signature and semantics, but reorganised so that the per-iteration inner
    products are merged into a **single global reduction**, instead of the three
    (:math:`p^T A p`, :math:`r^T r`, :math:`r^T z`) that standard PCG performs.

    Standard PCG has the inner products on the critical path: each reduction
    must complete to form a scalar before the next vector update can start.
    The pipelined formulation carries the images of the search direction as
    auxiliary recurrences. With :math:`u = M r`, :math:`w = A u`,
    :math:`m = M w`, :math:`n = A m`, :math:`s = A p`, :math:`q = M s` and
    :math:`z = A q`, iteration :math:`k` computes

    .. math::

        \\gamma_k = r_k^T u_k,\\quad \\delta_k = w_k^T u_k,\\quad
        \\beta_k = \\gamma_k / \\gamma_{k-1},\\quad
        \\alpha_k = \\frac{\\gamma_k}
                         {\\delta_k - \\beta_k \\gamma_k / \\alpha_{k-1}},

        z_k = n_k + \\beta_k z_{k-1},\\quad
        q_k = m_k + \\beta_k q_{k-1},\\quad
        s_k = w_k + \\beta_k s_{k-1},\\quad
        p_k = u_k + \\beta_k p_{k-1},

        x_{k+1} = x_k + \\alpha_k p_k,\\quad
        r_{k+1} = r_k - \\alpha_k s_k,\\quad
        u_{k+1} = u_k - \\alpha_k q_k,\\quad
        w_{k+1} = w_k - \\alpha_k z_k,

    with :math:`\\beta_k = 0`, :math:`\\alpha_k = \\gamma_k/\\delta_k` on the
    first iteration and after every restart. In exact arithmetic the
    iterates are those of :func:`conjugate_gradients`. The three scalars
    :math:`\\gamma_k`, :math:`\\delta_k` and :math:`r_k^T r_k` come from one
    fused kernel and one non-blocking allreduce (``comm.isum``), and the
    applies :math:`m_k = M w_k`, :math:`n_k = A m_k` do not depend on them,
    so they run while the reduction is in flight.

    Cost per iteration vs. standard PCG:

    - reductions:        1 (combined, overlapped) vs. 3
    - operator applies:  1 (:math:`A m`)          vs. 1
    - preconditioner:    1 (:math:`M w`)          vs. 1
    - vector updates:    8 axpy/axpby             vs. ~4
    - work fields:       9                        vs. 4

    i.e. it trades extra vector updates and memory for two fewer
    synchronisations -- a gain when reductions are latency-bound (MPI
    allreduce at high rank counts, or the blocking device->host copy on the
    GPU).

    Reference: P. Ghysels and W. Vanroose, *Hiding global synchronization
    latency in the preconditioned Conjugate Gradient algorithm*, Parallel
    Computing 40 (2014) 224-238.

    The residual, preconditioned residual and operator images are advanced by
    recurrence rather than recomputed, and in this formulation the rounding
    errors of those recurrences are *amplified* rather than merely accumulated
    (Cools et al., SIAM J. Matrix Anal. Appl. 39 (2018) 426). Without
    safeguards the recursive residual keeps shrinking while the true residual
    ``b - Ax`` stalls orders of magnitude above it (measured: at condition
    number 1e6 and ``rtol=1e-8`` it stopped at a true relative residual of
    5e-5), and in float32 it diverges. Two safeguards bound the error:

    - **Residual replacement** (Cools et al., 2018): every
      `replacement_interval` iterations the recurrence vectors are recomputed
      from their definitions (``r = b - Ax``, ``u = M r``, ``w = Au``,
      ``s = Ap``, ``q = M s``, ``z = Aq``), which resets the gap between the
      recursive and the true residual, at the cost of four operator and two
      preconditioner applies. If the true and recursive residual norms differ
      by more than a factor of two, the search direction is discarded as well
      and CG restarts from the true residual, because a direction built from
      strongly drifted recurrences is not conjugate to the previous ones and
      the solve stalls along it (observed in float32).
    - **True-residual check**: convergence is only declared once ``b - Ax``
      itself meets the tolerance (one extra operator apply). If it does not,
      CG restarts from the true residual; if the true residual has not
      decreased since the previous such check, the solve has reached its
      attainable accuracy and a :class:`ConvergenceError` is raised rather
      than returning an unconverged solution.

    A non-positive :math:`\\gamma_k` or denominator of :math:`\\alpha_k` on
    recurrence vectors first triggers a restart from recomputed vectors
    (where they equal :math:`r^T M r` and :math:`u^T A u` exactly); only if it
    recurs there is the operator or preconditioner declared indefinite.

    Measured on diagonal test operators with condition numbers 1e4-1e7
    (float64, ``rtol`` 1e-8-1e-10), this needs about 10% more operator applies
    than :func:`conjugate_gradients` and reaches the same true residual.

    Parameters
    ----------
    comm, fc, b, x, hessp, prec, tol, maxiter, timer, rtol, atol
        As for :func:`conjugate_gradients`. Work fields are named
        ``pcg-work<depth>-<role>-...`` and stay in the collection as well.
    callback : callable, optional
        Called as ``callback(iteration, state_dict)`` at the start of every
        iteration, after the reduction completes, with keys "x", "r", "p",
        "rr" (global :math:`r^T r`) and "rz" (global :math:`r^T M r`). There
        is no ``"z"`` entry; the preconditioned residual is ``u`` here.
    replacement_interval : int, optional
        Iterations between residual replacements. The default depends on the
        precision: 50 for float64, 20 for float32, where the recurrences drift
        apart faster (measured: with 50, float32 solves at condition number
        1e4 did not converge). ``0`` disables periodic replacement; the
        true-residual check on convergence is always performed.
    residual : muGrid.Field, optional
        If given, the final residual ``r = b - Ax`` is copied into this field
        on (converged) return. Convergence is confirmed on the true residual,
        so this is ``b - Ax`` itself, at the cost of one field copy.

    Returns
    -------
    x : muGrid.Field
        Solution to the system Ax = b (same as input field x).

    Raises
    ------
    ConvergenceError
        If the true residual does not reach the tolerance within `maxiter`
        iterations, stagnates above it, or a breakdown (NaN, overflow) occurs;
        or if ``r^T M r`` or the curvature is not positive on freshly
        recomputed vectors, i.e. the operator or the preconditioner is not
        positive definite (on drifted recurrences a non-positive value first
        restarts the iteration).
    """
    if tol is not None:
        warnings.warn(
            "`tol` is deprecated; use `atol` for an absolute or `rtol` for "
            "a relative convergence criterion",
            DeprecationWarning,
            stacklevel=2,
        )
        atol = tol
        if rtol is None:
            rtol = 0.0
    if rtol is None:
        rtol = 1e-6

    from contextlib import nullcontext

    def timed(name):
        return timer(name) if timer is not None else nullcontext()

    if prec is None:
        prec = linalg.copy

    # Match the precision of the work fields to the right-hand side (float32
    # rhs -> single-precision solve throughout; double rhs is unchanged).
    dtype = getattr(b, "dtype", np.float64)
    _warn_unreachable_rtol(dtype, rtol, "conjugate_gradients_pipelined")
    if replacement_interval is None:
        replacement_interval = (
            20 if np.dtype(dtype) == np.dtype(np.float32) else 50)

    with _WorkFields(fc, "pcg") as work:
        with timed("startup"):
            # Work fields (zero-initialised by the collection)
            r = work.field("residual", b, dtype)
            u = work.field("prec-residual", b, dtype)
            w = work.field("w", b, dtype)
            m = work.field("m", b, dtype)
            n = work.field("n", b, dtype)
            p = work.field("p", b, dtype)
            s = work.field("s", b, dtype)
            q = work.field("q", b, dtype)
            z = work.field("z", b, dtype)

            # r = b - A x
            hessp(x, r)
            linalg.axpby(1.0, b, -1.0, r)
            # u = M^{-1} r ; w = A u
            with timed("prec"):
                prec(r, u)
            hessp(u, w)
            # Recurrence accumulators start at zero
            for f in (p, s, q, z):
                linalg.scal(0.0, f)

            bb = comm.sum(linalg.norm_sq(b))
            tol_sq = max(rtol * rtol * float(bb), atol * atol)

            gamma_prev = None
            alpha_prev = None

        def replace_residual(restart=None):
            """Recompute the recurrence vectors from their definitions and return
            ``(true_rr, restarted)``, the true squared residual norm |b - Ax|^2
            (global) and whether CG was restarted.

            A restart discards the search direction and its images, so the next
            iteration starts CG afresh from the current iterate. `restart=None`
            decides by the size of the drift: a search direction built from
            recurrences that have drifted far from the truth stalls the solve
            when kept (observed in float32), so if the true residual norm is
            off from the recursive one by more than a factor of two, CG
            restarts instead.
            """
            if restart is None:
                recursive_rr = float(comm.sum(linalg.norm_sq(r)))
            hessp(x, r)
            linalg.axpby(1.0, b, -1.0, r)
            true_rr = float(comm.sum(linalg.norm_sq(r)))
            if restart is None:
                restart = not (0.25 * recursive_rr <= true_rr <= 4.0 * recursive_rr)
            with timed("prec"):
                prec(r, u)
            hessp(u, w)
            if restart:
                for f in (p, s, q, z):
                    linalg.scal(0.0, f)
            else:
                hessp(p, s)
                with timed("prec"):
                    prec(s, q)
                hessp(q, z)
            return true_rr, restart

        # True squared residual at the previous failed convergence check, to tell
        # a solve that is still converging from one that has stagnated at its
        # attainable accuracy.
        last_true_rr = None
        rr = None
        restarted = True  # the first iteration starts from p = 0

        with timed("iteration"):
            for iteration in range(maxiter):
                if (replacement_interval and iteration > 0
                        and iteration % replacement_interval == 0):
                    # After a restart in the previous iteration p, s, q and z
                    # are still zero and gamma_prev/alpha_prev stale, so the
                    # replacement must restart too: the drift test alone would
                    # see no drift (r is the true residual already) and hand
                    # the next step a direction of zero with a non-zero beta.
                    with timed("replace"):
                        _, restarted = replace_residual(
                            restart=True if restarted else None)

                # Single combined reduction: (r,u), (w,u), (r,r). The three inner
                # products are computed by one fused kernel (one device->host copy)
                # and reduced across ranks in a *non-blocking* allreduce. The
                # preconditioner apply m = M^{-1} w and operator apply n = A m below
                # do not depend on gamma/delta/rr, so they run while the reduction
                # is in flight, hiding the global synchronisation latency (the
                # multi-node payoff of the pipelined formulation).
                with timed("reduce-begin"):
                    local = np.array(linalg.pipelined_cg_dots(r, u, w))
                    reduce_handle = comm.isum(local)

                # Apply preconditioner and operator for this step (overlaps the
                # in-flight reduction).
                with timed("prec"):
                    prec(w, m)
                with timed("hessp"):
                    hessp(m, n)

                # Complete the overlapped reduction.
                with timed("reduce-wait"):
                    gamma, delta, rr = (
                        float(v) for v in comm.isum_wait(reduce_handle).ravel()
                    )

                if callback:
                    with timed("callback"):
                        callback(
                            iteration,
                            {"x": x, "r": r, "p": p, "rr": rr, "rz": gamma},
                        )

                # NaN means a non-positive-definite operator; an infinity means
                # the iterate has outgrown the work fields' dynamic range. Both
                # must be rejected before the recurrence below: a non-finite
                # delta gives alpha = 0, and the *next* iteration would divide
                # by that zero alpha_prev, raising ZeroDivisionError instead of
                # this solver's ConvergenceError.
                _reject_non_finite(rr, "the squared residual |r|^2", iteration,
                                   dtype, "conjugate_gradients_pipelined")
                _reject_non_finite(delta, "the curvature w^T u", iteration, dtype,
                                   "conjugate_gradients_pipelined")
                _reject_non_finite(gamma, "the inner product r^T u", iteration,
                                   dtype, "conjugate_gradients_pipelined")
                if rr <= tol_sq:
                    # The recursive residual says converged; only the true one
                    # may decide. On failure CG restarts from the true residual:
                    # the current search direction was built from the drifted
                    # recurrences, and continuing along it stalls the solve
                    # (the m, n computed above belong to the stale w and are
                    # dropped).
                    with timed("replace"):
                        true_rr, _ = replace_residual(restart=True)
                    _reject_non_finite(true_rr, "the true squared residual "
                                       "|b - Ax|^2", iteration, dtype,
                                       "conjugate_gradients_pipelined")
                    if true_rr <= tol_sq:
                        if residual is not None:
                            linalg.copy(r, residual)
                        return x
                    if last_true_rr is not None and true_rr >= last_true_rr:
                        raise ConvergenceError(
                            "conjugate_gradients_pipelined: the true residual "
                            f"|b - Ax| = {np.sqrt(true_rr):.6e} has stagnated "
                            f"above the tolerance {np.sqrt(tol_sq):.6e} at "
                            f"iteration {iteration} (the recursive residual is "
                            f"{np.sqrt(rr):.6e}); the requested accuracy is not "
                            f"attainable in {np.dtype(dtype).name} for this "
                            "system. Loosen rtol, use float64, or use "
                            "conjugate_gradients."
                        )
                    last_true_rr = true_rr
                    restarted = True
                    continue

                if restarted:
                    beta = 0.0
                    denom = delta
                else:
                    beta = gamma / gamma_prev
                    denom = delta - beta * gamma / alpha_prev
                # gamma = r^T M r and denom = p^T A p are positive for positive
                # definite A and M. Here they come from recurrences, which drift,
                # so a non-positive value first restarts CG from vectors
                # recomputed from their definitions (where gamma = r^T M r and
                # denom = u^T A u exactly); only if it recurs on those is the
                # operator or the preconditioner indefinite. CG on an indefinite
                # system does not converge to its solution.
                if gamma <= 0.0 or denom <= 0.0:
                    if restarted:
                        raise ConvergenceError(
                            "conjugate_gradients_pipelined: r^T M r = "
                            f"{gamma:.6e} and the curvature u^T A u = "
                            f"{denom:.6e} must both be positive, at iteration "
                            f"{iteration}; the operator or the preconditioner "
                            "is not positive definite."
                        )
                    with timed("replace"):
                        replace_residual(restart=True)
                    restarted = True
                    continue
                restarted = False
                alpha = gamma / denom
                if alpha == 0.0:
                    raise ConvergenceError(
                        "conjugate_gradients_pipelined: the step length is zero at "
                        f"iteration {iteration} while |r|^2 = {rr:.6e} is above the "
                        f"tolerance {tol_sq:.6e}; the solve cannot make progress."
                    )
                gamma_prev = gamma
                alpha_prev = alpha

                with timed("update"):
                    # z = n + beta z ; q = m + beta q ; s = w + beta s ; p = u + beta p
                    linalg.axpby(1.0, n, beta, z)
                    linalg.axpby(1.0, m, beta, q)
                    linalg.axpby(1.0, w, beta, s)
                    linalg.axpby(1.0, u, beta, p)
                    # x += alpha p ; r -= alpha s ; u -= alpha q ; w -= alpha z
                    linalg.axpy(alpha, p, x)
                    linalg.axpy(-alpha, s, r)
                    linalg.axpy(-alpha, q, u)
                    linalg.axpy(-alpha, z, w)

        raise ConvergenceError(
            "Pipelined preconditioned conjugate gradient algorithm did not converge "
            f"in {maxiter} iterations (recursive |r| = "
            f"{np.sqrt(rr) if rr is not None else float('nan'):.6e}, tolerance "
            f"{np.sqrt(tol_sq):.6e})"
        )
