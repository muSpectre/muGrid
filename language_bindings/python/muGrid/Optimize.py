"""
Minimisers for nonlinear problems on muGrid fields.

The vectors of a minimiser are muGrid fields: they live where the fields of
the problem live (host or device), are distributed under MPI like them, and
are allocated once. Only scalars reach the host: an inner product is a local
reduction, summed over the processes with the communicator.

- :func:`l_bfgs_subspace` -- limited-memory BFGS in the free subspace for
  box constraints ``lower <= x <= upper`` and, optionally, one linear
  equality; with an optional preconditioner as the initial inverse Hessian.
- :func:`tr_newton_bounded` -- trust-region Newton-CG for box constraints.
"""

import math
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np

from . import linalg
from .Field import Field
from .Solvers import _WorkFields


@dataclass
class OptimizeResult:
    """
    Outcome of a minimisation.

    Attributes
    ----------
    success : bool
        True if one of the convergence tests was met (or the callback asked
        to stop).
    message : str
        The test that ended the run.
    fun : float
        Objective at the returned iterate.
    nit : int
        Number of iterations.
    nfev : int
        Number of evaluations of the objective and its gradient.
    max_grad : float
        Largest absolute entry of the projected gradient at the returned
        iterate.
    x : muGrid.Field
        The solution: the field passed to the minimiser.
    gradient : muGrid.Field
        Gradient at the solution. It is a work field of the minimiser and
        valid until the next call on the same collection.
    """

    success: bool
    message: str
    fun: float
    nit: int
    nfev: int
    max_grad: float
    x: object
    gradient: object


class _KernelOperations:
    """The vector operations of the minimiser, by muGrid's linalg kernels:
    one pass per operation, no temporaries, host or device."""

    def __init__(self, comm):
        self.comm = comm

    def dot(self, a, b):
        return float(self.comm.sum(linalg.vecdot(a, b)))

    def _max(self, local):
        """The maximum over the processes, nan if one of them has nan: the
        reduction of MPI keeps or drops a nan depending on its rank, so it
        travels as inf, and only an infinite result is looked at again."""
        largest = float(self.comm.max(math.inf if math.isnan(local) else local))
        if math.isinf(largest) and self.comm.max(float(math.isnan(local))) > 0:
            return math.nan
        return largest

    def norm_inf(self, a):
        return self._max(linalg.norm_inf(a))

    def copy(self, source, destination):
        linalg.copy(source, destination)

    def scale(self, alpha, x):
        linalg.scal(alpha, x)

    def axpy(self, alpha, x, y):
        """y += alpha x"""
        linalg.axpy(alpha, x, y)

    def step(self, alpha, d, x, lower, upper, out):
        """out = clip(x + alpha d)"""
        linalg.axpy_clip(alpha, d, x, lower, upper, out)

    def free_part(self, gradient, x, lower, upper, v, out):
        """out = v on the free variables, 0 on the bound-active ones"""
        linalg.mask_bound_active(gradient, x, lower, upper, v, out)

    # -- for the free-subspace L-BFGS: the free set is a 0/1 field `mask` --

    def fill(self, value, x):
        """x = value, everywhere"""
        x.sg[...] = value

    def multiply(self, mask, x):
        """x *= mask"""
        linalg.scal(mask, x)

    def masked_axpy(self, alpha, mask, x, y):
        """y += alpha mask x"""
        linalg.masked_axpy(alpha, mask, x, y)

    def masked_pair_dots(self, mask, s, y, q):
        """(mask s . y, mask s . s, mask y . y, s . q) in one pass"""
        return tuple(float(self.comm.sum(value)) for value in
                     linalg.masked_pair_dots(mask, s, y, q))

    def pair_dots(self, s, y):
        """(s . y, s . s, y . y)"""
        return self.dot(s, y), self.dot(s, s), self.dot(y, y)

    def block_outward(self, x, lower, upper, d, mask):
        """mask = d = 0 on the free variables on a bound with d pointing
        out of the box"""
        linalg.block_outward(x, lower, upper, d, mask)


class _NumpyOperations(_KernelOperations):
    """The same operations written as the numpy expressions of NuMPI's
    ``l_bfgs_subspace``, on the interior of the fields.

    For checks only: with these the iterates are bitwise NuMPI's on one
    process, because every sum and every update rounds as NuMPI's does (the
    kernels use fused multiply-add and sum in another order). Each operation
    makes temporaries of the size of a field.
    """

    @staticmethod
    def _values(bound):
        return bound.s if isinstance(bound, Field) else bound

    def dot(self, a, b):
        # NuMPI sums the product of the flattened vectors
        return float(self.comm.sum(float(np.sum(a.s.ravel() * b.s.ravel()))))

    def norm_inf(self, a):
        return self._max(float(np.max(np.abs(a.s))))

    def copy(self, source, destination):
        destination.s[...] = source.s

    def scale(self, alpha, x):
        x.s[...] *= alpha

    def axpy(self, alpha, x, y):
        y.s[...] += alpha * x.s

    def step(self, alpha, d, x, lower, upper, out):
        out.s[...] = np.clip(x.s + alpha * d.s, self._values(lower),
                             self._values(upper))

    def free_part(self, gradient, x, lower, upper, v, out):
        active = (((x.s <= self._values(lower)) & (gradient.s >= 0.0))
                  | ((x.s >= self._values(upper)) & (gradient.s <= 0.0)))
        out.s[...] = np.where(active, 0.0, v.s)

    def fill(self, value, x):
        x.s[...] = value

    def multiply(self, mask, x):
        x.s[...] *= mask.s

    def masked_axpy(self, alpha, mask, x, y):
        y.s[...] += alpha * (mask.s * x.s)

    def _sum(self, values):
        return float(self.comm.sum(float(np.sum(values.ravel()))))

    def masked_pair_dots(self, mask, s, y, q):
        return (self._sum(mask.s * (s.s * y.s)),
                self._sum(mask.s * (s.s * s.s)),
                self._sum(mask.s * (y.s * y.s)), self.dot(s, q))

    def block_outward(self, x, lower, upper, d, mask):
        blocked = (mask.s != 0) & (
            ((x.s <= self._values(lower)) & (d.s < 0.0))
            | ((x.s >= self._values(upper)) & (d.s > 0.0)))
        d.s[...] = np.where(blocked, 0.0, d.s)
        mask.s[...] = np.where(blocked, 0.0, mask.s)


#: Where :func:`l_bfgs_subspace` keeps its curvature pairs
PAIR_STORES = ("device", "host")


class _FieldPairs:
    """The curvature pairs ``(s, y, 1 / sᵀy)`` of the L-BFGS memory, newest
    first, as fields of the collection (``pair_store="device"``).

    The next pair is formed in the fields :meth:`candidate_for_writing`
    returns; :meth:`keep_candidate` makes it the newest pair and takes fresh
    fields for the next candidate. Fields of pairs that dropped out are
    reused, so at most ``maxcor + 1`` pairs of fields are allocated.
    """

    def __init__(self, new_field, maxcor):
        self._new_field = new_field
        self._maxcor = maxcor
        self._pairs = []                  # [(s, y, 1 / s.y)], newest first
        self._spare = []                  # (s, y) fields free for reuse
        self._nb_allocated = 0
        self._candidate = self._fields()

    def _fields(self):
        if self._spare:
            return self._spare.pop()
        self._nb_allocated += 1
        return (self._new_field(f"pair{self._nb_allocated}-s"),
                self._new_field(f"pair{self._nb_allocated}-y"))

    def __len__(self):
        return len(self._pairs)

    def candidate_for_writing(self):
        """The fields ``(s, y)`` into which the next pair is formed."""
        return self._candidate

    def keep_candidate(self, rho):
        """Store the candidate as the newest pair, ``rho = 1 / sᵀy``,
        dropping the oldest one beyond ``maxcor``."""
        s, y = self._candidate
        self._pairs.insert(0, (s, y, rho))
        if len(self._pairs) > self._maxcor:
            oldest_s, oldest_y, _ = self._pairs.pop()
            self._spare.append((oldest_s, oldest_y))
        self._candidate = self._fields()

    def drop(self):
        """Forget all pairs."""
        self._spare.extend((s, y) for s, y, _ in self._pairs)
        self._pairs.clear()

    def newest(self):
        """``(s, y)`` of the newest pair, as fields."""
        s, y, _ = self._pairs[0]
        return s, y

    def newest_first(self):
        """``(s, y, rho)`` of every pair, newest first. ``s`` and ``y`` are
        fields, valid until the next pair is taken."""
        return iter(self._pairs)

    def oldest_first(self):
        """As :meth:`newest_first`, oldest first."""
        return reversed(self._pairs)


class _HostPairs:
    """The curvature pairs in host memory (``pair_store="host"``), for runs
    whose device cannot hold ``2 * maxcor`` more fields. Same interface as
    :class:`_FieldPairs`.

    Only the candidate pair has fields on the device. It doubles as the
    staging area of the two-loop recursion: :meth:`newest_first` and
    :meth:`oldest_first` copy one stored pair at a time into it. A pair that
    is there already (the newest right after it was stored, the last one of
    the previous loop) is not copied again, so an iteration moves about
    ``4 * maxcor`` fields between host and device. The host buffers are
    page-locked (pinned), and every copy moves a field's whole buffer,
    ghosts included, which is contiguous: no temporary on the device. The
    copies are exact, so the iterates are those of ``pair_store="device"``.
    """

    def __init__(self, new_field, maxcor):
        import cupyx

        self._empty_pinned = cupyx.empty_pinned
        self._maxcor = maxcor
        self._candidate = (new_field("pair1-s"), new_field("pair1-y"))
        self._pairs = []                  # [(slot, 1 / s.y)], newest first
        self._slots = []                  # [(s, y)] pinned host buffers
        self._free_slots = []
        self._resident = None             # slot whose pair is in _candidate

    def __len__(self):
        return len(self._pairs)

    def candidate_for_writing(self):
        # the caller overwrites the fields: no stored pair is there any more
        self._resident = None
        return self._candidate

    def _host_buffer(self, field):
        buffer = field.sg
        order = ("F" if buffer.flags.f_contiguous
                 and not buffer.flags.c_contiguous else "C")
        return self._empty_pinned(buffer.shape, dtype=buffer.dtype,
                                  order=order)

    def keep_candidate(self, rho):
        if self._free_slots:
            slot = self._free_slots.pop()
        else:
            slot = len(self._slots)
            self._slots.append(tuple(self._host_buffer(field)
                                     for field in self._candidate))
        for field, buffer in zip(self._candidate, self._slots[slot]):
            field.sg.get(out=buffer)
        self._pairs.insert(0, (slot, rho))
        self._resident = slot
        if len(self._pairs) > self._maxcor:
            oldest_slot, _ = self._pairs.pop()
            self._free_slots.append(oldest_slot)

    def drop(self):
        self._free_slots.extend(slot for slot, _ in self._pairs)
        self._pairs.clear()
        self._resident = None

    def _load(self, slot):
        """The pair of ``slot``, in the candidate fields."""
        if self._resident != slot:
            for field, buffer in zip(self._candidate, self._slots[slot]):
                field.sg.set(buffer)
            self._resident = slot
        return self._candidate

    def newest(self):
        return self._load(self._pairs[0][0])

    def newest_first(self):
        for slot, rho in self._pairs:
            yield (*self._load(slot), rho)

    def oldest_first(self):
        for slot, rho in reversed(self._pairs):
            yield (*self._load(slot), rho)


class LinearConstraint:
    """
    One linear equality :math:`\\langle a, x \\rangle = V` for
    :func:`l_bfgs_subspace`, e.g. a prescribed volume.

    Parameters
    ----------
    a : muGrid.Field
        The weights: a field of the collection, shape and scalar type of the
        unknowns. They must not be negative.
    target : float
        The value :math:`V` of the sum over all processes.
    rtol : float, optional
        The equality is kept to ``rtol * max(|target|, |a|)``, with ``|a|``
        the Euclidean norm of the weights. The default is 1e-12 for float64
        fields and 1e-5 for float32 fields, about 100 times the round-off of
        the sum.
    """

    def __init__(self, a, target, rtol=None):
        self.a = a
        self.target = float(target)
        self.rtol = rtol


#: Relative size of a change of the objective that is treated as round-off
#: in the sufficient-decrease test of :func:`l_bfgs_subspace`
_OBJECTIVE_ROUNDOFF = 1e-10


def _stop_requested(answer):
    """True if a callback returned True, as a `bool` or a NumPy boolean
    (the result of a comparison of NumPy scalars); any other value, None
    included, lets the run continue."""
    return isinstance(answer, (bool, np.bool_)) and bool(answer)


def _sufficient_decrease(objective, trial_objective, slope, trial_slope, c1):
    """Armijo test for a step ``s`` with ``slope = <gradient, s>`` and
    ``trial_slope = <gradient at the trial point, s>``.

    Once the change of the objective is at its round-off, the plain test
    fails at random; then the approximate Armijo condition of Hager & Zhang
    is used, ``trial_slope <= (2 c1 - 1) slope``, which needs gradients only
    and is the Armijo condition itself for a quadratic. A trial point whose
    objective or slope is not finite is rejected first."""
    if not (math.isfinite(trial_objective) and math.isfinite(trial_slope)):
        return False
    if trial_objective <= objective + c1 * slope:
        return True
    at_roundoff = abs(trial_objective - objective) <= _OBJECTIVE_ROUNDOFF * max(
        abs(objective), abs(trial_objective))
    return at_roundoff and trial_slope <= (2 * c1 - 1) * slope


def l_bfgs_subspace(
        comm,
        fc,
        fun: callable,
        x,
        lower=0.0,
        upper=1.0,
        linear_constraint: LinearConstraint = None,
        precond: callable = None,
        maxcor: int = 20,
        gtol: float = 1e-5,
        xtol: float = 0.0,
        ftol: float = 0.0,
        maxiter: int = 500,
        c1: float = 1e-4,
        max_halvings: int = 40,
        callback: callable = None,
        timer=None,
        pair_store: str = "device",
        _arithmetic: str = "kernels",
):
    """
    Limited-memory BFGS in the free subspace for

    .. math::

        \\min_x f(x) \\quad \\text{subject to} \\quad
        \\mathrm{lower} \\le x \\le \\mathrm{upper}
        \\quad \\text{and, optionally,} \\quad \\langle a, x \\rangle = V .

    The algorithm is that of ``NuMPI.Optimization.l_bfgs_subspace``; here
    every vector is a field of `fc`, allocated once and updated in place by
    muGrid's linalg kernels, on the host or on the device.

    **Free variables.** A variable is *pinned* when it sits on a bound and
    the projected gradient pushes it out of the box; all others are *free*.
    The set is kept as a 0/1 field.

    1. The search direction is zero on the pinned variables, and the
       two-loop recursion sees only the free parts of the gradient and of
       the stored pairs. A free variable on a bound whose direction points
       out of the box is pinned as well.
    2. The pairs are :math:`s = x_{k+1} - x_k` and the difference
       :math:`y = g_{k+1} - g_k` of the *raw* gradients; they are restricted
       to the free variables only when they are used.
    3. The Armijo condition is tested for the step actually taken,
       :math:`f(x_t) \\le f(x) + c_1 \\langle g, x_t - x \\rangle` with the
       projected trial point :math:`x_t`.
    4. With the equality, the projection that restores it after a step
       moves only the variables the step moves.
    5. Where the decrease of the objective is below its round-off, the
       gradient-based Armijo condition of Hager & Zhang is used, so a tight
       `gtol` can be reached.

    A variable counts as sitting on a bound when it is exactly on it, where
    the clipping of every trial point puts it.

    **Preconditioner.** Without `precond` the two-loop recursion starts
    from the scaled identity on the free variables. With `precond`, a
    symmetric positive definite operator :math:`M`, the initial inverse
    Hessian is :math:`\\gamma P M P` with :math:`P` the projector onto the
    free variables, and :math:`\\gamma` from the newest pair whose free part
    has positive curvature. With the equality, the direction is made tangent
    to it in the metric of :math:`P M P`. A smoother is a good choice of
    :math:`M`, e.g. the Helmholtz filter :math:`(I - c\\,\\Delta)^{-1}` for
    the density of a topology optimisation.

    **Memory.** ``2 * maxcor + 2`` fields for the pairs and 6 work fields
    (8 with a preconditioner, 3 more with the equality), registered in `fc`
    under names starting with ``lbfgs-subspace-work``. With
    ``pair_store="host"`` the device holds 2 pair fields.

    Parameters
    ----------
    comm : muGrid.Communicator
        Communicator for the global reductions.
    fc : muGrid.GlobalFieldCollection, muGrid.LocalFieldCollection, or
         muGrid.CartesianDecomposition
        Collection of `x`, which also holds the work fields.
    fun : callable
        ``fun(x, gradient)`` writes the gradient of the objective at the
        field `x` into the field `gradient` and returns the objective, the
        *global* value, the same on every process. `x` is one of two fields
        the minimiser alternates between. A point with a non-finite
        objective (e.g. ``inf`` for an inadmissible state) is never
        accepted: the line search shortens the step. Evaluate the objective
        in double precision also when the fields are float32.
    x : muGrid.Field
        Start (projected onto the feasible set), overwritten with the
        solution. A real field, float64 or float32.
    lower, upper : float, muGrid.Field or None, optional
        The bounds: scalars, fields with one bound per entry of `x`, or
        None for no bound on that side. The defaults are 0 and 1. A variable
        is fixed by ``lower = upper`` there.
    linear_constraint : LinearConstraint, optional
        The equality :math:`\\langle a, x \\rangle = V`. Default: none.
    precond : callable, optional
        ``precond(v, Mv)`` writes :math:`M v` into the field `Mv`, with
        :math:`M` symmetric positive definite. It is applied twice per
        iteration, three times with the equality. Default: none.
    maxcor : int, optional
        Number of pairs kept. The default is 20.
    gtol : float, optional
        Stop when the largest absolute entry of the projected gradient on
        the free variables is at most `gtol`. The default is 1e-5.
    xtol : float, optional
        Stop when a quasi-Newton step changes no variable by more than
        `xtol`. Steps without pairs are not tested. The default 0 disables
        the test.
    ftol : float, optional
        Stop when a step changes the objective by less than `ftol` times
        ``max(1, |f_new|, |f_old|)``. The default 0 disables the test.
    maxiter : int, optional
        Maximum number of iterations. The default is 500.
    c1 : float, optional
        Constant of the Armijo condition. The default is 1e-4.
    max_halvings : int, optional
        Maximal number of step halvings in one line search. The default is
        40.
    callback : callable, optional
        ``callback(iteration, state)`` is called after every accepted step;
        returning True (a `bool` or a NumPy boolean) stops the run, which
        counts as a success. `state` is a dict with

        - "x": the current iterate (a field)
        - "gradient": its gradient (a field)
        - "fun": the objective
        - "step": the accepted step length
    timer : muGrid.Timer, optional
        Timer for the evaluations ("fun"), the preconditioner ("precond")
        and the vector work of the minimiser ("optimizer").
    pair_store : {"device", "host"}, optional
        Where the ``maxcor`` pairs are kept. "device" (default): as fields
        next to `x`. "host": for fields on a GPU, in page-locked host memory,
        copied to the device one pair at a time when the search direction is
        formed; this saves ``2 * maxcor`` fields of device memory and gives
        the same iterates. For fields in host memory both are the same.

    Returns
    -------
    OptimizeResult
        See :class:`OptimizeResult`. When `xtol` or `ftol` stops the run,
        the result is the iterate after the step that met the test. Reaching
        `maxiter`, a failed line search and a direction that does not
        descend are reported by ``success = False``.

    Raises
    ------
    ValueError
        If the objective at the (projected) start is not finite.
    RuntimeError
        If the equality cannot be met within the bounds.
    """
    if pair_store not in PAIR_STORES:
        raise ValueError(f"unknown pair store '{pair_store}'; choose from "
                         f"{PAIR_STORES}")
    if _arithmetic == "kernels":
        ops = _KernelOperations(comm)
    elif _arithmetic == "numpy":
        ops = _NumpyOperations(comm)
    else:
        raise ValueError(f"unknown arithmetic '{_arithmetic}'")

    def timed(name):
        return timer(name) if timer is not None else nullcontext()

    dtype = getattr(x, "dtype", np.float64)
    nfev = 0

    with _WorkFields(fc, "lbfgs-subspace") as work:

        def new_field(role):
            return work.field(role, x, dtype)

        # ---- the bounds: two scalars, or two fields ---------------------
        lower = -np.inf if lower is None else lower
        upper = np.inf if upper is None else upper
        if isinstance(lower, Field) != isinstance(upper, Field):
            if isinstance(lower, Field):
                scalar, upper = upper, new_field("upper-bound")
                ops.fill(scalar, upper)
            else:
                scalar, lower = lower, new_field("lower-bound")
                ops.fill(scalar, lower)

        # ---- the vectors, allocated once --------------------------------
        trial_x = new_field("iterate")
        gradient = new_field("gradient")
        trial_gradient = new_field("trial-gradient")
        residual = new_field("residual")        # projected gradient, free part
        direction = new_field("direction")
        mask = new_field("free-set")            # 1 free, 0 pinned
        if precond is not None:
            masked = new_field("masked")        # P v, the input of M
            scaling = new_field("scaling")      # P M P v
        weights = None
        if linear_constraint is not None:
            weights = linear_constraint.a
            target = linear_constraint.target
            free_weights = new_field("free-weights")    # mask * a
            unclipped = new_field("unclipped")          # x + alpha d
            zero = new_field("zero")
            weights_norm = math.sqrt(ops.dot(weights, weights))
            if weights_norm == 0.0:
                raise ValueError("the weights of the linear constraint are "
                                 "zero everywhere")
            rtol = linear_constraint.rtol
            if rtol is None:
                rtol = max(1e-12, 100 * float(np.finfo(dtype).eps))
            constraint_tolerance = rtol * max(abs(target), weights_norm)
        on_gpu = bool(getattr(x, "is_on_gpu", False))
        pairs = (_HostPairs if pair_store == "host" and on_gpu
                 else _FieldPairs)(new_field, maxcor)

        # ---- the pieces of one iteration --------------------------------
        def evaluate(point, gradient_out):
            nonlocal nfev
            nfev += 1
            with timed("fun"):
                return float(fun(point, gradient_out))

        def multiplier(masked_weights):
            """Multiplier of the equality: the a-weighted mean of the
            gradient over the variables where `masked_weights` (the
            weights times a 0/1 mask) is not zero; None if it is zero
            everywhere."""
            denominator = ops.dot(masked_weights, masked_weights)
            if denominator == 0.0:
                return None
            return ops.dot(masked_weights, gradient) / denominator

        def multiplier_on_bounds():
            """Multiplier of the equality when no weighted variable is
            strictly inside the box, so that none of them defines it.

            A variable on a bound is stationary for the multiplier mu if
            g - mu a does not push it into the box. With V(mu) the variables
            for which it does, Phi(mu) = sum_V a (g - mu a) is continuous,
            piecewise linear and decreasing in mu. Where it vanishes, either
            V is empty and the point is stationary for mu, or the variables
            pushed in from the two sides balance and mu is their own
            multiplier: they are the ones to release. Safeguarded Newton
            steps find the root. `residual`, `mask` and `free_weights` are
            scratch."""
            mu = ops.dot(weights, gradient) / (weights_norm * weights_norm)
            mu_low, mu_high = -math.inf, math.inf
            for _ in range(100):
                ops.copy(gradient, residual)
                ops.axpy(-mu, weights, residual)
                ops.fill(1.0, mask)
                ops.free_part(residual, x, lower, upper, mask, mask)
                ops.copy(weights, free_weights)
                ops.multiply(mask, free_weights)
                denominator = ops.dot(free_weights, free_weights)
                if denominator == 0.0:
                    return mu       # nothing is pushed into the box
                phi = ops.dot(free_weights, residual)
                if phi > 0.0:
                    mu_low = mu
                elif phi < 0.0:
                    mu_high = mu
                else:
                    return mu
                # the Newton step is the multiplier of the variables in V
                mu_new = mu + phi / denominator
                if not mu_low < mu_new < mu_high:
                    mu_new = 0.5 * (mu_low + mu_high)
                if mu_new == mu or not math.isfinite(mu_new):
                    return mu
                mu = mu_new
            return mu

        def residual_on_free_set():
            """residual = P (gradient - mu a) for the current mask; returns
            mu. Leaves mask * a in `free_weights`. If no free variable has a
            weight, mu is the one that chose the free set."""
            mu = 0.0
            ops.copy(gradient, residual)
            if weights is not None:
                ops.copy(weights, free_weights)
                ops.multiply(mask, free_weights)
                mu = multiplier(free_weights)
                if mu is None:
                    mu = fallback_multiplier
                ops.axpy(-mu, weights, residual)
            ops.multiply(mask, residual)
            return mu

        def release(mu):
            """Free the pinned variables that the multiplier `mu` of the
            free set pushes into the box, if one of them is pushed harder
            than `gtol`; True if any were freed. `unclipped`,
            `trial_gradient` and `direction` are scratch."""
            ops.copy(gradient, unclipped)
            ops.axpy(-mu, weights, unclipped)           # g - mu a
            ops.fill(1.0, direction)
            ops.free_part(unclipped, x, lower, upper, direction, direction)
            ops.copy(direction, trial_gradient)
            ops.multiply(mask, trial_gradient)
            ops.axpy(-1.0, trial_gradient, direction)   # 1: pinned, free by mu
            ops.multiply(direction, unclipped)
            if ops.norm_inf(unclipped) <= gtol:
                return False
            ops.axpy(1.0, direction, mask)
            return True

        def free_set():
            """The free set of the current iterate into `mask`, and its
            residual; returns the multiplier of the equality and the
            largest absolute entry of the residual."""
            nonlocal fallback_multiplier
            projected = gradient
            if weights is not None:
                # the projected gradient that decides which variables are
                # pinned takes its multiplier from the variables strictly
                # inside the box, or, if there are none, from those on the
                # bounds
                ops.free_part(zero, x, lower, upper, weights, free_weights)
                fallback_multiplier = multiplier(free_weights)
                if fallback_multiplier is None:
                    fallback_multiplier = multiplier_on_bounds()
                ops.copy(gradient, residual)
                ops.axpy(-fallback_multiplier, weights, residual)
                projected = residual
            ops.fill(1.0, mask)
            ops.free_part(projected, x, lower, upper, mask, mask)
            mu = residual_on_free_set()
            norm = ops.norm_inf(residual)
            # The residual takes its multiplier from the free set. Where it
            # vanishes, that multiplier decides on the pinned variables:
            # one that it pushes into the box is not stationary.
            while weights is not None and norm <= gtol and release(mu):
                mu = residual_on_free_set()
                norm = ops.norm_inf(residual)
            return mu, norm

        def masked_operator(v, out, v_is_masked=False):
            """out = P M P v. `out` may be `v`."""
            with timed("precond"):
                ops.copy(v, masked)
                if not v_is_masked:
                    ops.multiply(mask, masked)
                precond(masked, out)
                ops.multiply(mask, out)

        def usable(sy, ss, yy):
            """True if the curvature of a pair is clearly positive."""
            return sy > 1e-12 * math.sqrt(ss * yy)

        def initial_scaling():
            """gamma = <s, y> / <y, P M P y> of the newest pair whose free
            part has positive curvature; None without such a pair."""
            for s, y, _ in pairs.newest_first():
                sy, ss, yy, _ = ops.masked_pair_dots(mask, s, y, s)
                if usable(sy, ss, yy):
                    masked_operator(y, scaling)
                    return sy / ops.dot(masked, scaling)
            return None

        def two_loop(gamma):
            """direction = -H residual: the two-loop recursion on the free
            variables, with the initial inverse Hessian gamma I or
            gamma P M P. Pairs whose free part has no positive curvature are
            left out. Without a preconditioner gamma comes from the newest
            pair used. The sign is taken in the middle, where the direction
            is scaled anyway."""
            ops.copy(residual, direction)
            used = []                     # (rho, alpha) or None, newest first
            for s, y, _ in pairs.newest_first():
                sy, ss, yy, sq = ops.masked_pair_dots(mask, s, y, direction)
                if not usable(sy, ss, yy):
                    used.append(None)
                    continue
                if precond is None and gamma is None:
                    gamma = sy / yy
                rho = 1.0 / sy
                alpha = rho * sq
                ops.masked_axpy(-alpha, mask, y, direction)
                used.append((rho, alpha))
            if precond is not None:
                masked_operator(direction, direction, v_is_masked=True)
            ops.scale(-1.0 if gamma is None else -gamma, direction)
            for (s, y, _), pair in zip(pairs.oldest_first(), reversed(used)):
                if pair is None:
                    continue
                rho, alpha = pair
                beta = rho * ops.dot(y, direction)
                ops.masked_axpy(-alpha - beta, mask, s, direction)

        def make_tangent(in_metric_of_preconditioner):
            """Remove from the direction its component along the equality
            within the free variables: d -= <a_F, d> / <a_F, w> w, with
            w = a_F, or w = P M P a_F (the step of a constraint
            preconditioner). `free_weights` holds a_F = mask * a."""
            if weights is None:
                return
            shift = free_weights
            if in_metric_of_preconditioner and precond is not None:
                masked_operator(free_weights, scaling, v_is_masked=True)
                if ops.dot(free_weights, scaling) > 0.0:
                    shift = scaling
            denominator = ops.dot(free_weights, shift)
            if denominator == 0.0:
                return      # no free variable has a weight: tangent already
            ops.axpy(-ops.dot(free_weights, direction) / denominator, shift,
                     direction)

        def block():
            """Pin the free variables on a bound whose direction points out
            of the box; True if there were any."""
            nonlocal nb_free
            ops.block_outward(x, lower, upper, direction, mask)
            before, nb_free = nb_free, ops.dot(mask, mask)
            return nb_free != before

        def search_direction():
            """The direction, zero on the pinned variables and tangent to
            the equality; `mask` becomes the set of variables it moves.
            Returns the slope <gradient, direction>."""
            nonlocal nb_free
            gamma = None if precond is None else initial_scaling()
            two_loop(gamma)
            make_tangent(True)
            nb_free = ops.dot(mask, mask)
            zeroed = False
            while block():
                zeroed = True
                if weights is None:
                    break       # zeroing entries cannot block further ones
                ops.copy(weights, free_weights)
                ops.multiply(mask, free_weights)
                make_tangent(False)
            slope = ops.dot(gradient, direction)
            if slope < 0 or not zeroed:
                return slope
            # Zeroing the blocked variables spoiled the descent (possible
            # with the equality only): recompute on the smaller free set
            while True:
                residual_on_free_set()
                two_loop(gamma)
                make_tangent(True)
                if not block():
                    return ops.dot(gradient, direction)

        def restore_equality(moving_weights, out):
            """out = clip(unclipped - nu moving_weights) with nu such that
            <a, out> = target: the Euclidean projection onto the equality
            and the box that moves only the entries with a nonzero
            `moving_weights`. The residual of the equality is piecewise
            linear and decreasing in nu; safeguarded Newton steps find its
            root. Uses `trial_gradient` as scratch."""
            nu, nu_low, nu_high = 0.0, -math.inf, math.inf
            nu_previous, phi_previous, newton = None, math.inf, False
            for _ in range(60):
                ops.step(-nu, moving_weights, unclipped, lower, upper, out)
                phi = ops.dot(weights, out) - target
                if abs(phi) <= constraint_tolerance:
                    return
                # slope: minus the sum of a^2 over the moving entries
                # strictly inside the box
                ops.free_part(zero, out, lower, upper, moving_weights,
                              trial_gradient)
                slope = -ops.dot(trial_gradient, moving_weights)
                # a Newton step that did not halve |phi| is not trusted
                # twice in a row
                slow = newton and abs(phi) > 0.5 * abs(phi_previous)
                if phi > 0.0:
                    nu_low = nu
                else:
                    nu_high = nu
                bracketed = math.isfinite(nu_low) and math.isfinite(nu_high)
                nu_previous, phi_previous = nu, phi
                nu_newton = nu - phi / slope if slope < 0.0 else math.nan
                if nu_low < nu_newton < nu_high and not (slow and bracketed):
                    nu, newton = nu_newton, True
                elif bracketed:
                    nu, newton = 0.5 * (nu_low + nu_high), False
                else:
                    # every entry on a bound, the root on the open side
                    nu = nu + (2.0 if phi > 0.0 else -2.0) * max(abs(nu), 1.0)
                    newton = False
                    if abs(nu) > 1e20:
                        raise RuntimeError(
                            "l_bfgs_subspace: the linear constraint cannot "
                            "be met within the bounds (the target is "
                            + ("below" if phi > 0.0 else "above")
                            + " what the bounds allow)")
                if nu == nu_previous:
                    return          # the bracket has shrunk to round-off
            ops.step(-nu, moving_weights, unclipped, lower, upper, out)

        def trial_point(alpha):
            """trial_x = the feasible point for x + alpha d. The direction
            is zero on the pinned variables and tangent to the equality, so
            clipping to the box is all it takes unless a variable crossed a
            bound with the equality present."""
            ops.step(alpha, direction, x, lower, upper, trial_x)
            if weights is None or abs(
                    ops.dot(weights, trial_x) - target) <= constraint_tolerance:
                return
            ops.copy(x, unclipped)
            ops.axpy(alpha, direction, unclipped)
            restore_equality(free_weights, trial_x)

        def line_search(objective, mu, alpha):
            """Halve alpha until the trial point meets the Armijo condition
            for the step actually taken. With the equality the slopes are
            those of the tangential gradient, g - mu a. Leaves the step in
            the candidate pair; returns (objective, alpha) of the accepted
            point, or None."""
            if weights is not None:
                # the weights of the variables the direction moves
                ops.copy(weights, free_weights)
                ops.multiply(mask, free_weights)
            step, _ = pairs.candidate_for_writing()

            def slope_along(g):
                slope = ops.dot(g, step)
                if weights is not None:
                    slope -= mu * ops.dot(weights, step)
                return slope

            for _ in range(max_halvings):
                with timed("optimizer"):
                    trial_point(alpha)
                    ops.copy(trial_x, step)
                    ops.axpy(-1.0, x, step)
                    slope = slope_along(gradient)
                if slope < 0:
                    trial_objective = evaluate(trial_x, trial_gradient)
                    if _sufficient_decrease(objective, trial_objective, slope,
                                            slope_along(trial_gradient), c1):
                        return trial_objective, alpha
                alpha *= 0.5
            return None

        def initial_step(scaled):
            """1 for a direction with a natural length (from pairs or a
            preconditioner), else the step that moves x by a unit length"""
            if scaled:
                return 1.0
            return 1.0 / math.sqrt(ops.dot(direction, direction))

        def result(success, message):
            if x is not start_field:
                ops.copy(x, start_field)
            return OptimizeResult(
                success=success, message=message, fun=objective,
                nit=iteration, nfev=nfev, max_grad=max_grad,
                x=start_field, gradient=gradient)

        # ---- start: a feasible point ------------------------------------
        start_field = x
        iteration = 0
        nb_free = 0.0
        fallback_multiplier = 0.0
        max_grad = math.inf
        ops.step(0.0, x, x, lower, upper, x)            # x = clip(x)
        if weights is not None and abs(
                ops.dot(weights, x) - target) > constraint_tolerance:
            ops.copy(x, unclipped)
            restore_equality(weights, x)
        objective = evaluate(x, gradient)
        if not math.isfinite(objective):
            raise ValueError("the objective at the (projected) start is "
                             f"{objective}; it must be finite")

        for iteration in range(maxiter + 1):
            with timed("optimizer"):
                mu, max_grad = free_set()
            if max_grad <= gtol:
                return result(
                    True, "CONVERGENCE: NORM_OF_PROJECTED_GRADIENT_<=_GTOL")
            if iteration == maxiter:
                break

            # A direction that does not descend means the pairs are stale:
            # drop them and use the steepest descent
            with timed("optimizer"):
                slope = search_direction()
                if slope >= 0 and len(pairs) > 0:
                    pairs.drop()
                    free_set()
                    slope = search_direction()
            if slope >= 0:
                return result(False, "NO DESCENT DIRECTION")

            # If the quasi-Newton direction fails in the line search
            # (typically because the free set has just changed a lot),
            # retry once with the steepest descent
            quasi_newton_step = len(pairs) > 0
            accepted = line_search(objective, mu, initial_step(
                quasi_newton_step or precond is not None))
            if accepted is None and len(pairs) > 0:
                pairs.drop()
                quasi_newton_step = False
                with timed("optimizer"):
                    mu, _ = free_set()
                    slope = search_direction()
                if slope >= 0:
                    return result(False, "NO DESCENT DIRECTION")
                accepted = line_search(objective, mu,
                                       initial_step(precond is not None))
            if accepted is None:
                return result(False, "LINE SEARCH FAILED")
            trial_objective, alpha = accepted

            with timed("optimizer"):
                # the candidate pair holds the step; the tests on it, and
                # the pair from the raw gradients
                step, y = pairs.candidate_for_writing()
                message = None
                if (xtol > 0 and quasi_newton_step
                        and ops.norm_inf(step) < xtol):
                    message = "CONVERGENCE: NORM_OF_VARIABLE_STEP_<=_XTOL"
                elif ftol > 0 and abs(trial_objective - objective) < ftol * max(
                        1.0, abs(trial_objective), abs(objective)):
                    message = "CONVERGENCE: REL_REDUCTION_OF_F_<=_FTOL"
                ops.copy(trial_gradient, y)
                ops.axpy(-1.0, gradient, y)
                sy, ss, yy = ops.pair_dots(step, y)
                if usable(sy, ss, yy):
                    pairs.keep_candidate(1.0 / sy)

            # accept the trial point: swap the two sets of vectors
            x, trial_x = trial_x, x
            gradient, trial_gradient = trial_gradient, gradient
            objective = trial_objective

            if callback is not None:
                with timed("callback"):
                    stop = callback(iteration + 1, {
                        "x": x, "gradient": gradient, "fun": objective,
                        "step": alpha})
                if _stop_requested(stop):
                    iteration += 1
                    with timed("optimizer"):
                        _, max_grad = free_set()
                    return result(True, "STOPPED BY CALLBACK")
            if message is not None:
                iteration += 1
                with timed("optimizer"):
                    _, max_grad = free_set()
                return result(True, message)

        return result(False, "NO CONVERGENCE: MAXITERATIONS REACHED")


@dataclass
class TrustRegionResult(OptimizeResult):
    """Result of :func:`tr_newton_bounded`: :class:`OptimizeResult` and

    nb_hessp : int
        Number of Hessian-vector products.
    delta_history, rho_history : list of float
        Trust-region radius (as a root mean square per degree of freedom)
        and ratio of actual to predicted reduction, per iteration.
    """

    nb_hessp: int = 0
    delta_history: list = None
    rho_history: list = None


def _to_boundary(sds, dds, sdd, delta):
    """Both roots ``tau`` of ``|s + tau d|^2 = delta^2``, smaller first."""
    root = math.sqrt(max(sdd * sdd - dds * (sds - delta * delta), 0.0))
    return (-sdd - root) / dds, (-sdd + root) / dds


def tr_newton_bounded(
        comm,
        fc,
        fun: callable,
        x,
        hessp: callable,
        lower=0.0,
        upper=1.0,
        gtol: float = 1e-5,
        maxiter: int = 200,
        delta0: float = 0.05,
        delta_max: float = 0.5,
        eta: float = 0.1,
        inner_tol: float = None,
        inner_maxiter: int = None,
        hessp_tol: bool = False,
        fun_error: callable = None,
        request_accuracy: callable = None,
        eta_f: float = 0.25,
        max_accuracy_retries: int = 5,
        callback: callable = None,
        timer=None,
        _arithmetic: str = "kernels"):
    """
    Bound-constrained trust-region Newton-CG on muGrid fields.

    The algorithm is NuMPI's ``tr_newton_bounded``: Steihaug-Toint truncated
    conjugate gradients on the free variables, a projected trial step, and
    the usual radius update. Here every vector is a field of `fc`, allocated
    once and updated in place by muGrid's linalg kernels, on the host or on
    the device; only scalars reach the host.

    Parameters
    ----------
    comm : muGrid.Communicator
        Communicator of the global reductions.
    fc : muGrid.FieldCollection
        Collection of `x`; the work fields are registered in it.
    fun : callable
        ``fun(x, gradient) -> float``: writes the gradient at the field `x`
        into the field `gradient` and returns the objective, summed over all
        ranks. A trial point with a non-finite objective (e.g. ``inf`` for
        an inadmissible state) is rejected, and the radius shrinks.
    x : muGrid.Field
        Start vector, overwritten with the solution.
    hessp : callable
        ``hessp(x, v, Hv)`` writes the Hessian at `x` applied to `v` into
        `Hv`. With ``hessp_tol=True`` it is called as
        ``hessp(x, v, Hv, tol=...)`` with the forcing tolerance of the
        subproblem, for Hessians applied by an inner solve.
    lower, upper : float or muGrid.Field or None, optional
        Bounds, as in :func:`l_bfgs_subspace`. An entry is pinned by
        ``lower = upper`` there (NuMPI's ``zero_mask``).
    gtol : float, optional
        Stop when the largest absolute entry of the projected gradient is
        below `gtol` (absolute).
    maxiter : int, optional
        Maximal number of outer iterations.
    delta0, delta_max : float, optional
        Initial and largest trust-region radius, as a root mean square per
        degree of freedom (the Euclidean radius is this times ``sqrt(N)``).
    eta : float, optional
        A step is accepted when the ratio of actual to predicted reduction
        is at least `eta`.
    inner_tol : float, optional
        Relative residual tolerance of the Steihaug iteration. The default
        is the forcing sequence ``min(0.5, sqrt(|r| / |r_0|))`` on the
        projected gradient.
    inner_maxiter : int, optional
        Maximal number of Steihaug iterations; default the number of
        degrees of freedom.
    fun_error, request_accuracy, eta_f, max_accuracy_retries : optional
        Control of an inexactly evaluated objective, as in NuMPI:
        ``fun_error()`` returns the error of the last evaluations,
        ``request_accuracy(tol)`` asks for evaluations accurate to `tol`,
        and both points are evaluated again until the error is below
        ``eta_f`` times the predicted reduction.
    callback : callable, optional
        ``callback(iteration, state)`` after every accepted step, with
        `state` a dict of "x", "gradient", "fun", "max_grad", "delta" and
        "rho"; returning True (a `bool` or a NumPy boolean) stops the run,
        which counts as a success.
    timer : muGrid.Timer, optional
        Timer for "fun", "hessp" and the vector work ("optimizer").

    Returns
    -------
    TrustRegionResult
        Reaching `maxiter`, a collapsed trust region and a Hessian-vector
        product that is not finite are reported by ``success = False``, not
        by an exception.

    Raises
    ------
    ValueError
        If the objective at the (projected) start is not finite.
    """
    if _arithmetic == "kernels":
        ops = _KernelOperations(comm)
    elif _arithmetic == "numpy":
        ops = _NumpyOperations(comm)
    else:
        raise ValueError(f"unknown arithmetic '{_arithmetic}'")

    def timed(name):
        return timer(name) if timer is not None else nullcontext()

    dtype = getattr(x, "dtype", np.float64)
    nfev = 0
    nb_hessp = 0
    delta_history, rho_history = [], []

    with _WorkFields(fc, "trn") as work:

        def new_field(role):
            return work.field(role, x, dtype)

        lower = -np.inf if lower is None else lower
        upper = np.inf if upper is None else upper
        if isinstance(lower, Field) != isinstance(upper, Field):
            if isinstance(lower, Field):
                scalar, upper = upper, new_field("upper-bound")
                upper.s[...] = scalar
            else:
                scalar, lower = lower, new_field("lower-bound")
                lower.s[...] = scalar

        trial_x = new_field("iterate")
        gradient = new_field("gradient")
        trial_gradient = new_field("trial-gradient")
        projected = new_field("projected-gradient")    # r: g on the free set
        step = new_field("step")                       # s
        hessian_step = new_field("hessian-step")       # B s
        residual = new_field("residual")               # g + B s
        direction = new_field("direction")             # d
        hessian_direction = new_field("hessian-direction")   # B d
        masked = new_field("masked")                   # P v, input of hessp
        scratch = new_field("scratch")

        def evaluate(point, gradient_out):
            nonlocal nfev
            nfev += 1
            with timed("fun"):
                return float(fun(point, gradient_out))

        def free_part(v, out):
            # The free set is that of the current iterate: of x and gradient
            ops.free_part(gradient, x, lower, upper, v, out)

        def hessp_free(v, out, tolerance):
            """out = P B P v"""
            nonlocal nb_hessp
            nb_hessp += 1
            free_part(v, masked)
            with timed("hessp"):
                if hessp_tol:
                    hessp(x, masked, scratch, tol=tolerance)
                else:
                    hessp(x, masked, scratch)
            free_part(scratch, out)

        def steihaug(delta, tolerance):
            """Truncated CG for min r.s + s.B.s / 2 in |s| <= delta. Leaves
            the step in `step` and B s in `hessian_step`; returns
            (predicted reduction, on the boundary?)."""
            ops.fill(0.0, step)
            ops.fill(0.0, hessian_step)
            ops.copy(projected, residual)
            ops.copy(projected, direction)
            ops.scale(-1.0, direction)
            rr = ops.dot(residual, residual)
            if rr == 0.0:
                return 0.0, False
            rtol2 = tolerance * tolerance * rr
            # |s|^2, s.d and |d|^2 by recurrence would save three inner
            # products per step, but lose the exact trust-region test
            for _ in range(inner_maxiter):
                hessp_free(direction, hessian_direction, tolerance)
                dBd = ops.dot(direction, hessian_direction)
                if not math.isfinite(dBd):
                    # no test below would end the iteration on nan
                    return math.nan, False
                sds = ops.dot(step, step)
                sdd = ops.dot(step, direction)
                dds = ops.dot(direction, direction)
                if dBd <= 0.0:
                    # Negative curvature: to the sphere, at the intersection
                    # with the smaller model value. The model along
                    # s + tau d from six inner products, no trial vectors.
                    rs = ops.dot(projected, step)
                    rd = ops.dot(projected, direction)
                    sBs = ops.dot(step, hessian_step)
                    sBd = ops.dot(step, hessian_direction)
                    dBs = ops.dot(direction, hessian_step)

                    def model(tau):
                        return (rs + tau * rd + 0.5 * (
                            sBs + tau * (sBd + dBs) + tau * tau * dBd))
                    tau = min(_to_boundary(sds, dds, sdd, delta), key=model)
                    ops.axpy(tau, direction, step)
                    ops.axpy(tau, hessian_direction, hessian_step)
                    return -model(tau), True
                alpha = rr / dBd
                if sds + 2.0 * alpha * sdd + alpha * alpha * dds \
                        >= delta * delta:
                    _, tau = _to_boundary(sds, dds, sdd, delta)
                    ops.axpy(tau, direction, step)
                    ops.axpy(tau, hessian_direction, hessian_step)
                    return -model_value(), True
                ops.axpy(alpha, direction, step)
                ops.axpy(alpha, hessian_direction, hessian_step)
                ops.axpy(alpha, hessian_direction, residual)
                new_rr = ops.dot(residual, residual)
                if new_rr <= rtol2:
                    return -model_value(), False
                # d = -r + beta d
                ops.scale(new_rr / rr, direction)
                ops.axpy(-1.0, residual, direction)
                rr = new_rr
            return -model_value(), False

        def model_value():
            return (ops.dot(projected, step)
                    + 0.5 * ops.dot(step, hessian_step))

        def result(success, nit, max_grad, message):
            return TrustRegionResult(
                success=success, message=message, fun=objective, nit=nit,
                nfev=nfev, max_grad=max_grad, x=x, gradient=gradient,
                nb_hessp=nb_hessp, delta_history=delta_history,
                rho_history=rho_history)

        with timed("optimizer"):
            # ---- feasible start --------------------------------------------
            ops.step(0.0, x, x, lower, upper, x)
            objective = evaluate(x, gradient)
            if not math.isfinite(objective):
                raise ValueError("the objective at the (projected) start is "
                                 f"{objective}; it must be finite")

            nb_dof = int(round(comm.sum(float(x.s.size))))
            delta = float(delta0) * math.sqrt(nb_dof)
            delta_cap = float(delta_max) * math.sqrt(nb_dof)
            if inner_maxiter is None:
                inner_maxiter = nb_dof
            max_grad0 = None
            collapsed = "NO CONVERGENCE: trust region collapsed"

            for iteration in range(1, maxiter + 1):
                free_part(gradient, projected)
                max_grad = ops.norm_inf(projected)
                if max_grad <= gtol:
                    return result(
                        True, iteration - 1, max_grad,
                        "CONVERGENCE: NORM_OF_PROJECTED_GRADIENT_<=_GTOL")
                if not math.isfinite(max_grad):
                    # the subproblem would run to inner_maxiter on nan
                    return result(
                        False, iteration - 1, max_grad,
                        "NO CONVERGENCE: the projected gradient is not finite")
                if max_grad0 is None:
                    max_grad0 = max_grad
                if inner_tol is None:
                    tolerance = (min(0.5, math.sqrt(max_grad / max_grad0))
                                 if max_grad0 > 0 else 0.0)
                else:
                    tolerance = inner_tol

                predicted, on_boundary = steihaug(delta, tolerance)

                if predicted > 0.0:
                    # trial point; it differs from x + s only where the box
                    # clipped it, and there exactly ((x + s) - x is not s
                    # in floating point, so the steps cannot be compared)
                    ops.step(1.0, step, x, lower, upper, trial_x)
                    ops.copy(x, residual)               # (residual is free)
                    ops.axpy(1.0, step, residual)
                    ops.axpy(-1.0, trial_x, residual)
                    if ops.norm_inf(residual) > 0.0:
                        # clipped at the box: the model reduction of the
                        # step taken
                        ops.copy(trial_x, step)
                        ops.axpy(-1.0, x, step)
                        hessp_free(step, hessian_step, tolerance)
                        predicted = -model_value()
                if not math.isfinite(predicted):
                    return result(
                        False, iteration - 1, max_grad,
                        "NO CONVERGENCE: the Hessian-vector product is not "
                        "finite")
                if predicted <= 0.0:
                    # no reduction predicted: shrink and retry
                    delta *= 0.25
                    delta_history.append(delta / math.sqrt(nb_dof))
                    rho_history.append(float("nan"))
                    if delta < 1e-14 * delta_cap:
                        return result(False, iteration, max_grad, collapsed)
                    continue

                trial_objective = evaluate(trial_x, trial_gradient)

                if fun_error is not None and request_accuracy is not None:
                    previous_error = None
                    for _ in range(max_accuracy_retries):
                        error = fun_error()
                        if error <= eta_f * predicted:
                            break
                        if previous_error is not None \
                                and error > 0.9 * previous_error:
                            break
                        previous_error = error
                        request_accuracy(eta_f * predicted)
                        objective = evaluate(x, gradient)
                        trial_objective = evaluate(trial_x, trial_gradient)

                actual = objective - trial_objective
                floor = 10.0 * np.finfo(float).eps * (1.0 + abs(objective))
                if not math.isfinite(trial_objective):
                    # an inadmissible point, also for nan and -inf: rejected,
                    # and the radius shrinks
                    rho = -math.inf
                elif predicted <= floor and actual >= -floor:
                    rho = 1.0
                else:
                    rho = actual / predicted

                if rho < 0.25:
                    delta *= 0.25
                elif rho > 0.75 and on_boundary:
                    delta = min(2.0 * delta, delta_cap)
                delta_history.append(delta / math.sqrt(nb_dof))
                rho_history.append(float(rho))

                if rho >= eta:
                    ops.copy(trial_x, x)
                    ops.copy(trial_gradient, gradient)
                    objective = trial_objective
                    if callback is not None:
                        # max_grad of the accepted point
                        free_part(gradient, projected)
                        max_grad = ops.norm_inf(projected)
                        stop = callback(iteration, {
                            "x": x, "gradient": gradient,
                            "fun": objective, "max_grad": max_grad,
                            "delta": delta / math.sqrt(nb_dof),
                            "rho": rho})
                        if _stop_requested(stop):
                            return result(
                                True, iteration, max_grad,
                                "STOPPED BY CALLBACK")
                elif delta < 1e-14 * delta_cap:
                    return result(False, iteration, max_grad, collapsed)

            free_part(gradient, projected)
            max_grad = ops.norm_inf(projected)
            if max_grad <= gtol:
                return result(
                    True, maxiter, max_grad,
                    "CONVERGENCE: NORM_OF_PROJECTED_GRADIENT_<=_GTOL")
            return result(False, maxiter, max_grad,
                          "NO CONVERGENCE: MAXITERATIONS REACHED")
