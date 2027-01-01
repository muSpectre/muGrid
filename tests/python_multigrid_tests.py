#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
@file    python_multigrid_tests.py

@author  Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>

@date    18 Sep 2026

@brief   Functional tests for the multigrid grid-transfer operators

Copyright © 2026 Lars Pastewka

µGrid is free software; you can redistribute it and/or
modify it under the terms of the GNU Lesser General Public License as
published by the Free Software Foundation, either version 3, or (at
your option) any later version.

µGrid is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public License
along with µGrid; see the file COPYING. If not, write to the
Free Software Foundation, Inc., 59 Temple Place - Suite 330,
Boston, MA 02111-1307, USA.

Additional permission under GNU GPL version 3 section 7

If you modify this Program, or any covered work, by linking or combining it
with proprietary FFT implementations or numerical libraries, containing parts
covered by the terms of those libraries' licenses, the licensors of this
Program grant you additional permission to convey the resulting work.

------------------------------------------------------------------------------

``GridTransfer`` implements multilinear prolongation ``P`` between two nested
nodal grids and its exact adjoint ``R = Pᵀ``. Three properties carry the whole
construction, and each is checked here against an independent reference rather
than against a recorded output:

  * **Adjointness** ``⟨P c, f⟩ = ⟨c, Pᵀ f⟩`` to round-off. This is what makes a
    V-cycle built from these operators symmetric, which plain CG requires of a
    preconditioner.
  * **Polynomial reproduction**: ``P`` maps a linear displacement field to
    itself. This is why ``range(P)`` contains every rigid-body mode and every
    constant strain -- the near-nullspace property that lets a *geometric*
    hierarchy work for elasticity without being told about it.
  * **Agreement with an independent NumPy implementation** of the same tensor
    product rule, component by component.
"""

import muGrid
import numpy as np
import pytest

# --------------------------------------------------------------------------- #
# Independent NumPy reference: the same tensor-product rules, one 1D pass per
# spatial axis. Arrays are (nb_dof, *spatial) with periodic wrap-around.
# --------------------------------------------------------------------------- #


def _axis_slice(ax, sl):
    return (slice(None),) * (ax + 1) + (sl,)


def _prolong_reference(coarse, dim):
    """fine[2c] = coarse[c]; fine[2c+1] = (coarse[c] + coarse[c+1]) / 2."""
    out = coarse
    for ax in range(dim):
        axis = ax + 1
        n = out.shape[axis]
        new = np.empty(
            out.shape[:axis] + (2 * n,) + out.shape[axis + 1:], dtype=out.dtype
        )
        new[_axis_slice(ax, slice(0, None, 2))] = out
        new[_axis_slice(ax, slice(1, None, 2))] = 0.5 * (
            out + np.roll(out, -1, axis=axis)
        )
        out = new
    return out


def _restrict_reference(fine, dim):
    """coarse[c] = fine[2c] + (fine[2c-1] + fine[2c+1]) / 2, i.e. Pᵀ."""
    out = fine
    for ax in range(dim):
        axis = ax + 1
        even = out[_axis_slice(ax, slice(0, None, 2))]
        odd = out[_axis_slice(ax, slice(1, None, 2))]
        out = even + 0.5 * (odd + np.roll(odd, 1, axis=axis))
    return out


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _decomposition(comm, nb_grid_pts, nb_dof):
    """One nested level: a decomposition with a single ghost layer per side."""
    dim = len(nb_grid_pts)
    nb_ranks = comm.size if comm is not None else 1
    subdivisions = _power_of_two_subdivisions(dim, nb_ranks)
    return muGrid.CartesianDecomposition(
        comm,
        list(nb_grid_pts),
        nb_subdivisions=subdivisions,
        nb_ghosts_left=(1,) * dim,
        nb_ghosts_right=(1,) * dim,
    )


def _power_of_two_subdivisions(dim, nb_ranks):
    """Factor `nb_ranks` into powers of two, spread over the axes.

    The nesting precondition needs every subdivision count to divide the
    subdomain extent at every level, which power-of-two grids guarantee only
    for power-of-two rank counts. `muGrid.suggest_subdivisions` does not
    promise that (12 ranks gives [2, 2, 3]).
    """
    if nb_ranks & (nb_ranks - 1) != 0:
        pytest.skip(
            f"nested multigrid levels need a power-of-two rank count, "
            f"got {nb_ranks}"
        )
    subdivisions = [1] * dim
    axis = 0
    remaining = nb_ranks
    while remaining > 1:
        subdivisions[axis % dim] *= 2
        remaining //= 2
        axis += 1
    return subdivisions


def _fill(decomposition, field, values):
    """Write global `values` into the local interior, then fill the ghosts."""
    loc = decomposition.subdomain_locations
    shape = decomposition.nb_subdomain_grid_pts
    window = tuple(slice(o, o + n) for o, n in zip(loc, shape))
    field.s[:, 0] = values[(slice(None),) + window]
    decomposition.communicate_ghosts(field)


def _gather_interior(comm, decomposition, field, nb_dof, nb_grid_pts):
    """Assemble the global interior array from every rank's subdomain."""
    out = np.zeros((nb_dof,) + tuple(nb_grid_pts))
    loc = decomposition.subdomain_locations
    shape = decomposition.nb_subdomain_grid_pts
    window = tuple(slice(o, o + n) for o, n in zip(loc, shape))
    out[(slice(None),) + window] = field.s[:, 0]
    if comm is not None and comm.size > 1:
        # Communicator.sum takes scalars or 2D Fortran-contiguous float64
        # arrays (it is bound through Eigen), so flatten the spatial axes.
        flat = np.asfortranarray(out.reshape(nb_dof, -1))
        out = np.asarray(comm.sum(flat)).reshape(out.shape)
    return out


def _local_dot(a, b):
    """Interior-only inner product; ghosts are another rank's copies."""
    return float((np.asarray(a.s[:, 0]) * np.asarray(b.s[:, 0])).sum())


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("dim,nb_fine", [(2, (16, 16)), (3, (8, 8, 8))])
def test_prolong_matches_numpy_reference(comm, dim, nb_fine):
    """P agrees with an independent tensor-product implementation."""
    nb_dof = dim
    nb_coarse = tuple(n // 2 for n in nb_fine)
    rng = np.random.default_rng(0)
    coarse_values = rng.standard_normal((nb_dof,) + nb_coarse)

    coarse_decomp = _decomposition(comm, nb_coarse, nb_dof)
    fine_decomp = _decomposition(comm, nb_fine, nb_dof)
    coarse = coarse_decomp.collection.real_field("coarse", (nb_dof,))
    fine = fine_decomp.collection.real_field("fine", (nb_dof,))

    _fill(coarse_decomp, coarse, coarse_values)
    fine.s[...] = 0.0
    muGrid.GridTransfer(dim).prolong(coarse, fine)

    got = _gather_interior(comm, fine_decomp, fine, nb_dof, nb_fine)
    expected = _prolong_reference(coarse_values, dim)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("dim,nb_fine", [(2, (16, 16)), (3, (8, 8, 8))])
def test_restrict_matches_numpy_reference(comm, dim, nb_fine):
    """Pᵀ agrees with an independent tensor-product implementation."""
    nb_dof = dim
    nb_coarse = tuple(n // 2 for n in nb_fine)
    rng = np.random.default_rng(1)
    fine_values = rng.standard_normal((nb_dof,) + nb_fine)

    coarse_decomp = _decomposition(comm, nb_coarse, nb_dof)
    fine_decomp = _decomposition(comm, nb_fine, nb_dof)
    coarse = coarse_decomp.collection.real_field("coarse", (nb_dof,))
    fine = fine_decomp.collection.real_field("fine", (nb_dof,))

    _fill(fine_decomp, fine, fine_values)
    coarse.s[...] = 0.0
    muGrid.GridTransfer(dim).restrict(fine, coarse)

    got = _gather_interior(comm, coarse_decomp, coarse, nb_dof, nb_coarse)
    expected = _restrict_reference(fine_values, dim)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("dim,nb_fine", [(2, (16, 16)), (3, (8, 8, 8))])
def test_transfers_are_adjoint(comm, dim, nb_fine):
    """<P c, f> == <c, Pᵀ f>: the property that keeps a V-cycle symmetric."""
    nb_dof = dim
    nb_coarse = tuple(n // 2 for n in nb_fine)
    rng = np.random.default_rng(2)

    coarse_decomp = _decomposition(comm, nb_coarse, nb_dof)
    fine_decomp = _decomposition(comm, nb_fine, nb_dof)
    coarse = coarse_decomp.collection.real_field("coarse", (nb_dof,))
    fine = fine_decomp.collection.real_field("fine", (nb_dof,))
    prolonged = fine_decomp.collection.real_field("prolonged", (nb_dof,))
    restricted = coarse_decomp.collection.real_field("restricted", (nb_dof,))

    _fill(coarse_decomp, coarse, rng.standard_normal((nb_dof,) + nb_coarse))
    _fill(fine_decomp, fine, rng.standard_normal((nb_dof,) + nb_fine))

    transfer = muGrid.GridTransfer(dim)
    prolonged.s[...] = 0.0
    restricted.s[...] = 0.0
    transfer.prolong(coarse, prolonged)
    transfer.restrict(fine, restricted)

    lhs = _local_dot(prolonged, fine)
    rhs = _local_dot(coarse, restricted)
    if comm is not None and comm.size > 1:
        lhs = float(comm.sum(lhs))
        rhs = float(comm.sum(rhs))
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs))


@pytest.mark.parametrize("dim,nb_fine", [(2, (16, 16)), (3, (8, 8, 8))])
def test_prolong_reproduces_linear_fields(comm, dim, nb_fine):
    """P maps a linear displacement field to itself.

    This is what puts every rigid-body mode and every constant strain in
    range(P). The periodic wrap makes the last interval non-linear by
    construction, so the check covers the interior away from the seam.
    """
    nb_dof = dim
    nb_coarse = tuple(n // 2 for n in nb_fine)
    rng = np.random.default_rng(3)
    gradient = rng.standard_normal((nb_dof, dim))
    offset = rng.standard_normal(nb_dof)

    def linear_on(nb_grid_pts, spacing):
        axes = [np.arange(n) * spacing for n in nb_grid_pts]
        coords = np.meshgrid(*axes, indexing="ij")
        return np.stack(
            [
                sum(gradient[i, j] * coords[j] for j in range(dim)) + offset[i]
                for i in range(nb_dof)
            ]
        )

    coarse_values = linear_on(nb_coarse, 2.0)
    fine_values = linear_on(nb_fine, 1.0)

    coarse_decomp = _decomposition(comm, nb_coarse, nb_dof)
    fine_decomp = _decomposition(comm, nb_fine, nb_dof)
    coarse = coarse_decomp.collection.real_field("coarse", (nb_dof,))
    fine = fine_decomp.collection.real_field("fine", (nb_dof,))

    _fill(coarse_decomp, coarse, coarse_values)
    fine.s[...] = 0.0
    muGrid.GridTransfer(dim).prolong(coarse, fine)

    got = _gather_interior(comm, fine_decomp, fine, nb_dof, nb_fine)
    interior = (slice(None),) + tuple(slice(0, n - 2) for n in nb_fine)
    np.testing.assert_allclose(
        got[interior], fine_values[interior], rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("dim,nb_fine", [(2, (16, 16)), (3, (8, 8, 8))])
def test_prolong_reproduces_constants_everywhere(comm, dim, nb_fine):
    """A constant field prolongs exactly, seam included.

    Constants are the nullspace of the periodic stiffness operator, so an
    error here would feed the very modes the coarse solve projects out.
    """
    nb_dof = dim
    nb_coarse = tuple(n // 2 for n in nb_fine)
    constants = np.arange(1, nb_dof + 1, dtype=float)
    coarse_values = np.broadcast_to(
        constants.reshape((nb_dof,) + (1,) * dim), (nb_dof,) + nb_coarse
    ).copy()

    coarse_decomp = _decomposition(comm, nb_coarse, nb_dof)
    fine_decomp = _decomposition(comm, nb_fine, nb_dof)
    coarse = coarse_decomp.collection.real_field("coarse", (nb_dof,))
    fine = fine_decomp.collection.real_field("fine", (nb_dof,))

    _fill(coarse_decomp, coarse, coarse_values)
    fine.s[...] = 0.0
    muGrid.GridTransfer(dim).prolong(coarse, fine)

    got = _gather_interior(comm, fine_decomp, fine, nb_dof, nb_fine)
    expected = np.broadcast_to(
        constants.reshape((nb_dof,) + (1,) * dim), (nb_dof,) + tuple(nb_fine)
    )
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-13)


def test_single_precision_matches_double(comm):
    """The Real32 overloads run the same rule as the Real ones."""
    dim = 2
    nb_fine = (16, 16)
    nb_coarse = tuple(n // 2 for n in nb_fine)
    nb_dof = dim
    rng = np.random.default_rng(4)
    coarse_values = rng.standard_normal((nb_dof,) + nb_coarse)

    coarse_decomp = _decomposition(comm, nb_coarse, nb_dof)
    fine_decomp = _decomposition(comm, nb_fine, nb_dof)
    # register_real32_field returns the bare C++ field; the array views used
    # below live on the Python wrapper.
    coarse32 = muGrid.wrap_field(
        coarse_decomp.collection.register_real32_field("coarse32", (nb_dof,))
    )
    fine32 = muGrid.wrap_field(
        fine_decomp.collection.register_real32_field("fine32", (nb_dof,))
    )

    _fill(coarse_decomp, coarse32, coarse_values)
    fine32.s[...] = 0.0
    muGrid.GridTransfer(dim).prolong(coarse32, fine32)

    got = _gather_interior(comm, fine_decomp, fine32, nb_dof, nb_fine)
    expected = _prolong_reference(coarse_values, dim)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)


def test_rejects_grids_that_are_not_nested(comm):
    """A non-2:1 pair must raise rather than corrupt the subdomain seams."""
    dim = 2
    coarse_decomp = _decomposition(comm, (8, 8), dim)
    fine_decomp = _decomposition(comm, (12, 12), dim)  # not 2 x 8
    coarse = coarse_decomp.collection.real_field("coarse", (dim,))
    fine = fine_decomp.collection.real_field("fine", (dim,))

    with pytest.raises(RuntimeError, match="not nested"):
        muGrid.GridTransfer(dim).prolong(coarse, fine)


def test_rejects_mismatched_component_counts(comm):
    """A transfer acts component-wise and cannot change the DOF count."""
    dim = 2
    coarse_decomp = _decomposition(comm, (8, 8), dim)
    fine_decomp = _decomposition(comm, (16, 16), dim)
    coarse = coarse_decomp.collection.real_field("coarse", (2,))
    fine = fine_decomp.collection.real_field("fine", (3,))

    with pytest.raises(RuntimeError, match="component-wise"):
        muGrid.GridTransfer(dim).prolong(coarse, fine)


# --------------------------------------------------------------------------- #
# The V-cycle preconditioner
# --------------------------------------------------------------------------- #


def _serial_only(comm):
    if comm is not None and comm.size > 1:
        pytest.skip("MultigridReferencePreconditioner is serial for now")


def _uniform_setup(comm, dim, n, min_coarse=8, nu=2):
    from muGrid.Preconditioners import MultigridReferencePreconditioner

    h = 1.0 / n
    decomp = muGrid.CartesianDecomposition(
        comm,
        [n] * dim,
        nb_subdivisions=[1] * dim,
        nb_ghosts_left=(1,) * dim,
        nb_ghosts_right=(1,) * dim,
    )
    prec = MultigridReferencePreconditioner(
        decomp, (h,) * dim, 1.3, 0.7, min_coarse=min_coarse, nu=nu
    )
    return decomp, prec


def _zero_mean_field(collection, name, dim, seed):
    rng = np.random.default_rng(seed)
    field = collection.real_field(name, (dim,))
    values = rng.standard_normal(field.s.shape)
    axes = tuple(range(1, values.ndim))
    field.s[...] = values - values.mean(axis=axes, keepdims=True)
    return field


@pytest.mark.parametrize("nu", [1, 2, 3])
@pytest.mark.parametrize("dim,n", [(2, 32), (3, 16)])
def test_preconditioner_is_symmetric(comm, dim, n, nu):
    """<M⁻¹a, b> == <a, M⁻¹b>.

    Plain CG requires the preconditioner to be a fixed symmetric operator. The
    V-cycle is symmetric only because the pre- and post-smoothing counts are
    equal, the cycle count is fixed, and R is exactly Pᵀ -- so this test is what
    protects all three from being "optimised" apart.

    Swept over nu because nu is a tuning parameter: the cost measurements
    favour nu = 1, and a symmetry guarantee that held only at the value that
    happened to be the default would be worth very little.
    """
    _serial_only(comm)
    from muGrid import linalg

    decomp, prec = _uniform_setup(comm, dim, n, nu=nu)
    fc = decomp.collection
    a = _zero_mean_field(fc, "sym-a", dim, 0)
    b = _zero_mean_field(fc, "sym-b", dim, 1)
    ma = fc.real_field("sym-ma", (dim,))
    mb = fc.real_field("sym-mb", (dim,))

    prec.apply(a, ma)
    prec.apply(b, mb)

    lhs = linalg.vecdot(ma, b)
    rhs = linalg.vecdot(a, mb)
    assert abs(lhs - rhs) <= 1e-10 * max(abs(lhs), abs(rhs))


@pytest.mark.parametrize("nu", [1, 2, 3])
@pytest.mark.parametrize("dim,n", [(2, 32), (3, 16)])
def test_vcycle_converges_on_the_reference_operator(comm, dim, n, nu):
    """Used as a stationary iteration, the cycle contracts the residual.

    The measured factor is ~0.355 at nu = 2 in both 2D and 3D and degrades to
    ~0.5 at nu = 1; 0.6 covers the whole useful range of nu while still failing
    loudly if the cycle stops working. A weaker smoother contracts more slowly
    but costs proportionally less, which is the trade §8 of the plan measures.
    """
    _serial_only(comm)
    from muGrid import linalg

    decomp, prec = _uniform_setup(comm, dim, n, nu=nu)
    fc = decomp.collection
    level = prec.levels[0]

    rhs = _zero_mean_field(fc, "vc-rhs", dim, 2)
    x = fc.real_field("vc-x", (dim,))
    residual = fc.real_field("vc-res", (dim,))
    correction = fc.real_field("vc-corr", (dim,))
    x.set_zero()

    norms = []
    for _ in range(8):
        level.apply(x, residual)
        linalg.axpby(1.0, rhs, -1.0, residual)  # residual = rhs - K x
        norms.append(np.sqrt(linalg.norm_sq(residual)))
        prec.apply(residual, correction)
        linalg.axpy(1.0, correction, x)

    factors = [b / a for a, b in zip(norms[:-1], norms[1:])]
    assert max(factors[-3:]) < 0.6, f"residual factors {factors}"


def test_damping_is_derived_from_the_spectrum(comm):
    """omega = 1.7 / lambda_max, and lambda_max is dimension-dependent.

    A hardcoded damping is unsafe: the stability limit is 2/lambda_max, so the
    2D optimum diverges in 3D. This pins the rule rather than the value.
    """
    _serial_only(comm)
    _, prec_2d = _uniform_setup(comm, 2, 32)
    _, prec_3d = _uniform_setup(comm, 3, 16)

    for prec in (prec_2d, prec_3d):
        lambda_max = prec.SAFETY / prec.omega
        assert prec.omega < 2.0 / lambda_max  # strictly inside the limit
    assert prec_3d.omega < prec_2d.omega  # 3D has the larger lambda_max


def test_rejects_2d_p1_nodal_block(comm):
    """2D P1 has a non-diagonal nodal block and must be refused, not smoothed.

    The two-triangle Kuhn split breaks the x-y symmetry that cancels the
    off-diagonal, leaving K01 = lambda + mu exactly. 3D P1 keeps enough
    symmetry and is fine.
    """
    _serial_only(comm)
    from muGrid.Preconditioners import MultigridReferencePreconditioner

    decomp = muGrid.CartesianDecomposition(
        comm,
        [32, 32],
        nb_subdivisions=[1, 1],
        nb_ghosts_left=(1, 1),
        nb_ghosts_right=(1, 1),
    )
    with pytest.raises(NotImplementedError, match="diagonal nodal block"):
        MultigridReferencePreconditioner(
            decomp, (1 / 32, 1 / 32), 1.3, 0.7,
            element=muGrid._muGrid.FEMElement.p1, min_coarse=8,
        )


# --------------------------------------------------------------------------- #
# Hybrid Fourier/tridiagonal preconditioner
#
# Unlike the V-cycle this one runs under MPI, and unlike the V-cycle it is
# *exact* -- so the tests assert equality with K_ref^-1 rather than a
# convergence rate, and they run at whatever rank count the suite is given.
# --------------------------------------------------------------------------- #


def _slab_setup(comm, dim, n, lam=1.3, mu=0.7, dtype=np.float64):
    from muGrid.Preconditioners import HybridFourierTridiagonalPreconditioner
    from muGrid.Wrappers import IsotropicStiffnessOperator

    nb_ranks = 1 if comm is None else comm.size
    spacing = (1.0 / n,) * dim
    decomp = muGrid.CartesianDecomposition(
        comm, [n] * dim, nb_subdivisions=[nb_ranks] + [1] * (dim - 1),
        nb_ghosts_left=(1,) * dim, nb_ghosts_right=(1,) * dim)
    op = IsotropicStiffnessOperator(dim, spacing, muGrid.FEMElement.q1)
    prec = HybridFourierTridiagonalPreconditioner(
        decomp, spacing, lam, mu, communicator=comm, dtype=dtype)
    return decomp, op, prec, lam, mu


def _slab_slice(decomposition, glob):
    """This rank's slab of a global (dim, *nb_grid_pts) array."""
    # Slabs along the first grid axis; the leading axis is the component
    start = int(decomposition.subdomain_locations[0])
    return glob[:, start:start + int(decomposition.nb_subdomain_grid_pts[0])]


def _zero_mean_global(dim, n, seed):
    rng = np.random.default_rng(seed)
    glob = rng.standard_normal((dim,) + (n,) * dim)
    return glob - glob.mean(axis=tuple(range(1, dim + 1)), keepdims=True)


def _global_sum(comm, value):
    return float(value if comm is None or comm.size == 1
                 else comm.sum(float(value)))


@pytest.mark.parametrize("dim,n", [(2, 32), (3, 16), (2, 24), (3, 12)])
def test_hybrid_is_the_exact_reference_inverse(comm, dim, n):
    """K (M^-1 r) == r.

    The point of the hybrid over the V-cycle: it does not approximate K_ref^-1,
    it computes it -- without ever transforming the distributed axis. An
    approximate inverse would still converge, so only equality tests the claim.
    """
    if comm is not None and n % comm.size:
        pytest.skip(f"{n} planes do not divide among {comm.size} ranks")
    decomp, op, prec, lam, mu = _slab_setup(comm, dim, n)
    fc = decomp.collection
    r, z, f = (fc.real_field(f"hyb-{s}", (dim,)) for s in "rzf")

    r.p[...] = _slab_slice(decomp, _zero_mean_global(dim, n, 0))
    prec.apply(r, z)
    decomp.communicate_ghosts(z)
    op.apply_uniform(z, lam, mu, f)

    err = _global_sum(comm, ((np.asarray(f.p) - np.asarray(r.p)) ** 2).sum())
    ref = _global_sum(comm, (np.asarray(r.p) ** 2).sum())
    assert np.sqrt(err / ref) < 1e-11


@pytest.mark.parametrize("dim,n", [(2, 32), (3, 16)])
def test_hybrid_pcr_level_zero_keeps_every_mode(comm, dim, n):
    """Level 0 couples every mode, so it must run on all of them -- through
    the plain path (and on a GPU the fused last-level kernel), not a gather
    of nearly all. The all-zero mode never looks coupled (its coefficients
    are zero by design); it is kept anyway. Without PCR there are no levels.
    """
    nb_ranks = 1 if comm is None else comm.size
    if n % nb_ranks or n // nb_ranks < 2:
        pytest.skip(f"{n} planes do not split into {nb_ranks} slabs")
    _, _, prec, _, _ = _slab_setup(comm, dim, n)
    if not prec._use_pcr:
        assert prec.pcr_nb_coupled_modes == []
        return
    assert prec._pcr_active[0] is None
    assert prec.pcr_nb_coupled_modes[0] == int(np.prod(prec._mode_shape))


@pytest.mark.parametrize("dim,n", [(2, 128), (3, 64)])
def test_hybrid_pcr_truncation_is_exact(comm, dim, n):
    """Dropping the modes a PCR level no longer couples keeps K M^-1 = I.

    Past level 0 only the long-wavelength modes are still coupled at working
    precision (see _truncate_pcr); these grids are large enough that some are
    dropped once there are four or more ranks, and the result must not move.
    """
    nb_ranks = 1 if comm is None else comm.size
    if nb_ranks < 4 or nb_ranks & (nb_ranks - 1):
        pytest.skip("truncation needs a PCR of two or more levels "
                    "(4, 8, ... ranks)")
    if n % nb_ranks or n // nb_ranks < 2:
        pytest.skip(f"{n} planes do not split into {nb_ranks} slabs")
    decomp, op, prec, lam, mu = _slab_setup(comm, dim, n)
    counts = prec.pcr_nb_coupled_modes
    nb_modes = int(np.prod(prec._mode_shape))
    assert len(counts) == nb_ranks.bit_length() - 1
    assert all(a >= b for a, b in zip(counts, counts[1:])), "not nested"
    assert counts[-1] < nb_modes, f"nothing truncated: {counts}"

    fc = decomp.collection
    r, z, f = (fc.real_field(f"hyb-trunc-{s}", (dim,)) for s in "rzf")
    r.p[...] = _slab_slice(decomp, _zero_mean_global(dim, n, 4))
    prec.apply(r, z)
    decomp.communicate_ghosts(z)
    op.apply_uniform(z, lam, mu, f)
    err = _global_sum(comm, ((np.asarray(f.p) - np.asarray(r.p)) ** 2).sum())
    ref = _global_sum(comm, (np.asarray(r.p) ** 2).sum())
    assert np.sqrt(err / ref) < 1e-11


@pytest.mark.parametrize("dim,n", [(2, 32), (3, 16)])
def test_hybrid_is_symmetric(comm, dim, n):
    """<M^-1 a, b> == <a, M^-1 b>, which is what lets plain CG use it."""
    if comm is not None and n % comm.size:
        pytest.skip(f"{n} planes do not divide among {comm.size} ranks")
    decomp, _, prec, _, _ = _slab_setup(comm, dim, n)
    fc = decomp.collection
    a, b = (fc.real_field(f"hyb-sym-{s}", (dim,)) for s in "ab")
    ma, mb = (fc.real_field(f"hyb-sym-m{s}", (dim,)) for s in "ab")

    a.p[...] = _slab_slice(decomp, _zero_mean_global(dim, n, 1))
    b.p[...] = _slab_slice(decomp, _zero_mean_global(dim, n, 2))
    prec.apply(a, ma)
    prec.apply(b, mb)

    lhs = _global_sum(comm, (np.asarray(ma.p) * np.asarray(b.p)).sum())
    rhs = _global_sum(comm, (np.asarray(a.p) * np.asarray(mb.p)).sum())
    assert abs(lhs - rhs) <= 1e-10 * max(abs(lhs), abs(rhs))


def _singular_batch(nb_modes, size, dtype, singular_at):
    """A healthy batch of blocks with one exactly singular member."""
    rng = np.random.default_rng(3)
    blocks = (rng.standard_normal((nb_modes, size, size))
              + 1j * rng.standard_normal((nb_modes, size, size)))
    # Diagonally dominant, so every other block is comfortably invertible.
    blocks += size * np.eye(size)
    blocks[singular_at, -1] = blocks[singular_at, 0]  # duplicate row
    return blocks.astype(dtype)


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_batched_inverse_zeroes_only_the_declared_mode(dtype):
    """The singular mode comes back zero; the rest come back inverted.

    Zero rather than a pseudo-inverse because the hybrid throws that mode's
    solve away and redoes it globally, so an approximation there would be
    effort spent on an answer nobody reads -- and, as `_build_zero_mode`
    records, an approximation reached through a threshold nobody can set.
    """
    from muGrid.Preconditioners import _batched_inverse

    blocks = _singular_batch(6, 3, dtype, singular_at=2).reshape(2, 3, 3, 3)
    out = _batched_inverse(blocks, singular_mode=(0, 2))

    assert not np.any(out[0, 2]), "the declared mode must be exactly zero"
    healthy = [(i, j) for i in range(2) for j in range(3) if (i, j) != (0, 2)]
    for index in healthy:
        product = blocks[index] @ out[index]
        assert np.abs(product - np.eye(3)).max() <= 1e3 * np.finfo(dtype).eps


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_batched_inverse_refuses_an_undeclared_singular_mode(dtype):
    """A nullspace nobody declared stops the setup instead of riding along.

    The mode would otherwise be inverted to whatever LU produces for a singular
    matrix -- large, finite and wrong -- and the preconditioner would go on to
    be quietly wrong in it.
    """
    from muGrid.Preconditioners import _batched_inverse

    blocks = _singular_batch(6, 3, dtype, singular_at=2).reshape(2, 3, 3, 3)
    with pytest.raises(RuntimeError, match="batch of 3x3 Fourier-mode"):
        _batched_inverse(blocks)
    # Declaring a *different* mode does not excuse it either.
    with pytest.raises(RuntimeError, match="not the declared mode|as large as"):
        _batched_inverse(blocks, singular_mode=(1, 1))


def test_batched_inverse_tolerance_follows_the_precision():
    """A healthy complex64 batch is not mistaken for a singular one.

    Rounding in single precision lands ~1e-7 from the identity, which an
    absolute tolerance of 1e-8 -- what this used to carry -- reads as singular
    for *every* block in the batch. The hybrid runs at complex64 whenever the
    solver does, so that misfire was reachable from `dtype=np.float32` alone.
    """
    from muGrid.Preconditioners import _batched_inverse

    rng = np.random.default_rng(4)
    blocks = (rng.standard_normal((512, 3, 3))
              + 1j * rng.standard_normal((512, 3, 3)) + 3 * np.eye(3))
    single = blocks.astype(np.complex64)

    out = _batched_inverse(single)  # must not raise
    residual = np.abs(single @ out - np.eye(3, dtype=np.complex64)).max()
    assert residual > np.finfo(np.complex128).eps, (
        "expected genuine single-precision rounding, or this proves nothing")
    assert residual < 1e-8 * 1e3, "sanity: still a healthy inverse"


@pytest.mark.parametrize("dim,n", [(2, 32), (3, 16)])
def test_hybrid_zero_mode_is_a_true_pseudo_inverse(comm, dim, n):
    """The one singular mode is inverted on its range, and nowhere else.

    `test_hybrid_is_the_exact_reference_inverse` covers this too, but only
    through the whole preconditioner and only as a residual, so a zero mode
    that has picked up a kernel direction reads there as a vague loss of
    digits. Here it is the stated property -- ``T x = b`` on a kernel-free
    ``b``, with ``T`` reassembled rather than taken from the preconditioner --
    plus the bound that fails loudly when a kernel direction does survive: it
    enters divided by a singular value the operator does not have, so the norm
    does not drift, it jumps by ten orders of magnitude.
    """
    if comm is not None and comm.size > 1:
        pytest.skip("the zero-mode line is global; one rank assembles it all")
    _, _, prec, _, _ = _slab_setup(comm, dim, n)

    A0, A1, A2 = (np.asarray(prec.A[i][prec._zero_index]) for i in range(3))
    T = np.zeros((n * dim, n * dim), dtype=complex)
    for k in range(n):
        row = slice(k * dim, (k + 1) * dim)
        T[row, ((k + 1) % n) * dim:((k + 1) % n) * dim + dim] += A0
        T[row, row] += A1
        T[row, ((k - 1) % n) * dim:((k - 1) % n) * dim + dim] += A2

    rng = np.random.default_rng(7)
    b = rng.standard_normal((n, dim))
    b -= b.mean(axis=0)  # off the rigid-translation kernel, as apply() feeds it
    x = np.asarray(prec._zero_inv) @ b.reshape(-1)

    residual = T @ x - b.reshape(-1).astype(complex)
    assert (np.linalg.norm(residual) / np.linalg.norm(b)) < 1e-12
    # ...and the answer carries no kernel component of its own.
    mean = x.reshape(n, dim).mean(axis=0)
    assert np.abs(mean).max() <= 1e-12 * np.abs(x).max()

    # The inverse is bounded by the smallest singular value T actually has,
    # which is where a leaked kernel direction shows up: it would contribute
    # 1/(LAPACK noise) instead.
    singular = np.linalg.svd(T, compute_uv=False)
    smallest = singular[:-dim].min()  # the kernel is exactly dim-dimensional
    assert np.linalg.norm(np.asarray(prec._zero_inv), 2) <= 10 / smallest


@pytest.mark.parametrize("dim,n", [(2, 32), (3, 16)])
def test_hybrid_is_exact_in_single_precision(comm, dim, n):
    """`K (M^-1 r) == r` again, with the whole preconditioner at complex64.

    `dtype=np.float32` threads all the way down -- the symbol, the Thomas
    factors, the interface solve and the transforms all run at complex64 -- and
    nothing else in this suite builds the hybrid that way, so every tolerance
    on that path was unmeasured. Two of them turned out to be wrong, and single
    precision is where a threshold picked in double goes bad: it is not a
    scaled-down version of the same arithmetic, it is a floor eight orders
    higher, which absolute constants do not follow.

    This is also the sharper form of
    `test_hybrid_is_the_exact_reference_inverse`. That one catches a zero mode
    which has kept its nullspace only when the LAPACK build happens to expose
    it -- in double the computed zeros straddle `pinv`'s cutoff, so it fired in
    2D and not in 3D, and only on some numpy versions. At complex64 they sit
    ~1e-7 of the largest singular value, which is *always* the wrong side of a
    1e-15 cutoff, so the same defect shows up here at every size, in both
    dimensions, on any numpy: the error was 1.4e-1 in 2D and 1.1e-2 in 3D,
    against the ~1e-6 below.

    It does not cover the other tolerance that was wrong on this path, the one
    that made `_batched_inverse` pseudo-invert healthy complex64 blocks. That
    cost setup time (5x here) and left the answer intact, so it is pinned
    where it is visible instead, in
    `test_batched_inverse_tolerance_follows_the_precision`.
    """
    if comm is not None and n % comm.size:
        pytest.skip(f"{n} planes do not divide among {comm.size} ranks")
    decomp, op, prec, lam, mu = _slab_setup(comm, dim, n, dtype=np.float32)
    fc = decomp.collection
    r, z, f = (fc.real_field(f"hyb32-{s}", (dim,), dtype=np.float32)
               for s in "rzf")

    r.p[...] = _slab_slice(decomp, _zero_mean_global(dim, n, 0))
    prec.apply(r, z)
    decomp.communicate_ghosts(z)
    op.apply_uniform(z, lam, mu, f)

    err = _global_sum(comm, ((np.asarray(f.p) - np.asarray(r.p)) ** 2).sum())
    ref = _global_sum(comm, (np.asarray(r.p) ** 2).sum())
    # Measured 3.0e-7 (3D at 16) and 1.3e-6 (2D at 32), which is the complex64
    # floor of this operator; a preconditioner that has lost its nullspace
    # lands at 1e-2 and above, so the bound sits clear of both.
    assert np.sqrt(err / ref) < 1e-5


@pytest.mark.parametrize("dim,n", [(2, 32), (3, 16), (2, 24), (3, 12)])
def test_hybrid_is_rank_independent(comm, dim, n):
    """The answer does not depend on how the domain was cut.

    The strongest statement available about the distributed solve: the reduced
    interface system either reproduces the serial result exactly or it does not.
    """
    if comm is not None and n % comm.size:
        pytest.skip(f"{n} planes do not divide among {comm.size} ranks")
    decomp, _, prec, _, _ = _slab_setup(comm, dim, n)
    fc = decomp.collection
    r, z = (fc.real_field(f"hyb-ri-{s}", (dim,)) for s in "rz")
    glob = _zero_mean_global(dim, n, 3)
    r.p[...] = _slab_slice(decomp, glob)
    prec.apply(r, z)

    # Compare against a preconditioner built on a serial decomposition, which
    # every rank can construct for itself.
    serial_decomp, _, serial_prec, _, _ = _slab_setup(None, dim, n)
    sr, sz = (serial_decomp.collection.real_field(f"hyb-ri-s{s}", (dim,))
              for s in "rz")
    sr.p[...] = glob
    serial_prec.apply(sr, sz)

    want = _slab_slice(decomp, np.asarray(sz.p))
    got = np.asarray(z.p)
    assert np.abs(got - want).max() <= 1e-10 * np.abs(want).max()


def test_hybrid_rejects_a_non_slab_decomposition(comm):
    """A 3D split leaves no axis rank-local, so there is nothing to transform."""
    from muGrid.Preconditioners import HybridFourierTridiagonalPreconditioner

    if comm is not None and comm.size != 8:
        pytest.skip("needs exactly 8 ranks to build a 2x2x2 split")
    decomp = muGrid.CartesianDecomposition(
        comm, [16] * 3, nb_subdivisions=[2, 2, 2],
        nb_ghosts_left=(1,) * 3, nb_ghosts_right=(1,) * 3)
    with pytest.raises(ValueError, match="slab decomposition"):
        HybridFourierTridiagonalPreconditioner(
            decomp, (1 / 16,) * 3, 1.3, 0.7, communicator=comm)


@pytest.mark.parametrize("dim,n", [(2, 32), (3, 16)])
def test_hybrid_host_fused_kernel_matches_the_loop(comm, dim, n):
    """The host C++ sweep agrees with the elementwise one it replaces.

    This is the counterpart of `test_hybrid_fused_kernel_matches_the_loop` for
    the host, and unlike it this one runs everywhere. Without it the C++ kernel
    -- which carries the whole cost of the preconditioner on the host, and
    reimplements the recurrence in another language -- would only ever be
    checked on a machine with a GPU.
    """
    from muGrid.Preconditioners import HybridFourierTridiagonalPreconditioner

    if comm is not None and comm.size > 1:
        pytest.skip("single-rank comparison; the MPI path has its own tests")
    decomp = muGrid.CartesianDecomposition(
        comm, [n] * dim, nb_subdivisions=[1] * dim,
        nb_ghosts_left=(1,) * dim, nb_ghosts_right=(1,) * dim)
    prec = HybridFourierTridiagonalPreconditioner(
        decomp, (1.0 / n,) * dim, 1.3, 0.7, communicator=comm)

    rng = np.random.default_rng(11)
    shape = (prec.nz_local,) + tuple(prec._mode_shape) + (dim, 1)
    rhs = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
           ).astype(prec._cdtype)

    fused = prec._solve_local_fused_host(rhs)
    loop = prec._solve_local(rhs, fused=False)

    scale = float(np.abs(loop).max())
    assert float(np.abs(fused - loop).max()) <= 1e-11 * scale


def test_hybrid_host_fused_kernel_handles_the_exception_table(comm):
    """Modes whose factor recurrence has not converged take a separate path.

    The compressed factors are a head plus a table of full lines for the
    slow-converging low-`q` modes, and the kernel selects between them per
    mode. The table is only ever populated when the axis is longer than the
    head, so a grid with `nz <= HEAD_LENGTH` stores every factor in the head
    and leaves that branch untested; 2D at 64 is the cheapest size that does
    populate it. The assertion below pins that, so the test cannot quietly
    stop covering what it is named for.
    """
    from muGrid.Preconditioners import HybridFourierTridiagonalPreconditioner

    if comm is not None and comm.size > 1:
        pytest.skip("single-rank comparison")
    dim, n = 2, 64
    decomp = muGrid.CartesianDecomposition(
        comm, [n] * dim, nb_subdivisions=[1] * dim,
        nb_ghosts_left=(1,) * dim, nb_ghosts_right=(1,) * dim)
    prec = HybridFourierTridiagonalPreconditioner(
        decomp, (1.0 / n,) * dim, 1.3, 0.7, communicator=comm)
    assert prec._nb_exc > 0, "expected some modes to need the exception table"

    rng = np.random.default_rng(12)
    shape = (prec.nz_local,) + tuple(prec._mode_shape) + (dim, 1)
    rhs = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
           ).astype(prec._cdtype)

    fused = prec._solve_local_fused_host(rhs)
    loop = prec._solve_local(rhs, fused=False)
    scale = float(np.abs(loop).max())
    assert float(np.abs(fused - loop).max()) <= 1e-11 * scale


def _has_gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _has_gpu(), reason="needs a GPU")
@pytest.mark.parametrize("dim,n", [(2, 32), (3, 16)])
def test_hybrid_device_matches_host(comm, dim, n):
    """The device path computes the same thing as the host path.

    Host and device run *different* implementations of the sweep -- a C++
    kernel and a device kernel -- so this is the test that keeps the two from
    drifting apart, and it compares against the host *result* rather than
    merely a residual, which would pass for any exact inverse.
    """
    import cupy as cp
    from muGrid.Preconditioners import HybridFourierTridiagonalPreconditioner

    if comm is not None and comm.size > 1:
        pytest.skip("single-rank comparison; the MPI path has its own tests")
    spacing = (1.0 / n,) * dim
    glob = _zero_mean_global(dim, n, 7)

    host_decomp, _, host_prec, _, _ = _slab_setup(comm, dim, n)
    hr, hz = (host_decomp.collection.real_field(f"hyb-dev-h{s}", (dim,))
              for s in "rz")
    hr.p[...] = glob
    host_prec.apply(hr, hz)

    device = muGrid.Device.gpu(0)
    cp.cuda.Device(0).use()
    dev_decomp = muGrid.CartesianDecomposition(
        comm, [n] * dim, nb_subdivisions=[1] * dim,
        nb_ghosts_left=(1,) * dim, nb_ghosts_right=(1,) * dim, device=device)
    dev_prec = HybridFourierTridiagonalPreconditioner(
        dev_decomp, spacing, 1.3, 0.7, communicator=comm)
    dr, dz = (dev_decomp.collection.real_field(f"hyb-dev-d{s}", (dim,))
              for s in "rz")
    dr.p[...] = cp.asarray(glob)
    dev_prec.apply(dr, dz)

    want = np.asarray(hz.p)
    got = cp.asnumpy(cp.asarray(dz.p))
    assert np.abs(got - want).max() <= 1e-10 * np.abs(want).max()


@pytest.mark.skipif(not _has_gpu(), reason="needs a GPU")
@pytest.mark.parametrize("dim,n", [(2, 32), (3, 16)])
def test_hybrid_fused_kernel_matches_the_loop(comm, dim, n):
    """The fused sweep agrees with the elementwise one it replaces.

    `test_hybrid_device_matches_host` also covers this, but only together with
    the array module: if both drifted the same way it would still pass. This
    compares the two solvers on the same device and the same data, so it fails
    for the kernel alone.
    """
    import cupy as cp

    if comm is not None and comm.size > 1:
        pytest.skip("single-rank comparison")
    cp.cuda.Device(0).use()
    decomp = muGrid.CartesianDecomposition(
        comm, [n] * dim, nb_subdivisions=[1] * dim,
        nb_ghosts_left=(1,) * dim, nb_ghosts_right=(1,) * dim,
        device=muGrid.Device.gpu(0))
    from muGrid.Preconditioners import HybridFourierTridiagonalPreconditioner
    prec = HybridFourierTridiagonalPreconditioner(
        decomp, (1.0 / n,) * dim, 1.3, 0.7, communicator=comm)

    rng = cp.random.default_rng(11)
    shape = (prec.nz_local,) + prec._mode_shape + (dim, 1)
    rhs = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
           ).astype(prec._cdtype)

    fused = prec._solve_local_fused(rhs)
    loop = prec._solve_local(rhs, fused=False)

    scale = float(cp.abs(loop).max())
    assert float(cp.abs(fused - loop).max()) <= 1e-11 * scale


@pytest.mark.skipif(not _has_gpu(), reason="needs a GPU")
@pytest.mark.parametrize("n", [64, 66])
def test_hybrid_fused_kernel_handles_the_exception_table(comm, n):
    """The device sweep's exception-table path and its chunk tail.

    The device counterpart of
    `test_hybrid_host_fused_kernel_handles_the_exception_table`. The sweep runs
    in chunks of `linalg.block_thomas_gpu_chunk` planes with a step-by-step
    tail, so 66 planes -- not a multiple of the chunk -- is what exercises the
    tail in both directions; 64 is the plain case. Both populate the
    exception table, which the 16- and 32-plane grids above never do.
    """
    import cupy as cp
    from muGrid import linalg
    from muGrid.Preconditioners import HybridFourierTridiagonalPreconditioner

    if comm is not None and comm.size > 1:
        pytest.skip("single-rank comparison")
    dim = 2
    cp.cuda.Device(0).use()
    decomp = muGrid.CartesianDecomposition(
        comm, [n] * dim, nb_subdivisions=[1] * dim,
        nb_ghosts_left=(1,) * dim, nb_ghosts_right=(1,) * dim,
        device=muGrid.Device.gpu(0))
    prec = HybridFourierTridiagonalPreconditioner(
        decomp, (1.0 / n,) * dim, 1.3, 0.7, communicator=comm)
    assert prec._nb_exc > 0, "expected some modes to need the exception table"
    if n == 66:
        assert (prec.nz_local - 1) % linalg.block_thomas_gpu_chunk, \
            "expected a tail"

    rng = cp.random.default_rng(12)
    shape = (prec.nz_local,) + prec._mode_shape + (dim, 1)
    rhs = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
           ).astype(prec._cdtype)

    fused = prec._solve_local_fused(rhs)
    loop = prec._solve_local(rhs, fused=False)
    scale = float(cp.abs(loop).max())
    assert float(cp.abs(fused - loop).max()) <= 1e-11 * scale


@pytest.mark.skipif(not _has_gpu(), reason="needs a GPU")
def test_hybrid_fused_kernel_launches_one_warp_per_block(comm):
    """The device sweep launches one warp per block (32 threads on NVIDIA,
    64 on AMD), and that instantiation agrees with the reference loop in 2D
    (few modes, latency-bound) and 3D."""
    import cupy as cp
    from muGrid import linalg
    from muGrid.Preconditioners import HybridFourierTridiagonalPreconditioner

    if comm is not None and comm.size > 1:
        pytest.skip("single-rank comparison")
    cp.cuda.Device(0).use()
    warp = cp.cuda.runtime.getDeviceProperties(0)["warpSize"]
    assert linalg.block_thomas_gpu_launch_threads() == min(
        warp, linalg.block_thomas_gpu_threads)

    for nb_grid_pts in ((96, 96), (20, 12, 10)):
        dim = len(nb_grid_pts)
        decomp = muGrid.CartesianDecomposition(
            comm, list(nb_grid_pts), nb_subdivisions=[1] * dim,
            nb_ghosts_left=(1,) * dim, nb_ghosts_right=(1,) * dim,
            device=muGrid.Device.gpu(0))
        prec = HybridFourierTridiagonalPreconditioner(
            decomp, tuple(1.0 / n for n in nb_grid_pts), 1.3, 0.7,
            communicator=comm)
        rng = cp.random.default_rng(5)
        shape = (prec.nz_local,) + prec._mode_shape + (dim, 1)
        rhs = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
               ).astype(prec._cdtype)
        fused = prec._solve_local_fused(rhs)
        loop = prec._solve_local(rhs, fused=False)
        scale = float(cp.abs(loop).max())
        assert float(cp.abs(fused - loop).max()) <= 1e-11 * scale


def _nb_gpus():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount()
    except Exception:
        return 0


@pytest.mark.skipif(_nb_gpus() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("dim,n", [(2, 32), (3, 16)])
def test_hybrid_runs_on_its_own_gpu(comm, dim, n):
    """The preconditioner works on the decomposition's GPU, whatever cupy's
    current device is.

    With one GPU per rank, every rank but one holds its fields on a device other
    than cupy's default. The preconditioner used to allocate its factors on
    cupy's *current* device regardless, and the first kernel that mixed the two
    faulted with an illegal address -- after which the other ranks deadlocked in
    the interface exchange. Here cupy is left on device 0 while the fields live
    on ``(rank + 1) % nb_gpus``, which puts at least one rank on another device
    even in a serial run; the result must match the host path.
    """
    import cupy as cp

    nb_ranks = 1 if comm is None else comm.size
    rank = 0 if comm is None else comm.rank
    if n % nb_ranks or n // nb_ranks < 2:
        pytest.skip(f"{n} planes do not split into {nb_ranks} slabs")
    gpu = (rank + 1) % _nb_gpus()
    spacing = (1.0 / n,) * dim
    glob = _zero_mean_global(dim, n, 13)

    host_decomp, _, host_prec, _, _ = _slab_setup(comm, dim, n)
    hr, hz = (host_decomp.collection.real_field(f"hyb-own-h{s}", (dim,))
              for s in "rz")
    hr.p[...] = _slab_slice(host_decomp, glob)
    host_prec.apply(hr, hz)

    cp.cuda.Device(0).use()
    dev_decomp = muGrid.CartesianDecomposition(
        comm, [n] * dim, nb_subdivisions=[nb_ranks] + [1] * (dim - 1),
        nb_ghosts_left=(1,) * dim, nb_ghosts_right=(1,) * dim,
        device=muGrid.Device.gpu(gpu))
    from muGrid.Preconditioners import HybridFourierTridiagonalPreconditioner
    dev_prec = HybridFourierTridiagonalPreconditioner(
        dev_decomp, spacing, 1.3, 0.7, communicator=comm)
    dr, dz = (dev_decomp.collection.real_field(f"hyb-own-d{s}", (dim,))
              for s in "rz")
    with cp.cuda.Device(gpu):
        dr.p[...] = cp.asarray(_slab_slice(dev_decomp, glob))
    # Allocating a device field leaves the CUDA current device on the field's
    # GPU, so put cupy back on device 0 just before the apply under test.
    cp.cuda.Device(0).use()
    dev_prec.apply(dr, dz)

    assert cp.cuda.runtime.getDevice() == 0, "apply() leaked a device switch"
    with cp.cuda.Device(gpu):
        got = cp.asnumpy(cp.asarray(dz.p))
    want = np.asarray(hz.p)
    assert np.abs(got - want).max() <= 1e-10 * np.abs(want).max()


@pytest.mark.skipif(not _has_gpu(), reason="needs a GPU")
@pytest.mark.parametrize("dim,n", [(2, 32), (3, 16), (2, 128), (3, 64)])
@pytest.mark.parametrize("dtype,tol", [(np.float64, 1e-11),
                                       (np.float32, 1e-4)])
def test_hybrid_pcr_kernel_matches_the_products(comm, dim, n, dtype, tol):
    """The fused device PCR level agrees with the array products it replaces.

    Like `test_hybrid_fused_kernel_matches_the_loop` for the sweep: same
    device, same data, so it fails for the kernel alone. It needs a
    power-of-two rank count of at least two, where the interface is solved by
    parallel cyclic reduction at all; it also checks that a GPU build has the
    kernel, since the preconditioner would otherwise fall back silently.
    """
    import cupy as cp
    from muGrid import linalg

    nb_ranks = 1 if comm is None else comm.size
    if nb_ranks < 2 or nb_ranks & (nb_ranks - 1):
        pytest.skip("parallel cyclic reduction needs 2, 4, 8, ... ranks")
    if n % nb_ranks or n // nb_ranks < 2:
        pytest.skip(f"{n} planes do not split into {nb_ranks} slabs")
    assert hasattr(linalg, "pcr_step_gpu"), "GPU build without the PCR kernel"

    gpu = comm.rank % _nb_gpus()
    cp.cuda.Device(gpu).use()
    decomp = muGrid.CartesianDecomposition(
        comm, [n] * dim, nb_subdivisions=[nb_ranks] + [1] * (dim - 1),
        nb_ghosts_left=(1,) * dim, nb_ghosts_right=(1,) * dim,
        device=muGrid.Device.gpu(gpu))
    from muGrid.Preconditioners import HybridFourierTridiagonalPreconditioner
    prec = HybridFourierTridiagonalPreconditioner(
        decomp, (1.0 / n,) * dim, 1.3, 0.7, communicator=comm, dtype=dtype)
    assert prec._pcr_kernels is not None

    rng = cp.random.default_rng(17 + comm.rank)
    shape = (prec.nz_local,) + prec._mode_shape + (dim, 1)
    x = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
         ).astype(prec._cdtype)

    # Copied out: both paths return views of the exchange's receive buffers,
    # which the second call overwrites.
    fused = [g.copy() for g in prec._solve_reduced_pcr(x)]
    products = [g.copy() for g in prec._solve_reduced_pcr(x, fused=False)]

    # The all-zero mode's coefficients are zero by design (it is solved
    # separately), so both paths give zero there.
    for got, want in zip(fused, products):
        scale = float(cp.abs(want).max())
        assert float(cp.abs(got - want).max()) <= tol * scale
