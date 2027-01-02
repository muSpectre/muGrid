#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
@file     python_kokkos_kernel_tests.py

@author  Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>

@date    02 Jan 2027

@brief   the kernels of the operators against the formulas in NumPy

Copyright © 2027 Lars Pastewka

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
"""

import numpy as np
import pytest

import muGrid
import reference_kernels as reference
from conftest import create_device, get_test_devices, skip_if_gpu_unavailable

pytestmark = pytest.mark.skipif(not muGrid.has_kokkos,
                                reason="muGrid was built without Kokkos")

GRIDS = {2: (9, 8), 3: (5, 6, 7)}
SPACING = (0.5, 0.25, 2.0)
DTYPES = [np.float64, np.float32]


@pytest.fixture(params=get_test_devices())
def device(request):
    skip_if_gpu_unavailable(request.param)
    return request.param


@pytest.fixture(params=DTYPES, ids=["float64", "float32"])
def dtype(request):
    return request.param


@pytest.fixture(params=["native", "kokkos"])
def run(request):
    """Call a function with either set of kernels and return what it gave;
    the switch is as it was afterwards"""
    before = muGrid.kokkos.kernels_enabled()
    through_kokkos = request.param == "kokkos"
    muGrid.kokkos.set_kernels_enabled(through_kokkos)

    def call(function):
        launches = muGrid.kokkos.nb_kernel_launches()
        result = function()
        # the operator did go the way it was told to
        assert (muGrid.kokkos.nb_kernel_launches() > launches) \
            == through_kokkos
        return result

    yield call
    muGrid.kokkos.set_kernels_enabled(before)


def collection(nb_grid_pts, device, nb_quad=1):
    dim = len(nb_grid_pts)
    kwargs = {}
    if create_device(device) is not None:
        kwargs["device"] = create_device(device)
    return muGrid.GlobalFieldCollection(
        list(nb_grid_pts), nb_ghosts_left=(1,) * dim,
        nb_ghosts_right=(1,) * dim, nb_sub_pts={"quad": nb_quad}, **kwargs)


def make_field(fc, name, dtype, components=(), sub_pt="pixel"):
    if dtype == np.float64:
        return fc.real_field(name, components, sub_pt)
    return muGrid.wrap_field(
        fc.register_real32_field(name, components, sub_pt))


def fill(field, seed):
    """A value of its own in every entry of the buffer, ghosts included"""
    assign(field, np.random.default_rng(seed).standard_normal(
        field.sg.shape).astype(field.sg.dtype))


def assign(field, values):
    """Write a host array to the whole buffer, ghosts included"""
    if hasattr(field.sg, "get"):
        import cupy
        values = cupy.asarray(values)
    field.sg[...] = values


def content(field):
    """The whole buffer on the host"""
    array = field.sg
    return array.get() if hasattr(array, "get") else np.array(array)


def by_component(field, dim):
    """The whole buffer as [component and sub-point, grid...]"""
    array = content(field)
    return array.reshape(-1, *array.shape[-dim:])


def assert_same(result, expected, dtype):
    """Equal to rounding"""
    expected = np.reshape(expected, result.shape)
    tolerance = 1e-12 if dtype == np.float64 else 2e-5
    scale = max(np.abs(expected).max(), 1.0)
    assert np.abs(expected).max() > 0
    np.testing.assert_allclose(result, expected, rtol=tolerance,
                               atol=tolerance * scale)


def test_switch():
    before = muGrid.kokkos.kernels_enabled()
    try:
        muGrid.kokkos.set_kernels_enabled(True)
        assert muGrid.kokkos.kernels_enabled()
        muGrid.kokkos.set_kernels_enabled(False)
        assert not muGrid.kokkos.kernels_enabled()
    finally:
        muGrid.kokkos.set_kernels_enabled(before)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("increment", [False, True])
def test_laplace(dim, increment, device, dtype, run):
    fc = collection(GRIDS[dim], device)
    x = make_field(fc, "x", dtype)
    y = make_field(fc, "y", dtype)
    fill(x, 1)
    op = muGrid.LaplaceOperator(dim, -1.5, list(SPACING[:dim]))

    def call():
        fill(y, 2)
        if increment:
            op.apply_increment(x, 0.75, y)
        else:
            op.apply(x, y)
        return by_component(y, dim)

    fill(y, 2)
    expected = reference.updated(
        by_component(y, dim),
        reference.laplace(by_component(x, dim), -1.5, SPACING[:dim]),
        dim, 0.75 if increment else None)
    assert_same(run(call), expected, dtype)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("nb_components", [1, 3])
def test_grid_transfer(dim, nb_components, device, dtype, run):
    coarse = collection(GRIDS[dim], device)
    fine = collection([2 * n for n in GRIDS[dim]], device)
    xc = make_field(coarse, "xc", dtype, (nb_components,))
    yc = make_field(coarse, "yc", dtype, (nb_components,))
    xf = make_field(fine, "xf", dtype, (nb_components,))
    yf = make_field(fine, "yf", dtype, (nb_components,))
    fill(xc, 3)
    fill(xf, 4)
    transfer = muGrid.GridTransfer(dim)

    def prolong():
        fill(yf, 5)
        transfer.prolong(xc, yf)
        return by_component(yf, dim)

    def restrict():
        fill(yc, 6)
        transfer.restrict(xf, yc)
        return by_component(yc, dim)

    fill(yf, 5)
    fill(yc, 6)
    fine_values, coarse_values = by_component(yf, dim), by_component(yc, dim)
    expected = reference.updated(
        fine_values, reference.prolong(by_component(xc, dim), dim), dim)
    assert_same(run(prolong), expected, dtype)
    expected = reference.updated(
        coarse_values, reference.restrict(by_component(xf, dim), dim), dim)
    assert_same(run(restrict), expected, dtype)


@pytest.mark.parametrize("dim, axis", [(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)])
def test_restriction_weights_each_entry(dim, axis, device, dtype, run):
    """The sum over a row can overflow where its weighted sum does not"""
    coarse = collection(GRIDS[dim], device)
    fine = collection([2 * n for n in GRIDS[dim]], device)
    xf = make_field(fine, "xf", dtype)
    yc = make_field(coarse, "yc", dtype)
    large = dtype(0.6) * np.finfo(dtype).max
    values = np.zeros(xf.sg.shape, dtype)
    # a row along the axis, next to fine node (2, 2[, 2]), which is coarse
    # node (1, 1[, 1]); the ghosts are one wide
    row = [3] * dim
    row[axis] = slice(2, 5)
    row[axis - 1] = 4
    values[(..., *row)] = large
    assign(xf, values)
    transfer = muGrid.GridTransfer(dim)

    def restrict():
        assign(yc, np.zeros(yc.sg.shape, dtype))
        transfer.restrict(xf, yc)
        return by_component(yc, dim)

    result = run(restrict)
    expected = np.zeros(result.shape)
    expected[reference.inner(dim)] = reference.restrict(
        values.reshape(-1, *values.shape[-dim:]) / large, dim)
    assert result.max() == large
    np.testing.assert_array_equal(result, (expected * large).astype(dtype))


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("nb_components", [1, 2, 3])
@pytest.mark.parametrize("increment", [False, True])
def test_variable_stencil(dim, nb_components, increment, device, dtype, run):
    fc = collection(GRIDS[dim], device)
    op = muGrid.VariableStencilOperator(dim, nb_components)
    stencil = make_field(fc, "stencil", dtype, (op.nb_entries,))
    x = make_field(fc, "x", dtype, (nb_components,))
    y = make_field(fc, "y", dtype, (nb_components,))
    fill(stencil, 7)
    fill(x, 8)

    def call():
        fill(y, 9)
        if increment:
            op.apply_increment(stencil, x, 0.75, y)
        else:
            op.apply(stencil, x, y)
        return by_component(y, dim)

    fill(y, 9)
    expected = reference.updated(
        by_component(y, dim),
        reference.variable_stencil(by_component(stencil, dim),
                                   by_component(x, dim), dim),
        dim, 0.75 if increment else None)
    assert_same(run(call), expected, dtype)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("element", ["q1", "p1"])
def test_nodal_moments(dim, element, device, dtype, run):
    fc = collection(GRIDS[dim], device)
    rho = make_field(fc, "rho", dtype)
    moments = make_field(fc, "moments", dtype, (3,))
    gradients = make_field(fc, "gradients", dtype, (3,))
    fill(rho, 10)
    op = (muGrid.NodalMomentOperator2D if dim == 2
          else muGrid.NodalMomentOperator3D)(
        list(SPACING[:dim]), getattr(muGrid.FEMElement, element))

    def call():
        fill(moments, 11)
        fill(gradients, 12)
        op.compute(rho, moments, gradients)
        return np.stack([by_component(moments, dim),
                         by_component(gradients, dim)])

    fill(moments, 11)
    fill(gradients, 12)
    expected = reference.nodal_moments(
        reference.Element(dim, SPACING[:dim],
                          getattr(muGrid.FEMElement, element)),
        by_component(rho, dim)[0], element == "p1")
    expected = np.stack([
        reference.updated(by_component(field, dim), values, dim)
        for field, values in zip((moments, gradients), expected)])
    assert_same(run(call), expected, dtype)


FEM_ELEMENTS = [(2, "p1"), (2, "q1"), (3, "p1"), (3, "q1"), (3, "q1_reduced")]


@pytest.mark.parametrize("dim, element", FEM_ELEMENTS,
                         ids=[f"{d}d-{e}" for d, e in FEM_ELEMENTS])
@pytest.mark.parametrize("nb_components", [1, 2])
@pytest.mark.parametrize("increment", [False, True])
def test_fem_gradient(dim, element, nb_components, increment, device, dtype,
                      run):
    kind = getattr(muGrid.FEMElement, element, None)
    if kind is None:
        pytest.skip(f"no element {element}")
    op = muGrid.FEMGradientOperator(dim, list(SPACING[:dim]), kind, dtype)
    fc = collection(GRIDS[dim], device, op.nb_quad_pts)
    nodal = make_field(fc, "nodal", dtype, (nb_components,))
    gradient = make_field(fc, "gradient", dtype, (nb_components, dim), "quad")
    fill(nodal, 13)
    fill(gradient, 14)

    def apply():
        fill(gradient, 15)
        if increment:
            op.apply_increment(nodal, 0.75, gradient)
        else:
            op.apply(nodal, gradient)
        return by_component(gradient, dim)

    def transpose():
        fill(nodal, 16)
        fill(gradient, 14)
        if increment:
            op.transpose_increment(gradient, 0.75, nodal)
        else:
            op.transpose(gradient, nodal)
        return by_component(nodal, dim)

    coefficients = np.array(op.coefficients)[:, :, 0]
    alpha = 0.75 if increment else None
    nodes = by_component(nodal, dim)
    points = by_component(gradient, dim)
    fill(gradient, 15)
    expected = reference.stencil_apply(
        coefficients, op.offset, nodes, by_component(gradient, dim), alpha)
    assert_same(run(apply), expected, dtype)
    fill(nodal, 16)
    expected = reference.updated(
        by_component(nodal, dim), reference.stencil_transpose(
            coefficients, op.offset,
            points.reshape(nb_components, dim, -1, *points.shape[1:]),
            op.quadrature_weights), dim, alpha)
    assert_same(run(transpose), expected, dtype)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("nb_quad, nb_out", [(1, 1), (2, 3)])
def test_generic_operator(dim, nb_quad, nb_out, device, dtype, run):
    rng = np.random.default_rng(17)
    stencil = rng.standard_normal((nb_out, nb_quad, 1, *[3] * dim))
    op = muGrid.GenericLinearOperator([-1] * dim, stencil)
    fc = collection(GRIDS[dim], device, nb_quad)
    nodal = make_field(fc, "nodal", dtype, (2,))
    quad = make_field(fc, "quad", dtype, (2, nb_out), "quad")
    fill(nodal, 18)
    fill(quad, 19)

    def apply():
        op.apply(nodal, quad)
        return by_component(quad, dim)

    def transpose():
        fill(nodal, 20)
        op.transpose(quad, nodal)
        return by_component(nodal, dim)

    points = by_component(quad, dim)
    # the generic operator sets the whole output to zero first, with ghosts
    expected = reference.stencil_apply(
        stencil[:, :, 0], [-1] * dim, by_component(nodal, dim), 0 * points)
    assert_same(run(apply), expected, dtype)
    fill(quad, 19)
    values = reference.stencil_transpose(
        stencil[:, :, 0], [-1] * dim,
        points.reshape(2, nb_out, nb_quad, *points.shape[1:]),
        np.ones(nb_quad))
    expected = reference.updated(0 * by_component(nodal, dim), values, dim)
    assert_same(run(transpose), expected, dtype)


def test_generic_operator_scales_the_coefficient_first(device):
    """The weight times the coefficient is 1: the product with the field is as
    large as the field, though the weight times the field is not finite"""
    op = muGrid.GenericLinearOperator([0, 0], np.full((1, 1, 1, 1, 1), 1e-200))
    fc = collection(GRIDS[2], device)
    x = make_field(fc, "x", np.float64)
    y = make_field(fc, "y", np.float64)
    before = muGrid.kokkos.kernels_enabled()
    muGrid.kokkos.set_kernels_enabled(True)
    try:
        x.sg[...], y.sg[...] = 1e200, 0.0
        op.transpose(x, y, [1e200])
        interior = y.s.get() if hasattr(y.s, "get") else y.s
        np.testing.assert_allclose(interior, 1e200, rtol=1e-12)
    finally:
        muGrid.kokkos.set_kernels_enabled(before)


@pytest.mark.parametrize("dim", [2, 3])
def test_generic_operator_on_long_lines(dim, dtype, run):
    """The host sweeps a long line in blocks"""
    rng = np.random.default_rng(30)
    stencil = rng.standard_normal((1, 1, 1, *[3] * dim))
    op = muGrid.GenericLinearOperator([-1] * dim, stencil)
    fc = collection((3, 9001) if dim == 2 else (3, 2, 9001), "cpu")
    x = make_field(fc, "x", dtype)
    y = make_field(fc, "y", dtype)
    fill(x, 31)

    def apply():
        fill(y, 32)
        op.apply(x, y)
        return by_component(y, dim)

    def transpose():
        fill(y, 32)
        op.transpose(x, y)
        return by_component(y, dim)

    fill(y, 32)
    before, values = 0 * by_component(y, dim), by_component(x, dim)
    expected = reference.stencil_apply(stencil[:, :, 0], [-1] * dim, values,
                                       before)
    assert_same(run(apply), expected, dtype)
    expected = reference.updated(
        before, reference.stencil_transpose(
            stencil[:, :, 0], [-1] * dim, values[:, None, None], [1.0]),
        dim)
    assert_same(run(transpose), expected, dtype)


@pytest.mark.parametrize("dim, element", FEM_ELEMENTS,
                         ids=[f"{d}d-{e}" for d, e in FEM_ELEMENTS])
@pytest.mark.parametrize("length", [1, 63, 64, 65, 200])
@pytest.mark.parametrize("increment", [False, True])
def test_fem_divergence_on_long_lines(dim, element, length, increment, dtype,
                                      run):
    """The host works on 64 nodes of a line at a time"""
    kind = getattr(muGrid.FEMElement, element, None)
    if kind is None:
        pytest.skip(f"no element {element}")
    op = muGrid.FEMGradientOperator(dim, list(SPACING[:dim]), kind, dtype)
    fc = collection((3, length) if dim == 2 else (3, 2, length), "cpu",
                    op.nb_quad_pts)
    nodal = make_field(fc, "nodal", dtype, (1,))
    gradient = make_field(fc, "gradient", dtype, (1, dim), "quad")
    fill(gradient, 33)

    def transpose():
        fill(nodal, 34)
        if increment:
            op.transpose_increment(gradient, 0.75, nodal)
        else:
            op.transpose(gradient, nodal)
        return by_component(nodal, dim)

    fill(nodal, 34)
    points = by_component(gradient, dim)
    expected = reference.updated(
        by_component(nodal, dim), reference.stencil_transpose(
            np.array(op.coefficients)[:, :, 0], op.offset,
            points.reshape(1, dim, -1, *points.shape[1:]),
            op.quadrature_weights), dim, 0.75 if increment else None)
    assert_same(run(transpose), expected, dtype)


@pytest.mark.parametrize("corner", [0, 1])
def test_fem_divergence_of_large_values(corner, device, dtype):
    """What a cell gives to two nodes together can overflow where neither of
    their parts does. It does overflow in the native kernel of the host."""
    op = muGrid.FEMGradientOperator(3, [1.0, 4.0, 3.2],
                                    muGrid.FEMElement.q1, dtype)
    fc = collection(GRIDS[3], device, op.nb_quad_pts)
    nodal = make_field(fc, "nodal", dtype, (1,))
    gradient = make_field(fc, "gradient", dtype, (1, 3), "quad")
    large = 0.9 * np.finfo(dtype).max
    values = np.zeros(gradient.sg.shape, dtype)
    points = values.reshape(3, op.nb_quad_pts, *values.shape[-3:])
    # the first and the last point are at opposite ends of the cell
    points[0, -corner, 2, 3, 3] = 1
    expected = reference.stencil_transpose(
        np.array(op.coefficients)[:, :, 0], op.offset, points[np.newaxis],
        op.quadrature_weights)
    assign(gradient, values * dtype(large))

    before = muGrid.kokkos.kernels_enabled()
    muGrid.kokkos.set_kernels_enabled(True)
    try:
        op.transpose(gradient, nodal)
    finally:
        muGrid.kokkos.set_kernels_enabled(before)
    result = by_component(nodal, 3)[reference.inner(3)]
    assert np.isfinite(result).all()
    assert 0.8 < np.abs(expected).max() < 1
    np.testing.assert_allclose(result / dtype(large), expected, rtol=1e-5,
                               atol=1e-12)


STIFFNESS_ELEMENTS = [(2, "p1"), (2, "q1"), (3, "p1"), (3, "q1")]
# A device works on tiles of 4 x 8 x 8 nodes in 3D: less than one, whole ones
# and a rest along each axis
STIFFNESS_GRIDS = {"small": GRIDS, "tiles": {2: (16, 33), 3: (8, 16, 24)},
                   "rest": {2: (17, 35), 3: (9, 18, 25)}}


@pytest.mark.parametrize("dim, element", STIFFNESS_ELEMENTS,
                         ids=[f"{d}d-{e}" for d, e in STIFFNESS_ELEMENTS])
@pytest.mark.parametrize("increment", [False, True])
@pytest.mark.parametrize("grid", STIFFNESS_GRIDS)
def test_isotropic_stiffness(dim, element, increment, grid, device, dtype,
                             run):
    kind = getattr(muGrid.FEMElement, element, None)
    if kind is None:
        pytest.skip(f"no element {element}")
    fc = collection(STIFFNESS_GRIDS[grid][dim], device)
    u = make_field(fc, "u", dtype, (dim,))
    f = make_field(fc, "f", dtype, (dim,))
    lam = make_field(fc, "lam", dtype)
    mu = make_field(fc, "mu", dtype)
    fill(u, 21)
    fill(lam, 22)
    fill(mu, 23)
    op = (muGrid.IsotropicStiffnessOperator2D if dim == 2
          else muGrid.IsotropicStiffnessOperator3D)(list(SPACING[:dim]), kind)

    def fields():
        fill(f, 24)
        if increment:
            op.apply_increment(u, lam, mu, 0.75, f)
        else:
            op.apply(u, lam, mu, f)
        return by_component(f, dim)

    def constants():
        fill(f, 25)
        if increment:
            op.apply_uniform_increment(u, 1.25, 0.5, 0.75, f)
        else:
            op.apply_uniform(u, 1.25, 0.5, f)
        return by_component(f, dim)

    alpha = 0.75 if increment else None
    values = by_component(u, dim)
    lam_values, mu_values = by_component(lam, dim), by_component(mu, dim)
    fem = reference.Element(dim, SPACING[:dim], kind)
    fill(f, 24)
    expected = reference.updated(
        by_component(f, dim),
        reference.stiffness(fem, values, lam_values, mu_values), dim, alpha)
    assert_same(run(fields), expected, dtype)
    fill(f, 25)
    expected = reference.updated(
        by_component(f, dim),
        reference.stiffness(fem, values, np.full_like(lam_values, 1.25),
                            np.full_like(mu_values, 0.5)), dim, alpha)
    assert_same(run(constants), expected, dtype)


@pytest.mark.parametrize("grid", STIFFNESS_GRIDS)
def test_isotropic_stiffness_planes(grid, device, dtype, run):
    """A range of planes writes those and no other"""
    fc = collection(STIFFNESS_GRIDS[grid][3], device)
    u = make_field(fc, "u", dtype, (3,))
    f = make_field(fc, "f", dtype, (3,))
    lam = make_field(fc, "lam", dtype)
    mu = make_field(fc, "mu", dtype)
    fill(u, 26)
    fill(lam, 27)
    fill(mu, 28)
    op = muGrid.IsotropicStiffnessOperator3D(list(SPACING))

    def call():
        fill(f, 29)
        op.apply_planes(u, lam, mu, f, 1, 3)
        return by_component(f, 3)

    fill(f, 29)
    expected = by_component(f, 3).astype(float)
    # counted from the first plane that is no ghost
    expected[:, 2:4, 1:-1, 1:-1] = reference.stiffness(
        reference.Element(3, SPACING, muGrid.FEMElement.q1),
        by_component(u, 3), by_component(lam, 3),
        by_component(mu, 3))[:, 1:3]
    assert_same(run(call), expected, dtype)


@pytest.fixture(params=STIFFNESS_ELEMENTS,
                ids=[f"{d}d-{e}" for d, e in STIFFNESS_ELEMENTS])
def stiffness(request):
    dim, element = request.param
    cls = (muGrid.IsotropicStiffnessOperator2D if dim == 2
           else muGrid.IsotropicStiffnessOperator3D)
    kind = getattr(muGrid.FEMElement, element)
    return (dim, cls(list(SPACING[:dim]), kind),
            reference.Element(dim, SPACING[:dim], kind))


def uneven_collection(nb_grid_pts, device):
    """Ghosts that differ from side to side and axis to axis"""
    dim = len(nb_grid_pts)
    kwargs = {}
    if create_device(device) is not None:
        kwargs["device"] = create_device(device)
    return muGrid.GlobalFieldCollection(
        list(nb_grid_pts), nb_ghosts_left=(1, 2, 1)[:dim],
        nb_ghosts_right=(2, 1, 3)[:dim], **kwargs)


def owned(fc, field, dim):
    """The pixels of the whole buffer that are no ghosts"""
    return tuple(slice(left, left + n) for left, n in
                 zip(fc.nb_ghosts_left, field.s.shape[-dim:]))


@pytest.mark.parametrize("grid", STIFFNESS_GRIDS)
@pytest.mark.parametrize("make_collection", [collection, uneven_collection])
def test_stiffness_macro_rhs_and_diagonal(stiffness, grid, make_collection,
                                          device, dtype, run):
    dim, op, fem = stiffness
    fc = make_collection(STIFFNESS_GRIDS[grid][dim], device)
    out = make_field(fc, "out", dtype, (dim,))
    lam = make_field(fc, "lam", dtype)
    mu = make_field(fc, "mu", dtype)
    fill(lam, 31)
    fill(mu, 32)
    strain = np.random.default_rng(33).standard_normal(dim * dim)

    def macro_rhs():
        fill(out, 34)
        op.apply_macro_rhs(lam, mu, strain, out)
        return by_component(out, dim)

    def diagonal():
        fill(out, 35)
        op.assemble_diagonal(lam, mu, out)
        return by_component(out, dim)

    # written wherever the stencil fits, also on ghosts
    material = by_component(lam, dim), by_component(mu, dim)
    fill(out, 34)
    expected = reference.updated(
        by_component(out, dim), reference.macro_rhs(fem, *material, strain),
        dim)
    assert_same(run(macro_rhs), expected, dtype)
    fill(out, 35)
    expected = reference.updated(
        by_component(out, dim), reference.stiffness_diagonal(fem, *material),
        dim)
    assert_same(run(diagonal), expected, dtype)


@pytest.mark.parametrize("grid", STIFFNESS_GRIDS)
@pytest.mark.parametrize("make_collection", [collection, uneven_collection])
def test_stiffness_sensitivity(stiffness, grid, make_collection, device,
                               dtype, run):
    dim, op, fem = stiffness
    fc = make_collection(STIFFNESS_GRIDS[grid][dim], device)
    forward = make_field(fc, "forward", dtype, (dim,))
    costate = make_field(fc, "costate", dtype, (dim,))
    shear = make_field(fc, "shear", dtype)
    vol = make_field(fc, "vol", dtype)
    fill(forward, 41)
    fill(costate, 42)
    strains = np.random.default_rng(43).standard_normal((2, dim * dim))

    def call():
        fill(shear, 44)
        fill(vol, 45)
        op.compute_sensitivity(forward, strains[0], costate, strains[1],
                               shear, vol)
        return np.stack([by_component(shear, dim), by_component(vol, dim)])

    fill(shear, 44)
    fill(vol, 45)
    expected = np.stack([by_component(shear, dim),
                         by_component(vol, dim)]).astype(float)
    pixels = owned(fc, shear, dim)
    for field, values in zip(expected, reference.sensitivity(
            fem, by_component(forward, dim), strains[0],
            by_component(costate, dim), strains[1])):
        field[(0, *pixels)] = values[pixels]
    assert_same(run(call), expected, dtype)


@pytest.mark.parametrize("grid", STIFFNESS_GRIDS)
@pytest.mark.parametrize("make_collection", [collection, uneven_collection])
def test_stiffness_average_stress(stiffness, grid, make_collection, device,
                                  dtype, run):
    dim, op, fem = stiffness
    fc = make_collection(STIFFNESS_GRIDS[grid][dim], device)
    u = make_field(fc, "u", dtype, (dim,))
    lam = make_field(fc, "lam", dtype)
    mu = make_field(fc, "mu", dtype)
    fill(u, 51)
    fill(lam, 52)
    fill(mu, 53)
    # not symmetric, so that a transposed result is noticed
    strain = np.random.default_rng(54).standard_normal(dim * dim)

    def call():
        return np.array(op.average_stress(u, lam, mu, strain))

    expected = reference.stress_integral(
        fem, by_component(u, dim), by_component(lam, dim),
        by_component(mu, dim), strain, owned(fc, lam, dim))
    np.testing.assert_allclose(
        run(call), expected, rtol=0,
        atol=(1e-12 if dtype == np.float64 else 1e-4)
        * np.abs(expected).max())
