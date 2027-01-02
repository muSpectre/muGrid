#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
@file     python_kokkos_linalg_tests.py

@author  Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>

@date    02 Jan 2027

@brief   the linear algebra on fields against the same operations in NumPy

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
Program grant you additional permission to convey the resulting work.
"""

import ctypes

import numpy as np
import pytest

import muGrid
from conftest import create_device, get_test_devices, skip_if_gpu_unavailable
from muGrid import linalg

pytestmark = pytest.mark.skipif(not muGrid.has_kokkos,
                                reason="muGrid was built without Kokkos")

comm = muGrid.Communicator.world() if muGrid.has_mpi else muGrid.Communicator()

#: grid, ghost layers, components, sub-points per pixel
LAYOUTS = {
    "line": ((24,), 0, (), 1),
    "line_ghosts": ((24,), 2, (3,), 1),
    "plane": ((9, 8), 0, (2,), 1),
    "plane_ghosts": ((9, 8), 1, (), 1),
    "plane_wide_ghosts": ((9, 8), 2, (2, 2), 3),
    "volume": ((5, 6, 7), 0, (3,), 2),
    "volume_ghosts": ((5, 6, 7), 1, (3, 3), 2),
}


@pytest.fixture(params=["native", "kokkos"])
def kernels(request):
    """Either set of kernels; the switch is as it was afterwards"""
    before = muGrid.kokkos.linalg_enabled()
    muGrid.kokkos.set_linalg_enabled(request.param == "kokkos")
    yield request.param
    muGrid.kokkos.set_linalg_enabled(before)


def to_numpy(array):
    return array.get() if hasattr(array, "get") else np.array(array)


def fill(field, values):
    """Set the whole buffer of a field from a numpy array"""
    if hasattr(field.sg, "get"):
        import cupy
        values = cupy.asarray(values)
    field.sg[...] = values


def make_fields(layout, dtype, device, nb_fields=3):
    """Fields on a decomposed grid, each entry a value of its own, ghosts
    included: the update kernels reach them, the sums must not"""
    nb_grid_pts, nb_ghosts, components, nb_sub_pts = LAYOUTS[layout]
    dim = len(nb_grid_pts)
    nb_grid_pts = [nb_grid_pts[0] * comm.size] + list(nb_grid_pts[1:])
    kwargs = {} if create_device(device) is None else {
        "device": create_device(device)}
    decomposition = muGrid.CartesianDecomposition(
        comm, nb_grid_pts, [comm.size] + [1] * (dim - 1), (nb_ghosts,) * dim,
        (nb_ghosts,) * dim, nb_sub_pts={"quad": nb_sub_pts}, **kwargs)
    rng = np.random.default_rng(1234 + comm.rank)
    fields = []
    for number in range(nb_fields):
        field = decomposition.real_field(f"f{number}", components, "quad",
                                         dtype=dtype)
        values = rng.standard_normal(field.sg.shape).astype(dtype)
        fill(field, values)
        fields.append(field)
    return decomposition, fields


def make_local_fields(dtype, device, nb_fields=3):
    local = muGrid.LocalFieldCollection(2, "points", {"quad": 2})
    for pixel in (11, 3, 7, 0, 5, 20, 21):
        local.add_pixel(pixel)
    local.initialise()
    rng = np.random.default_rng(99 + comm.rank)
    fields = []
    for number in range(nb_fields):
        field = local.real_field(f"f{number}", (3,), "quad", dtype=dtype)
        field.s[...] = rng.standard_normal(field.s.shape).astype(dtype)
        fields.append(field)
    return local, fields


def pixels(field, values):
    """Of values for the whole buffer, those that are no ghosts"""
    before = to_numpy(field.sg)
    fill(field, values)
    inside = to_numpy(field.s)
    fill(field, before)
    return inside


def dot(field, a, b):
    """Sum over the pixels, in double precision; the first is conjugated"""
    wide = complex if np.iscomplexobj(a) else float
    return np.vdot(pixels(field, a).astype(wide),
                   pixels(field, b).astype(wide))


# What the operations are: in place on arrays, as the kernels on fields. `dot`
# is the sum over the pixels.
def np_axpy(dot, alpha, x, y):
    y += alpha * x


def np_scal(dot, alpha, x):
    x *= alpha


def np_axpby(dot, alpha, x, beta, y):
    y[...] = alpha * x + beta * y


def np_copy(dot, x, y):
    y[...] = x


def np_axpy_norm_sq(dot, alpha, x, y):
    y += alpha * x
    return dot(y, y).real


OPERATIONS = {
    "axpy": (lambda x, y, z: linalg.axpy(0.75, x, y),
             lambda dot, x, y, z: np_axpy(dot, 0.75, x, y)),
    "scal": (lambda x, y, z: linalg.scal(-1.5, x),
             lambda dot, x, y, z: np_scal(dot, -1.5, x)),
    "axpby": (lambda x, y, z: linalg.axpby(0.75, x, -0.25, y),
              lambda dot, x, y, z: np_axpby(dot, 0.75, x, -0.25, y)),
    "copy": (lambda x, y, z: linalg.copy(x, y),
             lambda dot, x, y, z: np_copy(dot, x, y)),
    "vecdot": (lambda x, y, z: linalg.vecdot(x, y),
               lambda dot, x, y, z: dot(x, y)),
    "norm_sq": (lambda x, y, z: linalg.norm_sq(x),
                lambda dot, x, y, z: dot(x, x)),
    "axpy_norm_sq": (
        lambda x, y, z: linalg.axpy_norm_sq(0.75, x, y),
        lambda dot, x, y, z: np_axpy_norm_sq(dot, 0.75, x, y)),
    "pipelined_cg_dots": (
        lambda x, y, z: linalg.pipelined_cg_dots(x, y, z),
        lambda dot, x, y, z: [dot(x, y), dot(z, y), dot(x, x)]),
}


def check(fields, operation, expectation, exact=False):
    """Run `operation(*fields)` and compare with what `expectation(dot,
    *arrays)` makes of the same values, on all of the buffers. Returns what
    the operation returned."""
    start = [to_numpy(field.sg) for field in fields]
    wide = [a.astype(complex if np.iscomplexobj(a) else float) for a in start]
    with np.errstate(invalid="ignore"):
        expected = expectation(lambda a, b: dot(
            next(f for f, w in zip(fields, wide) if w is a), a, b), *wide)
    result = operation(*fields)
    dtype = max((a.dtype for a in start), key=lambda d: np.finfo(d).eps)
    eps = 0 if exact else np.finfo(dtype).eps
    for field, values in zip(fields, wide):
        np.testing.assert_allclose(to_numpy(field.sg), values, rtol=0,
                                   atol=4 * eps * np.abs(values).max())
    if expected is None:
        assert result is None
    else:
        # Absolute as well: the terms of a dot product can cancel. A sum over
        # values that were just updated has the rounding of the update.
        changed = any(np.any(w != a) for w, a in zip(wide, start))
        rtol = 4 * np.finfo(dtype).eps if changed else 0
        np.testing.assert_allclose(result, expected, rtol=max(rtol, 1e-13),
                                   atol=1e-13)
    return result


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("operation", list(OPERATIONS))
def test_operations(kernels, operation, layout,
                    dtype, device):
    skip_if_gpu_unavailable(device)
    decomposition, fields = make_fields(layout, dtype, device)
    check(fields, *OPERATIONS[operation])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("operation", list(OPERATIONS))
def test_operations_on_a_local_collection(kernels, operation, dtype):
    local, fields = make_local_fields(dtype, "cpu")
    check(fields, *OPERATIONS[operation])


@pytest.mark.parametrize("device", get_test_devices())
def test_sums_leave_out_the_ghosts(kernels, device):
    """A sum over fields whose ghosts hold other values than their pixels
    is known in closed form"""
    skip_if_gpu_unavailable(device)
    decomposition, (x, y, z) = make_fields("volume_ghosts", np.float64, device)
    for field, value in ((x, 2.0), (y, 3.0), (z, 5.0)):
        field.sg[...] = 1e6
        field.s[...] = value
    nb_entries = x.s.size
    assert linalg.vecdot(x, y) == 6.0 * nb_entries
    assert linalg.norm_sq(y) == 9.0 * nb_entries
    assert linalg.pipelined_cg_dots(x, y, z) == pytest.approx(
        [6.0 * nb_entries, 15.0 * nb_entries, 4.0 * nb_entries], rel=1e-14)
    # y = 3 + 0.5 * 2 on the pixels, and the ghosts are updated too
    assert linalg.axpy_norm_sq(0.5, x, y) == 16.0 * nb_entries
    assert float(to_numpy(y.sg).max()) == 1.5e6


def test_single_precision_sums_in_double(kernels):
    """The sum of squares of a float32 field leaves the range of a float"""
    decomposition, (x, y, z) = make_fields("plane_ghosts", np.float32, "cpu")
    x.s[...] = 3e19
    assert linalg.norm_sq(x) == pytest.approx(9e38 * x.s.size, rel=1e-6)
    assert np.isfinite(linalg.vecdot(x, x))


#: single and double precision, real and complex
DTYPES = [np.float64, np.float32, np.complex128, np.complex64]


def real_dtype(dtype):
    return np.zeros(0, dtype).real.dtype.type


def random_values(rng, shape, dtype):
    values = rng.standard_normal(shape)
    if np.issubdtype(dtype, np.complexfloating):
        values = values + 1j * rng.standard_normal(shape)
    return values.astype(dtype)


def make_collection(layout, device):
    """A decomposed grid, or a collection of material points"""
    if layout == "local":
        points = muGrid.LocalFieldCollection(
            2, "points", {"quad": 2},
            **({} if create_device(device) is None else
               {"device": create_device(device)}))
        for pixel in (11, 3, 7, 0, 5, 20, 21):
            points.add_pixel(pixel)
        points.initialise()
        return points, 2
    nb_grid_pts, nb_ghosts, _, nb_sub_pts = LAYOUTS[layout]
    dim = len(nb_grid_pts)
    return muGrid.CartesianDecomposition(
        comm, [nb_grid_pts[0] * comm.size] + list(nb_grid_pts[1:]),
        [comm.size] + [1] * (dim - 1), (nb_ghosts,) * dim,
        (nb_ghosts,) * dim, nb_sub_pts={"quad": nb_sub_pts},
        **({} if create_device(device) is None else
           {"device": create_device(device)})), nb_sub_pts


def make_field(collection, name, components, dtype, rng):
    make = (collection.complex_field
            if np.issubdtype(dtype, np.complexfloating)
            else collection.real_field)
    field = make(name, components, "quad", dtype=dtype)
    fill(field, random_values(rng, field.sg.shape, dtype))
    return field


EVERYWHERE = list(LAYOUTS) + ["local"]


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
@pytest.mark.parametrize("layout", EVERYWHERE)
@pytest.mark.parametrize("operation", [
    "axpy", "scal", "axpby", "copy", "vecdot", "norm_sq", "axpy_norm_sq"])
def test_complex_fields(kernels, operation, layout, dtype, device):
    """With complex factors, and the first field of a product conjugated"""
    skip_if_gpu_unavailable(device)
    operations = {
        "axpy": (lambda x, y: linalg.axpy(0.75 - 0.5j, x, y),
                 lambda dot, x, y: np_axpy(dot, 0.75 - 0.5j, x, y)),
        "scal": (lambda x, y: linalg.scal(-1.5 + 2j, x),
                 lambda dot, x, y: np_scal(dot, -1.5 + 2j, x)),
        "axpby": (lambda x, y: linalg.axpby(0.75j, x, -0.25 + 1j, y),
                  lambda dot, x, y: np_axpby(dot, 0.75j, x, -0.25 + 1j, y)),
        "copy": (lambda x, y: linalg.copy(x, y),
                 lambda dot, x, y: np_copy(dot, x, y)),
        "vecdot": (lambda x, y: linalg.vecdot(x, y),
                   lambda dot, x, y: dot(x, y)),
        "norm_sq": (lambda x, y: linalg.norm_sq(x),
                    lambda dot, x, y: dot(x, x).real),
        "axpy_norm_sq": (
            lambda x, y: linalg.axpy_norm_sq(0.75 + 1j, x, y),
            lambda dot, x, y: np_axpy_norm_sq(dot, 0.75 + 1j, x, y)),
    }
    collection, _ = make_collection(layout, device)
    rng = np.random.default_rng(5 + comm.rank)
    x = make_field(collection, "x", (3,), dtype, rng)
    y = make_field(collection, "y", (3,), dtype, rng)
    check([x, y], *operations[operation])


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", EVERYWHERE)
@pytest.mark.parametrize("nb_factors", [1, 3])
def test_scal_by_a_field(kernels, nb_factors, layout, dtype, device):
    """A factor per pixel and component, or one for all components"""
    skip_if_gpu_unavailable(device)
    collection, _ = make_collection(layout, device)
    rng = np.random.default_rng(6 + comm.rank)
    alpha = make_field(collection, "alpha", (nb_factors,), real_dtype(dtype),
                       rng)
    x = make_field(collection, "x", (3,), dtype, rng)
    check([alpha, x], linalg.scal, lambda dot, alpha, x: np_scal(
        dot, alpha, x))


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", EVERYWHERE)
def test_cross(kernels, layout, dtype, device):
    skip_if_gpu_unavailable(device)
    collection, _ = make_collection(layout, device)
    rng = np.random.default_rng(7 + comm.rank)
    fields = [make_field(collection, name, (3,), dtype, rng)
              for name in ("a", "b", "out")]

    def cross(dot, a, b, out):
        out[...] = np.cross(a, b, axis=0)

    check(fields, linalg.cross, cross)
    with pytest.raises(RuntimeError, match="distinct from both inputs"):
        linalg.cross(fields[0], fields[1], fields[1])


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("layout", EVERYWHERE)
def test_leray_project(kernels, layout, dtype, device):
    skip_if_gpu_unavailable(device)
    collection, _ = make_collection(layout, device)
    rng = np.random.default_rng(8 + comm.rank)
    cplx = np.complex128 if dtype == np.float64 else np.complex64
    fields = [make_field(collection, "k", (3,), dtype, rng),
              make_field(collection, "invk", (3,), dtype, rng),
              make_field(collection, "N", (3,), cplx, rng),
              make_field(collection, "out", (3,), cplx, rng)]

    def project(dot, k, invk, nonlinear, out):
        out -= k * np.sum(invk * nonlinear, axis=0)

    check(fields, linalg.leray_project, project)


def np_axpy_clip(lower, upper, d, x, out, other):
    out[...] = np.clip(x + 0.75 * d, lower, upper)


def np_mask_bound_active(lower, upper, gradient, x, v, out):
    active = ((x <= lower) & (gradient >= 0)) | (
        (x >= upper) & (gradient <= 0))
    out[...] = np.where(active, 0, v)


def np_block_outward(lower, upper, x, d, mask, other):
    pinned = (mask != 0) & (((x <= lower) & (d < 0)) | ((x >= upper) & (d > 0)))
    d[pinned] = mask[pinned] = 0


BOUNDS = {
    "axpy_clip": (lambda lower, upper, a, b, c, d:
                  linalg.axpy_clip(0.75, a, b, lower, upper, c),
                  np_axpy_clip),
    "mask_bound_active": (lambda lower, upper, a, b, c, d:
                          linalg.mask_bound_active(a, b, lower, upper, c, d),
                          np_mask_bound_active),
    "block_outward": (lambda lower, upper, a, b, c, d:
                      linalg.block_outward(a, lower, upper, b, c),
                      np_block_outward),
}


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("layout", EVERYWHERE)
@pytest.mark.parametrize("bounds", ["numbers", "fields"])
@pytest.mark.parametrize("operation", list(BOUNDS))
def test_bounds(kernels, operation, bounds, layout, dtype, device):
    """The entries are multiples of a half: many are on a bound, and zero"""
    skip_if_gpu_unavailable(device)
    collection, _ = make_collection(layout, device)
    rng = np.random.default_rng(9 + comm.rank)
    fields = [make_field(collection, name, (3,), dtype, rng)
              for name in ("lower", "upper", "a", "b", "c", "d")]
    for field in fields:
        fill(field, (np.round(4 * to_numpy(field.sg)) / 4).astype(dtype))
    if bounds == "fields":
        fill(fields[0], -np.abs(to_numpy(fields[0].sg)))
        fill(fields[1], np.abs(to_numpy(fields[1].sg)))

    def either(lower, upper):
        return (lower, upper) if bounds == "fields" else (-0.5, 0.75)

    operate, expect = BOUNDS[operation]
    # every number is a multiple of 1/16: nothing is rounded
    check(fields, lambda lower, upper, *others: operate(
        *either(lower, upper), *others),
        lambda dot, lower, upper, *others: expect(
            *either(lower, upper), *others), exact=True)


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("layout", EVERYWHERE)
@pytest.mark.parametrize("operation", ["masked_axpy", "masked_pair_dots",
                                       "norm_inf"])
def test_masked_operations_and_the_maximum(kernels, operation, layout, dtype,
                                           device):
    skip_if_gpu_unavailable(device)
    collection, _ = make_collection(layout, device)
    rng = np.random.default_rng(10 + comm.rank)
    fields = [make_field(collection, name, (3,), dtype, rng)
              for name in ("mask", "s", "y", "q")]
    fill(fields[0], (to_numpy(fields[0].sg) > 0).astype(dtype))
    if operation == "masked_axpy":
        check(fields, lambda m, s, y, q: linalg.masked_axpy(0.75, m, s, y),
              lambda dot, m, s, y, q: np_axpy(dot, 0.75 * m, s, y))
    elif operation == "masked_pair_dots":
        mask, s, y, q = (to_numpy(field.s).astype(float) for field in fields)
        check(fields, linalg.masked_pair_dots, lambda dot, *arrays: [
            np.sum(mask * s * y), np.sum(mask * s * s),
            np.sum(mask * y * y), np.sum(s * q)])
    else:
        largest = np.abs(to_numpy(fields[1].s)).max()
        assert check(fields, lambda m, s, y, q: linalg.norm_inf(s),
                     lambda dot, *arrays: largest) == largest


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("layout", ["line", "volume_ghosts"])
def test_the_maximum_keeps_a_nan_and_ignores_ghosts(kernels, layout, dtype,
                                                     device):
    skip_if_gpu_unavailable(device)
    collection, _ = make_collection(layout, device)
    x = make_field(collection, "x", (), dtype, np.random.default_rng(11))
    x.sg[...] = np.nan
    x.s[...] = -2
    assert linalg.norm_inf(x) == 2
    # wherever it is: in a vector register or in what is left over
    pixels = np.ndindex(*x.s.shape)
    for index in list(pixels)[::7] + [(-1,) * len(x.s.shape)]:
        x.s[...] = -2
        x.s[index] = np.nan
        assert np.isnan(linalg.norm_inf(x))


def test_fields_that_do_not_fit_are_refused(kernels):
    one = muGrid.GlobalFieldCollection((4, 4))
    other = muGrid.GlobalFieldCollection((4, 4))
    x = one.real_field("x", (2,))
    y = other.real_field("y", (2,))
    z = one.real_field("z", (3,))
    for operation in (lambda a, b: linalg.axpy(1.0, a, b), linalg.copy,
                      linalg.vecdot,
                      lambda a, b: linalg.axpy_norm_sq(1.0, a, b),
                      lambda a, b: linalg.axpby(1.0, a, 1.0, b)):
        with pytest.raises(RuntimeError, match="same collection"):
            operation(x, y)
        with pytest.raises(RuntimeError, match="same number of"):
            operation(x, z)


def test_a_process_without_pixels_contributes_nothing(kernels):
    """Its buffer may have entries nevertheless, which belong to no pixel"""
    collection = muGrid.GlobalFieldCollection(
        (4, 5), nb_subdomain_grid_pts=(0, 5))
    x = collection.real_field("x")
    assert x.sg.size == 0
    nb_entries = x._cpp.buffer_size
    if nb_entries:
        address = x.sg.__array_interface__["data"][0]
        np.ctypeslib.as_array(
            ctypes.cast(address, ctypes.POINTER(ctypes.c_double)),
            (nb_entries,))[:] = 1.0
    assert linalg.norm_sq(x) == 0.0
    assert linalg.vecdot(x, x) == 0.0
    assert list(linalg.pipelined_cg_dots(x, x, x)) == [0.0] * 3
    assert linalg.norm_inf(x) == 0.0
    assert list(linalg.masked_pair_dots(x, x, x, x)) == [0.0] * 4


def test_collections_must_be_initialised(kernels):
    """There is no memory to work on before"""
    collection = muGrid.LocalFieldCollection(2, "m")
    x = collection.real_field("x")
    y = collection.real_field("y")
    for operation in (lambda: linalg.axpy(1.0, x, y),
                      lambda: linalg.scal(2.0, x),
                      lambda: linalg.axpby(1.0, x, 2.0, y),
                      lambda: linalg.copy(x, y),
                      lambda: linalg.vecdot(x, y),
                      lambda: linalg.norm_sq(x),
                      lambda: linalg.axpy_norm_sq(1.0, x, y),
                      lambda: linalg.pipelined_cg_dots(x, y, y)):
        # the second wording is that of the native scal and axpby
        with pytest.raises(RuntimeError, match="not been initialised" if
                           kernels == "kokkos" else
                           "not been initialised|unknown number of entries"):
            operation()


def test_the_switch():
    before = muGrid.kokkos.linalg_enabled()
    try:
        for enabled in (True, False):
            muGrid.kokkos.set_linalg_enabled(enabled)
            assert muGrid.kokkos.linalg_enabled() == enabled
    finally:
        muGrid.kokkos.set_linalg_enabled(before)


def test_conjugate_gradients(kernels):
    """A solve ends at the solution in closed form, and after no more steps
    than the right-hand side has different eigenvalues, or a few more"""
    from muGrid.Solvers import conjugate_gradients
    decomposition = muGrid.CartesianDecomposition(
        comm, [16 * comm.size, 12], [comm.size, 1], (1, 1), (1, 1))
    laplace = muGrid.LaplaceOperator(2, -1.0)
    rhs = decomposition.real_field("rhs")
    solution = decomposition.real_field("solution")
    x, y = decomposition.coords

    def right_hand_side(x, y):
        # zero mean, and many eigenfunctions of the operator
        return (np.sin(2 * np.pi * x) ** 3 * np.cos(4 * np.pi * y) ** 5
                + np.cos(6 * np.pi * y) ** 3 * np.exp(np.sin(2 * np.pi * x)))

    rhs.s[...] = right_hand_side(x, y)

    def hessp(x_field, ax_field):
        decomposition.communicate_ghosts(x_field)
        laplace.apply(x_field, ax_field)

    iterations = []
    conjugate_gradients(comm, decomposition, rhs, solution, hessp=hessp,
                        rtol=1e-10, maxiter=500,
                        callback=lambda it, *args: iterations.append(it))
    nb_grid_pts = (16 * comm.size, 12)
    x, y = np.meshgrid(*(np.arange(n) / n for n in nb_grid_pts),
                       indexing="ij")
    waves = np.meshgrid(*(np.fft.fftfreq(n) for n in nb_grid_pts),
                        indexing="ij")
    eigenvalues = sum(4 * np.sin(np.pi * q) ** 2 for q in waves)
    eigenvalues[0, 0] = 1
    spectrum = np.fft.fft2(right_hand_side(x, y)) / eigenvalues
    spectrum[0, 0] = 0
    expected = np.fft.ifft2(spectrum).real[tuple(decomposition.icoords)]
    assert 5 < len(iterations) <= len(np.unique(eigenvalues.round(9)))
    np.testing.assert_allclose(np.array(solution.s).reshape(expected.shape),
                               expected, rtol=0,
                               atol=1e-8 * np.abs(expected).max())
