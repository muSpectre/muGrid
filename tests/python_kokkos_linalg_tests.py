#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
@file     python_kokkos_linalg_tests.py

@author  Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>

@date    02 Jan 2027

@brief   the Kokkos linear algebra against the native kernels interface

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


@pytest.fixture
def kernels():
    """Switch between the native kernels and Kokkos; as it was afterwards"""
    before = muGrid.kokkos.linalg_enabled()

    def use(name):
        muGrid.kokkos.set_linalg_enabled(name == "kokkos")

    yield use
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


def both(kernels, fields, operation):
    """Run `operation(*fields)` with either set of kernels on the same
    input. Returns what it returned and what it left in the fields, each
    (native, kokkos)"""
    start = [to_numpy(field.sg) for field in fields]
    results, buffers = [], []
    for name in ("native", "kokkos"):
        for field, values in zip(fields, start):
            fill(field, values)
        kernels(name)
        results.append(operation(*fields))
        buffers.append([to_numpy(field.sg) for field in fields])
    return results, buffers


OPERATIONS = {
    "axpy": lambda x, y, z: linalg.axpy(0.75, x, y),
    "scal": lambda x, y, z: linalg.scal(-1.5, x),
    "axpby": lambda x, y, z: linalg.axpby(0.75, x, -0.25, y),
    "copy": lambda x, y, z: linalg.copy(x, y),
    "vecdot": lambda x, y, z: linalg.vecdot(x, y),
    "norm_sq": lambda x, y, z: linalg.norm_sq(x),
    "axpy_norm_sq": lambda x, y, z: linalg.axpy_norm_sq(0.75, x, y),
    "pipelined_cg_dots": lambda x, y, z: linalg.pipelined_cg_dots(x, y, z),
}


def compare(operation, results, buffers, dtype):
    # The updates are the same arithmetic on every entry, up to the rounding
    # of a product that one compiled loop fuses with its sum and the other
    # does not; the sums add in another order, and in double
    for native, kokkos in zip(*buffers):
        np.testing.assert_allclose(
            kokkos, native, rtol=0,
            atol=4 * np.finfo(dtype).eps * np.abs(native).max())
    if results[0] is not None:
        # Absolute as well: the terms of a dot product can cancel. The sum
        # over values just updated has the rounding of the update.
        rtol = 1e-13
        if operation == "axpy_norm_sq":
            rtol = max(rtol, 4 * np.finfo(dtype).eps)
        np.testing.assert_allclose(results[1], results[0], rtol=rtol,
                                   atol=1e-13)


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("operation", list(OPERATIONS))
def test_kokkos_kernels_do_what_the_native_ones_do(kernels, operation, layout,
                                                   dtype, device):
    skip_if_gpu_unavailable(device)
    decomposition, fields = make_fields(layout, dtype, device)
    results, buffers = both(kernels, fields, OPERATIONS[operation])
    compare(operation, results, buffers, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("operation", list(OPERATIONS))
def test_kokkos_kernels_on_a_local_collection(kernels, operation, dtype):
    local, fields = make_local_fields(dtype, "cpu")
    results, buffers = both(kernels, fields, OPERATIONS[operation])
    compare(operation, results, buffers, dtype)


@pytest.mark.parametrize("device", get_test_devices())
def test_sums_leave_out_the_ghosts(kernels, device):
    """A sum over fields whose ghosts hold other values than their pixels
    is known in closed form"""
    skip_if_gpu_unavailable(device)
    decomposition, (x, y, z) = make_fields("volume_ghosts", np.float64, device)
    kernels("kokkos")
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
    kernels("kokkos")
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
        "axpy": lambda x, y: linalg.axpy(0.75 - 0.5j, x, y),
        "scal": lambda x, y: linalg.scal(-1.5 + 2j, x),
        "axpby": lambda x, y: linalg.axpby(0.75j, x, -0.25 + 1j, y),
        "copy": lambda x, y: linalg.copy(x, y),
        "vecdot": lambda x, y: linalg.vecdot(x, y),
        "norm_sq": lambda x, y: linalg.norm_sq(x),
        "axpy_norm_sq": lambda x, y: linalg.axpy_norm_sq(0.75 + 1j, x, y),
    }
    collection, _ = make_collection(layout, device)
    rng = np.random.default_rng(5 + comm.rank)
    x = make_field(collection, "x", (3,), dtype, rng)
    y = make_field(collection, "y", (3,), dtype, rng)
    results, buffers = both(kernels, [x, y], operations[operation])
    compare(operation, results, buffers, dtype)
    if operation == "vecdot":
        fill(y, buffers[1][1])
        fill(x, buffers[1][0])
        expected = np.vdot(to_numpy(x.s).astype(complex),
                           to_numpy(y.s).astype(complex))
        np.testing.assert_allclose(results[1], expected, rtol=1e-12,
                                   atol=1e-12)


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
    start = to_numpy(x.sg)
    results, buffers = both(kernels, [alpha, x], linalg.scal)
    compare("scal", results, buffers, dtype)
    np.testing.assert_allclose(buffers[1][1], start * buffers[1][0],
                               rtol=8 * np.finfo(dtype).eps)


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", EVERYWHERE)
def test_cross(kernels, layout, dtype, device):
    skip_if_gpu_unavailable(device)
    collection, _ = make_collection(layout, device)
    rng = np.random.default_rng(7 + comm.rank)
    fields = [make_field(collection, name, (3,), dtype, rng)
              for name in ("a", "b", "out")]
    results, buffers = both(kernels, fields, linalg.cross)
    compare("cross", results, buffers, dtype)
    a, b, out = buffers[1]
    np.testing.assert_allclose(
        out, np.cross(a, b, axis=0), rtol=0,
        atol=8 * np.finfo(dtype).eps * np.abs(out).max())
    kernels("kokkos")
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
    start = to_numpy(fields[3].sg)
    results, buffers = both(kernels, fields, linalg.leray_project)
    compare("leray_project", results, buffers, dtype)
    k, invk, nonlinear, out = buffers[1]
    expected = start - k * np.sum(invk.astype(float) * nonlinear, axis=0)
    np.testing.assert_allclose(
        out, expected, rtol=0, atol=8 * np.finfo(dtype).eps
        * np.abs(expected).max())


BOUNDS = {
    "axpy_clip": lambda lower, upper, a, b, c, d:
        linalg.axpy_clip(0.75, a, b, lower, upper, c),
    "mask_bound_active": lambda lower, upper, a, b, c, d:
        linalg.mask_bound_active(a, b, lower, upper, c, d),
    "block_outward": lambda lower, upper, a, b, c, d:
        linalg.block_outward(a, lower, upper, b, c),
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
    low, high = -0.5, 0.75
    if bounds == "fields":
        low, high = fields[:2]
        fill(low, -np.abs(to_numpy(low.sg)))
        fill(high, np.abs(to_numpy(high.sg)))
    results, buffers = both(
        kernels, fields, lambda lower, upper, *others:
        BOUNDS[operation](low, high, *others))
    for native, kokkos in zip(*buffers):
        np.testing.assert_array_equal(kokkos, native)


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
    results, buffers = both(kernels, fields, {
        "masked_axpy": lambda m, s, y, q: linalg.masked_axpy(0.75, m, s, y),
        "masked_pair_dots": linalg.masked_pair_dots,
        "norm_inf": lambda m, s, y, q: linalg.norm_inf(s)}[operation])
    compare(operation, results, buffers, dtype)
    if operation == "norm_inf":
        assert results[1] == results[0] == np.abs(to_numpy(fields[1].s)).max()


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("layout", ["line", "volume_ghosts"])
def test_the_maximum_keeps_a_nan_and_ignores_ghosts(kernels, layout, dtype,
                                                     device):
    skip_if_gpu_unavailable(device)
    collection, _ = make_collection(layout, device)
    x = make_field(collection, "x", (), dtype, np.random.default_rng(11))
    kernels("kokkos")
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
    kernels("kokkos")
    for operation in (lambda a, b: linalg.axpy(1.0, a, b), linalg.copy,
                      linalg.vecdot,
                      lambda a, b: linalg.axpy_norm_sq(1.0, a, b),
                      lambda a, b: linalg.axpby(1.0, a, 1.0, b)):
        with pytest.raises(RuntimeError, match="same collection"):
            operation(x, y)
        with pytest.raises(RuntimeError, match="same number of"):
            operation(x, z)


@pytest.mark.parametrize("name", ["native", "kokkos"])
def test_a_process_without_pixels_contributes_nothing(kernels, name):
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
    kernels(name)
    assert linalg.norm_sq(x) == 0.0
    assert linalg.vecdot(x, x) == 0.0
    assert list(linalg.pipelined_cg_dots(x, x, x)) == [0.0] * 3
    assert linalg.norm_inf(x) == 0.0
    assert list(linalg.masked_pair_dots(x, x, x, x)) == [0.0] * 4


@pytest.mark.parametrize("name", ["native", "kokkos"])
def test_collections_must_be_initialised(kernels, name):
    """There is no memory to work on before"""
    collection = muGrid.LocalFieldCollection(2, "m")
    x = collection.real_field("x")
    y = collection.real_field("y")
    kernels(name)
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
                           name == "kokkos" else
                           "not been initialised|unknown number of entries"):
            operation()


def test_the_switch(kernels):
    kernels("kokkos")
    assert muGrid.kokkos.linalg_enabled()
    kernels("native")
    assert not muGrid.kokkos.linalg_enabled()


def test_conjugate_gradients_takes_the_same_path(kernels):
    """A solve iterates as often and ends at the same solution with either
    set of kernels"""
    from muGrid.Solvers import conjugate_gradients
    decomposition = muGrid.CartesianDecomposition(
        comm, [16 * comm.size, 12], [comm.size, 1], (1, 1), (1, 1))
    laplace = muGrid.LaplaceOperator(2, -1.0)
    rhs = decomposition.real_field("rhs")
    solution = decomposition.real_field("solution")
    x, y = decomposition.coords
    # zero mean, and many eigenfunctions of the operator
    rhs.s[...] = (np.sin(2 * np.pi * x) ** 3 * np.cos(4 * np.pi * y) ** 5
                  + np.cos(6 * np.pi * y) ** 3 * np.exp(np.sin(2 * np.pi * x)))

    def hessp(x_field, ax_field):
        decomposition.communicate_ghosts(x_field)
        laplace.apply(x_field, ax_field)

    outcomes = []
    for name in ("native", "kokkos"):
        kernels(name)
        solution.sg[...] = 0
        iterations = []
        conjugate_gradients(comm, decomposition, rhs, solution, hessp=hessp,
                            rtol=1e-10, maxiter=500,
                            callback=lambda it, *args: iterations.append(it))
        outcomes.append((len(iterations), np.array(solution.s)))
    assert outcomes[0][0] == outcomes[1][0] > 5
    np.testing.assert_allclose(outcomes[1][1], outcomes[0][1], rtol=1e-9,
                               atol=1e-12)
