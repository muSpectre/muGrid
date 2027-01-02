#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
@file     python_kokkos_fourier_tests.py

@author  Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>

@date    02 Jan 2027

@brief   the kernels on the modes of Fourier fields against NumPy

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

import itertools

import numpy as np
import pytest

import muGrid
import reference_kernels as reference
from conftest import get_test_devices, skip_if_gpu_unavailable
from muGrid import linalg

pytestmark = pytest.mark.skipif(not muGrid.has_kokkos,
                                reason="muGrid was built without Kokkos")

DTYPES = [np.complex128, np.complex64]


@pytest.fixture(params=["native", "kokkos"], autouse=True)
def kernels(request):
    """Either set of kernels; the switch is as it was afterwards"""
    before = muGrid.kokkos.linalg_enabled()
    muGrid.kokkos.set_linalg_enabled(request.param == "kokkos")
    yield
    muGrid.kokkos.set_linalg_enabled(before)


def random_complex(rng, shape, dtype):
    return (rng.standard_normal(shape)
            + 1j * rng.standard_normal(shape)).astype(dtype)


def suffix(dtype):
    return "_f32" if dtype == np.complex64 else ""


def run(device, kernel, inputs, outputs):
    """Call `kernel(*arrays)` with copies of the arrays on the device; the
    arrays at positions `outputs` come back"""
    if device == "cpu":
        arrays = [array.copy() for array in inputs]
        kernel(*arrays)
    else:
        import cupy
        arrays = [cupy.asarray(array) for array in inputs]
        kernel(*(array.data.ptr for array in arrays))
        cupy.cuda.Device().synchronize()
        arrays = [array.get() for array in arrays]
    return [arrays[i] for i in outputs]


def compare(results, expected, dtype, factor=100):
    for result, values in zip(results, expected, strict=True):
        assert np.abs(values).max() > 0
        np.testing.assert_allclose(
            result, values, rtol=0,
            atol=factor * np.finfo(dtype).eps * np.abs(values).max())


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", [2, 3])
# one mode, and groups of 64 modes that are full and that are not
@pytest.mark.parametrize("nb_modes", [1, 64, 150])
@pytest.mark.parametrize("nz,nb_head", [(1, 1), (2, 2), (9, 4)])
def test_block_thomas(nz, nb_head, nb_modes, dim, dtype, device):
    """Modes that read the first planes and modes with a line of their own"""
    skip_if_gpu_unavailable(device)
    rng = np.random.default_rng(3)
    nb_exc = 2
    exc_index = np.full(nb_modes, -1, dtype=np.int32)
    exc_index[::5] = rng.integers(0, nb_exc, len(exc_index[::5]))
    arrays = [0.3 * random_complex(rng, shape, dtype) for shape in (
        (nz, nb_modes, dim), (nb_head, nb_modes, dim, dim),
        (nz, nb_exc, dim, dim))]
    arrays.append(exc_index)
    arrays += [0.3 * random_complex(rng, (nb_modes, dim, dim), dtype)
               for _ in range(2)]
    arrays += [np.zeros((nz, nb_modes, dim), dtype) for _ in range(2)]
    arrays = [np.ascontiguousarray(a) for a in arrays]
    if device == "cpu":
        kernel = getattr(linalg, f"block_thomas_{dim}d{suffix(dtype)}")
    else:
        sweep = getattr(linalg, f"block_thomas_gpu_{dim}d{suffix(dtype)}")

        def kernel(*addresses):
            sweep(*addresses, nz, nb_modes, nb_head, nb_exc)
    compare(run(device, kernel, arrays, (6, 7)),
            reference.block_thomas(*arrays[:6]), dtype)


def test_block_thomas_on_arrays_aligned_to_their_real_numbers():
    """An array need not be aligned to its complex numbers"""
    nz, nb_modes, dim = 5, 70, 3
    rng = np.random.default_rng(4)

    def shifted(shape):
        size = int(np.prod(shape))
        buffer = np.zeros(2 * size + 2)
        start = 1 if buffer.__array_interface__["data"][0] % 16 == 0 else 0
        array = buffer[start:start + 2 * size].view(complex).reshape(shape)
        assert array.__array_interface__["data"][0] % 16 == 8
        array[...] = 0.3 * random_complex(rng, shape, complex)
        return array

    vectors = [shifted((nz, nb_modes, dim)) for _ in range(3)]
    blocks = [shifted((nb_modes, dim, dim)) for _ in range(2)]
    head, exc = shifted((nz, nb_modes, dim, dim)), shifted((nz, 1, dim, dim))
    exc_index = np.full(nb_modes, -1, dtype=np.int32)
    linalg.block_thomas_3d(vectors[0], head, exc, exc_index, *blocks,
                           vectors[1], vectors[2])
    compare(vectors[1:], reference.block_thomas(
        vectors[0], head, exc, exc_index, *blocks), np.complex128)


def elastic_stencil(dim, nb_grid_pts):
    """A stencil with the null space and the symmetry of elasticity: the
    translations, and S[d] = S[-d]^T"""
    stencil = np.zeros((3,) * dim + (dim, dim))
    for offset in itertools.product((-1, 0, 1), repeat=dim):
        if not any(offset):
            continue
        d = np.array(offset, dtype=float)
        block = -(np.outer(d, d) + 0.5 * np.eye(dim)) / (d @ d) ** 2
        stencil[tuple(i + 1 for i in offset)] = block
        stencil[(1,) * dim] -= block
    # Real coefficients add up to zero only within rounding: the symbol at
    # zero frequency then has an inverse, of huge entries
    stencil[(1,) * dim] *= 1 + 8 * np.finfo(float).eps
    return stencil


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", DTYPES)
# Short lines along axis 0, of which a team takes many, and long ones
@pytest.mark.parametrize("nb_modes", [(1, 7), (3, 200), (65, 128), (300, 5),
                                      (1, 1, 3), (2, 40, 9), (33, 64, 12),
                                      (129, 8, 8)])
# The tables may list the frequencies in any order, zero anywhere
@pytest.mark.parametrize("shift", [0, 1])
def test_green_symbol(shift, nb_modes, dtype, device):
    skip_if_gpu_unavailable(device)
    dim = len(nb_modes)
    nb_grid_pts = [max(2 * (nb_modes[0] - 1), 1)] + list(nb_modes[1:])
    q = [np.arange(nb_modes[0]) / nb_grid_pts[0]]
    q += [np.fft.fftfreq(n) for n in nb_modes[1:]]
    q = [np.roll(table, shift) for table in q]
    zero = np.ravel_multi_index([shift % n for n in nb_modes], nb_modes,
                                order="F")
    nb = int(np.prod(nb_modes))
    field = random_complex(np.random.default_rng(5), (dim, nb), dtype)
    stencil = elastic_stencil(dim, nb_grid_pts)
    if device == "cpu":
        apply = getattr(linalg, f"apply_green_symbol_{dim}d{suffix(dtype)}")
    else:
        apply = getattr(linalg,
                        f"apply_green_symbol_gpu_{dim}d{suffix(dtype)}")

    def kernel(f, *tables):
        apply(f, nb, 1, stencil, list(tables), list(nb_modes), 0.25)

    result, = run(device, kernel, [field, *q], (0,))
    expected = reference.green_symbol(field, stencil, q, 0.25)
    # zero frequency is projected out
    np.testing.assert_array_equal(result[:, zero], 0)
    # Against each mode's own magnitude: a wrong long wavelength does not
    # hide behind, nor spoil, the others. Single precision is accurate to
    # 1e-4 on a device.
    scale = np.abs(expected).max(axis=0)
    error = np.abs(result - expected).max(axis=0)
    tolerance = (1e-10 if dtype == np.complex128 else
                 2e-7 if device == "cpu" else 2e-4)
    assert np.all(error <= tolerance * scale)
    if nb > 1:
        assert np.delete(scale, zero).min() > 0


@pytest.mark.parametrize("device",
                         [d for d in get_test_devices() if d != "cpu"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_block_products(n, dtype, device):
    skip_if_gpu_unavailable(device)
    rng = np.random.default_rng(6)
    nb_modes, stride = 1000, 1003
    field = random_complex(rng, (n, stride), dtype)
    diag = random_complex(rng, (n, nb_modes), dtype).real.copy()
    upper = random_complex(rng, (max(n * (n - 1) // 2, 1), nb_modes), dtype)
    blocks = random_complex(rng, (n, n, nb_modes), dtype)
    hermitian = getattr(linalg, "block_matvec_hermitian_gpu" + suffix(dtype))
    dense = getattr(linalg, "block_matvec_dense_gpu" + suffix(dtype))
    inside = field[:, :nb_modes]
    for kernel, inputs, full in (
            (lambda d, u, f: hermitian(n, d, u, f, stride, nb_modes),
             [diag, upper, field], reference.hermitian(diag, upper)),
            (lambda b, f: dense(n, b, f, stride, nb_modes), [blocks, field],
             blocks)):
        result, = run(device, kernel, inputs, (len(inputs) - 1,))
        compare([result[:, :nb_modes]],
                [reference.block_products(full, inside)], dtype)
        # what lies between the components is left alone
        np.testing.assert_array_equal(result[:, nb_modes:],
                                      field[:, nb_modes:])


@pytest.mark.parametrize("device",
                         [d for d in get_test_devices() if d != "cpu"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", [2, 3])
def test_cyclic_reduction(dim, dtype, device):
    skip_if_gpu_unavailable(device)
    rng = np.random.default_rng(7)
    nb, m = 700, 2 * dim
    step, final, products = (
        getattr(linalg, f"pcr_{name}_gpu{suffix(dtype)}")
        for name in ("step", "final_step", "products"))

    def arrays(*sizes):
        return [random_complex(rng, (size, nb), dtype) for size in sizes]

    level = arrays(m * m, m * dim, m * dim, m, dim, dim)
    reduced = reference.cyclic_reduction_step(dim, *level)
    compare(run(device, lambda *a: step(dim, nb, *a), level + arrays(m),
                (6,)), [reduced], dtype)
    # in place
    compare(run(device, lambda *a: step(dim, nb, *a, a[3]), level, (3,)),
            [reduced], dtype)
    ends = arrays(dim * m, dim * m, dim, dim)
    right, left = (end.reshape(dim, m, nb) for end in ends[:2])
    compare(run(device, lambda *a: final(dim, nb, *a), level + ends, (8, 9)),
            [reference.block_products(end, reduced) for end in (right, left)],
            dtype)
    compare(run(device, lambda *a: products(dim, nb, *a),
                ends[:2] + [level[3]] + ends[2:], (3, 4)),
            [reference.block_products(end, level[3])
             for end in (right, left)], dtype)
