#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
@file    python_generic_operator_combinations_tests.py

@brief   GenericLinearOperator apply and transpose against a plain NumPy
         reference for the meaningful combinations of nodal sub-points,
         quadrature points, operator outputs and field values (scalar,
         vector, tensor), in 2D and 3D, on CPU and GPU, in double and
         single precision.

The operator acts on every component of the field value separately:

    y[v, k, q](n) = sum_i sum_s S[k, q, i](s) x[v, i](n + o + s)
    x[v, i](n)    = sum_{k, q} w_q sum_s S[k, q, i](s) y[v, k, q](n - o - s)

with v the (possibly multi-dimensional) value index of the field, i the
nodal sub-point, q the quadrature point and k the operator output.
"""

import zlib

import numpy as np
import pytest

from conftest import cp, create_device, get_test_devices, skip_if_gpu_unavailable

import muGrid
from muGrid import GenericLinearOperator

GRID = {2: (7, 5), 3: (5, 4, 3)}

# (nodal sub-points, quadrature points) per pixel
ELEMENTS = {
    2: [(1, 1),    # finite differences, pixel-centred values
        (1, 2),    # linear triangles, two per pixel
        (1, 4),    # bilinear quadrilateral
        (2, 3),    # two nodal sub-points (e.g. staggered values)
        (4, 4),    # biquadratic quadrilateral, reduced quadrature
        (4, 9)],   # biquadratic quadrilateral, full quadrature
    3: [(1, 1),    # finite differences
        (1, 5),    # linear tetrahedra, five per voxel
        (1, 8),    # trilinear hexahedron
        (8, 27)],  # triquadratic hexahedron
}

# value shape of the nodal field: scalar, vector, second-order tensor
VALUE_SHAPES = {2: [(), (2,), (3,), (2, 2)], 3: [(), (3,), (3, 3)]}

# operator outputs: interpolation or Laplacian, gradient, Hessian
NB_OUTPUTS = {2: [1, 2, 4], 3: [1, 3, 9]}

# (offset per axis, stencil extent per axis): finite-element 2^d stencil
# reading the pixel and its upper neighbours, centred 3^d stencil
STENCILS = {"fe": (0, 2), "centred": (-1, 3)}

CASES = [(dim, nb_nodes, nb_quad, value_shape, nb_out, stencil)
         for dim in (2, 3)
         for nb_nodes, nb_quad in ELEMENTS[dim]
         for value_shape in VALUE_SHAPES[dim]
         for nb_out in NB_OUTPUTS[dim]
         for stencil in STENCILS]


def _case_id(case):
    dim, nb_nodes, nb_quad, value_shape, nb_out, stencil = case
    value = "x".join(str(v) for v in value_shape) or "scalar"
    return f"{dim}d-n{nb_nodes}-q{nb_quad}-{value}-out{nb_out}-{stencil}"


def _fields(device, dim, nb_nodes, nb_quad, value_shape, nb_out, dtype, grid=None):
    """Periodic collection with one ghost layer, nodal and quadrature field."""
    device_obj = create_device(device)
    kwargs = {"device": device_obj} if device_obj else {}
    grid = GRID[dim] if grid is None else grid
    fc = muGrid.GlobalFieldCollection(list(grid), nb_ghosts_left=[1] * dim,
                                      nb_ghosts_right=[1] * dim, **kwargs)
    fc.set_nb_sub_pts("nodal_points", nb_nodes)
    fc.set_nb_sub_pts("quad_points", nb_quad)
    nodal = fc.real_field("nodal", value_shape, "nodal_points", dtype=dtype)
    quad = fc.real_field("quad", (*value_shape, nb_out), "quad_points", dtype=dtype)
    return nodal, quad


def _set_periodic(field, values, dim, device):
    """Interior values and their periodic images in the ghost layers."""
    pad = [(0, 0)] * (values.ndim - dim) + [(1, 1)] * dim
    padded = np.pad(values, pad, mode="wrap").astype(field.sg.dtype)
    field.sg[...] = cp.asarray(padded) if device == "gpu" else padded


def _get(field, device):
    return cp.asnumpy(field.s) if device == "gpu" else np.array(field.s)


def _shift(a, shift, dim):
    """a(n + shift) on the periodic grid (last dim axes)."""
    return np.roll(a, [-s for s in shift], axis=tuple(range(-dim, 0)))


def _reference_apply(stencil, offset, x, value_shape, nb_out, nb_quad, dim):
    nb_nodes = stencil.shape[2]
    grid = x.shape[-dim:]
    xs = x.reshape((-1, nb_nodes, *grid))                        # [v, i, grid]
    y = np.zeros((xs.shape[0], nb_out, nb_quad, *grid))
    for s in np.ndindex(stencil.shape[3:]):
        shifted = _shift(xs, np.add(offset, s), dim)
        y += np.einsum("kqi,vi...->vkq...", stencil[(Ellipsis, *s)], shifted)
    return y.reshape((*value_shape, nb_out, nb_quad, *grid))


def _reference_transpose(stencil, offset, y, weights, value_shape, dim):
    nb_out, nb_quad, nb_nodes = stencil.shape[:3]
    grid = y.shape[-dim:]
    ys = y.reshape((-1, nb_out, nb_quad, *grid))                 # [v, k, q, grid]
    x = np.zeros((ys.shape[0], nb_nodes, *grid))
    for s in np.ndindex(stencil.shape[3:]):
        shifted = _shift(ys, -np.add(offset, s), dim)
        x += np.einsum("kqi,q,vkq...->vi...", stencil[(Ellipsis, *s)], weights, shifted)
    return x.reshape((*value_shape, nb_nodes, *grid))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_apply_and_transpose(case, device, dtype):
    _check_apply_and_transpose(case, device, dtype)


# Rows of 301 pixels with 64 and 72 values per quadrature pixel: the host
# kernels cut such a row into three blocks of unequal length (101, 101, 99).
LONG_ROW_CASES = [((301, 3), (2, 1, 4, (2, 2), 4, "fe")),
                  ((301, 3), (2, 1, 4, (2, 2), 4, "centred")),
                  ((301, 3, 3), (3, 1, 8, (3,), 3, "fe")),
                  ((301, 3, 3), (3, 1, 8, (3,), 3, "centred"))]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("grid, case", LONG_ROW_CASES,
                         ids=[_case_id(case) for _, case in LONG_ROW_CASES])
def test_apply_and_transpose_on_long_rows(grid, case, device, dtype):
    """Rows that the host kernels sweep in several blocks."""
    _check_apply_and_transpose(case, device, dtype, grid)


def _check_apply_and_transpose(case, device, dtype, grid=None):
    skip_if_gpu_unavailable(device)
    dim, nb_nodes, nb_quad, value_shape, nb_out, stencil_name = case
    offset_1d, extent = STENCILS[stencil_name]
    offset = [offset_1d] * dim
    rng = np.random.default_rng(zlib.crc32(_case_id(case).encode()))
    stencil = rng.standard_normal((nb_out, nb_quad, nb_nodes, *[extent] * dim))
    op = GenericLinearOperator(offset, stencil)
    nodal, quad = _fields(device, dim, nb_nodes, nb_quad, value_shape, nb_out, dtype,
                          grid)
    rtol = 1e-5 if dtype == np.float32 else 1e-12

    # apply
    x = rng.standard_normal(nodal.s.shape)
    _set_periodic(nodal, x, dim, device)
    op.apply(nodal_field=nodal, quadrature_point_field=quad)
    expected = _reference_apply(stencil, offset, x.astype(dtype).astype(float),
                                value_shape, nb_out, nb_quad, dim)
    np.testing.assert_allclose(_get(quad, device), expected, rtol=rtol,
                               atol=rtol * np.abs(expected).max())

    # transpose, without and with quadrature weights
    y = rng.standard_normal(quad.s.shape)
    weights = rng.uniform(0.5, 1.5, nb_quad)
    for w in (None, weights):
        _set_periodic(quad, y, dim, device)
        nodal.s[...] = 0
        op.transpose(quadrature_point_field=quad, nodal_field=nodal,
                     weights=None if w is None else list(w))
        expected = _reference_transpose(stencil, offset, y.astype(dtype).astype(float),
                                        np.ones(nb_quad) if w is None else w,
                                        value_shape, dim)
        np.testing.assert_allclose(_get(nodal, device), expected, rtol=rtol,
                                   atol=rtol * np.abs(expected).max())
