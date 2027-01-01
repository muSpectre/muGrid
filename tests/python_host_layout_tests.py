"""
The memory layout of fields: structure of arrays, in every memory space.

Each entry of a field (one component on one sub-point) is a block of all
buffer pixels of its own. The blocks follow each other with the sub-points
fastest and the component indices after them, last index fastest. Within a
block the pixels are ordered with their first index fastest. The array views
of a field (``.s``, ``.sg``, ...) index (components, sub-point, pixels); the
layout is in their strides.

Host fields were arrays of structures before, and the layout was a choice of
the decomposition for a while; neither is left. These tests run serially
and, with the ``comm`` fixture, on however many ranks the test process has.
"""

import numpy as np
import pytest

import muGrid


def _decomposition(comm, nb_grid_pts, nb_sub_pts=None):
    dim = len(nb_grid_pts)
    # Slabs along the last axis, which every rank count divides here
    return muGrid.CartesianDecomposition(
        comm, nb_grid_pts, [1] * (dim - 1) + [comm.size], (1,) * dim,
        (1,) * dim, nb_sub_pts=nb_sub_pts or {})


@pytest.mark.parametrize("nb_grid_pts", [(6, 8), (5, 4, 8)])
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex128])
def test_fields_are_structures_of_arrays(comm, nb_grid_pts, dtype):
    nb_grid_pts = list(nb_grid_pts[:-1]) + [nb_grid_pts[-1] * comm.size]
    dim = len(nb_grid_pts)
    nb_sub_pts = 2
    decomposition = _decomposition(comm, nb_grid_pts, {"quad": nb_sub_pts})
    make = (decomposition.complex_field if dtype == np.complex128
            else decomposition.real_field)
    kwargs = {} if dtype == np.complex128 else {"dtype": dtype}
    field = make("u", (2, 3), "quad", **kwargs)
    view = field.sg
    assert view.shape[:3] == (2, 3, nb_sub_pts)
    item = view.itemsize
    pixels = view.shape[3:]
    nb_buffer_pixels = int(np.prod(pixels))

    # The blocks: sub-points fastest, then the last component index
    assert view.strides[2] == nb_buffer_pixels * item
    assert view.strides[1] == nb_sub_pts * nb_buffer_pixels * item
    assert view.strides[0] == 3 * nb_sub_pts * nb_buffer_pixels * item
    # The pixels of a block: last index fastest, nothing in between
    expected = item
    for axis in reversed(range(dim)):
        assert view.strides[3 + axis] == expected
        expected *= pixels[axis]
    assert view[0, 0, 0].flags.c_contiguous
    # ... so the whole buffer is one C-ordered array, with its ghosts
    assert view.flags.c_contiguous
    assert field.pg.flags.c_contiguous
    assert np.shares_memory(field.pg, view)
    # Without the ghosts the views are strided, unless there are none
    has_ghosts = field.s.shape != view.shape
    assert field.s.flags.c_contiguous != has_ghosts
    assert field.p.flags.c_contiguous != has_ghosts

    # One buffer, without gaps: the entries follow each other
    def address(array):
        return array.__array_interface__["data"][0]

    base = address(view)
    block = 0
    for a in range(2):
        for b in range(3):
            for s in range(nb_sub_pts):
                assert address(view[a, b, s]) == (
                    base + block * nb_buffer_pixels * item)
                block += 1
    assert field._cpp.nb_buffer_entries * 6 * item == (
        block * nb_buffer_pixels * item)


def test_pixel_layout_counts_the_sub_points_fastest(comm):
    decomposition = _decomposition(comm, [6, 4 * comm.size], {"quad": 2})
    field = decomposition.real_field("u", (3, 1), "quad")
    field.sg[...] = np.random.default_rng(1).standard_normal(field.sg.shape)
    assert np.shares_memory(field.pg, field.sg)
    for s in range(2):
        np.testing.assert_array_equal(field.pg[:, s], field.sg[:, 0, s])
    # Several last components on several sub-points: the same rule,
    # j = c * S + s, with and without ghosts
    tensor = decomposition.real_field("t", (2, 3), "quad")
    tensor.sg[...] = np.random.default_rng(2).standard_normal(tensor.sg.shape)
    assert tensor.pg.shape == (2, 6) + tensor.sg.shape[3:]
    assert tensor.p.shape == (2, 6) + tensor.s.shape[3:]
    assert np.shares_memory(tensor.pg, tensor.sg)
    assert np.shares_memory(tensor.p, tensor.sg)
    for c in range(3):
        for s in range(2):
            np.testing.assert_array_equal(
                tensor.pg[:, c * 2 + s], tensor.sg[:, c, s])
            np.testing.assert_array_equal(
                tensor.p[:, c * 2 + s], tensor.s[:, c, s])
    # The pixel view is the sub-point view with two axes merged
    np.testing.assert_array_equal(
        tensor.pg, tensor.sg.reshape(tensor.pg.shape))
    # Writes through the pixel view land in the field
    tensor.p[1, 5] = 7.0
    assert np.all(tensor.s[1, 2, 1] == 7.0)


def test_there_is_no_choice_of_layout(comm):
    assert not hasattr(muGrid, "StorageOrder")
    with pytest.raises(TypeError):
        muGrid.CartesianDecomposition(
            comm, [4, 4 * comm.size], [1, comm.size], (1, 1), (1, 1),
            storage_order="soa")
    with pytest.raises(TypeError):
        muGrid.GlobalFieldCollection([4, 4], storage_order="soa")
    with pytest.raises(TypeError):
        muGrid.FFTEngine([4, 4], comm, storage_order="soa")
    decomposition = _decomposition(comm, [4, 4 * comm.size])
    field = decomposition.real_field("u", (2,))
    assert not hasattr(field._cpp, "storage_order")
    assert not hasattr(decomposition.collection._cpp, "storage_order")


def test_fourier_fields_have_the_layout_too(comm):
    engine = muGrid.FFTEngine([6, 4 * comm.size], comm)
    field = engine.fourier_space_field("u_hat", (2,))
    view = field.s
    nb_modes = int(np.prod(view.shape[2:]))
    if nb_modes == 0:
        return
    assert view.strides[0] == nb_modes * view.itemsize
    assert view.strides[-1] == view.itemsize
    # No ghosts in Fourier space: the array is C-ordered as a whole, with
    # the half-complex axis last, as the output of numpy.fft.rfftn
    assert view.flags.c_contiguous
    assert engine.nb_fourier_grid_pts[-1] == engine.nb_domain_grid_pts[-1] // 2 + 1


def test_stiffness_operator_refuses_first_axis_fastest_pixels():
    """A collection made directly can be given pixel strides. The kernels
    would read fields with the first axis fastest at the wrong pixels."""

    def collection(strides):
        return muGrid.GlobalFieldCollection(
            [5, 4], [7, 6], [-1, -1], strides, {}, [1, 1], [1, 1])

    operator = muGrid.IsotropicStiffnessOperator2D((1.0, 1.0))
    macro = [0.0] * 4
    good, bad = collection([6, 1]), collection([1, 7])
    fields = {name: (fc.real_field("u", (2,)), fc.real_field("f", (2,)),
                     fc.real_field("g_shear"), fc.real_field("g_vol"))
              for name, fc in (("good", good), ("bad", bad))}
    u, f, g_shear, g_vol = fields["good"]
    operator.apply_uniform(u, 1.0, 1.0, f)
    operator.compute_sensitivity(u, macro, u, macro, g_shear, g_vol)
    u, f, g_shear, g_vol = fields["bad"]
    with pytest.raises(RuntimeError, match="last axis fastest"):
        operator.apply_uniform(u, 1.0, 1.0, f)
    with pytest.raises(RuntimeError, match="last axis fastest"):
        operator.compute_sensitivity(u, macro, u, macro, g_shear, g_vol)
