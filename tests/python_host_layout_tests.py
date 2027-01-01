"""
The two host layouts: array of structures and structure of arrays.

A decomposition can keep the components of a pixel next to each other in
host memory (array of structures, the default) or each component as a block
of its own (structure of arrays, the order device memory always has). The
layout changes no result: the array views of a field have the same shape and
content, and the halo exchange, the stiffness operator and the reductions
give the same answer. These tests compare the two on the same data. They run
serially and, with the ``comm`` fixture, on however many ranks the test
process has.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

import muGrid
from muGrid import linalg
from muGrid.Parallel import _MPI_LAUNCHER_SIZE_VARS

LAYOUTS = ("aos", "soa")
ORDER = {"aos": muGrid.StorageOrder.ArrayOfStructures,
         "soa": muGrid.StorageOrder.StructureOfArrays}
EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir,
                        "examples")


def _decomposition(comm, nb_grid_pts, layout, nb_sub_pts=None):
    dim = len(nb_grid_pts)
    # Slabs along the last axis, which every rank count divides here
    return muGrid.CartesianDecomposition(
        comm, nb_grid_pts, [1] * (dim - 1) + [comm.size], (1,) * dim,
        (1,) * dim, nb_sub_pts=nb_sub_pts or {}, storage_order=layout)


def _fill(decomposition, field, seed):
    """Values that depend on the global position and the component only, so
    that they are the same whatever the layout and the rank count"""
    coords = decomposition.coords
    values = np.zeros(field.s.shape)
    for index in np.ndindex(*field.s.shape[:-len(coords)]):
        phase = seed + 0.37 * sum((1 + i) * k for i, k in enumerate(index))
        values[index] = sum(
            np.sin(2 * np.pi * (1 + axis) * x + phase + axis)
            for axis, x in enumerate(coords))
    field.s[...] = values


# -- the decomposition ----------------------------------------------------- #


@pytest.mark.parametrize("given, order", [
    (None, "aos"), ("aos", "aos"), ("soa", "soa"), ("SoA", "soa"),
    (muGrid.StorageOrder.ArrayOfStructures, "aos"),
    (muGrid.StorageOrder.StructureOfArrays, "soa")])
def test_decomposition_takes_the_host_layout(comm, given, order):
    kwargs = {} if given is None else {"storage_order": given}
    decomposition = muGrid.CartesianDecomposition(
        comm, [4, 2 * comm.size + 2], [1, comm.size], (1, 1), (1, 1),
        **kwargs)
    field = decomposition.real_field("u", (2,))
    assert field._cpp.storage_order == ORDER[order]
    assert decomposition.collection._cpp.storage_order == ORDER[order]


def test_unknown_host_layout_is_refused(comm):
    with pytest.raises(ValueError, match="'aos' or 'soa'"):
        muGrid.CartesianDecomposition(
            comm, [4, 4], [1, 1], (1, 1), (1, 1), storage_order="rows")


@pytest.mark.parametrize("nb_grid_pts", [(6, 8), (5, 4, 8)])
def test_views_have_the_same_shape_and_the_layout_is_in_the_strides(
        comm, nb_grid_pts):
    nb_grid_pts = list(nb_grid_pts[:-1]) + [nb_grid_pts[-1] * comm.size]
    dim = len(nb_grid_pts)
    fields = {}
    for layout in LAYOUTS:
        decomposition = _decomposition(comm, nb_grid_pts, layout)
        fields[layout] = (decomposition,
                          decomposition.real_field("u", (dim,)))
    aos, soa = (fields[layout][1] for layout in LAYOUTS)
    assert aos.s.shape == soa.s.shape
    assert aos.sg.shape == soa.sg.shape
    item = aos.sg.itemsize
    nb_buffer_pixels = int(np.prod(aos.sg.shape[2:]))
    # Component, then the first grid axis
    assert aos.sg.strides[0] == item and aos.sg.strides[2] == dim * item
    assert soa.sg.strides[0] == nb_buffer_pixels * item
    assert soa.sg.strides[2] == item
    # The pixels are ordered alike: first axis fastest
    assert aos.sg.strides[3] == dim * aos.sg.shape[2] * item
    assert soa.sg.strides[3] == soa.sg.shape[2] * item


# -- the halo exchange ----------------------------------------------------- #


@pytest.mark.parametrize("nb_grid_pts", [(6, 8), (5, 4, 8)])
def test_ghosts_are_filled_alike(comm, nb_grid_pts):
    nb_grid_pts = list(nb_grid_pts[:-1]) + [nb_grid_pts[-1] * comm.size]
    dim = len(nb_grid_pts)
    filled = {}
    for layout in LAYOUTS:
        decomposition = _decomposition(comm, nb_grid_pts, layout,
                                       {"quad": 2})
        nodal = decomposition.real_field("u", (dim,))
        quad = decomposition.real_field("q", (dim, dim), "quad")
        for seed, field in enumerate((nodal, quad)):
            field.sg[...] = -7.0
            _fill(decomposition, field, seed)
            decomposition.communicate_ghosts(field)
        filled[layout] = (np.array(nodal.sg), np.array(quad.sg))
    for aos, soa in zip(filled["aos"], filled["soa"]):
        np.testing.assert_array_equal(aos, soa)
        assert (aos != -7.0).all()


@pytest.mark.parametrize("nb_grid_pts", [(6, 8), (5, 4, 8)])
def test_ghosts_are_reduced_alike(comm, nb_grid_pts):
    nb_grid_pts = list(nb_grid_pts[:-1]) + [nb_grid_pts[-1] * comm.size]
    dim = len(nb_grid_pts)
    reduced = {}
    for layout in LAYOUTS:
        decomposition = _decomposition(comm, nb_grid_pts, layout)
        field = decomposition.real_field("u", (dim,))
        field.sg[...] = 0.25
        _fill(decomposition, field, 3)
        decomposition.reduce_ghosts(field)
        reduced[layout] = np.array(field.s)
    np.testing.assert_array_equal(reduced["aos"], reduced["soa"])


# -- the stiffness operator ------------------------------------------------ #


def _stiffness(comm, nb_grid_pts, layout, element, dtype):
    dim = len(nb_grid_pts)
    decomposition = _decomposition(comm, nb_grid_pts, layout)
    fields = {name: decomposition.real_field(name, components, dtype=dtype)
              for name, components in (
                  ("u", (dim,)), ("v", (dim,)), ("f", (dim,)), ("lam", ()),
                  ("mu", ()), ("g_shear", ()), ("g_vol", ()))}
    _fill(decomposition, fields["u"], 0)
    _fill(decomposition, fields["v"], 5)
    for seed, name in ((1, "lam"), (2, "mu")):
        _fill(decomposition, fields[name], seed)
        fields[name].s[...] += 4.0  # positive moduli
    for name in ("u", "v", "lam", "mu"):
        decomposition.communicate_ghosts(fields[name])
    operator_class = (muGrid.IsotropicStiffnessOperator2D if dim == 2
                      else muGrid.IsotropicStiffnessOperator3D)
    operator = operator_class(tuple(0.5 + 0.25 * axis for axis in range(dim)),
                              getattr(muGrid.FEMElement, element))
    return decomposition, operator, fields


STIFFNESS_CASES = [
    (grid, element, dtype)
    for grid in ((7, 8), (6, 5, 8))
    for element in ("q1", "p1")
    for dtype in (np.float64, np.float32)]


@pytest.mark.parametrize("nb_grid_pts, element, dtype", STIFFNESS_CASES)
def test_stiffness_operator_gives_the_same_in_both_layouts(
        comm, nb_grid_pts, element, dtype):
    """The kernels are the same code but for the address of a value, so the
    results agree to rounding"""
    nb_grid_pts = list(nb_grid_pts[:-1]) + [nb_grid_pts[-1] * comm.size]
    dim = len(nb_grid_pts)
    macro = [0.01 * (1 + i) for i in range(dim * dim)]
    results = {}
    for layout in LAYOUTS:
        decomposition, op, x = _stiffness(comm, nb_grid_pts, layout, element,
                                          dtype)
        out = {}
        op.apply(x["u"], x["lam"], x["mu"], x["f"])
        out["apply"] = np.array(x["f"].s)
        op.apply_increment(x["u"], x["lam"], x["mu"], 0.5, x["f"])
        out["apply_increment"] = np.array(x["f"].s)
        op.apply_uniform(x["u"], 1.5, 0.75, x["f"])
        out["apply_uniform"] = np.array(x["f"].s)
        op.apply_uniform_increment(x["u"], 1.5, 0.75, -0.25, x["f"])
        out["apply_uniform_increment"] = np.array(x["f"].s)
        op.apply_macro_rhs(x["lam"], x["mu"], macro, x["f"])
        out["apply_macro_rhs"] = np.array(x["f"].s)
        op.assemble_diagonal(x["lam"], x["mu"], x["f"])
        out["assemble_diagonal"] = np.array(x["f"].s)
        out["average_stress"] = np.array(
            [comm.sum(value) for value in
             op.average_stress(x["u"], x["lam"], x["mu"], macro)])
        op.compute_sensitivity(x["u"], macro, x["v"], macro, x["g_shear"],
                               x["g_vol"])
        out["sensitivity_shear"] = np.array(x["g_shear"].s)
        out["sensitivity_vol"] = np.array(x["g_vol"].s)
        results[layout] = out
    for name, aos in results["aos"].items():
        assert np.abs(aos).max() > 0, name
        # Not bit for bit: the two kernels are vectorized differently, so
        # the compiler may contract other products and sums of a node's force
        eps = np.finfo(dtype).eps
        np.testing.assert_allclose(
            results["soa"][name], aos, rtol=0, err_msg=name,
            atol=(1e-5 if name == "average_stress" else 64 * eps)
            * np.abs(aos).max())


@pytest.mark.parametrize("nb_grid_pts", [(6, 4), (6, 5, 4)])
def test_stiffness_operator_refuses_mixed_layouts(comm, nb_grid_pts):
    """Nodal fields in different layouts: a field in one layout read with
    the strides of the other would be wrong, not slow"""
    nb_grid_pts = list(nb_grid_pts[:-1]) + [nb_grid_pts[-1] * comm.size]
    dim = len(nb_grid_pts)
    aos, soa = (_decomposition(comm, nb_grid_pts, layout)
                for layout in LAYOUTS)
    u = aos.real_field("u", (dim,))
    v = soa.real_field("v", (dim,))
    f = soa.real_field("f", (dim,))
    g_shear, g_vol = aos.real_field("g_shear"), aos.real_field("g_vol")
    operator = (muGrid.IsotropicStiffnessOperator2D((1.0, 1.0)) if dim == 2
                else muGrid.IsotropicStiffnessOperator3D((1.0, 1.0, 1.0)))
    macro = [0.0] * (dim * dim)
    for call in (lambda: operator.apply_uniform(u, 1.0, 1.0, f),
                 lambda: operator.apply_uniform(f, 1.0, 1.0, u),
                 lambda: operator.compute_sensitivity(u, macro, v, macro,
                                                      g_shear, g_vol),
                 lambda: operator.compute_sensitivity(v, macro, u, macro,
                                                      g_shear, g_vol)):
        with pytest.raises(RuntimeError, match="same memory layout"):
            call()


@pytest.mark.parametrize("dof_order", LAYOUTS)
def test_stiffness_operator_refuses_last_axis_fastest_pixels(dof_order):
    """A collection made directly, without a decomposition, stores the
    pixels with the last axis fastest when that is asked for or, in
    structure-of-arrays order, when nothing is asked for. The kernels would
    read such fields at the wrong pixels."""
    AoS, SoA = (ORDER[layout] for layout in LAYOUTS)

    def collection(pixels):
        return muGrid.GlobalFieldCollection(
            [5, 4], [], [], pixels, {}, ORDER[dof_order], [1, 1], [1, 1])

    operator = muGrid.IsotropicStiffnessOperator2D((1.0, 1.0))
    macro = [0.0] * 4
    good, bad = collection(AoS), collection(SoA)
    fields = {name: (fc.real_field("u", (2,)), fc.real_field("f", (2,)),
                     fc.real_field("g_shear"), fc.real_field("g_vol"))
              for name, fc in (("good", good), ("bad", bad))}
    u, f, g_shear, g_vol = fields["good"]
    operator.apply_uniform(u, 1.0, 1.0, f)
    operator.compute_sensitivity(u, macro, u, macro, g_shear, g_vol)
    u, f, g_shear, g_vol = fields["bad"]
    with pytest.raises(RuntimeError, match="first axis fastest"):
        operator.apply_uniform(u, 1.0, 1.0, f)
    with pytest.raises(RuntimeError, match="first axis fastest"):
        operator.compute_sensitivity(u, macro, u, macro, g_shear, g_vol)
    # The default of a bare structure-of-arrays collection
    if dof_order == "soa":
        default = muGrid.GlobalFieldCollection(
            [5, 4], sub_pts={}, storage_order=SoA, nb_ghosts_left=[1, 1],
            nb_ghosts_right=[1, 1])
        with pytest.raises(RuntimeError, match="first axis fastest"):
            operator.apply_uniform(default.real_field("u", (2,)), 1.0, 1.0,
                                   default.real_field("f", (2,)))


# -- the reductions -------------------------------------------------------- #


@pytest.mark.parametrize("nb_grid_pts", [(6, 8), (5, 4, 8)])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reductions_give_the_same_in_both_layouts(comm, nb_grid_pts, dtype):
    nb_grid_pts = list(nb_grid_pts[:-1]) + [nb_grid_pts[-1] * comm.size]
    dim = len(nb_grid_pts)
    results = {}
    for layout in LAYOUTS:
        decomposition = _decomposition(comm, nb_grid_pts, layout)
        r, u, w = (decomposition.real_field(name, (dim,), dtype=dtype)
                   for name in "ruw")
        for seed, field in enumerate((r, u, w)):
            # Ghosts hold other, large values: an interior reduction that
            # read one of them would be far off
            field.sg[...] = 1e6
            _fill(decomposition, field, seed)
        out = {
            "vecdot": comm.sum(linalg.vecdot(r, u)),
            "norm_sq": comm.sum(linalg.norm_sq(r)),
            "norm_inf": comm.max(linalg.norm_inf(w)),
            "pipelined_cg_dots": [comm.sum(value) for value in
                                  linalg.pipelined_cg_dots(r, u, w)],
        }
        out["axpy_norm_sq"] = comm.sum(linalg.axpy_norm_sq(0.5, u, w))
        out["after_axpy"] = np.array(w.s)
        linalg.axpby(2.0, r, -1.0, u)
        linalg.scal(0.5, u)
        out["after_axpby_scal"] = np.array(u.s)
        results[layout] = out
    for name, aos in results["aos"].items():
        if name.startswith("after_"):
            np.testing.assert_array_equal(results["soa"][name], aos)
        else:
            # The same values summed in another order
            np.testing.assert_allclose(results["soa"][name], aos, rtol=1e-5,
                                       err_msg=name)
    # ... and right, not only alike: against NumPy on the interior
    for layout in LAYOUTS:
        decomposition = _decomposition(comm, nb_grid_pts, layout)
        r, u = (decomposition.real_field(name, (dim,)) for name in "ru")
        for seed, field in enumerate((r, u)):
            field.sg[...] = 1e6
            _fill(decomposition, field, seed)
        np.testing.assert_allclose(
            comm.sum(linalg.vecdot(r, u)),
            comm.sum(float((np.array(r.s) * np.array(u.s)).sum())))
        np.testing.assert_allclose(
            comm.max(linalg.norm_inf(r)),
            comm.max(float(np.abs(np.array(r.s)).max())))


# -- a whole solve --------------------------------------------------------- #


subprocess_ok = pytest.mark.skipif(
    any(var in os.environ for var in _MPI_LAUNCHER_SIZE_VARS),
    reason="a child process would join the MPI launcher's job",
)


@subprocess_ok
@pytest.mark.parametrize("nb_grid_pts, options", [
    ("12,12", ["-k", "fused", "-P", "none"]),
    ("8,8,8", ["-k", "fused", "-P", "none"]),
    # With the FFT engine as the decomposition
    ("12,12", ["-k", "fused", "-P", "reference"]),
    ("8,8,8", ["-k", "fused", "-P", "reference"]),
    ("8,8,8", ["-k", "fused", "-P", "reference", "--precision", "single"]),
    ("12,12", ["-k", "fused", "-P", "green-jacobi"]),
    ("8,8,8", ["-k", "fused", "-P", "heterogeneous-multigrid"]),
    ("64,64", ["-k", "fused", "-P", "multigrid"]),
    # Gradient, stress and divergence as separate operators
    ("12,12", ["-k", "generic", "-P", "none"]),
    ("8,8,8", ["-k", "generic", "-P", "reference"])])
def test_homogenization_gives_the_same_in_both_layouts(tmp_path, nb_grid_pts,
                                                       options):
    """The whole solve: operators, preconditioners, transforms, reductions"""
    pytest.importorskip("muTimer")
    results = {}
    for layout in LAYOUTS:
        out_path = str(tmp_path / f"{layout}.json")
        out = subprocess.run(
            [sys.executable, os.path.join(EXAMPLES, "homogenization.py"),
             "-n", nb_grid_pts, "-d", "cpu", "-i", "600", *options,
             "--host-layout", layout, "--json-out", out_path],
            capture_output=True, text=True, timeout=600,
            env=dict(os.environ), cwd=str(tmp_path))
        assert out.returncode == 0, out.stderr[-2000:]
        with open(out_path) as fh:
            results[layout] = json.load(fh)
        # What the example reports is how its fields are laid out
        assert results[layout]["config"]["host_layout"] == layout
        assert results[layout]["results"]["converged"]
    # Two solves to a tolerance, with reductions summed in another order
    single = "single" in options
    np.testing.assert_allclose(results["soa"]["results"]["C_eff"],
                               results["aos"]["results"]["C_eff"],
                               rtol=1e-3 if single else 1e-5, atol=1e-7)
