"""
The operators besides the stiffness operator in the two host layouts.

A decomposition or an FFT engine can keep the components of a pixel next to
each other in host memory (array of structures, the default) or each
component as a block of its own (structure of arrays). Every operator takes
fields in either layout and gives the same result; these tests run each one on
the same data in both and compare the array views. They run serially and,
with the ``comm`` fixture, on however many ranks the test process has.
"""

import os

import numpy as np
import pytest

import muGrid

LAYOUTS = ("aos", "soa")
GRIDS = [(6, 4), (5, 4, 3)]


def _last_axis_slabs(comm, nb_grid_pts):
    """The grid with its last axis scaled so that every rank gets the same
    number of planes"""
    return list(nb_grid_pts[:-1]) + [nb_grid_pts[-1] * comm.size]


def _decomposition(comm, nb_grid_pts, layout, nb_sub_pts=None):
    dim = len(nb_grid_pts)
    return muGrid.CartesianDecomposition(
        comm, nb_grid_pts, [1] * (dim - 1) + [comm.size], (1,) * dim,
        (1,) * dim, nb_sub_pts=nb_sub_pts or {}, storage_order=layout)


def _fill(decomposition, field, seed):
    """Values that depend on the global position, the component and the
    sub-point only: the same whatever the layout and the rank count"""
    coords = decomposition.coords
    values = np.zeros(field.s.shape)
    for index in np.ndindex(*field.s.shape[:-len(coords)]):
        phase = seed + 0.37 * sum((1 + i) * k for i, k in enumerate(index))
        values[index] = sum(
            np.sin(2 * np.pi * (1 + axis) * x + phase + axis)
            for axis, x in enumerate(coords))
    field.s[...] = values
    decomposition.communicate_ghosts(field)


def _assert_same(results, dtype=np.float64):
    """`results[layout][name]`: equal to rounding. (Not bit for bit: the
    compiler may contract products and sums differently where the strides
    differ.)"""
    assert results["aos"].keys() == results["soa"].keys()
    for name, aos in results["aos"].items():
        assert np.abs(aos).max() > 0, name
        np.testing.assert_allclose(
            results["soa"][name], aos, rtol=0, err_msg=name,
            atol=64 * np.finfo(dtype).eps * np.abs(aos).max())


def _order(field):
    return {muGrid.StorageOrder.ArrayOfStructures: "aos",
            muGrid.StorageOrder.StructureOfArrays: "soa"}[
        field._cpp.storage_order]


# -- stencils -------------------------------------------------------------- #


@pytest.mark.parametrize("nb_grid_pts", GRIDS)
@pytest.mark.parametrize("nb_components", [1, 2])
def test_generic_operator(comm, nb_grid_pts, nb_components):
    """Several operators, several quadrature points, several components: the
    quadrature field has (component, operator) components on nb_quad
    sub-points, which is where the layouts differ most"""
    nb_grid_pts = _last_axis_slabs(comm, nb_grid_pts)
    dim = len(nb_grid_pts)
    nb_operators, nb_quad = 2, 3
    rng = np.random.default_rng(7)
    stencil = rng.standard_normal((nb_operators, nb_quad) + (2,) * dim)
    operator = muGrid.GenericLinearOperator([0] * dim, stencil)
    results = {}
    for layout in LAYOUTS:
        decomposition = _decomposition(comm, nb_grid_pts, layout,
                                       {"quad": nb_quad})
        nodal = decomposition.real_field("nodal", (nb_components,))
        quad = decomposition.real_field(
            "quad", (nb_components, nb_operators), "quad")
        back = decomposition.real_field("back", (nb_components,))
        assert _order(quad) == layout
        _fill(decomposition, nodal, 1)
        operator.apply(nodal, quad)
        decomposition.communicate_ghosts(quad)
        operator.transpose(quad, back)
        results[layout] = {"apply": np.array(quad.s),
                           "transpose": np.array(back.s)}
    _assert_same(results)


@pytest.mark.parametrize("nb_grid_pts", GRIDS)
@pytest.mark.parametrize("element", ["q1", "p1"])
@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_fem_gradient_operator(comm, nb_grid_pts, element, vector, dtype):
    """The gradient of a vector field has (component, direction) components
    on the quadrature points of the element"""
    nb_grid_pts = _last_axis_slabs(comm, nb_grid_pts)
    dim = len(nb_grid_pts)
    nb_components = dim if vector else 1
    operator = muGrid.FEMGradientOperator(
        dim, [0.5 + 0.25 * axis for axis in range(dim)],
        getattr(muGrid.FEMElement, element), dtype=dtype)
    results = {}
    for layout in LAYOUTS:
        decomposition = _decomposition(comm, nb_grid_pts, layout,
                                       {"quad": operator.nb_quad_pts})

        def field(name, components, sub_pt="pixel"):
            if dtype == np.float64:
                return decomposition.real_field(name, components, sub_pt)
            return muGrid.wrap_field(
                decomposition.collection._cpp.register_real32_field(
                    name, components, sub_pt))

        nodal = field("nodal", (nb_components,))
        gradient = field("gradient", (nb_components, dim), "quad")
        divergence = field("divergence", (nb_components,))
        _fill(decomposition, nodal, 2)
        operator.apply(nodal, gradient)
        decomposition.communicate_ghosts(gradient)
        operator.transpose(gradient, divergence)
        results[layout] = {"gradient": np.array(gradient.s),
                           "divergence": np.array(divergence.s)}
        # The derivative along the first axis of a field that is linear in
        # it, away from the periodic jump: right in itself, not only alike
        if layout == "soa" and not vector and comm.size == 1:
            nodal.s[...] = decomposition.icoords[0]
            decomposition.communicate_ghosts(nodal)
            operator.apply(nodal, gradient)
            np.testing.assert_allclose(
                gradient.s[0, 0, :, :-1], 1 / 0.5, rtol=1e-5)
            assert np.abs(gradient.s[0, 1, :, :-1]).max() < 1e-5
    _assert_same(results, dtype)


@pytest.mark.parametrize("nb_grid_pts", GRIDS)
def test_laplace_operator(comm, nb_grid_pts):
    """One value per pixel: the layouts coincide, and the operator must not
    refuse the one it was not written for"""
    nb_grid_pts = _last_axis_slabs(comm, nb_grid_pts)
    operator = muGrid.LaplaceOperator(len(nb_grid_pts), 1.5)
    results = {}
    for layout in LAYOUTS:
        decomposition = _decomposition(comm, nb_grid_pts, layout)
        u, lap = decomposition.real_field("u"), decomposition.real_field("l")
        _fill(decomposition, u, 3)
        operator.apply(u, lap)
        results[layout] = {"laplace": np.array(lap.s)}
    _assert_same(results)


@pytest.mark.parametrize("nb_grid_pts", GRIDS)
@pytest.mark.parametrize("element", ["q1", "p1"])
def test_nodal_moment_operator(comm, nb_grid_pts, element):
    nb_grid_pts = _last_axis_slabs(comm, nb_grid_pts)
    dim = len(nb_grid_pts)
    operator = (muGrid.NodalMomentOperator2D if dim == 2
                else muGrid.NodalMomentOperator3D)(
        [0.5 + 0.25 * axis for axis in range(dim)],
        getattr(muGrid.FEMElement, element))
    results = {}
    for layout in LAYOUTS:
        decomposition = _decomposition(comm, nb_grid_pts, layout)
        rho = decomposition.real_field("rho")
        moments = decomposition.real_field("moments", (operator.nb_moments,))
        gradients = decomposition.real_field("gradients",
                                             (operator.nb_moments,))
        _fill(decomposition, rho, 4)
        operator.compute(rho, moments, gradients)
        results[layout] = {"moments": np.array(moments.s),
                           "gradients": np.array(gradients.s)}
    _assert_same(results)


# -- multigrid ------------------------------------------------------------- #


@pytest.mark.parametrize("nb_grid_pts", GRIDS)
@pytest.mark.parametrize("nb_components", [1, 2])
def test_grid_transfer(comm, nb_grid_pts, nb_components):
    coarse_pts = _last_axis_slabs(comm, nb_grid_pts)
    fine_pts = [2 * n for n in coarse_pts]
    transfer = muGrid.GridTransfer(len(coarse_pts))
    results = {}
    for layout in LAYOUTS:
        coarse = _decomposition(comm, coarse_pts, layout)
        fine = _decomposition(comm, fine_pts, layout)
        c = coarse.real_field("c", (nb_components,))
        f = fine.real_field("f", (nb_components,))
        r = coarse.real_field("r", (nb_components,))
        _fill(coarse, c, 5)
        transfer.prolong(c, f)
        fine.communicate_ghosts(f)
        transfer.restrict(f, r)
        results[layout] = {"prolong": np.array(f.s),
                           "restrict": np.array(r.s)}
    _assert_same(results)


@pytest.mark.parametrize("components", [(), (2,), (2, 2)])
def test_grid_transfer_between_layouts(comm, components):
    """Between layouts a tensor would come out with its components
    permuted, so that is refused. A scalar and a vector are the same in
    both."""
    coarse_pts = _last_axis_slabs(comm, (4, 3))
    transfer = muGrid.GridTransfer(2)
    results = {}
    for coarse_layout, fine_layout in (("aos", "aos"), ("aos", "soa"),
                                       ("soa", "aos")):
        coarse = _decomposition(comm, coarse_pts, coarse_layout)
        fine = _decomposition(comm, [2 * n for n in coarse_pts], fine_layout)
        c = coarse.real_field("c", components)
        f = fine.real_field("f", components)
        r = coarse.real_field("r", components)
        _fill(coarse, c, 6)
        if len(components) > 1 and coarse_layout != fine_layout:
            with pytest.raises(RuntimeError, match="same memory layout"):
                transfer.prolong(c, f)
            with pytest.raises(RuntimeError, match="same memory layout"):
                transfer.restrict(f, r)
            continue
        transfer.prolong(c, f)
        results[coarse_layout, fine_layout] = np.array(f.s)
    for mixed in set(results) - {("aos", "aos")}:
        np.testing.assert_allclose(results[mixed], results["aos", "aos"],
                                   rtol=1e-14)
    assert len(results) == (1 if len(components) > 1 else 3)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_multigrid_lays_out_its_coarse_levels_as_the_fine_one(layout):
    from muGrid.Multigrid import MultigridPreconditioner

    fine = _decomposition(muGrid.Communicator(), [32, 32], layout)
    multigrid = MultigridPreconditioner(lambda x, y: None, fine, 2)
    levels = list(multigrid.levels) + list(multigrid.tail or [])
    assert len(levels) > 2
    for level in levels:
        assert _order(level.decomposition.real_field("probe", (2,))) == layout


@pytest.mark.parametrize("nb_grid_pts", GRIDS)
@pytest.mark.parametrize("nb_components", [1, 2])
def test_variable_stencil_operator(comm, nb_grid_pts, nb_components):
    nb_grid_pts = _last_axis_slabs(comm, nb_grid_pts)
    operator = muGrid.VariableStencilOperator(len(nb_grid_pts),
                                              nb_components)
    results = {}
    for layout in LAYOUTS:
        decomposition = _decomposition(comm, nb_grid_pts, layout)
        stencil = decomposition.real_field("stencil", (operator.nb_entries,))
        x = decomposition.real_field("x", (nb_components,))
        y = decomposition.real_field("y", (nb_components,))
        _fill(decomposition, stencil, 7)
        _fill(decomposition, x, 8)
        operator.apply(stencil, x, y)
        results[layout] = {"apply": np.array(y.s)}
        operator.apply_increment(stencil, x, 0.5, y)
        results[layout]["increment"] = np.array(y.s)
    _assert_same(results)


# -- the FFT engine -------------------------------------------------------- #


@pytest.mark.parametrize("nb_grid_pts, decomposition", [
    ((6, 4), "auto"), ((4, 6, 4), "slab"), ((4, 6, 4), "pencil")])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_fft_engine(comm, nb_grid_pts, decomposition, dtype):
    """The engine lays out its real-space, Fourier-space and work fields
    alike, and so the buffers of its transposes between ranks; a vector
    field is transformed component by component"""
    nb_grid_pts = [2 * comm.size * n for n in nb_grid_pts] \
        if comm.size > 1 else list(nb_grid_pts)
    results = {}
    for layout in LAYOUTS:
        engine = muGrid.FFTEngine(nb_grid_pts, comm, storage_order=layout,
                                  decomposition=decomposition)
        if dtype == np.float64:
            real = engine.real_space_field("real", (3,))
            fourier = engine.fourier_space_field("fourier", (3,))
            back = engine.real_space_field("back", (3,))
        else:
            real = engine.real_space_field("real", (3,), dtype=np.float32)
            fourier = engine.fourier_space_field("fourier", (3,),
                                                 dtype=np.complex64)
            back = engine.real_space_field("back", (3,), dtype=np.float32)
        assert _order(real) == _order(fourier) == layout
        _fill(engine, real, 9)
        engine.fft(real, fourier)
        engine.ifft(fourier, back)
        np.testing.assert_allclose(
            back.s * engine.normalisation, real.s,
            atol=64 * np.finfo(dtype).eps * np.prod(nb_grid_pts) ** 0.5)
        results[layout] = {"fourier": np.array(fourier.s)}
    _assert_same(results, dtype)


# -- files ----------------------------------------------------------------- #


def test_netcdf_file_is_the_same_whatever_the_layout(comm, tmp_path_factory):
    """A field written from one layout reads back into the other"""
    if not muGrid.has_netcdf:
        pytest.skip("muGrid was built without NetCDF")
    nb_grid_pts = _last_axis_slabs(comm, (5, 4, 3))
    path = comm.bcast(
        str(tmp_path_factory.mktemp("layout") / "field.nc")
        if comm.rank == 0 else None)
    written = {}
    for layout in LAYOUTS:
        name = f"{path}.{layout}"
        decomposition = _decomposition(comm, nb_grid_pts, layout)
        field = decomposition.real_field("u", (3,))
        _fill(decomposition, field, 10)
        written[layout] = np.array(field.p)
        writer = muGrid.FileIONetCDF(name, muGrid.OpenMode.Write, comm)
        writer.register_field_collection(decomposition.collection)
        writer.append_frame().write(["u"])
        writer.close()
    np.testing.assert_array_equal(written["soa"], written["aos"])
    for write_layout, read_layout in (("aos", "soa"), ("soa", "aos")):
        decomposition = _decomposition(comm, nb_grid_pts, read_layout)
        field = decomposition.real_field("u", (3,))
        reader = muGrid.FileIONetCDF(f"{path}.{write_layout}",
                                     muGrid.OpenMode.Read, comm)
        reader.register_field_collection(decomposition.collection)
        reader.read(0, ["u"])
        reader.close()
        np.testing.assert_array_equal(field.p, written[write_layout])
    comm.barrier()
    if comm.rank == 0:
        for layout in LAYOUTS:
            os.remove(f"{path}.{layout}")
