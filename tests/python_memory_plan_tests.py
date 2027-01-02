"""
The memory plan: every buffer is requested while the problem is set up.

After `muGrid.memory.commit()` a request for a buffer is an error. The tests
run kernels and solves with the plan committed and strict, and, in a build
with MUGRID_COUNT_HEAP_ALLOCATIONS, count what they take from the heap.
"""

import os
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest

import muGrid
from muGrid import linalg, memory
from muGrid.Parallel import _MPI_LAUNCHER_SIZE_VARS
from muGrid.Solvers import (conjugate_gradients, conjugate_gradients_energy,
                            conjugate_gradients_pipelined, prepare)

comm = muGrid.Communicator.world() if muGrid.has_mpi else muGrid.Communicator()

counts_heap = pytest.mark.skipif(
    memory.nb_heap_allocations() < 0,
    reason="muGrid was built without MUGRID_COUNT_HEAP_ALLOCATIONS")


@pytest.fixture(autouse=True)
def fresh_plan():
    """Every test starts in the set-up and leaves it so"""
    memory.reset()
    memory.set_strict(True)
    yield
    memory.reset()
    memory.set_strict(True)


def make_problem(nb_grid_pts=(8, 6, 5), dtype=np.float64):
    dim = len(nb_grid_pts)
    decomposition = muGrid.CartesianDecomposition(
        comm, [nb_grid_pts[0] * comm.size] + list(nb_grid_pts[1:]),
        [comm.size] + [1] * (dim - 1), (1,) * dim, (1,) * dim,
        nb_sub_pts={"quad": 8 if dim == 3 else 4})
    fields = {
        "x": decomposition.real_field("x", dtype=dtype),
        "y": decomposition.real_field("y", dtype=dtype),
        "z": decomposition.real_field("z", dtype=dtype),
        "v": decomposition.real_field("v", (dim,), dtype=dtype),
        "w": decomposition.real_field("w", (dim,), dtype=dtype),
        "g": decomposition.real_field("g", (dim,), "quad", dtype=dtype),
        "lam": decomposition.real_field("lam", dtype=dtype),
        "mu": decomposition.real_field("mu", dtype=dtype),
    }
    rng = np.random.default_rng(7 + comm.rank)
    for field in fields.values():
        field.sg[...] = rng.random(field.sg.shape)
    return decomposition, fields


def test_the_plan_lists_the_buffers():
    before = memory.nb_bytes("cpu")
    collection = muGrid.GlobalFieldCollection((16, 8))
    field = collection.real_field("a field with a name", (3,))
    plan = memory.plan()
    mine = [entry for entry in plan
            if entry["label"] == "a field with a name"]
    assert len(mine) == 1
    assert mine[0]["bytes"] == 8 * 3 * 16 * 8 == field.s.nbytes
    assert mine[0]["space"] == "cpu"
    assert memory.nb_bytes("cpu") == before + 8 * 3 * 16 * 8
    # largest first
    sizes = [entry["bytes"] for entry in plan]
    assert sizes == sorted(sizes, reverse=True)
    assert "a field with a name" in memory.format_plan()
    del field, collection
    assert memory.nb_bytes("cpu") == before


def test_a_buffer_after_the_commit_is_refused():
    collection = muGrid.GlobalFieldCollection((8, 8))
    early = collection.real_field("early")
    assert not memory.is_committed()
    memory.commit()
    assert memory.is_committed()
    with pytest.raises(MemoryError, match="'late'.*after the memory plan"):
        collection.real_field("late")
    # what exists is used as before, and freeing is not asking
    early.s[...] = 1.0
    assert linalg.norm_sq(early) == 64.0
    assert memory.late_allocations() == []

    # changing the problem is said, and recorded
    with memory.recommit("one more field"):
        collection.real_field("added")
    late = memory.late_allocations()
    assert [entry["bytes"] for entry in late] == [8 * 64]
    assert late[0]["recommit"] and "one more field" in late[0]["label"]
    with pytest.raises(MemoryError):
        collection.real_field("later still")

    memory.reset()
    assert not memory.is_committed() and memory.late_allocations() == []
    collection.real_field("after the reset")


def test_a_buffer_has_the_reason_of_the_scope_it_is_in():
    collection = muGrid.GlobalFieldCollection((8, 8))
    memory.commit()
    with memory.recommit("outer"):
        collection.real_field("a")
        with memory.recommit("inner"):
            collection.real_field("b")
        collection.real_field("c")
    with pytest.raises(MemoryError):
        collection.real_field("d")
    assert [entry["label"] for entry in memory.late_allocations()] == [
        "a (outer)", "b (inner)", "c (outer)"]


def test_not_strict_records_instead():
    collection = muGrid.GlobalFieldCollection((8, 8))
    memory.set_strict(False)
    assert not memory.is_strict()
    memory.commit()
    collection.real_field("tolerated", (2,))
    late = memory.late_allocations()
    assert [(entry["label"], entry["bytes"], entry["recommit"])
            for entry in late] == [("tolerated", 2 * 8 * 64, False)]


def kernels(decomposition, f):
    dim = len(decomposition.nb_domain_grid_pts)
    laplace = muGrid.LaplaceOperator(dim, -1.0)
    gradient = muGrid.FEMGradientOperator(dim, [1.0] * dim)
    stiffness = (muGrid.IsotropicStiffnessOperator3D if dim == 3
                 else muGrid.IsotropicStiffnessOperator2D)([1.0] * dim)
    return {
        "axpy": lambda: linalg.axpy(0.5, f["x"], f["y"]),
        "scal": lambda: linalg.scal(0.999, f["x"]),
        "axpby": lambda: linalg.axpby(0.5, f["x"], 0.5, f["y"]),
        "copy": lambda: linalg.copy(f["x"], f["z"]),
        "vecdot": lambda: linalg.vecdot(f["v"], f["w"]),
        "norm_sq": lambda: linalg.norm_sq(f["v"]),
        "norm_inf": lambda: linalg.norm_inf(f["v"]),
        "axpy_norm_sq": lambda: linalg.axpy_norm_sq(0.1, f["x"], f["y"]),
        "pipelined_cg_dots": lambda: linalg.pipelined_cg_dots(
            f["x"], f["y"], f["z"]),
        "ghost exchange": lambda: decomposition.communicate_ghosts(f["v"]),
        "laplace": lambda: laplace.apply(f["x"], f["y"]),
        "gradient": lambda: gradient.apply(f["x"], f["g"]),
        "divergence": lambda: gradient.transpose(f["g"], f["x"]),
        "stiffness": lambda: stiffness.apply(
            f["v"], f["lam"], f["mu"], f["w"]),
    }


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_kernels_ask_for_nothing(dim, dtype):
    """With the plan committed and strict, every kernel runs: none asks
    for a buffer, at its first call or later. (What they take from the
    heap is counted in the C++ tests: from here, every call through a
    binding allocates on its own.)"""
    decomposition, fields = make_problem((8, 6, 5)[:dim], dtype)
    operations = kernels(decomposition, fields)
    if dtype == np.float32:  # the gradient operator is double only
        del operations["gradient"], operations["divergence"]
    memory.commit()
    for operation in operations.values():
        for call in range(2):
            operation()
    assert memory.late_allocations() == []


def poisson(decomposition, fields):
    """A screened Poisson problem, which is positive definite: the
    operator, and a right-hand side"""
    laplace = muGrid.LaplaceOperator(len(decomposition.nb_domain_grid_pts),
                                     -1.0)

    def hessp(x, ax):
        decomposition.communicate_ghosts(x)
        laplace.apply(x, ax)
        linalg.axpy(1.0, x, ax)

    return hessp, fields["x"]


def solve(solver, decomposition, fields, prec=None, maxiter=500):
    hessp, rhs = poisson(decomposition, fields)
    fields["y"].sg[...] = 0
    iterations = []
    solver(comm, decomposition, rhs, fields["y"], hessp=hessp, prec=prec,
           rtol=1e-4, maxiter=maxiter,
           callback=lambda it, *args: iterations.append(it))
    return len(iterations)


SOLVERS = [conjugate_gradients, conjugate_gradients_energy,
           conjugate_gradients_pipelined]


def preconditioners(decomposition, fields, dtype):
    """Preconditioners of the Poisson problem that keep fields of their own"""
    from muGrid.Preconditioners import JacobiPreconditioner
    diagonal = 2.0 * len(decomposition.nb_domain_grid_pts) + 1 + np.zeros(
        fields["x"].s.shape[1:])
    return {"none": None,
            "jacobi": JacobiPreconditioner(diagonal.astype(dtype))}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("prec", ["none", "jacobi"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_a_prepared_solver_asks_for_nothing(solver, prec, dtype):
    """`prepare` makes the work fields of a solver and of its
    preconditioner. With the plan then committed and strict, the first
    solve runs, and so does the next."""
    decomposition, fields = make_problem(dtype=dtype)
    prec = preconditioners(decomposition, fields, dtype)[prec]
    prepare(solver, decomposition, fields["x"], prec=prec)
    planned = memory.nb_bytes("cpu")
    memory.commit()
    first = solve(solver, decomposition, fields, prec)
    assert first > 3
    assert solve(solver, decomposition, fields, prec) == first
    assert memory.late_allocations() == []
    assert memory.nb_bytes("cpu") == planned


@pytest.mark.parametrize("solver", SOLVERS)
def test_an_unprepared_solver_names_what_it_lacks(solver):
    decomposition, fields = make_problem()
    memory.commit()
    with pytest.raises(MemoryError, match="-work0-residual-"):
        solve(solver, decomposition, fields)


def test_a_first_solve_prepares_as_well():
    """Without `prepare`, the first solve makes the work fields and so
    belongs to the set-up; this is how the other solvers are prepared"""
    decomposition, fields = make_problem()
    first = solve(conjugate_gradients, decomposition, fields)
    labels = [entry["label"] for entry in memory.plan()]
    assert any(label.startswith("cg-work0") for label in labels)
    memory.commit()
    assert solve(conjugate_gradients, decomposition, fields) == first
    assert memory.late_allocations() == []


def test_a_nested_solve_is_prepared_one_level_deeper():
    """A solve inside the preconditioner of another has work fields of its
    own, which `prepare(..., depth=1)` makes"""
    decomposition, fields = make_problem()
    hessp, rhs = poisson(decomposition, fields)

    def inner(r, z):
        z.sg[...] = 0
        conjugate_gradients(comm, decomposition, r, z, hessp=hessp,
                            rtol=1e-2, maxiter=200)

    prepare(conjugate_gradients, decomposition, rhs, prec=inner)
    prepare(conjugate_gradients, decomposition, rhs, depth=1)
    memory.commit()
    fields["y"].sg[...] = 0
    conjugate_gradients(comm, decomposition, rhs, fields["y"], hessp=hessp,
                        prec=inner, rtol=1e-6, maxiter=200)
    assert memory.late_allocations() == []


@pytest.mark.parametrize("optimizer", ["l_bfgs_subspace",
                                       "tr_newton_bounded"])
def test_an_optimizer_asks_for_nothing_after_its_first_run(optimizer):
    """The optimizers have no `prepare`: their first run makes the work
    fields and so belongs to the set-up. A bounded quadratic on one
    process, since the objective is evaluated with numpy."""
    from muGrid import Optimize
    if comm.size > 1:
        pytest.skip("the objective is summed on one process")
    fc = muGrid.GlobalFieldCollection((12, 10))
    x = fc.real_field("x")
    rng = np.random.default_rng(2)
    curvature = 1 + rng.random(x.s.shape)
    target = 2 * rng.random(x.s.shape) - 0.5     # partly out of the bounds

    def fun(point, gradient):
        gradient.s[...] = curvature * (point.s - target)
        return float(0.5 * (curvature * (point.s - target) ** 2).sum())

    def hessp(point, v, out):
        out.s[...] = curvature * v.s

    def run():
        x.s[...] = 0.5
        if optimizer == "l_bfgs_subspace":
            Optimize.l_bfgs_subspace(muGrid.Communicator(), fc, fun, x,
                                     lower=0.0, upper=1.0, gtol=1e-8)
        else:
            Optimize.tr_newton_bounded(muGrid.Communicator(), fc, fun, x,
                                       hessp, lower=0.0, upper=1.0,
                                       gtol=1e-8)
        return np.array(x.s)

    first = run()
    np.testing.assert_allclose(first, np.clip(target, 0, 1), atol=1e-6)
    memory.commit()
    np.testing.assert_array_equal(run(), first)
    assert memory.late_allocations() == []


def test_a_multigrid_preconditioner_has_its_buffers_when_it_is_made():
    """The hierarchy, its fields and the coarse solve are made by the
    constructor: the first V-cycle already runs with the plan committed"""
    from muGrid.Preconditioners import MultigridReferencePreconditioner
    if comm.size > 1:
        pytest.skip("MultigridReferencePreconditioner is serial for now")
    n = 32
    decomposition = muGrid.CartesianDecomposition(
        comm, [n, n], [1, 1], (1, 1), (1, 1))
    prec = MultigridReferencePreconditioner(
        decomposition, (1 / n, 1 / n), 1.3, 0.7, min_coarse=8)
    r = decomposition.real_field("r", (2,))
    z = decomposition.real_field("z", (2,))
    r.s[...] = np.random.default_rng(4).random(r.s.shape) - 0.5
    prec.prepare(r)
    memory.commit()
    for cycle in range(2):
        prec.apply(r, z)
    assert np.isfinite(z.s).all() and np.abs(z.s).max() > 0
    assert memory.late_allocations() == []


def test_prepare_knows_its_solvers():
    decomposition, fields = make_problem()
    with pytest.raises(ValueError, match="first solve"):
        prepare(print, decomposition, fields["x"])


def test_a_prepared_engine_transforms_without_a_new_buffer():
    """`FFTEngine.prepare` sizes the work areas of a distributed transform
    for fields of a shape, and leaves nothing else behind"""
    engine = muGrid.FFTEngine([8 * comm.size, 6, 4], comm)
    real = engine.real_space_field("real", (3,))
    fourier = engine.fourier_space_field("fourier", (3,))
    before = Counter(entry["label"] for entry in memory.plan())
    engine.prepare((3,))
    added = Counter(entry["label"] for entry in memory.plan()) - before
    # only work areas came, and nothing on one process, which needs none
    # unless the backend transforms axis by axis (MUGRID_FFT_NO_ND)
    needs_none = comm.size == 1 and engine.backend_name == "PocketFFT"
    assert set(added) == (set() if needs_none else {"fft-work-area"})
    real.s[...] = np.random.default_rng(3).random(real.s.shape)
    reference = np.array(real.s)
    memory.commit()
    engine.fft(real, fourier)
    engine.ifft(fourier, real)
    np.testing.assert_allclose(real.s * engine.normalisation, reference,
                               atol=1e-12)
    assert memory.late_allocations() == []


@pytest.mark.parametrize("nb_grid_pts", [(8,), (8, 6), (8, 6, 4)])
def test_a_prepared_axis_by_axis_engine_asks_for_nothing(monkeypatch,
                                                         nb_grid_pts):
    """A backend without transforms of several axes needs the work areas on
    one process too"""
    monkeypatch.setenv("MUGRID_FFT_NO_ND", "1")
    shape = (nb_grid_pts[0] * comm.size,) + nb_grid_pts[1:]
    if len(shape) == 1 and comm.size > 1:
        pytest.skip("1D transforms are serial")
    engine = muGrid.FFTEngine(shape, comm)
    real = engine.real_space_field("real", (3,))
    fourier = engine.fourier_space_field("fourier", (3,))
    engine.prepare((3,))
    real.s[...] = np.random.default_rng(3).random(real.s.shape)
    reference = np.array(real.s)
    memory.commit()
    engine.fft(real, fourier)
    engine.ifft(fourier, real)
    np.testing.assert_allclose(real.s * engine.normalisation, reference,
                               atol=1e-12)
    assert memory.late_allocations() == []


def test_preparing_an_engine_keeps_the_fields_of_the_user(monkeypatch):
    """The temporary fields take names that are free in both collections"""
    monkeypatch.setenv("MUGRID_FFT_NO_ND", "1")  # transforms on one process
    engine = muGrid.FFTEngine([8 * comm.size, 6, 4], comm)
    made = []
    for kind in ("real", "fourier"):
        # the names that `prepare` asks for, whatever they are
        method = f"{kind}_space_field"
        original = getattr(engine, method)
        monkeypatch.setattr(
            engine, method, lambda name, *args, original=original, **kwargs:
            made.append(name) or original(name, *args, **kwargs))
    engine.prepare()
    name = made[0]
    real = engine.real_space_collection.real_field(name)
    fourier = engine.fourier_space_collection.complex_field(name)
    real.s[...], fourier.s[...] = 3.0, 4.0
    engine.prepare()
    assert engine.real_space_collection.field_names == [name]
    assert engine.fourier_space_collection.field_names == [name]
    assert (real.s == 3.0).all() and (fourier.s == 4.0).all()


@pytest.mark.parametrize("failing", ["real_space_field",
                                     "fourier_space_field", "fft"])
def test_a_failed_preparation_leaves_no_field(monkeypatch, failing):
    """If a buffer is refused on the way, those made before are freed"""
    monkeypatch.setenv("MUGRID_FFT_NO_ND", "1")  # transforms on one process
    engine = muGrid.FFTEngine([8 * comm.size, 6, 4], comm)

    def refuse(*args, **kwargs):
        raise MemoryError("refused")

    monkeypatch.setattr(engine, failing, refuse)
    with pytest.raises(MemoryError, match="refused"):
        engine.prepare()
    assert engine.real_space_collection.field_names == []
    assert engine.fourier_space_collection.field_names == []


def test_green_jacobi_prepares_an_object_with_apply_only():
    """The inner preconditioner only has to have `apply`"""
    from muGrid.Preconditioners import GreenJacobiPreconditioner

    class Identity:
        def apply(self, r, z):
            linalg.copy(r, z)

    decomposition, fields = make_problem()
    prec = GreenJacobiPreconditioner(Identity(), fields["lam"])
    prepare(conjugate_gradients, decomposition, fields["x"], prec=prec)
    prec.apply(fields["x"], fields["y"])
    assert np.isfinite(fields["y"].s).all()


def test_a_prepared_fourier_preconditioner_asks_for_nothing():
    from muGrid.Preconditioners import FourierPreconditioner
    nb_grid_pts = [8 * comm.size, 6, 5]
    engine = muGrid.FFTEngine(nb_grid_pts, comm,
                              nb_ghosts_left=(1, 1, 1),
                              nb_ghosts_right=(1, 1, 1))
    fc = engine.real_space_collection
    laplace = muGrid.LaplaceOperator(3, -1.0)
    rhs, solution = (engine.real_space_field(name) for name in ("b", "x"))
    rng = np.random.default_rng(11 + comm.rank)
    rhs.s[...] = rng.random(rhs.s.shape)
    rhs.s[...] -= comm.sum(float(rhs.s.sum())) / comm.sum(rhs.s.size)

    def hessp(x, ax):
        engine.communicate_ghosts(x)
        laplace.apply(x, ax)

    # the inverse of the symbol of the stencil, with its null space removed
    symbol = sum(2 - 2 * np.cos(2 * np.pi * q) for q in engine.fftfreq)
    kernel = np.where(symbol > 1e-12, 1 / np.where(symbol > 1e-12, symbol, 1),
                      0.0)
    prec = FourierPreconditioner(engine, kernel)
    prepare(conjugate_gradients, fc, rhs, prec=prec)
    memory.commit()
    iterations = []
    conjugate_gradients(comm, fc, rhs, solution, hessp=hessp, prec=prec,
                        rtol=1e-8, maxiter=50,
                        callback=lambda it, *args: iterations.append(it))
    # the exact inverse of the operator: it converges at once
    assert 1 <= len(iterations) <= 3
    assert memory.late_allocations() == []


def test_transforms_ask_for_no_buffer_after_the_first():
    """The work areas of a transform grow with the first transform of the
    largest field, which so belongs to the set-up. (Its backend still takes
    small work areas from the heap per call; they become part of the plan
    with the exchange buffers.)"""
    engine = muGrid.FFTEngine([8 * comm.size, 6, 4], comm)
    real = engine.real_space_field("real")
    fourier = engine.fourier_space_field("fourier")
    real.s[...] = np.random.default_rng(3).random(real.s.shape)
    reference = np.array(real.s)
    engine.fft(real, fourier)
    engine.ifft(fourier, real)
    real.s[...] = reference
    memory.commit()
    for call in range(2):
        engine.fft(real, fourier)
        engine.ifft(fourier, real)
        real.s[...] *= engine.normalisation
        np.testing.assert_allclose(real.s, reference, atol=1e-12)
    assert memory.late_allocations() == []


@pytest.mark.skipif(comm.size == 1,
                    reason="one process transforms without work areas")
def test_a_first_transform_after_the_commit_names_its_work_area():
    engine = muGrid.FFTEngine([8 * comm.size, 6, 4], comm)
    real = engine.real_space_field("real")
    fourier = engine.fourier_space_field("fourier")
    memory.commit()
    with pytest.raises(MemoryError, match="fft-work-area"):
        engine.fft(real, fourier)


@counts_heap
def test_the_heap_counter_counts():
    collection = muGrid.GlobalFieldCollection((4, 4))
    before = memory.nb_heap_allocations()
    collection.real_field("counted")
    assert memory.nb_heap_allocations() > before


def test_stiffness_takes_long_rows_in_pieces():
    """The fused stiffness kernel accumulates a row in a buffer on the
    stack, 256 nodes at a time. A grid with 300 nodes along the row gives
    what the same problem gives with that axis as a slow one."""
    if comm.size > 1:
        pytest.skip("one process: the two grids are decomposed differently")
    rng = np.random.default_rng(5)
    displacement = rng.random((3, 4, 5, 300))
    lam, mu = rng.random((4, 5, 300)) + 1, rng.random((4, 5, 300)) + 1
    forces = []
    for long_last in (True, False):
        shape = (4, 5, 300) if long_last else (300, 5, 4)
        decomposition = muGrid.CartesianDecomposition(
            comm, shape, (1, 1, 1), (1, 1, 1), (1, 1, 1))
        u = decomposition.real_field("u", (3,))
        f = decomposition.real_field("f", (3,))
        lam_field = decomposition.real_field("lam")
        mu_field = decomposition.real_field("mu")
        if long_last:
            u.s[:, 0] = displacement
            lam_field.s[0], mu_field.s[0] = lam, mu
        else:  # the same body with its axes, and its components, reversed
            u.s[:, 0] = displacement.transpose(0, 3, 2, 1)[::-1]
            lam_field.s[0] = lam.transpose(2, 1, 0)
            mu_field.s[0] = mu.transpose(2, 1, 0)
        for field in (u, lam_field, mu_field):
            decomposition.communicate_ghosts(field)
        muGrid.IsotropicStiffnessOperator3D([1.0, 1.0, 1.0]).apply(
            u, lam_field, mu_field, f)
        force = np.array(f.s[:, 0])
        forces.append(force if long_last
                      else force[::-1].transpose(0, 3, 2, 1))
    assert np.abs(forces[0]).max() > 0.1
    np.testing.assert_allclose(forces[1], forces[0], rtol=1e-11, atol=1e-12)


@pytest.fixture
def cupy():
    """CuPy, in a process with a GPU of muGrid's own backend"""
    if not muGrid.has_gpu:
        pytest.skip("needs a GPU build")
    module = pytest.importorskip("cupy")
    try:
        if not module.is_available():
            pytest.skip("needs a GPU")
    except Exception:
        pytest.skip("needs a GPU")
    return module


def test_device_buffers_name_their_device(cupy):
    """Those of operators and transforms too, which belong to no field"""
    device = muGrid.Device.gpu()
    collection = muGrid.GlobalFieldCollection(
        (8, 8), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1), device=device)
    x, y = collection.real_field("x"), collection.real_field("y")
    muGrid.GenericLinearOperator([0, 0], np.ones((1, 1, 1, 2, 2))).apply(x, y)
    engine = muGrid.FFTEngine((16, 16, 16), comm, device=device)
    real = engine.real_space_field("r")
    engine.fft(real, engine.fourier_space_field("f"))
    buffers = memory.plan()
    if comm.size > 1:
        assert "fft-work-area" in [entry["label"] for entry in buffers]
    spaces = {entry["space"] for entry in buffers} - {"cpu"}
    assert spaces and all(":" in space for space in spaces), spaces


@pytest.fixture
def native_kernels():
    """muGrid's own kernels: those of Kokkos have no work area in the plan"""
    linalg_before = muGrid.kokkos.linalg_enabled()
    kernels_before = muGrid.kokkos.kernels_enabled()
    muGrid.kokkos.set_linalg_enabled(False)
    muGrid.kokkos.set_kernels_enabled(False)
    yield
    muGrid.kokkos.set_linalg_enabled(linalg_before)
    muGrid.kokkos.set_kernels_enabled(kernels_before)


@pytest.mark.parametrize("work_area", ["linalg-reduction-scratch",
                                       "stiffness-average-scratch"])
def test_a_refused_device_work_area_is_forgotten(cupy, native_kernels,
                                                    work_area):
    """A work area that has to grow is freed first. If the larger one was
    refused, its address was used nevertheless by the next smaller call,
    which then wrote into whatever had been allocated there since."""
    def problem(nb_grid_pts):
        collection = muGrid.GlobalFieldCollection(
            (nb_grid_pts,) * 3, nb_ghosts_left=(1,) * 3,
            nb_ghosts_right=(1,) * 3, device=muGrid.Device.gpu())
        u = collection.real_field("u", (3,))
        lam, mu = collection.real_field("lam"), collection.real_field("mu")
        for field in (u, lam, mu):
            field.sg[...] = 1.0
        return u, lam, mu

    stiffness = muGrid.IsotropicStiffnessOperator3D([1.0] * 3)

    def run(u, lam, mu):
        if work_area.startswith("linalg"):
            return linalg.norm_sq(u)
        return np.array(stiffness.average_stress(
            u, lam, mu, [1.0] + [0.0] * 8))

    def sizes():
        return [entry["bytes"] for entry in memory.plan()
                if entry["label"] == work_area]

    small = problem(8)
    expected = run(*small)
    # the reductions have two areas, of which an earlier test may have left
    # the one that this does not use
    nb_areas = len(sizes())
    # a grid whose work area is larger than any an earlier test left
    nb_grid_pts = 16
    while True:
        large = problem(nb_grid_pts)
        memory.commit()
        try:
            run(*large)
        except MemoryError:
            break
        memory.reset()
        nb_grid_pts *= 2
        assert nb_grid_pts <= 256
    assert len(sizes()) == nb_areas - 1
    memory.reset()
    np.testing.assert_allclose(run(*small), expected)
    assert len(sizes()) == nb_areas  # a new one, not the old address


def test_device_transpose_with_weights_asks_once(cupy):
    """The weights go to the device in a buffer that is kept: it was a new
    one in every call, all of which the committed plan refused"""
    collection = muGrid.GlobalFieldCollection(
        (6, 6), sub_pts={"quad": 2}, nb_ghosts_left=(1, 1),
        nb_ghosts_right=(1, 1), device=muGrid.Device.gpu())
    operator = muGrid.GenericLinearOperator(
        [0, 0], np.arange(1.0, 17.0).reshape((2, 2, 2, 2)))
    nodal = collection.real_field("nodal")
    quad = collection.real_field("quad", (2,), "quad")
    quad.sg[...] = 1.0
    operator.transpose(quad, nodal, [0.5, 2.0])
    memory.commit()
    for weights in ([0.5, 2.0], [3.0, 1.0]):
        operator.transpose(quad, nodal, weights)
        stencil = np.arange(1.0, 17.0).reshape((2, 2, 2, 2))
        expected = np.einsum("cqij,q->", stencil, weights)
        np.testing.assert_allclose(nodal.s.get(), expected)
    assert memory.late_allocations() == []


#: A first solve on a device, after `prepare` and `commit`. The reductions of
#: a process share their scratch, so that an earlier test may have made it:
#: this runs in a process of its own.
DEVICE_SOLVE_PROGRAM = """
import sys
import numpy as np
import cupy
import muGrid
from muGrid import Solvers, memory
from muGrid.Preconditioners import JacobiPreconditioner

solver = getattr(Solvers, sys.argv[1])
dtype = np.dtype(sys.argv[2])
comm = muGrid.Communicator()
fc = muGrid.CartesianDecomposition(
    comm, (8, 6, 5), (1, 1, 1), (1, 1, 1), (1, 1, 1),
    device=muGrid.Device.gpu())
b, x = (fc.real_field(name, dtype=dtype) for name in "bx")
values = np.random.default_rng(1).random(b.s.shape)
b.s[...] = cupy.asarray(values - values.mean(), dtype=dtype)
laplace = muGrid.LaplaceOperator(3, -1.0)

def hessp(u, au):
    fc.communicate_ghosts(u)
    laplace.apply(u, au)

prec = None
if sys.argv[3] == "jacobi":
    prec = JacobiPreconditioner(np.full(b.s.shape, 6.0, dtype=dtype))
Solvers.prepare(solver, fc, b, prec=prec)
memory.commit()
solver(comm, fc, b, x, hessp=hessp, prec=prec, rtol=1e-4, maxiter=200)
assert memory.late_allocations() == []
memory.reset()
ax = fc.real_field("ax", dtype=dtype)
hessp(x, ax)
assert float(cupy.abs(ax.s - b.s).max()) < 1e-2
print("done")
"""


@pytest.mark.skipif(
    any(var in os.environ for var in _MPI_LAUNCHER_SIZE_VARS),
    reason="a child process would join the MPI launcher's job")
@pytest.mark.parametrize("prec", ["none", "jacobi"])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("solver", [
    "conjugate_gradients", "conjugate_gradients_energy",
    "conjugate_gradients_pipelined"])
def test_a_prepared_device_solve_asks_for_nothing(cupy, tmp_path, solver,
                                                  dtype, prec):
    path = os.pathsep.join(os.path.abspath(p) for p in sys.path if p)
    result = subprocess.run(
        [sys.executable, "-c", DEVICE_SOLVE_PROGRAM, solver, dtype, prec],
        capture_output=True, text=True, timeout=120, cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1:] == ["done"]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_a_prepared_device_engine_transforms_without_a_new_buffer(cupy,
                                                                  dtype):
    """On a device the transform has a scratch buffer on one process too"""
    engine = muGrid.FFTEngine([8 * comm.size, 6, 4], comm,
                              device=muGrid.Device.gpu())
    complex_dtype = np.complex64 if dtype == np.float32 else np.complex128
    real = engine.real_space_field("real", (3,), dtype)
    fourier = engine.fourier_space_field("fourier", (3,), complex_dtype)
    reference = np.random.default_rng(3).random(real.s.shape).astype(dtype)
    real.s[...] = cupy.asarray(reference)
    engine.prepare((3,), dtype)
    memory.commit()
    engine.fft(real, fourier)
    engine.ifft(fourier, real)
    np.testing.assert_allclose(
        real.s.get() * engine.normalisation, reference,
        atol=1e-5 if dtype == np.float32 else 1e-12)
    assert memory.late_allocations() == []


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("kind", ["stored", "evaluated", "green-jacobi"])
def test_a_prepared_block_preconditioner_asks_for_nothing(request, device,
                                                          kind):
    """Those of a vector problem transform with the engine as well"""
    from muGrid.Preconditioners import (
        make_green_jacobi_preconditioner,
        make_reference_stiffness_preconditioner)
    if device == "gpu":
        request.getfixturevalue("cupy")
    nb_grid_pts = (8 * comm.size, 8)
    engine = muGrid.FFTEngine(
        nb_grid_pts, comm, nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1),
        device=(muGrid.Device.gpu() if device == "gpu"
                else muGrid.Device.cpu()))
    if kind == "green-jacobi":
        lam, mu = (engine.real_space_field(name) for name in ("lam", "mu"))
        lam.s[...], mu.s[...] = 1.3, 0.7
        start = engine.subdomain_locations[0]
        hard = (np.arange(lam.s.shape[-2]) + start) % 8 < 4
        for field in (lam, mu):
            field.s[..., np.flatnonzero(hard), :] *= 10.0
            engine.communicate_ghosts(field)
        prec = make_green_jacobi_preconditioner(
            engine, muGrid.IsotropicStiffnessOperator2D([1.0, 1.0]), lam, mu,
            2, reference_lambda=1.3, reference_mu=0.7)
    else:
        prec = make_reference_stiffness_preconditioner(
            engine, nb_components=2, element=muGrid.FEMElement.q1,
            grid_spacing=(1.0, 1.0), lambda_ref=1.3, mu_ref=0.7,
            evaluate_symbol=kind == "evaluated")
    r, z = (engine.real_space_field(name, (2,)) for name in "rz")
    r.s[...] = 1.0
    r.s[..., ::2] = -1.0
    prec.prepare(r)
    memory.commit()
    prec.apply(r, z)
    assert float(abs(z.s).max()) > 0
    assert memory.late_allocations() == []


def test_preparing_an_engine_frees_no_field_in_use(cupy):
    """On one process a transform on a device returns before it is done. An
    allocator with a pool could hand out the memory of the temporary fields
    while the transform still writes them."""
    idle = []
    blocks = {}

    def allocate(nb_bytes):
        block = cupy.cuda.Memory(nb_bytes)
        blocks[block.ptr] = block
        return block.ptr

    def deallocate(ptr):
        idle.append(cupy.cuda.Stream.null.done)
        cupy.cuda.Stream.null.synchronize()
        del blocks[ptr]

    engine = muGrid.FFTEngine([128] * 3, comm, device=muGrid.Device.gpu())
    engine.prepare((3,))  # makes the scratch and the plans, which may wait
    muGrid.set_device_allocator(allocate, deallocate)
    try:
        engine.prepare((3,))
    finally:
        muGrid.clear_device_allocator()
    assert len(idle) >= 2 and all(idle), idle
