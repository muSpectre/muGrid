"""
Kokkos inside muGrid: the gate kernels and the start-up protocol.

In a build with Kokkos, one stencil and one reduction are dispatched by
Kokkos over unmanaged views of muGrid fields, and must give what the
hand-written kernels give. Kokkos is started by their first use, never by the
import, at most once per process, and not next to a second copy of Kokkos.
What happens at the end of a process is in python_lifecycle_matrix_tests.py,
whose every cell uses Kokkos in such a build.

In a build without Kokkos the same functions exist and refuse.
"""

import ctypes
import glob
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import muGrid
from muGrid import linalg
from muGrid.Parallel import _MPI_LAUNCHER_SIZE_VARS

with_kokkos = pytest.mark.skipif(not muGrid.has_kokkos,
                                 reason="muGrid was built without Kokkos")
subprocess_ok = pytest.mark.skipif(
    any(var in os.environ for var in _MPI_LAUNCHER_SIZE_VARS),
    reason="a child process would join the MPI launcher's job",
)


def _decomposition(comm, nb_grid_pts, **kwargs):
    """Split along the last axis, which grows with the number of ranks: every
    rank holds `nb_grid_pts`"""
    dim = len(nb_grid_pts)
    nb_grid_pts = list(nb_grid_pts[:-1]) + [nb_grid_pts[-1] * comm.size]
    return muGrid.CartesianDecomposition(
        comm, nb_grid_pts, [1] * (dim - 1) + [comm.size], (1,) * dim,
        (1,) * dim, **kwargs)


def _field(decomposition, name, dtype, components=()):
    if dtype == np.float64:
        return decomposition.real_field(name, components)
    return muGrid.wrap_field(
        decomposition.collection._cpp.register_real32_field(
            name, int(np.prod(components, dtype=int))))


def _fill(decomposition, field, seed):
    """Values that depend on the global position only"""
    values = sum(np.sin(2 * np.pi * (1 + axis) * x + seed + axis)
                 for axis, x in enumerate(decomposition.coords))
    field.s[...] = values
    decomposition.communicate_ghosts(field)


# -- the kernels ----------------------------------------------------------- #


@with_kokkos
@pytest.mark.parametrize("nb_grid_pts", [(7, 5), (6, 5, 4)])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_laplace_gives_what_the_operator_gives(comm, nb_grid_pts, dtype):
    decomposition = _decomposition(comm, nb_grid_pts)
    u = _field(decomposition, "u", dtype)
    by_kokkos = _field(decomposition, "by_kokkos", dtype)
    by_hand = _field(decomposition, "by_hand", dtype)
    _fill(decomposition, u, 1)
    tolerance = 32 * float(np.finfo(dtype).eps) * float(
        np.abs(u.s).max()) * 1.5

    muGrid.LaplaceOperator(len(nb_grid_pts), 1.5).apply(u, by_hand)
    muGrid.kokkos.laplace(u, by_kokkos, 1.5)
    assert muGrid.kokkos.state() == "running"
    assert np.abs(by_hand.s).max() > 0.1
    # On the ghosts too, wherever the stencil has its neighbours
    np.testing.assert_allclose(by_kokkos.sg, by_hand.sg, rtol=0,
                               atol=tolerance)

    muGrid.LaplaceOperator(len(nb_grid_pts), -0.5).apply_increment(
        u, 1.0, by_hand)
    muGrid.kokkos.laplace(u, by_kokkos, -0.5, increment=True)
    np.testing.assert_allclose(by_kokkos.sg, by_hand.sg, rtol=0,
                               atol=tolerance)


@with_kokkos
@pytest.mark.parametrize("nb_grid_pts", [(9,), (7, 5), (6, 5, 4)])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_vecdot_gives_what_the_reduction_gives(nb_grid_pts, dtype):
    """Over the interior only, all components and sub-points"""
    dim = len(nb_grid_pts)
    collection = muGrid.GlobalFieldCollection(
        list(nb_grid_pts), [], [], {"quad": 2}, [1] * dim, [2] * dim)
    register = (collection._cpp.register_real_field if dtype == np.float64
                else collection._cpp.register_real32_field)
    a = muGrid.wrap_field(register("a", 3, "quad"))
    b = muGrid.wrap_field(register("b", 3, "quad"))
    rng = np.random.default_rng(3)
    a.sg[...] = rng.standard_normal(a.sg.shape)
    b.sg[...] = rng.standard_normal(b.sg.shape)

    expected = float(np.sum(a.s.astype(np.float64) * b.s))
    got = float(muGrid.kokkos.vecdot(a, b))
    # Plain floats: pytest.approx refuses NumPy scalars as tolerances
    eps = float(np.finfo(dtype).eps)
    assert got == pytest.approx(expected, rel=64 * eps,
                                abs=64 * eps * a.s.size)
    assert got == pytest.approx(float(linalg.vecdot(a, b)),
                                rel=64 * eps, abs=64 * eps * a.s.size)
    # The ghosts hold other values: leaving them out matters
    assert abs(float(np.sum(a.sg * b.sg)) - expected) > 1e-3


@with_kokkos
def test_single_precision_vecdot_is_summed_in_double():
    """The square of a float32 value can leave the float32 range; the sum
    is formed and returned in double, as by the hand-written reduction"""
    collection = muGrid.GlobalFieldCollection(
        [6, 4], nb_ghosts_left=[1, 1], nb_ghosts_right=[1, 1])
    a = muGrid.wrap_field(collection._cpp.register_real32_field("a", 1))
    a.s[...] = 1.0
    a.s[0, 0, 2, 1] = 1e20
    got = muGrid.kokkos.vecdot(a, a)
    assert np.isfinite(got)
    assert got == pytest.approx(1e40, rel=1e-6)
    assert got == pytest.approx(float(linalg.vecdot(a, a)), rel=1e-12)
    # ... and keeps what a float32 sum would lose next to the large term
    small = muGrid.wrap_field(collection._cpp.register_real32_field("s", 1))
    small.s[...] = 1.0
    small.s[0, 0, 0, 0] = 3e4
    assert muGrid.kokkos.vecdot(small, small) == 9e8 + 23


@with_kokkos
def test_vecdot_sums_over_the_ranks_like_the_reduction(comm):
    decomposition = _decomposition(comm, (6, 4))
    u = decomposition.real_field("u", (2,))
    values = sum(np.sin(2 * np.pi * (1 + axis) * x)
                 for axis, x in enumerate(decomposition.coords))
    u.s[...] = values
    decomposition.communicate_ghosts(u)
    assert comm.sum(muGrid.kokkos.vecdot(u, u)) == pytest.approx(
        comm.sum(linalg.vecdot(u, u)), rel=1e-13)


@with_kokkos
def test_kernels_check_their_fields(comm):
    decomposition = _decomposition(comm, (6, 4))
    scalar = decomposition.real_field("scalar")
    vector = decomposition.real_field("vector", (2,))
    other = _decomposition(comm, (6, 4)).real_field("other")
    with pytest.raises(RuntimeError, match="scalar field"):
        muGrid.kokkos.laplace(vector, scalar)
    # In place, a point's result would overwrite what its neighbours read
    with pytest.raises(RuntimeError, match="different fields"):
        muGrid.kokkos.laplace(scalar, scalar)
    with pytest.raises(RuntimeError, match="same field collection"):
        muGrid.kokkos.laplace(scalar, other)
    with pytest.raises(RuntimeError, match="same field collection"):
        muGrid.kokkos.vecdot(scalar, other)
    with pytest.raises(RuntimeError, match="same number of values"):
        muGrid.kokkos.vecdot(scalar, vector)
    no_ghosts = muGrid.GlobalFieldCollection([6, 4])
    with pytest.raises(RuntimeError, match="ghost layer"):
        muGrid.kokkos.laplace(no_ghosts.real_field("a"),
                              no_ghosts.real_field("b"))


@with_kokkos
def test_what_is_built_in():
    assert muGrid.kokkos.backend() in ("Serial", "OpenMP", "Cuda", "HIP")
    major, minor, patch = (int(n) for n in muGrid.kokkos.version().split("."))
    assert major >= 5
    assert muGrid.kokkos.host_backend() in ("Serial", "OpenMP")
    muGrid.kokkos.ensure_initialized()
    muGrid.kokkos.ensure_initialized()  # does nothing the second time
    assert muGrid.kokkos.concurrency() >= 1
    assert muGrid.kokkos.find_foreign_kokkos() == []
    if muGrid.kokkos.backend() in ("Cuda", "HIP"):
        assert muGrid.kokkos.device_id() >= 0
    else:
        assert muGrid.kokkos.device_id() == -1
        assert muGrid.kokkos.host_backend() == muGrid.kokkos.backend()


# -- on a device ----------------------------------------------------------- #


def _on_device(array):
    import cupy
    return cupy.asnumpy(array)


with_device = pytest.mark.skipif(
    not (muGrid.has_kokkos and muGrid.has_gpu and muGrid.is_gpu_available()),
    reason="needs muGrid with Kokkos and a GPU")


@with_device
@pytest.mark.parametrize("nb_grid_pts", [(9, 8), (6, 5, 4)])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_device_kernels_give_what_the_host_kernels_give(comm, nb_grid_pts,
                                                        dtype):
    """The same source on both: the device result equals the host result"""
    pytest.importorskip("cupy")
    import cupy
    results = {}
    rng = np.random.default_rng(1)
    values = None
    for device in ("cpu", "gpu"):
        decomposition = _decomposition(comm, nb_grid_pts, device=device)
        u = decomposition.real_field("u", dtype=dtype)
        lap = decomposition.real_field("lap", dtype=dtype)
        v = decomposition.real_field("v", (3,), dtype=dtype)
        if values is None:
            values = (rng.standard_normal(u.s.shape),
                      rng.standard_normal(v.s.shape))
        xp = cupy if device == "gpu" else np
        u.s[...] = xp.asarray(values[0], dtype=dtype)
        v.s[...] = xp.asarray(values[1], dtype=dtype)
        decomposition.communicate_ghosts(u)
        muGrid.kokkos.laplace(u, lap, 1.5)
        results[device] = (
            np.array(lap.s) if device == "cpu" else _on_device(lap.s),
            float(muGrid.kokkos.vecdot(v, v)))
    eps = float(np.finfo(dtype).eps)
    np.testing.assert_allclose(results["gpu"][0], results["cpu"][0],
                               rtol=0, atol=64 * eps
                               * np.abs(results["cpu"][0]).max())
    assert results["gpu"][1] == pytest.approx(results["cpu"][1],
                                              rel=64 * eps)
    assert np.abs(results["cpu"][0]).max() > 0
    assert muGrid.kokkos.backend() in ("Cuda", "HIP")
    assert muGrid.kokkos.device_id() == 0


@with_device
def test_device_kernels_refuse_mixed_fields():
    device = muGrid.GlobalFieldCollection(
        [6, 4], nb_ghosts_left=[1, 1], nb_ghosts_right=[1, 1],
        device=muGrid.Device.gpu())
    host = muGrid.GlobalFieldCollection(
        [6, 4], nb_ghosts_left=[1, 1], nb_ghosts_right=[1, 1])
    with pytest.raises(TypeError):
        muGrid.kokkos.laplace(host.real_field("a"), device.real_field("b"))
    with pytest.raises(TypeError):
        muGrid.kokkos.vecdot(device.real_field("c"), host.real_field("d"))


@with_device
@subprocess_ok
def test_kokkos_runs_on_every_device_of_the_process():
    """Kokkos starts on one device; kernels run on that of their fields, and
    what it holds on the others is gone after the teardown"""
    pytest.importorskip("cupy")  # counts the devices in the subprocess
    out = _run("""
        import muGrid
        import cupy
        count = cupy.cuda.runtime.getDeviceCount()
        if count < 2:
            print("ONE DEVICE")
            raise SystemExit(0)
        fields = []
        for device_id in range(count):
            collection = muGrid.GlobalFieldCollection(
                [6, 4], nb_ghosts_left=[1, 1], nb_ghosts_right=[1, 1],
                device=muGrid.Device.gpu(device_id))
            a, b = collection.real_field("a"), collection.real_field("b")
            with cupy.cuda.Device(device_id):
                a.sg[...] = device_id + 1
            fields.append((collection, a, b))
        # the last one first, then back and forth
        for device_id in [*reversed(range(count)), *range(count)]:
            _, a, b = fields[device_id]
            assert muGrid.kokkos.vecdot(a, a) == 24 * (device_id + 1) ** 2
            muGrid.kokkos.laplace(a, b)
            assert muGrid.kokkos.vecdot(b, b) == 0
            assert muGrid.kokkos.device_id() == count - 1
        try:
            muGrid.kokkos.ensure_initialized(count)
        except RuntimeError as error:
            assert f"this process sees {count} device" in str(error), error
            print("REFUSED")
        muGrid._muGrid.runtime_shutdown(False)
        assert muGrid.kokkos.state() == "finalized"
        """)
    assert out.returncode == 0, out.stderr
    if "ONE DEVICE" in out.stdout:
        pytest.skip("needs two GPUs")
    assert "REFUSED" in out.stdout, out.stdout + out.stderr
    assert not out.stderr, out.stderr


@with_device
@subprocess_ok
def test_kokkos_started_on_a_named_device_serves_host_fields_first():
    """A process can name the device before a host field starts Kokkos,
    which would take the current one"""
    pytest.importorskip("cupy")  # counts the devices in the subprocess
    out = _run("""
        import muGrid
        import cupy
        if cupy.cuda.runtime.getDeviceCount() < 2:
            print("ONE DEVICE")
            raise SystemExit(0)
        muGrid.kokkos.ensure_initialized(1)
        assert muGrid.kokkos.device_id() == 1
        host = muGrid.GlobalFieldCollection(
            [6, 4], nb_ghosts_left=[1, 1], nb_ghosts_right=[1, 1])
        a = host.real_field("a")
        a.s[...] = 2.0
        assert muGrid.kokkos.vecdot(a, a) == 4 * 6 * 4
        device = muGrid.GlobalFieldCollection(
            [6, 4], nb_ghosts_left=[1, 1], nb_ghosts_right=[1, 1],
            device=muGrid.Device.gpu(1))
        b = device.real_field("b")
        b.set_zero()
        assert muGrid.kokkos.vecdot(b, b) == 0
        print("WORKED")
        """)
    assert out.returncode == 0, out.stderr
    if "ONE DEVICE" in out.stdout:
        pytest.skip("needs two GPUs")
    assert "WORKED" in out.stdout, out.stdout + out.stderr


@with_device
@subprocess_ok
def test_kokkos_with_a_device_backend_needs_a_device():
    """Without a GPU in sight Kokkos cannot start, also not for host fields:
    that is an error with a reason, which names the kernels that go on"""
    out = _run("""
        import muGrid
        host = muGrid.GlobalFieldCollection(
            [6, 4], nb_ghosts_left=[1, 1], nb_ghosts_right=[1, 1])
        a = host.real_field("a")
        a.s[...] = 2.0
        try:
            muGrid.kokkos.vecdot(a, a)
        except RuntimeError as error:
            assert "no device is available" in str(error), error
            assert "MUGRID_KERNEL_BACKEND=native" in str(error), error
            print("REFUSED")
        assert muGrid.kokkos.state() == "not started"
        assert muGrid.linalg.vecdot(a, a) == 4 * 6 * 4
        print("HOST KERNELS WORK")
        """, env={"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "",
                  "ROCR_VISIBLE_DEVICES": "",
                  "MUGRID_KERNEL_BACKEND": "native",
                  "MUGRID_LINALG_BACKEND": ""})
    assert out.returncode == 0, out.stderr
    assert "REFUSED" in out.stdout, out.stdout + out.stderr
    assert "HOST KERNELS WORK" in out.stdout, out.stdout + out.stderr


@with_device
@subprocess_ok
def test_kernels_leave_the_current_device_as_it_was():
    """Kokkos selects a device when it starts, runs a kernel and is
    finalised. A process that has selected another one finds that one
    selected afterwards."""
    pytest.importorskip("cupy")
    out = _run("""
        import muGrid
        import cupy
        runtime = cupy.cuda.runtime
        if runtime.getDeviceCount() < 2:
            print("ONE DEVICE")
            raise SystemExit(0)

        def fields(**kwargs):
            collection = muGrid.GlobalFieldCollection(
                [6, 4], nb_ghosts_left=[1, 1], nb_ghosts_right=[1, 1],
                **kwargs)
            return (collection, collection.real_field("a"),
                    collection.real_field("b"))

        _, host_a, _ = fields()
        host_a.s[...] = 2.0
        first, a, b = fields(device=muGrid.Device.gpu(0))
        with cupy.cuda.Device(0):
            a.sg[...] = 3.0
            b.sg[...] = 1.0
        # Allocating on the second device leaves it selected
        second = fields(device=muGrid.Device.gpu(1))
        runtime.setDevice(1)

        # Starts Kokkos, on the current device
        assert muGrid.kokkos.vecdot(host_a, host_a) == 4 * 6 * 4
        assert muGrid.kokkos.device_id() == 1
        assert runtime.getDevice() == 1, "start-up"
        muGrid.kokkos.laplace(a, b)
        assert runtime.getDevice() == 1, "laplace"
        assert muGrid.kokkos.vecdot(a, a) == 9 * 6 * 4
        assert runtime.getDevice() == 1, "vecdot"
        with cupy.cuda.Device(0):
            assert float(abs(b.s).max()) == 0
        runtime.setDevice(0)
        muGrid.kokkos.laplace(second[1], second[2])
        assert runtime.getDevice() == 0, "the device Kokkos started on"
        runtime.setDevice(1)
        muGrid._muGrid.runtime_shutdown(False)
        assert muGrid.kokkos.state() == "finalized"
        assert runtime.getDevice() == 1, "teardown"
        print("WORKED")
        """)
    assert out.returncode == 0, out.stderr
    if "ONE DEVICE" in out.stdout:
        pytest.skip("needs two GPUs")
    assert "WORKED" in out.stdout, out.stdout + out.stderr


@pytest.mark.skipif(
    not (muGrid.has_kokkos and muGrid.has_gpu),
    reason="needs muGrid with Kokkos and a device backend")
def test_build_names_the_architecture_kokkos_was_configured_for():
    """muGrid's device code is compiled for that one alone, whatever
    CMAKE_CUDA_ARCHITECTURES or CMAKE_HIP_ARCHITECTURES say"""
    assert muGrid.device_arch
    assert "," not in muGrid.device_arch
    options = muGrid.build_info()["options"].split("; ")
    named = [option.split("=", 1)[1] for option in options
             if option.startswith(("CUDA_ARCHITECTURES=",
                                   "HIP_ARCHITECTURES="))]
    assert named == [muGrid.device_arch]


# -- the start-up protocol ------------------------------------------------- #


def _run(code, env=None):
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True,
        text=True, timeout=120, env=dict(os.environ, **(env or {})))


@with_kokkos
@subprocess_ok
def test_kokkos_is_not_started_by_the_import():
    """Neither Kokkos nor MPI nor the runtime: the import must not decide
    the order in which the three come up"""
    result = _run("""
        import muGrid
        print("STATE", muGrid.kokkos.state(), "|", muGrid.runtime_state(),
              "|", muGrid._muGrid.mpi_initialized())
        collection = muGrid.GlobalFieldCollection(
            [6, 4], nb_ghosts_left=[1, 1], nb_ghosts_right=[1, 1])
        a, b = collection.real_field("a"), collection.real_field("b")
        print("STATE", muGrid.kokkos.state(), "|", muGrid.runtime_state())
        muGrid.kokkos.laplace(a, b)
        print("STATE", muGrid.kokkos.state(), "|", muGrid.runtime_state(),
              "|", muGrid._muGrid.runtime_nb_registered())
        """)
    assert result.returncode == 0, result.stderr
    states = [line[6:] for line in result.stdout.splitlines()
              if line.startswith("STATE ")]
    assert states == ["not started | not started | False",
                      "not started | not started",
                      "running | running | 1"]
    assert result.stderr == ""


@with_kokkos
@subprocess_ok
def test_kokkos_starts_once_per_process():
    """After the teardown Kokkos is gone for good; the kernels say so, and
    fields that were used with it are still destroyed cleanly"""
    result = _run("""
        import muGrid
        collection = muGrid.GlobalFieldCollection(
            [6, 4], nb_ghosts_left=[1, 1], nb_ghosts_right=[1, 1])
        a, b = collection.real_field("a"), collection.real_field("b")
        muGrid.kokkos.laplace(a, b)
        muGrid._muGrid.runtime_shutdown(False)
        print("STATE", muGrid.kokkos.state())
        for call in (lambda: muGrid.kokkos.laplace(a, b),
                     lambda: muGrid.kokkos.vecdot(a, b),
                     muGrid.kokkos.ensure_initialized):
            try:
                call()
                print("STARTED AGAIN")
            except RuntimeError as error:
                print("REFUSED", str(error).splitlines()[0])
        del a, b, collection
        """)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "STATE finalized"
    assert len(lines) == 4
    for line in lines[1:]:
        assert line.startswith("REFUSED Kokkos has been finalised")
    assert result.stderr == ""


@with_kokkos
@subprocess_ok
def test_kokkos_is_not_started_after_the_teardown():
    result = _run("""
        import muGrid
        muGrid._muGrid.runtime_shutdown(False)
        try:
            muGrid.kokkos.ensure_initialized()
            print("STARTED")
        except RuntimeError as error:
            print("REFUSED", str(error).splitlines()[0])
        print("STATE", muGrid.kokkos.state())
        """)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "REFUSED muGrid has been torn down; Kokkos is not started after "
        "that, since nothing would finalise it",
        "STATE not started"]


def _fake_second_kokkos():
    """The stand-in for a second copy of Kokkos that the build makes next
    to the C++ tests"""
    build = os.environ.get("TESTS_BUILDDIR")
    found = glob.glob(os.path.join(build, "*mugrid_fake_second_kokkos.*")) \
        if build else []
    if not found:
        pytest.skip("needs TESTS_BUILDDIR, the directory of the built tests")
    return found[0]


@with_kokkos
@subprocess_ok
@pytest.mark.parametrize("visible_to_all", [True, False])
def test_second_copy_of_kokkos_is_refused(visible_to_all):
    """Two copies of Kokkos in one process would each take themselves for
    the only one. A copy another package has loaded is named and Kokkos
    is not started, whether it was loaded for everybody to see or privately,
    as Python loads extension modules."""
    library = _fake_second_kokkos()
    mode = ctypes.RTLD_GLOBAL if visible_to_all else ctypes.RTLD_LOCAL
    result = _run(f"""
        import ctypes
        import muGrid
        print("BEFORE", muGrid.kokkos.find_foreign_kokkos())
        second = ctypes.CDLL({library!r}, mode={int(mode)})
        print("AFTER", len(muGrid.kokkos.find_foreign_kokkos()))
        try:
            muGrid.kokkos.ensure_initialized()
            print("STARTED")
        except RuntimeError as error:
            print("REFUSED", str(error).splitlines()[0])
        print("STATE", muGrid.kokkos.state())
        """)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "BEFORE []"
    assert lines[1] == "AFTER 1"
    assert lines[2].startswith("REFUSED Another copy of Kokkos is loaded")
    assert os.path.basename(library) in lines[2]
    assert lines[3] == "STATE not started"


# -- a build without Kokkos ------------------------------------------------ #


@pytest.mark.skipif(muGrid.has_kokkos, reason="muGrid was built with Kokkos")
def test_build_without_kokkos_says_so():
    assert muGrid.kokkos.state() == "not built"
    assert muGrid.kokkos.backend() == ""
    assert muGrid.kokkos.host_backend() == ""
    assert muGrid.kokkos.device_id() == -1
    assert muGrid.kokkos.version() == ""
    assert muGrid.kokkos.find_foreign_kokkos() == []
    collection = muGrid.GlobalFieldCollection(
        [6, 4], nb_ghosts_left=[1, 1], nb_ghosts_right=[1, 1])
    a, b = collection.real_field("a"), collection.real_field("b")
    for call in (muGrid.kokkos.ensure_initialized,
                 muGrid.kokkos.concurrency,
                 lambda: muGrid.kokkos.laplace(a, b),
                 lambda: muGrid.kokkos.vecdot(a, b)):
        with pytest.raises(RuntimeError, match="built without Kokkos"):
            call()
    # the linear algebra stays on its native kernels
    assert not muGrid.kokkos.linalg_enabled()
    with pytest.raises(RuntimeError, match="built without Kokkos"):
        muGrid.kokkos.set_linalg_enabled(True)
    muGrid.kokkos.set_linalg_enabled(False)
    assert not muGrid.kokkos.linalg_enabled()
    # Nothing was started by asking
    assert muGrid.runtime_state() in ("not started", "running")
