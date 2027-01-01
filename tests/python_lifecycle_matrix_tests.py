"""
The lifecycle matrix: every way a Python process with muGrid in it starts
and ends must end cleanly.

muGrid's runtime (core/runtime.hh) releases what must be gone before MPI is
-- open files -- at whichever comes first: the module's exit handler, or
the start of MPI_Finalize, whoever calls it. This must not depend on who
started MPI, on the order of the imports, on how the process ends, or on
which objects are still alive then. Each cell of the matrix is a process of
its own (the runtime is one per process and its teardown is final), run
directly and under ``mpiexec -n 2``:

* who starts MPI, and in which order the modules are imported
* how the process ends
* what is alive at the end: a distributed FFT engine, a decomposition with
  its fields, and a NetCDF file that was written and never closed, whose
  Python object is never destroyed
* in a build with Kokkos: Kokkos, started by a kernel in the work, with the
  fields the kernel ran on alive

A cell passes if the process exits with the expected code and without an
abort message, if the runtime was torn down exactly as expected, and if the
file holds every frame that was written. Kokkos, where it is built in, must
have been finalised by then, before MPI.

The tests need a process that is not itself under an MPI launcher: a child
that calls MPI_Init there would try to join the launcher's job.
"""

import os
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import muGrid
from muGrid.Parallel import _MPI_LAUNCHER_SIZE_VARS

try:
    import mpi4py  # noqa: F401
    HAS_MPI4PY = True
except ImportError:
    HAS_MPI4PY = False

HAS_MPIEXEC = shutil.which("mpiexec") is not None

pytestmark = pytest.mark.skipif(
    any(var in os.environ for var in _MPI_LAUNCHER_SIZE_VARS),
    reason="a child process would join the MPI launcher's job",
)

# What MPI libraries and C++ runtimes print when a process is torn down in
# the wrong order
ABORT_MARKERS = [
    "after MPI_FINALIZE", "MPI_ABORT", "MPI_Abort", "Segmentation fault",
    "terminate called", "Aborted", "double free", "core dumped",
    "PMPI_", "Fatal error in", "Kokkos::finalize", "Kokkos ERROR",
    "Kokkos::abort",
]

NB_FRAMES = 3

# Runs last of all Python exit handlers, because it is registered first:
# after muGrid's own, so that it sees what that did. (mpi4py finalises MPI
# later still, when the interpreter is gone; the runtime is told by MPI.)
PRELUDE = """
import atexit
import ctypes
import os
import sys

def emit(*parts):
    # One write per line: the ranks of an MPI job share the output, and
    # print() writes a line and its end separately
    sys.stdout.flush()
    os.write(1, (" ".join(str(part) for part in parts) + "\\n").encode())

def _report():
    import muGrid
    m = muGrid._muGrid
    emit("REPORT", muGrid.runtime_state().replace(" ", "_"),
         m.runtime_teardown_trigger() or "-", int(m.mpi_initialized()),
         int(m.mpi_finalized()), len(m.runtime_teardown_errors()),
         m.runtime_nb_registered(), files_open(),
         muGrid.kokkos.state().replace(" ", "_"))

def files_open():
    # The files the work left open, which only the runtime can have closed
    return sum(file.is_open for file in globals().get("files", []))

atexit.register(_report)
"""

# How MPI comes into the process. Each leaves `muGrid` imported and `comm`.
STARTS = {
    # No MPI at all
    "serial": """
        import muGrid
        comm = muGrid.Communicator()
        """,
    # muGrid starts MPI; mpi4py is not in the process
    "mugrid_starts": """
        import muGrid
        comm = muGrid.Communicator.world()
        """,
    # mpi4py starts MPI before muGrid is imported
    "mpi4py_first": """
        from mpi4py import MPI
        import muGrid
        comm = muGrid.Communicator(MPI.COMM_WORLD)
        """,
    # muGrid is imported first, mpi4py starts MPI afterwards
    "mugrid_first_mpi4py_starts": """
        import muGrid
        from mpi4py import MPI
        comm = muGrid.Communicator(MPI.COMM_WORLD)
        """,
    # muGrid starts MPI, mpi4py is imported into the running MPI
    "mugrid_starts_then_mpi4py": """
        import muGrid
        comm = muGrid.Communicator.world()
        from mpi4py import MPI
        assert MPI.Is_initialized()
        """,
}
NEEDS_MPI4PY = {"mpi4py_first", "mugrid_first_mpi4py_starts",
                "mugrid_starts_then_mpi4py"}
# Who finalises MPI at the end: muGrid's exit handler does if muGrid started
# it, before the report; mpi4py does if it started it, after the report
MUGRID_FINALIZES = {"mugrid_starts", "mugrid_starts_then_mpi4py"}

# What the process does and leaves alive. `keep` holds everything; the file
# object gets a reference that is never given back, so that Python never
# destroys it: only the runtime can close the file.
WORK = """
import numpy as np

keep = []
files = []

def work(path):
    nb_grid_pts = [8, 8]
    decomposition = muGrid.CartesianDecomposition(
        comm, nb_grid_pts, [1, comm.size], (1, 1), (1, 1))
    ghosted = decomposition.real_field("ghosted")
    ghosted.p[...] = 1.0
    decomposition.communicate_ghosts(ghosted)
    keep.extend([decomposition, ghosted])

    if muGrid.has_kokkos:
        # Starts Kokkos the first time. The fields stay alive to the end.
        laplacian = decomposition.real_field("laplacian")
        muGrid.kokkos.laplace(ghosted, laplacian)
        assert abs(laplacian.p).max() == 0
        assert muGrid.kokkos.vecdot(ghosted, ghosted) == ghosted.p.size
        assert muGrid.kokkos.state() == "running"
        keep.append(laplacian)

    if hasattr(muGrid, "FFTEngine"):
        engine = muGrid.FFTEngine(nb_grid_pts, comm)
        real = engine.real_space_field("real")
        fourier = engine.fourier_space_field("fourier")
        real.p[...] = 1.0
        engine.fft(real, fourier)
        keep.extend([engine, real, fourier])

    if muGrid.has_netcdf:
        fc = muGrid.GlobalFieldCollection(
            nb_grid_pts, nb_subdomain_grid_pts=nb_grid_pts)
        field = fc.register_real_field("frame-number", 1, "pixel")
        values = np.from_dlpack(field)
        writer = muGrid.FileIONetCDF(path, muGrid.OpenMode.Overwrite, comm)
        writer.register_field_collection(fc)
        for frame in range(%d):
            values[...] = float(frame + 1)
            writer.append_frame().write(["frame-number"])
        ctypes.pythonapi.Py_IncRef(ctypes.py_object(writer))
        keep.extend([fc, field, writer])
        files.append(writer)
    emit("WORKED", muGrid._muGrid.runtime_nb_registered(), files_open())
""" % NB_FRAMES

# How the process ends: (code after the work, exit code, extra environment)
ENDS = {
    "normal": ("work(path)", 0, {}),
    "uncaught_exception": ("""
        work(path)
        raise RuntimeError("the run failed")
        """, 1, {}),
    "sys_exit_inside_the_work": ("""
        def callback():
            sys.exit(3)
        work(path)
        callback()
        """, 3, {}),
    # The same work many times over, as a test suite or a notebook does
    "many_contexts": ("""
        import gc
        for repetition in range(10):
            work(path)
            if muGrid.has_netcdf:
                keep[-1].close()
            del keep[:]
            del files[:]
            gc.collect()
        # Kokkos stays up from its first use to the end of the process
        assert muGrid._muGrid.runtime_nb_registered() == int(
            muGrid.has_kokkos)
        work(path)
        """, 0, {}),
    "finalize_left_to_the_os": ("work(path)", 0,
                                {"MUGRID_MPI_FINALIZE": "0"}),
    # muGrid's MPI is stopped by hand with everything alive; work goes on
    "finalize_mpi_by_hand": ("""
        work(path)
        muGrid.finalize_mpi()
        emit("TRIGGER", muGrid._muGrid.runtime_teardown_trigger(),
             muGrid.Communicator().size, files_open())
        """, 0, {}),
    # The user stops mpi4py's MPI by hand with everything alive
    "mpi4py_finalize_by_hand": ("""
        work(path)
        MPI.Finalize()
        emit("TRIGGER", muGrid._muGrid.runtime_teardown_trigger(),
             muGrid.Communicator().size, files_open())
        """, 0, {}),
}


def _cells():
    for start in STARTS:
        for end in ENDS:
            if end == "finalize_mpi_by_hand" and start != "mugrid_starts":
                continue
            if end == "mpi4py_finalize_by_hand" and start not in (
                    "mpi4py_first", "mugrid_first_mpi4py_starts"):
                continue
            if end == "finalize_left_to_the_os" and start == "serial":
                continue
            for nb_ranks in (1, 2):
                if start == "serial" and nb_ranks > 1:
                    continue
                if end == "finalize_left_to_the_os" and nb_ranks > 1:
                    # A launcher takes a rank that ends without MPI_Finalize
                    # for a crashed one (Open MPI's mpiexec fails the job)
                    continue
                yield start, end, nb_ranks


def _expected_report(start, end):
    """(state, trigger, MPI initialised, MPI finalised) at the last Python
    exit handler"""
    if start == "serial":
        # A NetCDF file of an MPI build goes through MPI (PnetCDF), which
        # muGrid then starts and stops
        # ... and so does Kokkos, which muGrid starts after MPI
        with_mpi = muGrid.has_mpi and (muGrid.has_netcdf or
                                       muGrid.has_kokkos)
        return "torn_down", "python", int(with_mpi), int(with_mpi)
    if end == "finalize_mpi_by_hand":
        return "torn_down", "finalize_mpi", 1, 1
    if end == "mpi4py_finalize_by_hand":
        return "torn_down", "MPI_Finalize", 1, 1
    finalized = start in MUGRID_FINALIZES and end != "finalize_left_to_the_os"
    return "torn_down", "python", 1, int(finalized)


def _run_cell(tmp_path, start, end, nb_ranks):
    code, exit_code, env = ENDS[end]
    path = str(tmp_path / "frames.nc")
    program = "\n".join([
        PRELUDE, textwrap.dedent(STARTS[start]), WORK,
        f"path = {path!r}", textwrap.dedent(code)])
    command = [sys.executable, "-c", program]
    if nb_ranks > 1:
        command = ["mpiexec", "-n", str(nb_ranks), "--oversubscribe"] + command
    # os.environ is Python's copy from interpreter start: a child must not
    # inherit the variables MPI_Init of this process put into the C
    # environment, or it takes itself for part of this process's job
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=300,
        env=dict(os.environ, **env), cwd=str(tmp_path))
    return result, exit_code, path


def _frames_in(path):
    """Number of frames and the values of the last one, read back here"""
    fc = muGrid.GlobalFieldCollection([8, 8], nb_subdomain_grid_pts=[8, 8])
    field = fc.register_real_field("frame-number", 1, "pixel")
    reader = muGrid.FileIONetCDF(path, muGrid.OpenMode.Read,
                                 muGrid.Communicator())
    try:
        reader.register_field_collection(fc)
        nb_frames = len(reader)
        reader.read(nb_frames - 1)
        return nb_frames, np.from_dlpack(field).copy()
    finally:
        reader.close()


@pytest.mark.parametrize("start, end, nb_ranks", list(_cells()))
def test_process_ends_cleanly(tmp_path, start, end, nb_ranks):
    if start != "serial" and not muGrid.has_mpi:
        pytest.skip("needs an MPI build")
    if start in NEEDS_MPI4PY and not HAS_MPI4PY:
        pytest.skip("needs mpi4py")
    if nb_ranks > 1 and not HAS_MPIEXEC:
        pytest.skip("needs mpiexec")

    result, exit_code, path = _run_cell(tmp_path, start, end, nb_ranks)
    context = f"\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"

    # mpiexec reports the first non-zero exit code of its ranks
    assert result.returncode == exit_code, context
    for marker in ABORT_MARKERS:
        assert marker not in result.stderr, f"{marker!r} in stderr{context}"
        assert marker not in result.stdout, f"{marker!r} in stdout{context}"

    lines = result.stdout.splitlines()
    nb_files = int(muGrid.has_netcdf)
    # At the end of the work the file is open, and the runtime knows of it
    # and of Kokkos
    nb_registered = nb_files + int(muGrid.has_kokkos)
    worked = [line for line in lines if line.startswith("WORKED ")]
    assert len(worked) >= nb_ranks, context
    assert worked[-nb_ranks:] == [
        f"WORKED {nb_registered} {nb_files}"] * nb_ranks
    reports = [line.split()[1:] for line in lines
               if line.startswith("REPORT ")]
    assert len(reports) == nb_ranks, context
    state, trigger, initialized, finalized = _expected_report(start, end)
    for report in reports:
        # ... no errors while releasing, nothing left to release, and the
        # file, whose Python object is alive and was never closed, is closed
        # ... and Kokkos is finalised
        assert report == [state, trigger, str(initialized), str(finalized),
                          "0", "0", "0",
                          "finalized" if muGrid.has_kokkos
                          else "not_built"], context
    if end in ("finalize_mpi_by_hand", "mpi4py_finalize_by_hand"):
        # Released when MPI went: the file is closed. Communicators are
        # serial afterwards.
        triggers = [line.split()[1:] for line in lines
                    if line.startswith("TRIGGER ")]
        assert triggers == [[trigger, "1", "0"]] * nb_ranks, context

    if muGrid.has_netcdf:
        # ... and complete
        nb_frames, last = _frames_in(path)
        assert nb_frames == NB_FRAMES, context
        np.testing.assert_array_equal(last, float(NB_FRAMES))


# -- the thread level ------------------------------------------------------ #


def _run(code, env=None):
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True,
        text=True, timeout=120, env=dict(os.environ, **(env or {})))


@pytest.mark.skipif(not (muGrid.has_mpi and HAS_MPI4PY),
                    reason="needs an MPI build and mpi4py")
@pytest.mark.parametrize("level, accepted", [
    ("single", False), ("funneled", False), ("serialized", True),
    ("multiple", True)])
def test_mpi_of_too_low_a_thread_level_is_refused(level, accepted):
    """The binding releases the GIL around MPI calls, which may then come
    from any thread, one at a time: MPI must have been asked for that. An
    MPI that was not is refused when muGrid first meets it, with what to do
    about it, and not used on trust. With MPI running before muGrid is
    imported that is the import, whose default communicators are the
    world's."""
    result = _run(f"""
        import mpi4py
        mpi4py.rc.thread_level = {level!r}
        from mpi4py import MPI
        granted = ["single", "funneled", "serialized", "multiple"][
            MPI.Query_thread()]
        try:
            import muGrid
            comm = muGrid.Communicator(MPI.COMM_WORLD)
            print("ACCEPTED", granted, comm.size,
                  muGrid._muGrid.runtime_attached_to_mpi())
        except ImportError as error:
            print("REFUSED", granted, "|", str(error).splitlines()[0])
        """)
    assert result.returncode == 0, result.stderr
    (line,) = [line for line in result.stdout.splitlines()
               if line.startswith(("ACCEPTED", "REFUSED"))]
    # An MPI library may grant more than it was asked for
    granted = line.split()[1]
    if granted in ("serialized", "multiple"):
        assert line == f"ACCEPTED {granted} 1 True"
    else:
        assert not accepted
        assert line.startswith(f"REFUSED {granted} | ")
        assert f"thread level '{granted}'" in line
        assert "at least 'serialized'" in line
        assert "mpi4py.rc.thread_level" in line


@pytest.mark.skipif(not (muGrid.has_mpi and HAS_MPI4PY),
                    reason="needs an MPI build and mpi4py")
def test_thread_level_is_checked_after_teardown_too():
    """Torn down before MPI started, there is nothing left to release at
    its end, but a communicator made afterwards still calls MPI with the
    GIL released"""
    result = _run("""
        import muGrid
        muGrid._muGrid.runtime_shutdown(False)
        assert muGrid.runtime_state() == "torn down"
        import mpi4py
        mpi4py.rc.thread_level = "single"
        from mpi4py import MPI
        granted = ["single", "funneled", "serialized", "multiple"][
            MPI.Query_thread()]
        try:
            comm = muGrid.Communicator(MPI.COMM_WORLD)
            print("ACCEPTED", granted, comm.size)
        except RuntimeError as error:
            print("REFUSED", granted, "|", str(error).splitlines()[0])
        """)
    assert result.returncode == 0, result.stderr
    (line,) = [line for line in result.stdout.splitlines()
               if line.startswith(("ACCEPTED", "REFUSED"))]
    granted = line.split()[1]
    if granted in ("serialized", "multiple"):
        assert line == f"ACCEPTED {granted} 1"
    else:
        assert line.startswith(f"REFUSED {granted} | ")
        assert "at least 'serialized'" in line


def test_thread_level_the_binding_needs():
    assert muGrid._muGrid.runtime_required_thread_level() == "serialized"


# -- in this process ------------------------------------------------------- #


def test_runtime_is_not_started_by_import():
    result = _run("""
        import muGrid
        print(muGrid.runtime_state(), muGrid.mpi_initialized(),
              muGrid._muGrid.runtime_attached_to_mpi())
        fc = muGrid.GlobalFieldCollection([4, 4])
        fc.real_field("a")
        muGrid.Communicator()
        print(muGrid.runtime_state(), muGrid.mpi_initialized())
        """)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["not started False False",
                                          "not started False"]


@pytest.mark.skipif(not muGrid.has_netcdf, reason="needs NetCDF")
def test_open_files_are_registered_and_closed_ones_are_not(tmp_path):
    registered = muGrid._muGrid.runtime_nb_registered
    before = registered()
    fc = muGrid.GlobalFieldCollection([4, 4], nb_subdomain_grid_pts=[4, 4])
    fc.register_real_field("a", 1, "pixel")
    files = [muGrid.FileIONetCDF(str(tmp_path / f"{i}.nc"),
                                 muGrid.OpenMode.Overwrite,
                                 muGrid.Communicator())
             for i in range(3)]
    assert registered() == before + 3
    assert all(file.is_open for file in files)
    files[0].close()
    assert registered() == before + 2
    assert not files[0].is_open
    files[0].close()  # closing twice is not an error
    assert registered() == before + 2
    del files[1]  # destroyed while open
    assert registered() == before + 1
    files[-1].close()
    assert registered() == before
    assert muGrid.runtime_state() == "running"


# -- with a GPU ------------------------------------------------------------ #

# The same question with device memory and a GPU runtime in the process,
# and with CuPy, which has a memory pool and exit handlers of its own,
# imported before or after muGrid.
GPU_WORK = """
keep = []

def work(path):
    device = muGrid.Device.gpu()
    decomposition = muGrid.CartesianDecomposition(
        comm, [16, 16], [1, comm.size], (1, 1), (1, 1), device=device)
    ghosted = decomposition.real_field("ghosted")
    decomposition.communicate_ghosts(ghosted)
    fc = muGrid.GlobalFieldCollection([16, 16], device=device)
    field = fc.real_field("on-device")
    keep.extend([decomposition, ghosted, fc, field])
    if "cupy" in sys.modules:
        import cupy
        ghosted.p[...] = 1.0
        decomposition.communicate_ghosts(ghosted)
        keep.append(cupy.ones(1024) + cupy.asarray(field.s).sum())
    emit("WORKED")
"""


def _gpu_cells():
    for start in ("serial", "mugrid_starts", "mpi4py_first"):
        for cupy_import in ("no_cupy", "cupy_first", "cupy_last"):
            for end in ("normal", "uncaught_exception"):
                for nb_ranks in (1, 2):
                    if start == "serial" and nb_ranks > 1:
                        continue
                    yield start, cupy_import, end, nb_ranks


@pytest.mark.parametrize("start, cupy_import, end, nb_ranks",
                         list(_gpu_cells()))
def test_process_with_gpu_ends_cleanly(tmp_path, start, cupy_import, end,
                                       nb_ranks):
    if not muGrid.is_gpu_available():
        pytest.skip("needs a GPU")
    if start != "serial" and not muGrid.has_mpi:
        pytest.skip("needs an MPI build")
    if start in NEEDS_MPI4PY and not HAS_MPI4PY:
        pytest.skip("needs mpi4py")
    if nb_ranks > 1 and not HAS_MPIEXEC:
        pytest.skip("needs mpiexec")
    if cupy_import != "no_cupy":
        pytest.importorskip("cupy")

    code, exit_code, env = ENDS[end]
    program = "\n".join([
        PRELUDE,
        "import cupy" if cupy_import == "cupy_first" else "",
        textwrap.dedent(STARTS[start]),
        "import cupy" if cupy_import == "cupy_last" else "",
        GPU_WORK, "path = None", textwrap.dedent(code)])
    command = [sys.executable, "-c", program]
    if nb_ranks > 1:
        command = ["mpiexec", "-n", str(nb_ranks), "--oversubscribe"] + command
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=300,
        env=dict(os.environ, **env), cwd=str(tmp_path))
    context = f"\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"

    assert result.returncode == exit_code, context
    for marker in ABORT_MARKERS:
        assert marker not in result.stderr, f"{marker!r} in stderr{context}"
    lines = result.stdout.splitlines()
    assert lines.count("WORKED") == nb_ranks, context
    reports = [line.split()[1:] for line in lines
               if line.startswith("REPORT ")]
    assert len(reports) == nb_ranks, context
    with_mpi = int(start != "serial")
    finalized = int(start in MUGRID_FINALIZES)
    # The device work does not use Kokkos, which is then never started
    kokkos = "not_started" if muGrid.has_kokkos else "not_built"
    for report in reports:
        assert report == ["torn_down", "python", str(with_mpi),
                          str(finalized), "0", "0", "0", kokkos], context


# Device memory and Kokkos in one process: the Kokkos kernels run on the
# device fields, Kokkos is finalised at the teardown and the device memory
# is freed after it.
GPU_KOKKOS_WORK = """
keep = []

def work(path):
    device = muGrid.Device.gpu()
    decomposition = muGrid.CartesianDecomposition(
        comm, [16, 16], [1, comm.size], (1, 1), (1, 1), device=device)
    ghosted = decomposition.real_field("ghosted")
    laplacian = decomposition.real_field("laplacian")
    # Array views of device fields are CuPy arrays: a process without CuPy
    # must not touch them, or it would import CuPy after all
    with_cupy = "cupy" in sys.modules
    if with_cupy:
        ghosted.p[...] = 1.0
    else:
        ghosted.set_zero()
    laplacian.set_zero()
    decomposition.communicate_ghosts(ghosted)
    # Starts Kokkos the first time, on the device of the fields
    muGrid.kokkos.laplace(ghosted, laplacian)
    assert muGrid.kokkos.vecdot(laplacian, laplacian) == 0
    if with_cupy:
        assert float(abs(laplacian.p).max()) == 0
        assert muGrid.kokkos.vecdot(ghosted, ghosted) == ghosted.p.size
    else:
        assert muGrid.kokkos.vecdot(ghosted, ghosted) == 0
        assert "cupy" not in sys.modules
    assert muGrid.kokkos.state() == "running"
    assert muGrid.kokkos.device_id() == 0
    # ... and a host field in the same process
    host = muGrid.CartesianDecomposition(
        comm, [16, 16], [1, comm.size], (1, 1), (1, 1))
    on_host = host.real_field("on-host")
    on_host.p[...] = 2.0
    assert muGrid.kokkos.vecdot(on_host, on_host) == 4 * on_host.p.size
    keep.extend([decomposition, ghosted, laplacian, host, on_host])
    if with_cupy:
        import cupy
        keep.append(cupy.ones(1024) + cupy.asarray(ghosted.s).sum())
    emit("WORKED")
"""


@pytest.mark.parametrize("start, cupy_import, end, nb_ranks",
                         list(_gpu_cells()))
def test_process_with_gpu_and_kokkos_ends_cleanly(tmp_path, start,
                                                  cupy_import, end,
                                                  nb_ranks):
    if not muGrid.has_kokkos:
        pytest.skip("muGrid was built without Kokkos")
    if not muGrid.is_gpu_available():
        pytest.skip("needs a GPU")
    if start != "serial" and not muGrid.has_mpi:
        pytest.skip("needs an MPI build")
    if start in NEEDS_MPI4PY and not HAS_MPI4PY:
        pytest.skip("needs mpi4py")
    if nb_ranks > 1 and not HAS_MPIEXEC:
        pytest.skip("needs mpiexec")
    if cupy_import != "no_cupy":
        pytest.importorskip("cupy")

    code, exit_code, env = ENDS[end]
    program = "\n".join([
        PRELUDE,
        "import cupy" if cupy_import == "cupy_first" else "",
        textwrap.dedent(STARTS[start]),
        "import cupy" if cupy_import == "cupy_last" else "",
        GPU_KOKKOS_WORK, "path = None", textwrap.dedent(code)])
    command = [sys.executable, "-c", program]
    if nb_ranks > 1:
        command = ["mpiexec", "-n", str(nb_ranks), "--oversubscribe"] + command
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=300,
        env=dict(os.environ, **env), cwd=str(tmp_path))
    context = f"\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"

    assert result.returncode == exit_code, context
    for marker in ABORT_MARKERS:
        assert marker not in result.stderr, f"{marker!r} in stderr{context}"
    lines = result.stdout.splitlines()
    assert lines.count("WORKED") == nb_ranks, context
    reports = [line.split()[1:] for line in lines
               if line.startswith("REPORT ")]
    assert len(reports) == nb_ranks, context
    state, trigger, initialized, finalized = _expected_report(start, end)
    for report in reports:
        assert report == [state, trigger, str(initialized), str(finalized),
                          "0", "0", "0", "finalized"], context
