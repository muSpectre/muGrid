"""
The benchmark database (examples/benchmark_db.py): the build and job
provenance of a run, the peak memory of a data point, and that rows written
before those columns existed stay readable.
"""

import csv
import errno
import json
import multiprocessing
import os
import re
import stat
import subprocess
import sys
import types

import pytest

import muGrid
from muGrid.Parallel import _MPI_LAUNCHER_SIZE_VARS

EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                        "examples")
sys.path.insert(0, EXAMPLES)
import benchmark_db as db  # noqa: E402

# A child process that starts MPI would try to join the launcher's job
subprocess_ok = pytest.mark.skipif(
    any(var in os.environ for var in _MPI_LAUNCHER_SIZE_VARS),
    reason="a child process would join the MPI launcher's job",
)

BUILD = {"compiler": "GNU 13.3.0", "build_type": "Release",
         "mpi": "Open MPI v4.1.6", "gpu_runtime": "none",
         "libraries": "Eigen 5.0.1; NumPy 2.3.0", "nodes": 2,
         "library_version": "1.7.2",
         "build_options": "CXXFLAGS=; arch=default; coverage=OFF"}
PROV = {"timestamp": "2026-12-31T00:00:00", "version": "1.7.2",
        "commit": "abcdef0", "dirty": 0, "cpu": "some CPU (8 logical cores)",
        "gpu": "none", **BUILD,
        "build_id": "1.7.2 | CXXFLAGS=; coverage=OFF"}
POINT = {"benchmark": "homogenization", "study": "time_vs_size",
         "label": "cpu1", "device": "cpu", "nranks": 1, "dim": 3, "n": 16,
         "precision": "double", "maxiter": 10}


# -- how muGrid was built -------------------------------------------------- #


def test_build_info_names_the_build():
    info = muGrid.build_info()
    assert set(info) == {"version", "compiler", "build_type", "gpu_runtime",
                         "eigen", "options", "mpi", "netcdf"}
    assert all(isinstance(value, str) for value in info.values())
    assert info["version"] == muGrid.__version__
    # CMake always knows the compiler: "<identification> <version>"
    name, version = info["compiler"].rsplit(" ", 1)
    assert name and version[0].isdigit()
    assert bool(info["mpi"]) == muGrid.has_mpi
    assert bool(info["gpu_runtime"]) == muGrid.has_gpu
    assert bool(info["netcdf"]) == muGrid.has_netcdf
    # One line each: they become cells of a table. Commas are fine (the CSV
    # writer quotes them), and flags such as -fsanitize=address,undefined
    # have them.
    assert not any("\n" in value or "\r" in value for value in info.values())


def test_build_info_does_not_start_mpi():
    out = subprocess.run(
        [sys.executable, "-c",
         "import muGrid; muGrid.build_info(); print(muGrid.mpi_initialized())"],
        capture_output=True, text=True, timeout=120, env=dict(os.environ),
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["False"]


def test_build_metadata_is_that_of_this_build(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_NUM_NODES", raising=False)
    monkeypatch.delenv("SLURM_NNODES", raising=False)
    meta = db.build_metadata()
    info = muGrid.build_info()
    assert list(meta) == db.BUILD_FIELDS + ["build_id"]
    # What identifies the loaded muGrid to the cache of data points
    version = info["version"]
    if version == "unknown" or version.endswith("-dirty"):
        # Such a version does not say which code was compiled
        assert meta["build_id"] == ""
    else:
        assert meta["build_id"] == f"{version} | {info['options']}"
    assert info["options"].startswith("CXXFLAGS=")
    assert meta["compiler"] == info["compiler"]
    assert meta["build_type"] == info["build_type"]
    assert meta["mpi"] == (info["mpi"] or "none")
    assert meta["gpu_runtime"] == (info["gpu_runtime"] or "none")
    assert "NumPy " in meta["libraries"]
    assert meta["nodes"] == 1
    # What was compiled, which need not be what is checked out
    assert meta["library_version"] == info["version"]
    assert meta["build_options"] == info["options"]


def test_node_count_comes_from_the_batch_system(monkeypatch):
    monkeypatch.delenv("SLURM_NNODES", raising=False)
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "16")
    assert db.job_nodes() == 16
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "not a number")
    assert db.job_nodes() == 1


def test_build_metadata_is_blank_if_mugrid_cannot_be_asked(monkeypatch):
    monkeypatch.setattr(db, "_BUILD_QUERY", "raise SystemExit(1)")
    monkeypatch.delenv("SLURM_JOB_NUM_NODES", raising=False)
    monkeypatch.delenv("SLURM_NNODES", raising=False)
    meta = db.build_metadata()
    assert meta == {**{key: "" for key in db.BUILD_FIELDS}, "nodes": 1,
                    "build_id": ""}


def test_unknown_build_is_reported_with_its_reason(monkeypatch, capsys):
    monkeypatch.setattr(db, "_BUILD_QUERY", "raise RuntimeError('no muGrid')")
    db.build_metadata()
    warning = capsys.readouterr().err
    assert "could not ask muGrid how it was built" in warning
    assert "RuntimeError: no muGrid" in warning


def test_run_provenance_has_every_provenance_field():
    prov = db.run_provenance(timestamp="2026-12-31T00:00:00")
    # ... and the identity of the build, which goes to the cache of data
    # points and not into a column
    assert set(prov) == set(db.PROVENANCE_FIELDS) | {"build_id"}
    assert "build_id" not in db.FIELDS
    assert set(db.PROVENANCE_FIELDS) <= set(db.FIELDS)


# -- the CSV file ---------------------------------------------------------- #


def test_rows_round_trip_with_build_and_memory_columns(tmp_path):
    path = str(tmp_path / "results.csv")
    row = {**PROV, **POINT, "npts": 4096, "iters": 10, "secs": 1.5,
           "host_mem_gb": 0.25, "device_mem_gb": 0.125, "status": "ok"}
    db.append_rows([row], path)
    (loaded,) = db.load(path)
    for key, value in BUILD.items():
        assert loaded[key] == value
    assert loaded["host_mem_gb"] == 0.25
    assert loaded["device_mem_gb"] == 0.125


def test_file_without_the_new_columns_is_migrated(tmp_path):
    path = str(tmp_path / "results.csv")
    old_fields = [f for f in db.FIELDS
                  if f not in db.BUILD_FIELDS + ["host_mem_gb",
                                                 "device_mem_gb"]]
    old_row = {**{k: PROV[k] for k in ("version", "commit", "dirty", "cpu",
                                       "gpu")},
               "timestamp": "2026-06-28T00:00:00", **POINT, "secs": 2.5}
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=old_fields,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerow(old_row)

    db.append_rows([{**PROV, **POINT, "secs": 1.5, "host_mem_gb": 0.25}],
                   path)

    with open(path, newline="") as fh:
        assert next(csv.reader(fh)) == db.FIELDS
    old, new = db.load(path)
    assert old["secs"] == 2.5 and new["secs"] == 1.5
    # The old row keeps its values and has blank cells in the new columns
    assert old["cpu"] == PROV["cpu"]
    assert old["compiler"] == "" and old["nodes"] is None
    assert old["host_mem_gb"] is None
    assert new["compiler"] == BUILD["compiler"] and new["nodes"] == 2
    assert new["host_mem_gb"] == 0.25 and new["device_mem_gb"] is None


def _append_in_a_process(path, writer, nb_appends):
    for i in range(nb_appends):
        db.append_rows([{**PROV, **POINT, "label": f"writer-{writer}",
                         "n": i}], path)


def test_concurrent_writers_lose_no_rows_while_migrating(tmp_path):
    """Jobs that append to one database at the same time: the one that
    migrates an old header must not write back what it read before another
    one appended"""
    pytest.importorskip("fcntl")
    path = str(tmp_path / "results.csv")
    old_fields = [f for f in db.FIELDS if f not in db.BUILD_FIELDS]
    nb_old, nb_writers, nb_appends = 200, 8, 25
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=old_fields,
                                extrasaction="ignore")
        writer.writeheader()
        for i in range(nb_old):
            writer.writerow({**POINT, "label": "old", "n": i})

    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=_append_in_a_process,
                                 args=(path, w, nb_appends))
                 for w in range(nb_writers)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(300)
        assert process.exitcode == 0

    with open(path, newline="") as fh:
        assert next(csv.reader(fh)) == db.FIELDS
    rows = db.load(path)
    assert len(rows) == nb_old + nb_writers * nb_appends
    assert sorted(r["n"] for r in rows if r["label"] == "old") == list(
        range(nb_old))
    for w in range(nb_writers):
        assert sorted(r["n"] for r in rows
                      if r["label"] == f"writer-{w}") == list(range(nb_appends))
    assert not [name for name in os.listdir(tmp_path) if name.endswith(".tmp")]


def test_append_starts_a_file_that_only_the_lock_created(tmp_path):
    path = str(tmp_path / "results.csv")
    open(path, "w").close()  # exists, but has no header yet
    db.append_rows([{**PROV, **POINT, "secs": 1.5}], path)
    with open(path, newline="") as fh:
        assert next(csv.reader(fh)) == db.FIELDS
    assert [r["secs"] for r in db.load(path)] == [1.5]


def _libraries(monkeypatch, tmp_path, providers, versions):
    """`libraries` as the build query finds it, for the given installed
    distributions (import name -> distributions that provide it)"""
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "muGrid.py").write_text(
        "def build_info():\n    return {'eigen': '5.0.1'}\n")
    (stub / "sitecustomize.py").write_text(
        "from importlib import metadata\n"
        f"metadata.packages_distributions = lambda: {providers!r}\n"
        "metadata.distributions = lambda: []\n"
        f"metadata.version = lambda name: {versions!r}[name]\n")
    monkeypatch.setenv("PYTHONPATH", str(stub))
    return db.build_metadata()["libraries"]


def test_migration_keeps_the_permissions_of_the_database(tmp_path):
    """Who may read and write the results does not depend on the umask of
    the job that happens to migrate them"""
    if sys.platform == "win32":
        pytest.skip("no permission bits to keep")
    path = str(tmp_path / "results.csv")
    with open(path, "w", newline="") as fh:
        fh.write("timestamp,benchmark,secs\n2026-01-01T00:00:00,old,1.5\n")
    os.chmod(path, 0o660)
    old_umask = os.umask(0o022)
    try:
        db.append_rows([{**PROV, **POINT, "secs": 2.5}], path)
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o660
    assert [r["secs"] for r in db.load(path)] == [1.5, 2.5]
    assert sorted(os.listdir(tmp_path)) == ["results.csv", "results.csv.lock"]
    # Whoever may write the database can open the lock of its writers
    assert stat.S_IMODE(os.stat(path + ".lock").st_mode) == 0o660
    assert os.stat(path + ".lock").st_gid == os.stat(path).st_gid


def test_lock_file_is_shared_from_the_moment_it_exists(tmp_path, monkeypatch):
    """Another writer of the database's group may arrive at any time: the
    lock must never exist under its name with the creator's umask only"""
    if sys.platform == "win32":
        pytest.skip("no permission bits to keep")
    path = str(tmp_path / "results.csv")
    with open(path, "w", newline="") as fh:
        fh.write(",".join(db.FIELDS) + "\n")
    os.chmod(path, 0o660)
    seen = []
    real_link = os.link

    def link(source, target, **kwargs):
        real_link(source, target, **kwargs)
        seen.append(stat.S_IMODE(os.stat(target).st_mode))

    monkeypatch.setattr(os, "link", link)
    old_umask = os.umask(0o077)
    try:
        db.append_rows([{**PROV, **POINT, "secs": 2.5}], path)
        # An existing lock is left as it is, also by a later writer
        os.chmod(path + ".lock", 0o640)
        db.append_rows([{**PROV, **POINT, "secs": 3.5}], path)
    finally:
        os.umask(old_umask)
    assert seen == [0o660]
    assert stat.S_IMODE(os.stat(path + ".lock").st_mode) == 0o640
    assert sorted(os.listdir(tmp_path)) == ["results.csv", "results.csv.lock"]
    assert [r["secs"] for r in db.load(path)] == [2.5, 3.5]


def test_migration_goes_ahead_if_the_group_cannot_be_kept(
        tmp_path, monkeypatch, capsys):
    """The rows of a finished job are not held back for the group of the
    file: the migration says that it could not keep it"""
    if not hasattr(os, "chown"):
        pytest.skip("no groups to keep")
    path = str(tmp_path / "results.csv")
    with open(path, "w", newline="") as fh:
        fh.write("timestamp,benchmark,secs\n2026-01-01T00:00:00,old,1.5\n")
    real_stat = os.stat
    asked = []

    def stat_other_group(target, *args, **kwargs):
        status = real_stat(target, *args, **kwargs)
        if str(target).endswith(".tmp"):
            return os.stat_result(
                (*status[:5], status.st_gid + 1, *status[6:10]))
        return status

    def chown(target, uid, gid):
        asked.append((uid, gid))
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "stat", stat_other_group)
    monkeypatch.setattr(os, "chown", chown)
    db.append_rows([{**PROV, **POINT, "secs": 2.5}], path)
    monkeypatch.undo()
    # Asked for the group of the database, for the replacement and the lock
    assert asked and set(asked) == {(-1, os.stat(path).st_gid)}
    assert "could not be given its previous group" in capsys.readouterr().err
    assert [r["secs"] for r in db.load(path)] == [1.5, 2.5]


def test_writers_through_a_link_share_the_file_and_its_lock(tmp_path):
    """A migration replaces the file it is given. Given a link, it would
    replace the link, and writers using the two names would part ways."""
    if sys.platform == "win32":
        pytest.skip("links need privileges there")
    (tmp_path / "data").mkdir()
    (tmp_path / "work").mkdir()
    path = tmp_path / "data" / "results.csv"
    path.write_text("timestamp,benchmark,secs\n2026-01-01T00:00:00,old,1.5\n")
    link = tmp_path / "work" / "results.csv"
    link.symlink_to(path)
    db.append_rows([{**PROV, **POINT, "secs": 2.5}], str(link))
    db.append_rows([{**PROV, **POINT, "secs": 3.5}], str(path))
    assert link.is_symlink()
    assert [r["secs"] for r in db.load(str(path))] == [1.5, 2.5, 3.5]
    assert os.listdir(tmp_path / "work") == ["results.csv"]
    assert sorted(os.listdir(tmp_path / "data")) == ["results.csv",
                                                     "results.csv.lock"]


def _fail_flock(monkeypatch, code):
    fcntl = pytest.importorskip("fcntl")

    def flock(lock_file, operation):
        if operation == fcntl.LOCK_EX:
            raise OSError(code, os.strerror(code))

    monkeypatch.setattr(fcntl, "flock", flock)


def test_writer_stops_if_the_lock_cannot_be_taken(tmp_path, monkeypatch):
    """Another writer may hold the lock: writing regardless could migrate the
    file from a stale copy and lose that writer's rows"""
    path = str(tmp_path / "results.csv")
    with open(path, "w", newline="") as fh:
        fh.write("timestamp,benchmark,secs\n2026-01-01T00:00:00,old,1.5\n")
    _fail_flock(monkeypatch, errno.ENOLCK)
    with pytest.raises(OSError) as error:
        db.append_rows([{**PROV, **POINT, "secs": 2.5}], path)
    assert error.value.errno == errno.ENOLCK
    with open(path) as fh:
        assert fh.read().splitlines() == ["timestamp,benchmark,secs",
                                          "2026-01-01T00:00:00,old,1.5"]


def test_writer_runs_unlocked_where_locks_do_not_exist(tmp_path, monkeypatch):
    path = str(tmp_path / "results.csv")
    _fail_flock(monkeypatch, errno.ENOTSUP)
    db.append_rows([{**PROV, **POINT, "secs": 2.5}], path)
    assert [r["secs"] for r in db.load(path)] == [2.5]


def test_appending_results_does_not_make_the_checkout_dirty(
        tmp_path, monkeypatch):
    """The database is tracked and every study appends to it. If that made
    the checkout dirty, the second study of a job could not use the cache."""
    def git(*args):
        subprocess.run(["git", *args], cwd=str(tmp_path), check=True,
                       capture_output=True, env=dict(os.environ))

    try:
        git("init", "-q")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git is not available")
    database = tmp_path / "benchmarks" / "results.csv"
    database.parent.mkdir()
    database.write_text("timestamp\n")
    (tmp_path / "source.py").write_text("x = 1\n")
    git("add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@example.org", "commit",
        "-q", "-m", "initial")
    monkeypatch.setattr(db, "REPO_ROOT", str(tmp_path))
    monkeypatch.setattr(db, "DB_PATH", str(database))
    assert db.git_dirty() == 0
    database.write_text("timestamp\n2026-12-31T00:00:00\n")
    (tmp_path / "benchmarks" / "results.csv.lock").write_text("")
    assert db.git_dirty() == 0
    # Nor does a database of its own that a run is told to write (`--db`),
    # with the lock of its writers, if the run says which one it is
    other = tmp_path / "scratch [1].csv"
    other.write_text("timestamp\n")
    (tmp_path / "scratch [1].csv.lock").write_text("")
    assert db.git_dirty() == 1
    assert db.git_dirty(str(other)) == 0
    assert db.git_dirty(str(tmp_path.parent / "elsewhere.csv")) == 1
    other.unlink()
    (tmp_path / "scratch [1].csv.lock").unlink()
    if sys.platform != "win32":
        # Given a link, the run writes the file it points to
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "linked.csv").write_text("timestamp\n")
        (tmp_path / "data" / "linked.csv.lock").write_text("")
        (tmp_path / "alias.csv").symlink_to(tmp_path / "data" / "linked.csv")
        git("add", "alias.csv")
        git("-c", "user.name=t", "-c", "user.email=t@example.org", "commit",
            "-q", "-m", "link")
        assert db.git_dirty(str(tmp_path / "alias.csv")) == 0
        (tmp_path / "alias.csv").unlink()
        git("-c", "user.name=t", "-c", "user.email=t@example.org", "commit",
            "-q", "-a", "-m", "no link")
        for name in ("linked.csv", "linked.csv.lock"):
            (tmp_path / "data" / name).unlink()
    # ... but an edited source still does
    (tmp_path / "source.py").write_text("x = 2\n")
    assert db.git_dirty() == 1


@pytest.mark.parametrize("providers, expected", [
    # CuPy's distribution is named after its GPU toolkit
    ({"numpy": ["numpy"], "cupy": ["cupy-cuda12x"]},
     "Eigen 5.0.1; NumPy 2.3.0; CuPy 13.4.0 (cupy-cuda12x)"),
    # A distribution that merely starts with "cupy" is not CuPy
    ({"numpy": ["numpy"], "cupy_xarray": ["cupy-xarray"]},
     "Eigen 5.0.1; NumPy 2.3.0"),
    ({"numpy": ["numpy"], "cupy": ["cupy-cuda12x"],
      "cupy_xarray": ["cupy-xarray"]},
     "Eigen 5.0.1; NumPy 2.3.0; CuPy 13.4.0 (cupy-cuda12x)"),
    # Two providers of one import: which one is loaded is not known
    ({"numpy": ["numpy"], "cupy": ["cupy-cuda11x", "cupy-cuda12x"]},
     "Eigen 5.0.1; NumPy 2.3.0"),
])
def test_library_versions_are_those_of_what_is_imported(
        monkeypatch, tmp_path, providers, expected):
    versions = {"numpy": "2.3.0", "cupy-cuda12x": "13.4.0",
                "cupy-cuda11x": "13.3.0", "cupy-xarray": "0.1.4"}
    assert _libraries(monkeypatch, tmp_path, providers, versions) == expected


def test_library_is_found_if_its_distribution_lists_no_top_level(
        monkeypatch, tmp_path):
    """Python 3.10 does not list NumPy 2 among the providers of imports"""
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "sitecustomize.py").write_text(
        "from importlib import metadata\n"
        "metadata.packages_distributions = lambda: {}\n")
    # In front of what the child inherits; it finds muGrid as this process
    # does, which may be through the working directory
    inherited = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", str(stub) if not inherited
                       else os.pathsep.join([str(stub), inherited]))
    import numpy

    assert f"NumPy {numpy.__version__}" in db.build_metadata(
        )["libraries"].split("; ")


def test_build_is_recorded_if_the_libraries_cannot_be_looked_up(
        monkeypatch, tmp_path):
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "muGrid.py").write_text(
        "def build_info():\n"
        "    return {'eigen': '5.0.1', 'compiler': 'GNU 13.3.0',\n"
        "            'build_type': 'Release', 'mpi': '', 'gpu_runtime': ''}\n")
    (stub / "sitecustomize.py").write_text(
        "from importlib import metadata\n"
        "def broken(*args):\n"
        "    raise RuntimeError('no metadata')\n"
        "metadata.packages_distributions = lambda: {'numpy': ['numpy']}\n"
        "metadata.version = broken\n"
        "metadata.distributions = broken\n")
    monkeypatch.setenv("PYTHONPATH", str(stub))
    meta = db.build_metadata()
    assert meta["compiler"] == "GNU 13.3.0"
    assert meta["build_type"] == "Release"
    assert meta["libraries"] == "Eigen 5.0.1"


@subprocess_ok
def test_libraries_are_found_if_the_import_map_cannot_be_built(
        monkeypatch, tmp_path):
    """Building the map of imports reads every installed distribution, and
    one broken installation fails it. The build is recorded all the same,
    and the libraries are found in the files of their distributions."""
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "sitecustomize.py").write_text(
        "from importlib import metadata\n"
        "def broken():\n"
        "    raise RuntimeError('unreadable installation')\n"
        "metadata.packages_distributions = broken\n")
    inherited = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", str(stub) + (
        os.pathsep + inherited if inherited else ""))
    meta = db.build_metadata()
    assert meta["compiler"] == muGrid.build_info()["compiler"]
    assert meta["build_id"] == db._build_id(muGrid.build_info())
    import numpy
    assert f"NumPy {numpy.__version__}" in meta["libraries"].split("; ")


# -- the per-point cache --------------------------------------------------- #


def test_cache_keeps_the_build_of_the_measurement(tmp_path):
    cache = str(tmp_path / "cache")
    result = {"npts": 4096, "iters": 10, "secs": 1.5, "host_mem_gb": 0.25}
    measured, from_cache = db.cached_point(POINT, PROV, lambda: result,
                                           cache_dir=cache)
    assert measured == result and not from_cache

    def never():
        raise AssertionError("a cached point must not be measured again")

    replayed, from_cache = db.cached_point(POINT, PROV, never, cache_dir=cache)
    assert replayed == result and from_cache

    # Aggregated later, e.g. from a login node: the node count is the job's
    later = {**PROV, "timestamp": "2027-01-01T00:00:00", "nodes": 1}
    (row,) = db.cache_rows("homogenization", ["time_vs_size"], later,
                           cache_dir=cache)
    assert row["timestamp"] == later["timestamp"]
    for key, value in BUILD.items():
        assert row[key] == value
    assert row["host_mem_gb"] == 0.25 and row["status"] == "ok"


@pytest.mark.parametrize("version, known", [
    ("1.7.2", True), ("0.109.0-56-gf1774dbd", True),
    # Local edits, or a source archive: the version is the same whatever the
    # code is
    ("0.109.0-56-gf1774dbd-dirty", False), ("unknown", False), ("", False),
])
def test_only_a_known_unmodified_revision_identifies_a_build(version, known):
    info = {"version": version, "options": "CXXFLAGS=; coverage=OFF"}
    assert bool(db._build_id(info)) == known
    assert db._build_id({"version": "1.7.2"}) == ""


@pytest.mark.parametrize("changed", [
    {"build_type": "Debug"}, {"compiler": "Clang 19.1.0"},
    {"mpi": "MPICH Version: 4.2.0"}, {"gpu_runtime": "CUDA 12.6.85"},
    {"libraries": "Eigen 5.0.1; NumPy 2.4.0"}, {"nodes": 4},
    # The same commit is checked out, but the muGrid that is installed was
    # compiled from another revision, or is instrumented, or tuned
    {"build_id": "1.7.1 | CXXFLAGS=; coverage=OFF"},
    {"build_id": "1.7.2 | CXXFLAGS=; coverage=ON"},
    {"build_id": "1.7.2 | CXXFLAGS=; arch=-march=native; coverage=OFF"},
    # The same build on another node type of the cluster
    {"cpu": "another CPU (192 logical cores)"}, {"gpu": "4x some GPU"},
])
def test_another_build_or_machine_does_not_replay(tmp_path, changed):
    """The caller writes a replayed result into a row with its own build and
    hardware"""
    cache = str(tmp_path / "cache")
    db.cached_point(POINT, PROV, lambda: {"secs": 1.5}, cache_dir=cache)
    other = {**PROV, **changed}
    result, from_cache = db.cached_point(POINT, other, lambda: {"secs": 9.0},
                                         cache_dir=cache)
    assert result == {"secs": 9.0} and not from_cache
    result, from_cache = db.cached_point(POINT, other, lambda: None,
                                         cache_dir=cache)
    assert result == {"secs": 9.0} and from_cache
    # ... and the first one still has its own: sweeps of two builds, or on
    # two node types, that overlap do not take each other's finished points
    result, from_cache = db.cached_point(POINT, PROV, lambda: None,
                                         cache_dir=cache)
    assert result == {"secs": 1.5} and from_cache


def test_aggregation_leaves_out_points_of_another_build(tmp_path):
    """A run is rendered with one provenance: all its rows must share it"""
    cache = str(tmp_path / "cache")
    debug = {**PROV, "build_type": "Debug"}
    db.cached_point(POINT, PROV, lambda: {"secs": 1.5}, cache_dir=cache)
    db.cached_point({**POINT, "n": 32}, debug, lambda: {"secs": 9.0},
                    cache_dir=cache)
    db.cached_point(POINT, debug, lambda: {"secs": 8.0}, cache_dir=cache)
    (row,) = db.cache_rows("homogenization", ["time_vs_size"], PROV,
                           cache_dir=cache)
    assert (row["n"], row["secs"], row["build_type"]) == (16, 1.5, "Release")
    rows = db.cache_rows("homogenization", ["time_vs_size"], debug,
                         cache_dir=cache)
    assert sorted((row["n"], row["secs"], row["build_type"])
                  for row in rows) == [(16, 8.0, "Debug"), (32, 9.0, "Debug")]


def test_aggregation_takes_one_measurement_of_a_point(tmp_path, monkeypatch):
    """Jobs on different node counts can measure the same point with the
    same build on the same machine. From a login node the latest is taken,
    with the node count of its job."""
    cache = str(tmp_path / "cache")
    clock = iter(["2026-12-30T10:00:00", "2026-12-31T10:00:00"])
    monkeypatch.setattr(db, "now_iso", lambda: next(clock))
    db.cached_point(POINT, {**PROV, "nodes": 4}, lambda: {"secs": 1.5},
                    cache_dir=cache)
    db.cached_point(POINT, {**PROV, "nodes": 2}, lambda: {"secs": 2.5},
                    cache_dir=cache)
    login = {**PROV, "nodes": 1, "cpu": "login node",
             "timestamp": "2027-01-01T00:00:00"}
    (row,) = db.cache_rows("homogenization", ["time_vs_size"], login,
                           cache_dir=cache)
    assert (row["secs"], row["nodes"], row["cpu"]) == (2.5, 2, PROV["cpu"])
    assert row["timestamp"] == login["timestamp"]


def test_aggregation_does_not_mix_machines(tmp_path, monkeypatch, capsys):
    """A run is one set of curves, and its tables divide times by each
    other: points of two node types are never one run"""
    cache = str(tmp_path / "cache")
    clock = iter(f"2026-12-3{day}T10:00:00" for day in "0011")
    monkeypatch.setattr(db, "now_iso", lambda: next(clock))
    type_a, type_b = ({**PROV, "cpu": f"node type {name}"} for name in "AB")
    db.cached_point(POINT, type_a, lambda: {"secs": 1.0}, cache_dir=cache)
    db.cached_point({**POINT, "n": 32}, type_a, lambda: {"secs": 8.0},
                    cache_dir=cache)
    db.cached_point(POINT, type_b, lambda: {"secs": 2.0}, cache_dir=cache)
    db.cached_point({**POINT, "n": 64}, type_b, lambda: {"secs": 128.0},
                    cache_dir=cache)

    def aggregate(prov):
        rows = db.cache_rows("homogenization", ["time_vs_size"], prov,
                             cache_dir=cache)
        return sorted((row["cpu"], row["n"], row["secs"]) for row in rows)

    # On a node of a type: that type's points
    assert aggregate(type_a) == [("node type A", 16, 1.0),
                                 ("node type A", 32, 8.0)]
    assert "2 cached points measured on node type B" in capsys.readouterr().err
    # From elsewhere: those of the type measured last, never a mixture
    assert aggregate({**PROV, "cpu": "login node"}) == [
        ("node type B", 16, 2.0), ("node type B", 64, 128.0)]
    assert "2 cached points measured on node type A" in capsys.readouterr().err


def test_cache_record_without_build_is_not_taken_for_this_build(tmp_path):
    """Records written before the build was stored stay readable, but their
    numbers are not passed off as those of the current build"""
    cache = str(tmp_path / "cache")
    old = {"fields": POINT, "commit": PROV["commit"],
           "version": PROV["version"], "cpu": PROV["cpu"],
           "gpu": PROV["gpu"], "result": {"secs": 1.5}}
    db.cache_store(old, cache)
    assert db.cache_load(POINT, {**old, "build_id": ""}, cache)["result"] == {
        "secs": 1.5}
    assert db.cache_load(POINT, PROV, cache) is None
    assert db.cache_rows("homogenization", ["time_vs_size"], PROV,
                         cache_dir=cache) == []
    result, from_cache = db.cached_point(POINT, PROV, lambda: {"secs": 2.5},
                                         cache_dir=cache)
    assert result == {"secs": 2.5} and not from_cache


def test_cache_is_left_alone_if_the_build_is_unknown(tmp_path):
    """Without the identity of the loaded muGrid nothing says which code a
    number belongs to: nothing is replayed, and nothing is stored"""
    cache = str(tmp_path / "cache")
    unknown = {**PROV, **{key: "" for key in db.BUILD_FIELDS}, "build_id": ""}
    # A record that is keyed exactly as the unknown build would be
    db.cache_store({"fields": POINT, "commit": PROV["commit"],
                    "cpu": PROV["cpu"], "gpu": PROV["gpu"],
                    "build": {key: "" for key in db.BUILD_FIELDS},
                    "result": {"secs": 1.5}}, cache)
    assert db.cache_load(POINT, unknown, cache)["result"] == {"secs": 1.5}
    result, from_cache = db.cached_point(POINT, unknown,
                                         lambda: {"secs": 2.5},
                                         cache_dir=cache)
    assert result == {"secs": 2.5} and not from_cache
    assert db.cache_load(POINT, unknown, cache)["result"] == {"secs": 1.5}
    assert db.cache_rows("homogenization", ["time_vs_size"], unknown,
                         cache_dir=cache) == []


def test_unconverged_solve_is_recorded_without_a_time(tmp_path):
    """How long a solve took to hit the iteration limit is not a time to
    solution: the row says that it did not converge, and carries no time.
    The memory it took is kept: that does not depend on how the solve ended."""
    capped = {"npts": 4096, "iters": 60, "secs": 1.5, "converged": False,
              "host_mem_gb": 0.25, "device_mem_gb": 1.25}
    assert db.result_columns(capped) == {
        "status": "unconverged", "iters": 60, "host_mem_gb": 0.25,
        "device_mem_gb": 1.25}
    done = {**capped, "converged": True}
    assert db.result_columns(done) == {
        "status": "ok", "npts": 4096, "iters": 60, "secs": 1.5,
        "host_mem_gb": 0.25, "device_mem_gb": 1.25}
    # Results cached before convergence was reported are taken as they were
    assert db.result_columns({"secs": 1.5})["status"] == "ok"

    cache = str(tmp_path / "cache")
    db.cached_point(POINT, PROV, lambda: capped, cache_dir=cache)
    (row,) = db.cache_rows("homogenization", ["time_vs_size"], PROV,
                           cache_dir=cache)
    assert row["status"] == "unconverged" and row["iters"] == 60
    assert "secs" not in row
    assert (row["host_mem_gb"], row["device_mem_gb"]) == (0.25, 1.25)


# -- the rendered pages ---------------------------------------------------- #


def test_page_states_the_build_and_flags_runs_without_it():
    recorded = {**PROV, **POINT}
    old = {**PROV, **POINT, "timestamp": "2026-06-28T00:00:00",
           **{key: "" for key in db.BUILD_FIELDS}}
    new_block, old_block = sorted(
        db.provenance_markdown([recorded, old]).split("\n\n"),
        key=lambda block: "2026-06-28" in block)
    assert "**Compiler:** GNU 13.3.0 (Release build)" in new_block
    assert "**MPI:** Open MPI v4.1.6" in new_block
    assert "**GPU runtime:** none" in new_block
    assert "**Nodes:** 2" in new_block
    assert "TODO" not in new_block
    for label, _key, _field in db.RUN_METADATA:
        assert f"**{label}:** not recorded <!-- TODO" in old_block


def test_page_lists_what_differs_between_the_points_of_a_run():
    """`--aggregate-only` can collect points of jobs on different numbers of
    nodes into one run: the page must not state the first row's for all"""
    rows = [{**PROV, **POINT, "nodes": nodes, "n": n}
            for nodes, n in ((2, 16), (1, 32), (2.0, 64))]
    (block,) = db.provenance_markdown(rows).split("\n\n")
    assert ("**Nodes:** 1, 2 (differs between the points of this run)"
            in block)
    assert "**Compiler:** GNU 13.3.0 (Release build)" in block
    assert block.count("differs between") == 1
    # ... nor the first row's machine
    rows[1]["cpu"] = "another CPU (192 logical cores)"
    (block,) = db.provenance_markdown(rows).split("\n\n")
    assert ("**CPU:** another CPU (192 logical cores); some CPU (8 logical "
            "cores) (differs between the points of this run)") in block
    assert "**GPU:** none\n" in block


def _timing_rows(precision, nranks, preconds, timestamp):
    return [{**PROV, **POINT, "benchmark": "homogenization_preconditioner",
             "study": "reference_timing", "label": "cpuN", "nranks": nranks,
             "precision": precision, "precond": precond, "maxiter": 100,
             "tol": 1e-6, "timestamp": timestamp, "secs": 1.0, "iters": 96,
             "status": "ok"} for precond in preconds]


def test_rank_counts_are_series_of_their_own():
    """Jobs need not agree on the rank count of a config. Their results are
    different curves: neither replaces the other at a grid size, and the
    label of each states its own count."""
    rows = (_timing_rows("double", 16, ["reference"], "2026-12-31T00:00:00")
            + _timing_rows("double", 92, ["reference"], "2026-12-31T00:00:00")
            + _timing_rows("single", 92, ["reference"], "2026-06-28T00:00:00"))
    configs = db.render_configs(rows, "reference_timing")
    assert [(key, label) for key, label, _style in configs] == [
        (("cpuN", 16), "CPU (16 cores, MPI)"),
        (("cpuN", 92), "CPU (92 cores, MPI)")]
    # ... and can be told apart in a plot
    assert configs[0][2] != configs[1][2]
    assert all(db.config_key(row) in {key for key, *_ in configs}
               for row in rows)

    pytest.importorskip("matplotlib")
    pytest.importorskip("muTimer")
    import benchmark_homogenization_preconditioner as driver

    rows[0]["secs"], rows[1]["secs"] = 16.0, 92.0
    table = driver.timing_table([16], configs, driver.timing_from_rows(rows),
                                3)
    cells = {line.split("|")[1].strip(): line.split("|")[3].strip()
             for line in table.splitlines()[2:]}
    assert cells == {"CPU (16 cores, MPI), fp64": "16",
                     "CPU (92 cores, MPI), fp64": "92",
                     "CPU (92 cores, MPI), fp32": "1"}


def test_commands_are_those_of_what_was_run():
    """The page must not offer a command nobody ran: 92 ranks cannot run the
    multigrid on this sweep, and a precision whose job measured only the
    reference must not be listed with the multigrid of the other, nor with
    its iteration limit"""
    pytest.importorskip("matplotlib")
    pytest.importorskip("muTimer")
    import benchmark_homogenization_preconditioner as driver

    both = ["reference", "heterogeneous-multigrid"]
    old = _timing_rows("single", 92, ["reference"], "2026-06-28T00:00:00")
    for row in old:
        row["maxiter"] = 10
    rows = (_timing_rows("double", 16, both, "2026-12-31T00:00:00")
            + _timing_rows("double", 1, both, "2026-12-31T00:00:00")
            + _timing_rows("single", 1, ["reference"], "2026-06-28T00:00:00")
            + old)
    for row in rows:
        row["label"] = "cpu1" if row["nranks"] == 1 else "cpuN"
    lines = driver._commands(rows, 3, ["double", "single"]).splitlines()
    commands = [line for line in lines if not line.startswith("#")]
    (sixteen,) = [line for line in commands if "mpiexec -n 16 " in line]
    (ninety_two,) = [line for line in commands if "mpiexec -n 92 " in line]
    assert "--precision double " in sixteen and "multigrid" in sixteen
    assert "--precision single " in ninety_two and "-i 10 " in ninety_two
    assert "multigrid" not in ninety_two
    serial = [line for line in commands if "mpiexec" not in line]
    assert len(serial) == 2
    (fp32,) = [line for line in serial if "--precision single " in line]
    (fp64,) = [line for line in serial if "--precision double " in line]
    assert "multigrid" in fp64 and "multigrid" not in fp32

    # Precisions that were run alike share one command
    alike = (_timing_rows("double", 16, both, "2026-12-31T00:00:00")
             + _timing_rows("single", 16, both, "2026-12-30T00:00:00"))
    (command,) = [line for line in
                  driver._commands(alike, 3, ["double", "single"]).splitlines()
                  if "mpiexec" in line]
    assert "--precision {double|single} " in command


# -- peak memory ----------------------------------------------------------- #


def test_memory_metrics_are_gigabytes_and_skip_what_is_missing():
    assert db.memory_metrics({"peak_host_memory_bytes": 2_500_000_000,
                              "peak_device_memory_bytes": 500_000_000}) == {
        "host_mem_gb": 2.5, "device_mem_gb": 0.5}
    # A run on the CPU reports no device memory; an old example, nothing
    assert db.memory_metrics({"peak_host_memory_bytes": 1_000_000_000,
                              "peak_device_memory_bytes": None}) == {
        "host_mem_gb": 1.0}
    assert db.memory_metrics({}) == {}
    assert db.memory_columns({"secs": 1.0, "host_mem_gb": 1.0,
                              "device_mem_gb": None}) == {"host_mem_gb": 1.0}


@pytest.mark.parametrize("platform, factor", [("linux", 1024), ("darwin", 1)])
def test_peak_host_memory_is_converted_to_bytes(monkeypatch, platform, factor):
    """ru_maxrss is in kilobytes on Linux and in bytes on macOS"""
    resource = pytest.importorskip("resource")
    monkeypatch.setattr(resource, "getrusage",
                        lambda who: types.SimpleNamespace(ru_maxrss=123_456))
    monkeypatch.setattr(sys, "platform", platform)
    assert db.peak_memory_bytes()["host"] == 123_456 * factor


def test_peak_host_memory_is_that_of_this_process():
    pytest.importorskip("resource")
    # At least the interpreter with NumPy, at most this machine
    assert 20e6 < db.peak_memory_bytes()["host"] < 1e12


def test_peak_host_memory_is_unknown_without_the_resource_module(monkeypatch):
    """As on Windows: the examples must still write the rest of their JSON"""
    monkeypatch.setitem(sys.modules, "resource", None)  # import raises
    peak = db.peak_memory_bytes()
    assert peak["host"] is None
    assert db.memory_metrics({"peak_host_memory_bytes": peak["host"],
                              "peak_device_memory_bytes": None}) == {}


def test_peak_device_memory_needs_the_profiler():
    was_enabled = muGrid.memory_profiler.is_enabled()
    try:
        muGrid.memory_profiler.disable()
        assert db.peak_memory_bytes()["device"] is None
        with muGrid.memory_profile() as profile:
            fc = muGrid.GlobalFieldCollection([16, 16])
            fc.real_field("on-the-host")
            # Host fields are not device memory, in whichever pool they are
            # (on a unified-memory machine they share the device's)
            report = profile.report()
            assert sum(p["peak_bytes"] for p in report["pools"].values()) > 0
            assert report["device_peak_bytes"] == 0
            assert db.peak_memory_bytes()["device"] == 0
    finally:
        if was_enabled:
            muGrid.memory_profiler.enable()


def test_peak_memory_beyond_2_gib_is_summed_exactly(comm, monkeypatch):
    """Byte counts of real runs exceed what a 32-bit integer holds, on one
    rank or in the sum: they are reduced as 64-bit integers on every rank"""
    peak = 3 * 2**30 + 1
    monkeypatch.setattr(db, "_peak_resident_bytes", lambda: peak)
    assert db.peak_memory_bytes(comm)["host"] == comm.size * peak
    # ... also where each rank is below the limit and only the total is not
    monkeypatch.setattr(db, "_peak_resident_bytes", lambda: 2**31 - 1)
    assert db.peak_memory_bytes(comm)["host"] == comm.size * (2**31 - 1)
    assert muGrid.Communicator().sum(2**40 + 1) == 2**40 + 1


def test_peak_memory_is_summed_over_the_ranks(comm):
    pytest.importorskip("resource")
    alone = db.peak_memory_bytes()
    summed = db.peak_memory_bytes(comm)
    assert summed["host"] >= alone["host"]
    if comm.size > 1:
        # Every rank holds at least the interpreter
        assert summed["host"] > alone["host"]


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_peak_device_memory_of_a_gpu_field(device):
    if device == "gpu" and not muGrid.is_gpu_available():
        pytest.skip("needs a GPU")
    with muGrid.memory_profile():
        # A host field next to it must not count, wherever it is pooled
        host_fc = muGrid.GlobalFieldCollection([64, 64])
        host_fc.real_field("host-field", (5,))
        fc = muGrid.GlobalFieldCollection([64, 64], device=device)
        fc.real_field("field", (3,))
        peak = db.peak_memory_bytes()["device"]
        nb_bytes = 64 * 64 * 3 * 8
        if device == "gpu":
            assert nb_bytes <= peak < nb_bytes + 64 * 64 * 5 * 8
        else:
            assert peak == 0


# -- the examples report it ------------------------------------------------ #


@subprocess_ok
@pytest.mark.parametrize("example, arguments", [
    ("homogenization.py", ["-n", "8,8,8", "-k", "fused", "-i", "5"]),
    ("poisson.py", ["-n", "16,16,16", "-i", "5"]),
])
def test_example_reports_its_peak_memory(tmp_path, example, arguments):
    pytest.importorskip("muTimer")
    out_path = str(tmp_path / "result.json")
    out = subprocess.run(
        [sys.executable, os.path.join(EXAMPLES, example), *arguments,
         "-d", "cpu", "--json-out", out_path],
        capture_output=True, text=True, timeout=600, env=dict(os.environ),
        cwd=str(tmp_path),
    )
    assert out.returncode == 0, out.stderr[-2000:]
    with open(out_path) as fh:
        results = json.load(fh)["results"]
    assert results["peak_device_memory_bytes"] is None
    metrics = db.memory_metrics(results)
    if sys.platform == "win32":
        # No resident set size there: the example says so and writes the rest
        assert results["peak_host_memory_bytes"] is None
        assert metrics == {}
        return
    # At least the interpreter with NumPy, at most this machine
    assert 20e6 < results["peak_host_memory_bytes"] < 1e12
    assert set(metrics) == {"host_mem_gb"}


# Runs poisson.py as the benchmark does, in this interpreter, and then asks
# the profiler it switched on what CuPy allocated
_POISSON_CUPY_PEAK = """
import os
import runpy
import sys

import muGrid

sys.argv = sys.argv[1:]
# As when the script is launched directly: its directory is searched first
# (it imports benchmark_db from there)
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
runpy.run_path(sys.argv[0], run_name="__main__")
print("CUPY_PEAK", sum(
    buffer["peak_bytes"]
    for pool in muGrid.memory_profiler.report()["pools"].values()
    for buffer in pool["buffers"] if buffer["label"] == "<cupy>"))
"""


@subprocess_ok
def test_example_runs_in_the_wrapper_of_the_gpu_test(tmp_path):
    """The GPU test below runs poisson.py inside a wrapper that then reads
    the profiler. Without a GPU the wrapper itself is run here, so that it is
    not first exercised where only the GPU runner can see it fail."""
    pytest.importorskip("muTimer")
    out_path = str(tmp_path / "result.json")
    out = subprocess.run(
        [sys.executable, "-c", _POISSON_CUPY_PEAK,
         os.path.join(EXAMPLES, "poisson.py"), "-n", "16,16,16", "-i", "5",
         "-d", "cpu", "--json-out", out_path],
        capture_output=True, text=True, timeout=600, env=dict(os.environ),
        cwd=str(tmp_path))
    assert out.returncode == 0, out.stderr[-2000:]
    assert "CUPY_PEAK 0" in out.stdout.splitlines()
    with open(out_path) as fh:
        host_peak = json.load(fh)["results"]["peak_host_memory_bytes"]
    if sys.platform == "win32":
        assert host_peak is None  # no resident set size there
    else:
        assert host_peak > 0


@subprocess_ok
def test_device_peak_of_the_poisson_example_counts_cupy(tmp_path):
    """poisson.py keeps its solver vectors in CuPy arrays. They are device
    memory of the run only if CuPy allocates through muGrid, which the
    example sets up when it is asked for JSON."""
    pytest.importorskip("muTimer")
    pytest.importorskip("cupy")
    if not muGrid.is_gpu_available():
        pytest.skip("needs a GPU")

    def run(*command):
        out = subprocess.run(
            [sys.executable, *command], capture_output=True, text=True,
            timeout=600, env=dict(os.environ), cwd=str(tmp_path))
        assert out.returncode == 0, out.stderr[-2000:]
        return out.stdout

    out_path = str(tmp_path / "result.json")
    stdout = run("-c", _POISSON_CUPY_PEAK,
                 os.path.join(EXAMPLES, "poisson.py"), "-n", "32,32,32",
                 "-i", "5", "-d", "gpu", "--json-out", out_path)
    # muGrid's own fields would give a device peak without CuPy's arrays:
    # what the profiler holds under CuPy's label says that they are counted
    (line,) = [line for line in stdout.splitlines()
               if line.startswith("CUPY_PEAK ")]
    assert int(line.split()[1]) >= 32**3 * 8
    with open(out_path) as fh:
        results = json.load(fh)["results"]
    assert results["peak_device_memory_bytes"] >= int(line.split()[1])
    assert db.memory_metrics(results)["device_mem_gb"] > 0


@subprocess_ok
@pytest.mark.parametrize("maxiter, converged", [(2, False), (500, True)])
def test_example_reports_whether_it_converged(tmp_path, maxiter, converged):
    pytest.importorskip("muTimer")
    out_path = str(tmp_path / "result.json")
    out = subprocess.run(
        [sys.executable, os.path.join(EXAMPLES, "homogenization.py"),
         "-n", "8,8,8", "-k", "fused", "-i", str(maxiter), "-d", "cpu",
         "--json-out", out_path],
        capture_output=True, text=True, timeout=600, env=dict(os.environ),
        cwd=str(tmp_path),
    )
    assert out.returncode == 0, out.stderr[-2000:]
    with open(out_path) as fh:
        assert json.load(fh)["results"]["converged"] is converged


def test_tables_flag_unconverged_solves():
    pytest.importorskip("matplotlib")
    pytest.importorskip("muTimer")
    import benchmark_homogenization_preconditioner as driver

    rows = [
        {"study": "iterations", "label": P, "n": 16, "precision": "double",
         **columns}
        for P, columns in (
            ("none", db.result_columns({"iters": 20000, "secs": 9.0,
                                        "converged": False})),
            ("reference", db.result_columns({"iters": 96, "secs": 0.5,
                                             "converged": True})))]
    table = driver.iteration_table([16], driver.iters_from_rows(rows), 3)
    by_name = {line.split("|")[1].strip(): line.split("|")[2].strip()
               for line in table.splitlines()[2:]}
    assert by_name[driver.PRECOND_NAME["none"]] == "n.c."
    assert by_name[driver.PRECOND_NAME["reference"]] == "96"
    # No speedup over a solve that has no time
    assert not any("speedup" in name for name in by_name)
    assert driver._cell({16: rows[0]}, 16) == "n.c."
    assert driver._cell({16: rows[1]}, 16) == "0.5"


def test_poisson_benchmark_records_a_capped_solve_as_aggregation_does(
        monkeypatch, tmp_path):
    """Collected directly or replayed from the cache by `--aggregate-only`,
    a solve that hit the iteration limit is the same row: not converged,
    no time to solution, its peak memory kept"""
    pytest.importorskip("matplotlib")
    import benchmark as driver

    capped = {"npts": 4096, "iters": 5, "secs": 1.5, "gbps": 2.0,
              "converged": False, "host_mem_gb": 0.25}
    monkeypatch.setattr(driver, "run", lambda device, n, maxiter: capped)
    args = types.SimpleNamespace(
        sizes=[16], max_size=16, cpu1_max_size=16, maxiter=5, no_gpu=True,
        cache_dir=str(tmp_path / "cache"), force=False, jobs=1)
    (direct,) = driver.collect(args, PROV)
    (aggregated,) = db.cache_rows(driver.BENCHMARK, ["time_vs_size"], PROV,
                                  cache_dir=args.cache_dir)
    for row in (direct, aggregated):
        assert row["status"] == "unconverged" and row["iters"] == 5
        assert row.get("secs") is None and row["host_mem_gb"] == 0.25
    assert driver._cell({16: direct}, 16) == "n.c."


def test_fixed_work_benchmark_times_the_solves_it_caps(monkeypatch, tmp_path):
    """benchmark_homogenization.py times a fixed amount of work: at most
    `maxiter` iterations per load case, which unpreconditioned CG uses up
    on all but the smallest grids (its page says so). Stopping at the limit
    is the measurement there. Recorded as `unconverged`, as the benchmarks
    that run to convergence record it, the page would have no times left."""
    pytest.importorskip("matplotlib")
    import benchmark_homogenization as driver

    real_run = subprocess.run
    seen = {}

    def run(command, **kwargs):
        if "--json-out" not in command:
            return real_run(command, **kwargs)
        # The example says that it stopped at the limit, as it does
        out_path = command[command.index("--json-out") + 1]
        seen["maxiter"] = command[command.index("-i") + 1]
        with open(out_path, "w") as fh:
            json.dump({"config": {"nb_grid_pts_total": 4096},
                       "results": {"total_cg_iterations": 600,
                                   "total_time_seconds": 1.5,
                                   "memory_throughput_GBps": 2.0,
                                   "converged": False,
                                   "peak_host_memory_bytes": 250e6}}, fh)
        return real_run([sys.executable, "-c", "pass"], capture_output=True,
                        text=True)

    monkeypatch.setattr(driver.subprocess, "run", run)
    args = types.SimpleNamespace(
        sizes=[16], max_size=8, cpu1_max_size=16, maxiter=100, no_gpu=True,
        mpi_cpu_ranks=2, precision="double", force=False, jobs=1,
        cache_dir=str(tmp_path / "cache"))
    (direct,) = driver.collect(args, PROV)
    (aggregated,) = db.cache_rows(driver.BENCHMARK, ["time_vs_size"], PROV,
                                  cache_dir=args.cache_dir)
    assert seen["maxiter"] == "100"
    for row in (direct, aggregated):
        assert (row["status"], row["iters"], row["secs"]) == ("ok", 600, 1.5)
        assert row["host_mem_gb"] == 0.25


# -- the host layout benchmark --------------------------------------------- #


def test_host_layout_is_part_of_a_point_only_where_it_is_given(tmp_path):
    """The two layouts of a point are two cache records. Points of the
    benchmarks that have no layout keep the keys they had."""
    cache = str(tmp_path / "cache")
    plain = db.cache_path(POINT, PROV, cache)
    assert db.cache_path({**POINT, "host_layout": None}, PROV, cache) == plain
    assert db.cache_path({**POINT, "host_layout": ""}, PROV, cache) == plain
    paths = {db.cache_path({**POINT, "host_layout": layout}, PROV, cache)
             for layout in ("aos", "soa")}
    assert len(paths | {plain}) == 3

    for layout, secs in (("aos", 1.0), ("soa", 2.0)):
        db.cached_point({**POINT, "host_layout": layout}, PROV,
                        lambda: {"secs": secs, "apply_secs": secs / 2},
                        cache_dir=cache)
    rows = db.cache_rows("homogenization", ["time_vs_size"], PROV,
                         cache_dir=cache)
    assert sorted((row["host_layout"], row["secs"], row["apply_secs"])
                  for row in rows) == [("aos", 1.0, 0.5), ("soa", 2.0, 1.0)]


def test_host_layout_benchmark_measures_and_tabulates_both_layouts(
        monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    import benchmark_host_layout as driver

    asked = []

    def run(n, nranks, layout, precision, maxiter):
        asked.append((n, nranks, layout, precision, maxiter))
        if (n, nranks, layout) == (32, 1, "soa"):
            return db.OOM
        slower = 2.0 if layout == "soa" else 1.0
        return {"npts": n ** 3, "iters": 6 * maxiter, "gbps": 1.0,
                "secs": slower * n / 16, "apply_secs": slower * n / 32,
                "host_mem_gb": 0.5}

    monkeypatch.setattr(driver, "run", run)
    args = types.SimpleNamespace(
        sizes=[16, 32, 64], max_size=16, cpu1_max_size=64, mpi_cpu_ranks=4,
        precision="single", maxiter=10, force=False,
        cache_dir=str(tmp_path / "cache"))
    rows = driver.collect(args, PROV)
    # Both layouts of both series; the series that ran out of memory stops
    assert asked == [
        (16, 1, "aos", "single", 10), (32, 1, "aos", "single", 10),
        (64, 1, "aos", "single", 10), (16, 1, "soa", "single", 10),
        (32, 1, "soa", "single", 10), (16, 4, "aos", "single", 10),
        (16, 4, "soa", "single", 10)]
    assert [(r["label"], r["host_layout"], r["n"], r["status"])
            for r in rows] == [
        ("cpu1", "aos", 16, "ok"), ("cpu1", "aos", 32, "ok"),
        ("cpu1", "aos", 64, "ok"), ("cpu1", "soa", 16, "ok"),
        ("cpu1", "soa", 32, "oom"), ("cpuN", "aos", 16, "ok"),
        ("cpuN", "soa", 16, "ok")]

    # Through the database, as a page is rendered
    path = str(tmp_path / "results.csv")
    db.append_rows(rows, path)
    loaded = db.select_precisions(db.load(path), driver.BENCHMARK,
                                  [driver.STUDY])
    table = {line.split("|")[1].strip(): [c.strip() for c in
                                          line.split("|")[2:-1]]
             for line in driver.table_markdown(loaded, "secs").splitlines()[2:]}
    assert table == {
        "CPU (1 core), fp32, AoS": ["1", "2", "4"],
        "CPU (1 core), fp32, SoA": ["2", "OOM", "—"],
        "CPU (1 core), fp32, **SoA / AoS**": ["2.00", "—", "—"],
        "CPU (4 cores, MPI), fp32, AoS": ["1", "—", "—"],
        "CPU (4 cores, MPI), fp32, SoA": ["2", "—", "—"],
        "CPU (4 cores, MPI), fp32, **SoA / AoS**": ["2.00", "—", "—"]}
    apply = driver.table_markdown(loaded, "apply_secs")
    assert "| CPU (1 core), fp32, AoS | 0.5 | 1 | 2 |" in apply

    doc = str(tmp_path / "page.md")
    monkeypatch.setattr(sys, "argv", [
        "benchmark_host_layout.py", "--render-only", "--db", path,
        "--doc-out", doc, "--plot-out", str(tmp_path / "plot.png")])
    driver.main()
    with open(doc) as fh:
        page = fh.read()
    assert "at most `10` CG iterations per load case" in page
    assert "| CPU (1 core), fp32, **SoA / AoS** | 2.00 | — | — |" in page
    assert os.path.getsize(tmp_path / "plot.png") > 0


def test_host_layout_aggregate_takes_one_iteration_budget(monkeypatch,
                                                          tmp_path):
    """Points of several budgets in the cache are not one series: the page
    compares the layouts on the same amount of work"""
    pytest.importorskip("matplotlib")
    import benchmark_host_layout as driver

    cache = str(tmp_path / "cache")
    path = str(tmp_path / "results.csv")
    monkeypatch.setattr(driver.db, "run_provenance", lambda **kwargs: PROV)
    monkeypatch.setattr(
        driver, "run",
        lambda n, nranks, layout, precision, maxiter: {
            "npts": n ** 3, "iters": maxiter, "gbps": 1.0,
            "secs": float(maxiter), "apply_secs": 1.0, "host_mem_gb": 0.1})

    def main(*words):
        monkeypatch.setattr(sys, "argv", [
            "benchmark_host_layout.py", "--db", path, "--cache-dir", cache,
            "--sizes", "16", "--mpi-cpu-ranks", "1", *words])
        driver.main()

    main("--collect-only", "--maxiter", "10")
    main("--aggregate-only")  # one budget cached: no need to name it
    assert {r["maxiter"] for r in db.load(path)} == {10}
    main("--collect-only", "--maxiter", "50")
    os.remove(path)
    main("--aggregate-only", "--maxiter", "50")
    rows = db.load(path)
    assert sorted((r["host_layout"], r["maxiter"], r["secs"])
                  for r in rows) == [("aos", 50, 50.0), ("soa", 50, 50.0)]
    os.remove(path)
    with pytest.raises(SystemExit, match=r"--maxiter \[10, 50\]"):
        main("--aggregate-only", "--maxiter", "7")
    assert not os.path.exists(path)


@pytest.mark.parametrize("returncode, stderr, stdout, expected", [
    (1, "numpy._core._exceptions._ArrayMemoryError: Unable to allocate 9 GiB",
     "", "oom"),
    (1, "MemoryError", "", "oom"),
    (1, "", "terminate called after throwing std::bad_alloc", "oom"),
    (-9, "", "", "oom"),
    (1, "ValueError: something else", "", None)])
def test_host_layout_run_tells_out_of_memory_from_other_failures(
        monkeypatch, returncode, stderr, stdout, expected):
    """Out of memory is recorded and ends the series; any other failure is
    tried again by the next job"""
    pytest.importorskip("matplotlib")
    import benchmark_host_layout as driver

    monkeypatch.setattr(
        driver.subprocess, "run",
        lambda cmd, **kwargs: types.SimpleNamespace(
            returncode=returncode, stderr=stderr, stdout=stdout))
    result = driver.run(16, 1, "soa", "double", 10)
    assert result is (db.OOM if expected == "oom" else None)


@pytest.mark.parametrize("script", ["job_host_layout_double.sh",
                                    "job_host_layout_single.sh"])
def test_host_layout_jobs_ask_for_what_the_driver_takes(script, monkeypatch):
    """The job scripts are only run on the cluster: their options are
    checked here against the driver's parser"""
    pytest.importorskip("matplotlib")
    import benchmark_host_layout as driver

    with open(os.path.join(EXAMPLES, "..", "benchmarks", script)) as fh:
        text = fh.read()
    command = text[text.index("python3 examples/benchmark_host_layout.py"):]
    command = command[:command.index("\n\n")].replace("\\\n", " ")
    for name, value in re.findall(r'^(\w+)="?([^"#\n]*?)"?\s*(?:#.*)?$', text,
                                  re.M):
        command = command.replace(f"${name}", value.strip())
    words = command.split()[2:]
    assert "--collect-only" in words and "$" not in command
    seen = {}
    monkeypatch.setattr(driver, "collect",
                        lambda args, prov: seen.update(vars(args)) or [])
    monkeypatch.setattr(driver.db, "run_provenance", lambda **kwargs: PROV)
    monkeypatch.setattr(sys, "argv", ["benchmark_host_layout.py"] + words)
    with pytest.raises(SystemExit, match="No successful runs"):
        driver.main()
    assert seen["precision"] == script.split("_")[-1][:-3]
    assert seen["mpi_cpu_ranks"] == 92 and seen["maxiter"] == 100
    assert seen["sizes"][0] == 16 and seen["max_size"] == seen["sizes"][-1]


# -- the job scripts ------------------------------------------------------- #


@pytest.mark.parametrize("script", ["job_scaling_multigrid_double.sh",
                                    "job_scaling_multigrid_single.sh"])
def test_multigrid_jobs_split_every_grid_into_usable_subdomains(script):
    """The multigrid needs an even number of at least 4 grid points per axis
    on every rank, for every size the job sweeps"""
    with open(os.path.join(EXAMPLES, "..", "benchmarks", script)) as fh:
        text = fh.read()
    sizes = [int(n) for n in
             re.search(r'^SIZES="([^"]+)"', text, re.M).group(1).split()]
    nb_ranks = int(re.search(r"^MPI_CPU_RANKS=(\d+)", text, re.M).group(1))
    split = muGrid.suggest_subdivisions(3, nb_ranks)
    assert len(sizes) > 1
    for n in sizes:
        for parts in split:
            assert n % parts == 0, (n, split)
            assert n // parts >= 4 and (n // parts) % 2 == 0, (n, split)
