"""
The benchmark database (examples/benchmark_db.py): the build and job
provenance of a run, the peak memory of a data point, and that rows written
before those columns existed stay readable.
"""

import csv
import json
import os
import subprocess
import sys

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
         "libraries": "Eigen 5.0.1; NumPy 2.3.0", "nodes": 2}
PROV = {"timestamp": "2026-12-31T00:00:00", "version": "1.7.2",
        "commit": "abcdef0", "dirty": 0, "cpu": "some CPU (8 logical cores)",
        "gpu": "none", **BUILD}
POINT = {"benchmark": "homogenization", "study": "time_vs_size",
         "label": "cpu1", "device": "cpu", "nranks": 1, "dim": 3, "n": 16,
         "precision": "double", "maxiter": 10}


# -- how muGrid was built -------------------------------------------------- #


def test_build_info_names_the_build():
    info = muGrid.build_info()
    assert set(info) == {"version", "compiler", "build_type", "gpu_runtime",
                         "eigen", "mpi", "netcdf"}
    assert all(isinstance(value, str) for value in info.values())
    assert info["version"] == muGrid.__version__
    # CMake always knows the compiler: "<identification> <version>"
    name, version = info["compiler"].rsplit(" ", 1)
    assert name and version[0].isdigit()
    assert bool(info["mpi"]) == muGrid.has_mpi
    assert bool(info["gpu_runtime"]) == muGrid.has_gpu
    assert bool(info["netcdf"]) == muGrid.has_netcdf
    # One line each: they become cells of a CSV file and of a table
    assert not any("\n" in value or "," in value for value in info.values())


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
    assert list(meta) == db.BUILD_FIELDS
    assert meta["compiler"] == info["compiler"]
    assert meta["build_type"] == info["build_type"]
    assert meta["mpi"] == (info["mpi"] or "none")
    assert meta["gpu_runtime"] == (info["gpu_runtime"] or "none")
    assert "NumPy " in meta["libraries"]
    assert meta["nodes"] == 1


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
    assert meta == {**{key: "" for key in db.BUILD_FIELDS}, "nodes": 1}


def test_run_provenance_has_every_provenance_field():
    prov = db.run_provenance(timestamp="2026-12-31T00:00:00")
    assert set(prov) == set(db.PROVENANCE_FIELDS)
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

    # Aggregated later, by a build that differs: the row is the measurement's
    later = {**PROV, "timestamp": "2027-01-01T00:00:00",
             "compiler": "Clang 19.1.0", "nodes": 1}
    (row,) = db.cache_rows("homogenization", ["time_vs_size"], later,
                           cache_dir=cache)
    assert row["timestamp"] == later["timestamp"]
    for key, value in BUILD.items():
        assert row[key] == value
    assert row["host_mem_gb"] == 0.25 and row["status"] == "ok"


def test_cache_record_without_build_fields_still_aggregates(tmp_path):
    cache = str(tmp_path / "cache")
    db.cache_store({"fields": POINT, "commit": PROV["commit"],
                    "version": PROV["version"], "cpu": PROV["cpu"],
                    "gpu": PROV["gpu"], "result": {"secs": 1.5}}, cache)
    (row,) = db.cache_rows("homogenization", ["time_vs_size"], PROV,
                           cache_dir=cache)
    assert row["secs"] == 1.5 and "compiler" not in row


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


def test_peak_host_memory_grows_with_what_is_held():
    before = db.peak_memory_bytes()["host"]
    assert before > 0
    nb_bytes = 100_000_000
    block = bytearray(b"\x01") * nb_bytes  # written to, hence resident
    after = db.peak_memory_bytes()["host"]
    del block
    assert after - before > nb_bytes // 2
    assert db.peak_memory_bytes()["host"] >= after  # a peak never drops


def test_peak_device_memory_needs_the_profiler():
    was_enabled = muGrid.memory_profiler.is_enabled()
    try:
        muGrid.memory_profiler.disable()
        assert db.peak_memory_bytes()["device"] is None
        with muGrid.memory_profile():
            fc = muGrid.GlobalFieldCollection([16, 16])
            fc.real_field("on-the-host")
            # Host fields are not device memory
            assert db.peak_memory_bytes()["device"] == 0
    finally:
        if was_enabled:
            muGrid.memory_profiler.enable()


def test_peak_memory_is_summed_over_the_ranks(comm):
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
        fc = muGrid.GlobalFieldCollection([64, 64], device=device)
        fc.real_field("field", (3,))
        peak = db.peak_memory_bytes()["device"]
        if device == "gpu":
            assert peak >= 64 * 64 * 3 * 8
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
    # At least the interpreter with NumPy, at most this machine
    assert 20e6 < results["peak_host_memory_bytes"] < 1e12
    assert results["peak_device_memory_bytes"] is None
    metrics = db.memory_metrics(results)
    assert set(metrics) == {"host_mem_gb"}
