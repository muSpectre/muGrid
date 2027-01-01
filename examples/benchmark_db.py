#!/usr/bin/env python3
"""Tiny git-friendly benchmark database shared by the benchmark scripts.

The database is a single append-only CSV at ``benchmarks/results.csv`` (one row
per measured data point, "long" format). Every benchmark run appends a fresh
batch of rows stamped with the date, code version, and machine, so the file is a
growing history that can be committed to git and diffed line-by-line.

Plot/page generation is fully separated from data collection: the benchmark
scripts read rows back from this CSV (by default the most recent run for the
benchmark in question) and render tables and plots from them — so a page can be
regenerated at any time without re-running anything, and old runs stay
reproducible.

Schema (columns)
----------------
Provenance (same for every row of one run):
  timestamp  ISO-8601 local time the run started
  version    `git describe --tags --always --dirty`
  commit     short git hash
  dirty      1 if the working tree had uncommitted changes, else 0
  cpu        CPU model + logical core count
  gpu        GPU description (or "none")
  compiler   C++ compiler and version muGrid was built with
  build_type CMake build type of that build
  mpi        MPI library and version (or "none")
  gpu_runtime  GPU toolkit and version, e.g. "CUDA 12.6.85" (or "none")
  libraries  versions of Eigen, NumPy and CuPy
  nodes      number of nodes of the job (1 outside a batch system)
  (the six above are blank in rows of runs that predate them)
Identity of the data point:
  benchmark  e.g. "homogenization", "homogenization_preconditioner", "poisson"
  study      sub-plot within a benchmark, e.g. "time_vs_size", "mpi_scaling",
             "iterations", "reference_timing"
  label      series within a study, e.g. a config key ("cpu1"/"cpuN"/"gpu1"/
             "gpuN"), a rank count, or a preconditioner name
Run parameters:
  device nranks dim n npts precond precision maxiter tol material
  (`precision` is "double"/"single"; a blank cell reads as "double")
Results:
  iters secs gbps E setup_secs prec_precision
  host_mem_gb    peak resident memory, summed over the ranks, in GB (1e9 bytes)
  device_mem_gb  peak GPU memory handed out by muGrid, summed over the ranks,
                 in GB; blank for a run on the CPU
Unused columns for a given row are left blank.
"""

import contextlib
import csv
import datetime
import errno
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DB_PATH = os.path.join(REPO_ROOT, "benchmarks", "results.csv")
CACHE_DIR = os.path.join(REPO_ROOT, "benchmarks", "cache")

FIELDS = [
    # provenance
    "timestamp", "version", "commit", "dirty", "cpu", "gpu",
    # identity
    "benchmark", "study", "label",
    # run parameters
    "device", "nranks", "dim", "n", "npts", "precond", "precision",
    "maxiter", "tol",
    # results
    "iters", "secs", "gbps", "E",
    # status: blank/"ok" for a normal point, "oom" for a run that ran out of
    # memory, "unconverged" for a solve that stopped at the iteration limit
    # (recorded so the tables can flag them; left out of the plots)
    "status",
    # preconditioner setup time (s) and the preconditioner's own precision
    # when it differs from the solver's (blank: the solver's)
    "setup_secs", "prec_precision",
    # material identifier of a study whose material is not the default
    # inclusion (e.g. the phase field: geometry, interface width, contrast)
    "material",
    # build and job provenance (see BUILD_FIELDS)
    "compiler", "build_type", "mpi", "gpu_runtime", "libraries", "nodes",
    "library_version", "build_options",
    # peak memory in GB, summed over the ranks
    "host_mem_gb", "device_mem_gb",
    # where the components of a pixel sit in host memory, "aos" or "soa"
    # (blank: "aos", the only layout before it was a choice; "soa" is the
    # only one since the choice was removed), and the part
    # of `secs` spent applying the operator (kernel and halo exchange)
    "host_layout", "apply_secs",
]

# Provenance of the muGrid build and of the job, recorded with every run since
# the columns exist. Results are comparable only between runs that agree here.
# `library_version` is the revision the loaded muGrid was compiled from, which
# need not be the checkout's (`version`, `commit`: the benchmark scripts), and
# `build_options` its flags, tuning and instrumentation.
BUILD_FIELDS = ["compiler", "build_type", "mpi", "gpu_runtime", "libraries",
                "nodes", "library_version", "build_options"]

# Everything that is the same for all rows of one run
PROVENANCE_FIELDS = ["timestamp", "version", "commit", "dirty", "cpu",
                     "gpu"] + BUILD_FIELDS


# --------------------------------------------------------------------------- #
# Provenance helpers
# --------------------------------------------------------------------------- #
def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT,
                              capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def git_version():
    return _git("describe", "--tags", "--always", "--dirty") or "unknown"


def git_commit():
    return _git("rev-parse", "--short", "HEAD") or "unknown"


def git_dirty(db_path=None):
    """1 if the checkout differs from its commit, else 0.

    The results database is left out, and the file its writers lock: the
    database is tracked and the benchmarks append to it, so the first study
    of a job would otherwise make the checkout dirty, and no later one could
    read or write the cache of data points. `db_path` is the database the
    run writes to, if it is not the default one.
    """
    generated = set()
    root = os.path.realpath(REPO_ROOT)
    for database in (DB_PATH, db_path or DB_PATH):
        # The name the run was given, and the file that is written if that
        # name is a link (`append_rows` writes, and locks, the file itself)
        for path in (os.path.abspath(database), os.path.realpath(database)):
            for base in (REPO_ROOT, root):
                try:
                    relative = os.path.relpath(path, base)
                except ValueError:  # Windows: on another drive
                    continue
                if relative.startswith(os.pardir) or os.path.isabs(relative):
                    continue  # outside the checkout: not in its status
                relative = relative.replace(os.sep, "/")
                generated.update((relative, f"{relative}.lock"))
    # Untracked files one by one: a directory that holds nothing but the
    # database would otherwise be reported as a whole, and not be left out
    excluded = [f":(exclude,literal){name}" for name in sorted(generated)]
    return 1 if _git("status", "--porcelain", "--untracked-files=all", "--",
                     ".", *excluded) else 0


def detect_cpu():
    model = platform.processor() or "unknown CPU"
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return f"{model} ({os.cpu_count()} logical cores)"


def _label_from_names(names):
    uniq = sorted(set(names))
    return (f"{len(names)}x {uniq[0]}" if len(names) > 1 and len(uniq) == 1
            else ", ".join(names))


def _nvidia_gpu_names():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30)
        if out.returncode != 0:  # stub nvidia-smi on a non-NVIDIA host prints
            return []             # its error to stdout, so check the exit code
        return [n.strip() for n in out.stdout.splitlines() if n.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def _rocm_gpu_names():
    """AMD/ROCm device names (one per GPU), best-effort across tool versions."""
    # rocm-smi: lines look like "GPU[0]\t\t: Card series: Instinct MI300A".
    try:
        out = subprocess.run(["rocm-smi", "--showproductname"],
                             capture_output=True, text=True, timeout=30)
        by_idx = {}
        for line in out.stdout.splitlines():
            m = re.match(r"\s*GPU\[(\d+)\]", line)
            if not m:
                continue
            idx = int(m.group(1))
            if ":" in line and any(k in line for k in
                                   ("series", "model", "name", "Name")):
                by_idx[idx] = line.rsplit(":", 1)[1].strip()
            else:
                by_idx.setdefault(idx, "AMD GPU")
        if by_idx:
            return [by_idx[i] for i in sorted(by_idx)]
    except (OSError, subprocess.SubprocessError):
        pass
    # amd-smi fallback: count "GPU: <n>" stanzas.
    try:
        out = subprocess.run(["amd-smi", "list"],
                             capture_output=True, text=True, timeout=30)
        n = len(re.findall(r"^\s*GPU:\s*\d+", out.stdout, re.MULTILINE))
        if n:
            return ["AMD GPU"] * n
    except (OSError, subprocess.SubprocessError):
        pass
    return []


def detect_gpu():
    """(human-readable description, device count).

    Detection order: an explicit ``MUGRID_BENCH_GPU_COUNT`` override (set by batch
    scripts on hosts where the vendor CLI is unreliable — e.g. an AMD node that
    still has a stub ``nvidia-smi``), then NVIDIA (``nvidia-smi``), then AMD/ROCm
    (``rocm-smi`` / ``amd-smi``).
    """
    env_n = os.environ.get("MUGRID_BENCH_GPU_COUNT")
    if env_n is not None:
        try:
            n = int(env_n)
        except ValueError:
            n = 0
        if n <= 0:
            return "none", 0
        name = os.environ.get("MUGRID_BENCH_GPU_NAME", "GPU")
        return (f"{n}x {name}" if n > 1 else name), n

    names = _nvidia_gpu_names() or _rocm_gpu_names()
    if not names:
        return "none", 0
    return _label_from_names(names), len(names)


def now_iso():
    return datetime.datetime.now().isoformat(timespec="seconds")


# Run in a child interpreter, as the data points are: the driver itself then
# never loads muGrid (or a GPU runtime, or MPI) into the process that
# launches them.
_BUILD_QUERY = """
import json
from importlib import metadata

import muGrid

info = muGrid.build_info()
libraries = []
if info.get("eigen"):
    libraries.append("Eigen " + info["eigen"])
# The distribution that provides the import, found without importing it:
# CuPy's is named after its GPU toolkit (cupy-cuda12x, cupy-rocm-5-0, ...),
# and other distributions merely start with "cupy" (cupy-xarray). Left out
# if no distribution provides it, or more than one.
try:
    providers = metadata.packages_distributions()
except Exception:
    # One unreadable installation must not cost the record of the build:
    # the libraries are then looked for in the files of each distribution
    providers = {}


def providers_of(module):
    names = set(providers.get(module, []))
    if not names:
        # Python 3.10 lists only distributions that ship a top_level.txt,
        # which those built without setuptools (NumPy 2) do not: look for
        # the package among the files each distribution installed
        for dist in metadata.distributions():
            try:
                if any(len(path.parts) > 1 and path.parts[0] == module
                       for path in dist.files or []):
                    names.add(dist.metadata["Name"])
            except Exception:
                # An installation without usable metadata (a stray
                # egg-info directory, say) provides nothing to report
                continue
    return sorted(name for name in names if name)


for label, module in (("NumPy", "numpy"), ("CuPy", "cupy")):
    # What is installed next to muGrid must not cost the record of how
    # muGrid itself was built: a library that cannot be looked up is left out
    try:
        names = providers_of(module)
        if len(names) == 1:
            version = metadata.version(names[0])
            libraries.append(
                f"{label} {version}" if names[0].lower() == module
                else f"{label} {version} ({names[0]})")
    except Exception:
        pass
info["libraries"] = "; ".join(libraries)
print("MUGRID_BUILD_INFO " + json.dumps(info))
"""


def job_nodes():
    """Number of nodes of the batch job this process runs in (1 outside one)."""
    for var in ("SLURM_JOB_NUM_NODES", "SLURM_NNODES"):
        try:
            return max(int(os.environ[var]), 1)
        except (KeyError, ValueError):
            pass
    return 1


def build_metadata():
    """The BUILD_FIELDS of the muGrid that the data points will import.

    A value that does not apply reads "none" (`mpi` of a build without MPI,
    `gpu_runtime` of one without GPU support). If muGrid cannot be imported
    or does not report how it was built, the build fields are left blank,
    like those of a run that predates them.
    """
    meta = {key: "" for key in BUILD_FIELDS}
    meta["nodes"] = job_nodes()
    meta["build_id"] = ""
    try:
        out = subprocess.run([sys.executable, "-c", _BUILD_QUERY],
                             capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as error:
        _warn_build_unknown(str(error))
        return meta
    for line in out.stdout.splitlines():
        if line.startswith("MUGRID_BUILD_INFO "):
            try:
                info = json.loads(line.split(" ", 1)[1])
            except ValueError:
                break
            meta["compiler"] = info.get("compiler", "")
            meta["build_type"] = info.get("build_type", "")
            meta["mpi"] = info.get("mpi") or "none"
            meta["gpu_runtime"] = info.get("gpu_runtime") or "none"
            meta["libraries"] = info.get("libraries", "")
            meta["library_version"] = info.get("version", "")
            meta["build_options"] = info.get("options", "")
            meta["build_id"] = _build_id(info)
            return meta
    _warn_build_unknown((out.stderr.strip().splitlines() or ["no output"])[-1])
    return meta


def _build_id(info):
    """What identifies the code of the loaded muGrid to the cache of data
    points: the revision it was compiled from and its build options.

    Empty, which switches the cache off, if that does not identify the code:
    a build that does not know its revision (compiled from a source archive),
    or one of a modified checkout. Two such builds can differ and still
    report the same version.
    """
    version = info.get("version") or ""
    if (not version or "options" not in info or version == "unknown"
            or version.endswith("-dirty")):
        return ""
    return f"{version} | {info['options']}"


def _warn_build_unknown(reason):
    """Say on stderr that the rows of this run will lack the build columns:
    a run whose build is unknown is of little use as a baseline, and blank
    cells alone do not say why."""
    print(f"warning: could not ask muGrid how it was built ({reason}); "
          f"the build columns of this run stay blank", file=sys.stderr)


def run_provenance(timestamp=None, db_path=None):
    """Provenance fields shared by every row of one run (captured once).

    `db_path` is the database the run appends to, if not the default one;
    appending to it does not make the checkout count as dirty.
    """
    gpu, _ = detect_gpu()
    return {
        "timestamp": timestamp or now_iso(),
        "version": git_version(),
        "commit": git_commit(),
        "dirty": git_dirty(db_path),
        "cpu": detect_cpu(),
        "gpu": gpu,
        **build_metadata(),
    }


# --------------------------------------------------------------------------- #
# Peak memory of a data point
# --------------------------------------------------------------------------- #
def peak_memory_bytes(comm=None):
    """Peak memory of the calling run: ``{"host": bytes, "device": bytes}``.

    Called by an example at the end of its run, on every rank. `host` is the
    peak resident set size of the process, i.e. everything it holds in host
    memory, not only muGrid's fields; it is None where the platform does not
    report it (Windows). `device` is the peak of what was requested from
    muGrid's device allocator, read from the allocation profiler: it is None
    unless the profiler was recording (``muGrid.memory_profiler``), and it
    covers CuPy's arrays only if CuPy allocates through muGrid
    (``muGrid.route_cupy_through_mugrid``). Buffers requested on the host
    never count as device memory, also on a unified-memory machine. With
    `comm`, both are summed over the ranks.
    """
    import muGrid

    host = _peak_resident_bytes()
    device = None
    if muGrid.memory_profiler.is_enabled():
        device = muGrid.memory_profiler.report()["device_peak_bytes"]
    if comm is not None:
        # The platform, and whether the profiler records, are the same on
        # every rank: either all ranks have a value or none has
        if host is not None:
            host = comm.sum(host)
        if device is not None:
            device = comm.sum(device)
    return {"host": None if host is None else int(host),
            "device": None if device is None else int(device)}


def _peak_resident_bytes():
    """Peak resident set size of this process in bytes; None if unknown."""
    try:
        import resource
    except ImportError:  # not a POSIX platform
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Kilobytes on Linux and the BSDs, bytes on macOS
    return peak if sys.platform == "darwin" else peak * 1024


def memory_metrics(results):
    """Memory columns of a data point from an example's JSON `results`.

    Gigabytes (1e9 bytes, as `gbps`). A run on the CPU has no device memory;
    its `device_mem_gb` is left out, i.e. blank in the database.
    """
    metrics = {}
    host = results.get("peak_host_memory_bytes")
    device = results.get("peak_device_memory_bytes")
    if host is not None:
        metrics["host_mem_gb"] = host / 1e9
    if device:
        metrics["device_mem_gb"] = device / 1e9
    return metrics


def memory_columns(result):
    """The memory columns present in a data point's result dict."""
    return {key: result[key] for key in ("host_mem_gb", "device_mem_gb")
            if result.get(key) is not None}


# --------------------------------------------------------------------------- #
# Device / MPI configuration vocabulary (shared by the device-comparison plots)
# --------------------------------------------------------------------------- #
# key -> plot style + legend-label template. The label is derived from the rank
# count stored with each data point, so historical runs render with the right
# core/device count regardless of the machine doing the rendering.
CONFIG_META = {
    "cpu1": dict(style=dict(marker="o", color="#5e35b1"),
                 label=lambda nr: "CPU (1 core)"),
    "cpuN": dict(style=dict(marker="D", color="#3949ab"),
                 label=lambda nr: f"CPU ({nr} cores, MPI)"),
    "gpu1": dict(style=dict(marker="s", color="#00897b"),
                 label=lambda nr: "GPU (1 device)"),
    "gpuN": dict(style=dict(marker="^", color="#f4511e"),
                 label=lambda nr: f"GPU ({nr} devices, MPI)"),
}
CONFIG_ORDER = ["cpu1", "cpuN", "gpu1", "gpuN"]


def plan_configs(ncores, nb_gpus, want_gpu):
    """Configs to RUN on this machine, FASTEST FIRST: list of (key, device,
    nranks).

    Ordered multi-GPU, single GPU, full-node MPI, single CPU core — so the
    quickest configurations are measured first and the slow single core (the one
    most likely to be cut off by a wall-clock limit) comes last. Rendering
    re-sorts by `CONFIG_ORDER`, so this only affects execution order.
    """
    cfgs = []
    if want_gpu and nb_gpus > 1:
        cfgs.append(("gpuN", "gpu", nb_gpus))
    if want_gpu and nb_gpus >= 1:
        cfgs.append(("gpu1", "gpu", 1))
    cfgs.append(("cpuN", "cpu", ncores))
    cfgs.append(("cpu1", "cpu", 1))
    return cfgs


def grid_label(n, dim):
    """Per-axis grid size formatted as geometry, e.g. 128 -> "128³" (3D)."""
    return f"{n}{'²' if dim == 2 else '³'}"


def set_grid_size_xaxis(ax, ns, dim):
    """Label the (log) x-axis with grid *geometry* ticks (e.g. 128³) at the
    measured per-axis grid sizes `ns`, instead of total grid-point counts."""
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

    ns = sorted(ns)
    ax.xaxis.set_major_locator(FixedLocator(ns))
    ax.xaxis.set_major_formatter(
        FixedFormatter([grid_label(n, dim) for n in ns]))
    ax.xaxis.set_minor_locator(NullLocator())
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(45)
        lbl.set_horizontalalignment("right")
    ax.set_xlabel("Grid size")


def config_key(row):
    """The series a row belongs to in the tables and plots of a study: its
    config and its rank count.

    The rank count is part of it because jobs need not agree on it (the
    multigrid jobs use fewer ranks than the others, and an aggregated run can
    hold the points of both): results of different rank counts are different
    curves, and must neither replace each other at a grid size nor be joined
    into one line.
    """
    return (row["label"], int(row["nranks"]))


def render_configs(rows, study):
    """Ordered (key, label, style) for the series present in `study` rows,
    with `key` as given by `config_key`. A further rank count of a config
    is drawn with open markers."""
    counts = {}
    for r in rows:
        if r["study"] == study:
            label, nranks = config_key(r)
            counts.setdefault(label, set()).add(nranks)
    out = []
    for label in CONFIG_ORDER:
        meta = CONFIG_META[label]
        for position, nranks in enumerate(sorted(counts.get(label, ()))):
            style = dict(meta["style"])
            if position:
                style["fillstyle"] = "none"
            out.append(((label, nranks), meta["label"](nranks), style))
    return out


# --------------------------------------------------------------------------- #
# Page rendering: provenance and commands
# --------------------------------------------------------------------------- #
# Build and job metadata every reported benchmark result should state:
# (heading, database column, description). Runs that predate the columns have
# blank cells; the pages flag those with a TODO marker.
RUN_METADATA = [
    ("Compiler", "compiler", "compiler and version"),
    ("Libraries", "libraries", "key library versions (Eigen, NumPy, CuPy)"),
    ("MPI", "mpi", "MPI implementation and version"),
    ("GPU runtime", "gpu_runtime", "CUDA/ROCm version"),
    ("Nodes", "nodes", "node count"),
    ("muGrid library", "library_version",
     "revision the loaded muGrid was compiled from"),
    ("Build options", "build_options",
     "compiler flags, CPU tuning and instrumentation of the build"),
]


def todo_metadata(field):
    """HTML comment flagging a metadata field that the database lacks."""
    return f"<!-- TODO: benchmark metadata missing: {field} -->"


def _code_version(row):
    """`version (commit …)` for a row, flagging missing or dirty provenance."""
    version = row.get("version")
    commit = row.get("commit")
    if not version and not commit:
        return "not recorded " + todo_metadata("code version (commit)")
    parts = [f"`{version}`" if version else ""]
    if commit and commit != "unknown":
        parts.append(f"(commit `{commit}`")
        if str(row.get("dirty")) in ("1", "1.0", "True"):
            parts[-1] += ", uncommitted changes in the working tree)"
        else:
            parts[-1] += ")"
    return " ".join(p for p in parts if p)


def provenance_markdown(rows, study_titles=None):
    """Markdown block per measurement run (rows sharing one `timestamp`).

    Lists the run date, the studies and precisions it contributes to the page,
    the code version, the CPU/GPU recorded with the run, and the build and job
    metadata of `RUN_METADATA` -- a TODO marker where a run predates them.
    `study_titles` maps study keys to the headings used on the page.
    """
    study_titles = study_titles or {}
    runs = {}
    for r in rows:
        runs.setdefault(r.get("timestamp") or "", []).append(r)
    blocks = []
    for ts in sorted(runs):
        rr = runs[ts]
        r0 = rr[0]
        studies = sorted({study_titles.get(r["study"], r["study"])
                          for r in rr})
        precisions = [p for p in PRECISIONS
                      if any(norm_precision(r) == p for r in rr)]
        title = f"Run {ts}" if ts else "Run (date not recorded)"
        lines = [f'!!! info "{title}"',
                 f"    - **Results:** {', '.join(studies)} "
                 f"({', '.join(PRECISION_LABEL[p] for p in precisions)})"]
        if not ts:
            lines.append(f"    - **Date:** not recorded "
                         f"{todo_metadata('run timestamp')}")
        lines.append(f"    - **Code version:** {_code_version(r0)}")
        for label, key in (("CPU", "cpu"), ("GPU", "gpu")):
            # As below: an aggregated run can hold points of several machines
            values = sorted({str(r[key]) for r in rr if r.get(key)})
            lines.append(f"    - **{label}:** "
                         + ("; ".join(values) if values else "not recorded")
                         + (" (differs between the points of this run)"
                            if len(values) > 1 else ""))
        for label, key, field in RUN_METADATA:
            # One run can hold points of several jobs (`--aggregate-only`
            # collects what the cache has): what differs between them is
            # listed, not taken from the first row
            values = []
            for r in rr:
                value = r.get(key)
                if value in (None, ""):
                    continue
                if isinstance(value, float) and value.is_integer():
                    value = int(value)
                if key == "compiler" and r.get("build_type"):
                    value = f"{value} ({r['build_type']} build)"
                if str(value) not in values:
                    values.append(str(value))
            if not values:
                lines.append(f"    - **{label}:** not recorded "
                             f"{todo_metadata(field)}")
            elif len(values) == 1:
                lines.append(f"    - **{label}:** {values[0]}")
            else:
                lines.append(f"    - **{label}:** {', '.join(sorted(values))} "
                             f"(differs between the points of this run)")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def config_command(script, args, device, nranks):
    """Command line of one data point, as the benchmark drivers launch it."""
    cmd = f"python examples/{script} {args}".replace("{device}", device)
    if nranks > 1:
        cmd = (f"OMPI_MCA_rmaps_base_oversubscribe=1 mpiexec -n {nranks} "
               + cmd)
    return cmd


# --------------------------------------------------------------------------- #
# CSV I/O
# --------------------------------------------------------------------------- #
def _migrate_header(path):
    """Rewrite an existing CSV if its header predates a FIELDS change (e.g. a
    column was appended), so old and new rows stay column-aligned. The new
    file replaces the old one in a single step: a reader, or a job that is
    killed meanwhile, never sees half of it. Call with the writers' lock held
    (see `_writers_lock`)."""
    if not os.path.exists(path):
        return
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            return
        if header == FIELDS:
            return
        old_rows = list(csv.DictReader(fh, fieldnames=header))
    # A private file next to the database, given the database's permissions
    # before it takes its place: who may read and write the results must not
    # depend on the umask of whichever job happens to migrate them
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".",
                               prefix=os.path.basename(path) + ".",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS,
                                    extrasaction="ignore")
            writer.writeheader()
            for r in old_rows:
                writer.writerow({k: r.get(k, "") for k in FIELDS})
        shutil.copymode(path, tmp)
        _keep_group(path, tmp)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _keep_group(path, replacement):
    """Give `replacement` the group of the database at `path` it will replace.

    A new file gets the group of its directory or of its writer, which need
    not be the one the database is shared with. If the group cannot be set,
    the migration goes ahead and says so: the rows of a finished job are
    worth more than the group of the file, which its owner can set again.
    """
    if not hasattr(os, "chown"):
        return
    try:
        group = os.stat(path).st_gid
        if os.stat(replacement).st_gid != group:
            os.chown(replacement, -1, group)
    except OSError as error:
        print(f"warning: {path} was rewritten with new columns and could "
              f"not be given its previous group ({error}); check who may "
              f"write it", file=sys.stderr)


def _share_like(database, lock_path):
    """Give a new lock file the group and permissions of `database`.

    Whoever may append to the database must be able to open its lock. Left
    to the umask of the first writer, the lock of a group-writable database
    would typically be writable by that writer alone, and lock everybody
    else out of a database they could write to before the lock existed.
    Best effort: a writer that may not do this is no worse off than without.
    """
    try:
        status = os.stat(database)
    except OSError:
        return  # no database yet: it and its lock both follow the umask
    with contextlib.suppress(OSError, AttributeError):
        os.chown(lock_path, -1, status.st_gid)
    with contextlib.suppress(OSError):
        os.chmod(lock_path, stat.S_IMODE(status.st_mode))


def _create_lock_file(database, lock_path):
    """Create the lock file of `database` unless it exists, shared like the
    database from the moment it has its name.

    Created under its name and shared afterwards, it would for a moment be
    writable by its creator alone, and another writer of the database's
    group that arrives just then would be refused where it should wait. So
    it is made under a private name, shared, and then linked to its name,
    which leaves an existing lock file as it is.
    """
    if os.path.exists(lock_path):
        return
    # Created exclusively with the mode open() would use: the system applies
    # the umask, which is the process's and must not be touched to read it
    private = f"{lock_path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        os.close(os.open(private, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                         0o666))
    except OSError:
        return  # the caller's open() creates it, or reports why it cannot
    try:
        _share_like(database, private)
        os.link(private, lock_path)
    except OSError:
        # Another writer was first, or the file system has no links: in the
        # latter case the caller's open() creates the file
        pass
    finally:
        with contextlib.suppress(OSError):
            os.unlink(private)


# What flock() reports on a file system without locks
_NO_LOCKS = {getattr(errno, name)
             for name in ("ENOSYS", "ENOTSUP", "EOPNOTSUPP")
             if hasattr(errno, name)}


@contextlib.contextmanager
def _writers_lock(path):
    """Hold the lock that every writer of the CSV at `path` takes.

    Several jobs append to one database. Without the lock, two of them can
    both find an old header: the second then rewrites the file from what it
    read before the first appended, and the first one's rows are gone.

    The lock is an advisory one on ``<path>.lock``, a file of its own because
    a migration replaces the CSV. It works across the nodes of a cluster if
    the file system supports locks. Where locks do not exist (Windows, or a
    file system that reports not to support them) the writers run unlocked,
    as they did before the lock existed. Any other failure to take the lock
    is raised: another writer may hold it, and writing regardless could lose
    its rows.
    """
    try:
        import fcntl
    except ImportError:
        yield
        return
    lock_path = f"{path}.lock"
    _create_lock_file(path, lock_path)
    with open(lock_path, "a") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
        except OSError as error:
            if error.errno not in _NO_LOCKS:
                raise
            yield
            return
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def append_rows(rows, path=DB_PATH):
    """Append rows (list of dicts; subset of FIELDS) to the CSV, writing the
    header if the file does not exist yet. Safe against other processes that
    append at the same time (see `_writers_lock`)."""
    if not rows:
        return
    # The file itself, if `path` is a link to it: a migration replaces what
    # it is given, and every writer must take the lock next to the same file
    path = os.path.realpath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _writers_lock(path):
        # Only now is it known whether the file exists and what its header is
        is_new = not os.path.exists(path) or os.path.getsize(path) == 0
        if not is_new:
            _migrate_header(path)
        with open(path, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS,
                                    extrasaction="ignore")
            if is_new:
                writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in FIELDS})


def _num(v):
    """Parse a CSV string into int/float where possible, else keep as str."""
    if v == "" or v is None:
        return None
    try:
        i = int(v)
        return i
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def load(path=DB_PATH):
    """All rows as dicts with numeric fields coerced to int/float."""
    if not os.path.exists(path):
        return []
    numeric = {"dirty", "nranks", "dim", "n", "npts", "maxiter", "tol",
               "iters", "secs", "gbps", "E", "setup_secs", "nodes",
               "host_mem_gb", "device_mem_gb", "apply_secs"}
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({k: (_num(v) if k in numeric else v)
                         for k, v in r.items()})
    return rows


def runs_for(rows, benchmark):
    """Distinct run timestamps for a benchmark, newest first."""
    ts = {r["timestamp"] for r in rows if r["benchmark"] == benchmark}
    return sorted(ts, reverse=True)


def select(rows, benchmark, timestamp=None):
    """Rows for a benchmark from one run.

    timestamp=None selects the most recent run; otherwise the run whose
    timestamp starts with the given string (so a date like "2026-06-23" or a
    full timestamp both work).
    """
    sub = [r for r in rows if r["benchmark"] == benchmark]
    if not sub:
        return []
    if timestamp is None:
        target = max(r["timestamp"] for r in sub)
        return [r for r in sub if r["timestamp"] == target]
    return [r for r in sub if r["timestamp"].startswith(timestamp)]


def select_studies(rows, benchmark, studies, timestamp=None):
    """Rows for the given studies of a benchmark, each from its OWN latest run.

    Unlike `select`, which pins every row to a single run, this picks the most
    recent run *per study* independently (or, with `timestamp`, the run whose
    timestamp starts with the given string). A page that combines several
    studies (e.g. the preconditioner's iteration-count and timing studies) can
    therefore show the freshest data for each, even when the studies were
    measured by separate jobs that ran at different times.
    """
    out = []
    for study in studies:
        sub = [r for r in rows
               if r["benchmark"] == benchmark and r["study"] == study]
        if not sub:
            continue
        if timestamp is None:
            target = max(r["timestamp"] for r in sub)
            out.extend(r for r in sub if r["timestamp"] == target)
        else:
            out.extend(r for r in sub if r["timestamp"].startswith(timestamp))
    return out


# Floating-point precision names. A blank `precision` cell denotes a row
# measured in double precision.
PRECISIONS = ["double", "single"]

# When both precisions are overlaid on one plot, the device config sets the
# colour/marker and the precision sets the line style (double solid, single
# dashed); the short label is used as a legend/table suffix.
PRECISION_STYLE = {"double": dict(linestyle="-"),
                   "single": dict(linestyle="--")}
PRECISION_LABEL = {"double": "fp64", "single": "fp32"}


def norm_precision(row):
    """Precision of a row, defaulting a blank/missing cell to "double"."""
    return (row.get("precision") or "").strip() or "double"


def select_precisions(rows, benchmark, studies, timestamp=None):
    """Rows for the given studies, latest run **per (study, precision)**.

    Like `select_studies`, but within each study the rows are further grouped by
    precision and the most recent run is taken *independently for each
    precision*. This lets a page overlay the double- and single-precision curves
    even though they are measured by separate jobs (separate timestamps): the
    fp64 and fp32 scaling scripts each append their own dated run, and both show
    up here. With an explicit `timestamp` the behaviour matches `select_studies`
    (one pinned run, whatever precision it happens to be).
    """
    out = []
    for study in studies:
        sub = [r for r in rows
               if r["benchmark"] == benchmark and r["study"] == study]
        if not sub:
            continue
        groups = {}
        for r in sub:
            groups.setdefault(norm_precision(r), []).append(r)
        for grp in groups.values():
            if timestamp is None:
                target = max(r["timestamp"] for r in grp)
                out.extend(r for r in grp if r["timestamp"] == target)
            else:
                out.extend(r for r in grp
                           if r["timestamp"].startswith(timestamp))
    return out


# --------------------------------------------------------------------------- #
# Per-point result cache
# --------------------------------------------------------------------------- #
# Each data point (one benchmark/study/config/size/precision/... combination) is
# an independent measurement of ONE code version, reproducible up to timing
# noise. We cache its result in its own JSON file, keyed by the code commit plus
# the point's identity, so that:
#   * a job that dies part-way can be resubmitted and replays the finished points
#     from the cache in seconds instead of recomputing them (resumability),
#   * independent points can be measured by separate jobs / array tasks, each
#     writing its own file with no shared-file races (safe fan-out), and
#   * the committed CSV stays the human-facing *aggregate*, rebuilt from the
#     cache rather than being the primary, all-or-nothing store.
# The cache lives under benchmarks/cache/ and is git-ignored (regenerable).

# The OOM outcome is a real, cacheable result: at a fixed commit and machine a
# point either fits or it does not, so a resubmit should not re-attempt it.
OOM = "oom"
UNCONVERGED = "unconverged"


def result_columns(result):
    """Row columns for the measured `result` (a metrics dict) of a point.

    A solve that stopped at the iteration limit (``converged`` is False) gets
    the status `UNCONVERGED` and the iteration count it stopped at, and no
    time: how long it took to give up is not a time to solution, and must not
    sit in a table or a plot next to those of the solves that finished. Its
    peak memory is kept: the run did allocate it, whatever came of the solve.
    """
    if result.get("converged") is False:
        return {"status": UNCONVERGED, "iters": result.get("iters"),
                **memory_columns(result)}
    return {"status": "ok",
            **{key: value for key, value in result.items()
               if key != "converged"}}


# Identity + parameter fields that define a point. Two runs of the SAME commit
# with identical values here yield the same measurement, so the result is safe
# to reuse. Result columns (iters/secs/gbps/npts/status) are deliberately absent.
CACHE_KEY_FIELDS = ("benchmark", "study", "label", "device", "nranks", "dim",
                    "n", "precision", "precond", "maxiter", "tol",
                    "prec_precision", "material")


def cache_identity(prov):
    """What a cached number belongs to besides the commit of the checkout:
    the loaded muGrid (`build_id` and BUILD_FIELDS, which include the node
    count of the job) and the hardware it ran on.

    It is part of the key of a cache record. Builds of one commit therefore
    keep their records side by side (a Debug sweep does not replace the
    points of a Release sweep that is still running), and so do the node
    types of a cluster that share a checkout and a build.
    """
    return {"build_id": prov.get("build_id") or "",
            "build": {key: str(prov.get(key, "")) for key in BUILD_FIELDS},
            "cpu": str(prov.get("cpu") or ""),
            "gpu": str(prov.get("gpu") or "")}


def _record_identity(record):
    """`cache_identity` of what a cache record was measured with."""
    return cache_identity({**(record.get("build") or {}),
                           "build_id": record.get("build_id"),
                           "cpu": record.get("cpu"),
                           "gpu": record.get("gpu")})


# Identity that only some benchmarks have. Left out of the key where it is
# absent, so that the keys of every other point stay what they were.
OPTIONAL_CACHE_KEY_FIELDS = ("host_layout",)


def _cache_digest(fields, commit, identity):
    payload = {k: fields.get(k) for k in CACHE_KEY_FIELDS}
    payload.update({k: fields[k] for k in OPTIONAL_CACHE_KEY_FIELDS
                    if fields.get(k) not in (None, "")})
    blob = json.dumps([payload, identity], sort_keys=True, default=str)
    return hashlib.sha1(f"{commit}|{blob}".encode()).hexdigest()[:16]


def cache_path(fields, prov, cache_dir=CACHE_DIR):
    """File holding the cached result for one point at the commit, build
    and hardware of `prov`."""
    return os.path.join(
        cache_dir, str(fields["benchmark"]), str(fields["study"]),
        f"{_cache_digest(fields, prov['commit'], cache_identity(prov))}.json")


def cache_load(fields, prov, cache_dir=CACHE_DIR):
    """Cached record dict for a point measured at the commit, build and
    hardware of `prov`, or None if absent/unreadable."""
    try:
        with open(cache_path(fields, prov, cache_dir)) as fh:
            record = json.load(fh)
    except (OSError, ValueError):
        return None
    # The file name is a digest: what it holds is checked, not assumed
    if (record.get("commit") != prov["commit"]
            or _record_identity(record) != cache_identity(prov)):
        return None
    return record


def cache_store(record, cache_dir=CACHE_DIR):
    """Write a point record atomically to its cache file."""
    path = os.path.join(
        cache_dir, str(record["fields"]["benchmark"]),
        str(record["fields"]["study"]),
        _cache_digest(record["fields"], record["commit"],
                      _record_identity(record)) + ".json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"  # unique per process -> no concurrent clobber
    with open(tmp, "w") as fh:
        json.dump(record, fh, indent=2, default=str)
    os.replace(tmp, path)  # atomic rename


def cached_point(fields, prov, runner, cache_dir=CACHE_DIR, force=False):
    """Resolve one data point, reusing the cache when possible.

    `fields`   identity+parameter dict (a subset of FIELDS) for this point.
    `prov`     provenance from run_provenance() (supplies commit/version/cpu/gpu).
    `runner()` -> a metrics dict, the OOM sentinel ``db.OOM``, or None (transient
               failure).

    On a cache hit (same commit, build, job size and hardware, working tree
    clean, not `force`) the stored result is returned without running.
    Otherwise `runner()` is invoked and a real measurement or an OOM outcome
    is written to the cache (None is NOT cached — it is a transient failure
    worth retrying). Dirty working trees are never cached (the commit alone
    does not identify the code). Returns ``(result, from_cache)``.

    The caller writes a replayed result into a row with `prov`'s build and
    hardware, so a record counts only if it was measured with them
    (`cache_identity`): a Debug build must not replay the timings of a
    Release build of the commit, nor one node type those of another.
    """
    commit = prov["commit"]
    # The commit is that of the checkout, i.e. of the benchmark scripts. The
    # muGrid that is loaded is identified by `build_id`; without it nothing
    # says which code a number belongs to, and the cache is left alone.
    clean = str(prov.get("dirty", 0)) == "0" and bool(prov.get("build_id"))
    if clean and not force:
        rec = cache_load(fields, prov, cache_dir)
        if rec is not None:
            return rec["result"], True
    result = runner()
    if clean and result is not None:
        cache_store({
            "fields": {k: fields.get(k) for k in fields},
            "commit": commit,
            "version": prov.get("version"),
            "cpu": prov.get("cpu"),
            "gpu": prov.get("gpu"),
            "build": {key: prov.get(key, "") for key in BUILD_FIELDS},
            "build_id": prov.get("build_id", ""),
            "measured_at": now_iso(),
            "result": result,
        }, cache_dir)
    return result, False


def same_build(record, prov):
    """Whether cache `record` was measured with the muGrid build of `prov`.

    Compares `build_id`, which is the revision the loaded muGrid was compiled
    from and its build options, and BUILD_FIELDS but the node count, which
    belongs to the job and not to the build. The commit of the checkout does
    not say this: the muGrid that is installed may be older than the
    checkout, or instrumented. A record without a `build_id`, or a `prov`
    without one (muGrid could not be asked how it was built), never matches:
    its numbers cannot be shown to come from the current build.
    """
    build_id = prov.get("build_id")
    if not build_id or record.get("build_id") != build_id:
        return False
    recorded = record.get("build") or {}
    return all(str(recorded.get(key, "")) == str(prov.get(key, ""))
               for key in BUILD_FIELDS if key != "nodes")


def _one_machine(records, prov):
    """The records of one machine (CPU and GPU model) among `records`, a
    dict whose keys start with the CPU and the GPU.

    A run is one set of curves, and its tables divide one time by another:
    points of different machines must not be joined into a curve or into a
    speedup. If the cache holds several machines, the one of `prov` is
    taken (aggregating on a node of that type), else the one measured last;
    the others are named on stderr, to be aggregated from a node of theirs.
    """
    machines = {}
    for (cpu, gpu, _point), rec in records.items():
        machines.setdefault((cpu, gpu), []).append(rec)
    if not machines:
        return []
    here = (str(prov.get("cpu") or ""), str(prov.get("gpu") or ""))
    chosen = here if here in machines else max(
        machines, key=lambda machine: max(str(rec.get("measured_at") or "")
                                          for rec in machines[machine]))
    for cpu, gpu in sorted(machines):
        if (cpu, gpu) != chosen:
            print(f"note: {len(machines[cpu, gpu])} cached points measured "
                  f"on {cpu or 'an unknown CPU'} / {gpu or 'no GPU'} are not "
                  f"part of this run, which is of {chosen[0]} / {chosen[1]}; "
                  f"aggregate them on a node of that type",
                  file=sys.stderr)
    return machines[chosen]


def cache_rows(benchmark, studies, prov, cache_dir=CACHE_DIR):
    """CSV rows for every cached point of `benchmark`/`studies` at the current
    commit and build — the snapshot `--aggregate-only` appends to the DB as one
    dated run.

    The row's timestamp is this aggregation's (so all rows form one run), but
    the machine/version/commit are the cache's (what actually produced the
    number). Points measured with another build of the commit are left out
    (`same_build`). Neither the node count nor the hardware is compared, so
    that the points of batch jobs can be aggregated from a login node; each
    row keeps those of the job that measured it, and the page lists them if
    they differ. Of a point measured by several such jobs, the most recent
    measurement is taken. All rows are from one machine (`_one_machine`).
    """
    commit = prov["commit"]
    latest = {}
    for study in studies:
        d = os.path.join(cache_dir, str(benchmark), str(study))
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(d, name)) as fh:
                    rec = json.load(fh)
            except (OSError, ValueError):
                continue
            if rec.get("commit") != commit or not same_build(rec, prov):
                continue
            f = rec.get("fields", {})
            point = json.dumps({k: f.get(k) for k in CACHE_KEY_FIELDS
                                + OPTIONAL_CACHE_KEY_FIELDS},
                               sort_keys=True, default=str)
            # Per machine: see `_one_machine`
            point = (str(rec.get("cpu") or ""), str(rec.get("gpu") or ""),
                     point)
            if (point in latest and str(rec.get("measured_at") or "")
                    <= str(latest[point].get("measured_at") or "")):
                continue
            latest[point] = rec
    rows = []
    for rec in _one_machine(latest, prov):
        f = rec.get("fields", {})
        row = {"timestamp": prov["timestamp"], "version": rec.get("version"),
               "commit": rec.get("commit"), "dirty": 0, "cpu": rec.get("cpu"),
               "gpu": rec.get("gpu"), **rec.get("build", {}), **f}
        if f.get("n") is not None and f.get("dim") is not None:
            row["npts"] = int(f["n"]) ** int(f["dim"])
        res = rec.get("result")
        if res == OOM:
            row["status"] = "oom"
        elif isinstance(res, dict):
            row.update(result_columns(res))
        rows.append(row)
    return rows
