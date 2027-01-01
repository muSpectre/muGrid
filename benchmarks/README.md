# Benchmark database

`results.csv` is a small, git-friendly, **append-only** database of benchmark
measurements. Every benchmark run adds a fresh batch of rows stamped with the
date, code version, and machine, so the file is a growing, diffable history that
is meant to be committed and updated regularly.

Page generation is fully separated from data collection: the benchmark scripts
read rows back from this file and render the documentation tables and plots, so a
page can be regenerated at any time — and any historical run reproduced — without
re-measuring.

Underneath the CSV sits a per-point **result cache** (`benchmarks/cache/`,
git-ignored) that makes long collection jobs resumable — see
[Result cache & resumability](#result-cache--resumability). The CSV stays the
committed, human-facing aggregate; the cache is a regenerable work ledger.

## Format

One row per measured data point ("long" format), so new studies and series just
add rows (and, if needed, leave unrelated columns blank) rather than reshaping
the file. Columns:

| group | columns | meaning |
|---|---|---|
| provenance | `timestamp`, `version`, `commit`, `dirty`, `cpu`, `gpu` | when/what/where — identical across all rows of one run |
| build and job | `compiler`, `build_type`, `mpi`, `gpu_runtime`, `libraries`, `nodes`, `library_version`, `build_options` | how muGrid was built and what it ran with — identical across all rows of one run; blank in runs that predate the columns |
| identity | `benchmark`, `study`, `label` | which plot/series the point belongs to |
| parameters | `device`, `nranks`, `dim`, `n`, `npts`, `precond`, `precision`, `maxiter`, `tol` | enough to reproduce the run |
| results | `iters`, `secs`, `gbps`, `E`, `status` | the measurement; `status` is `ok` or `oom` (ran out of memory) |
| memory | `host_mem_gb`, `device_mem_gb` | peak memory of the data point in GB (10⁹ bytes), summed over the ranks |

- `version` is `git describe --tags --always --dirty`; `commit` is the short
  hash; `dirty=1` flags an uncommitted working tree (avoid for runs you intend
  to keep).
- `precision` is `double` (fp64) or `single` (fp32); a blank cell (or a file
  whose header lacks the column) reads as `double`. Appending rows rewrites an
  older header to the current column list. Each benchmark is run once
  per precision (separate jobs, hence separate `timestamp`s); the pages overlay
  whatever precisions are present — latest run *per precision* — with fp64 drawn
  solid and fp32 dashed.
- `compiler` and `build_type` name the C++ compiler and the CMake build type;
  `mpi` and `gpu_runtime` the MPI library and the GPU toolkit with their
  versions (`none` for a build without); `libraries` the versions of Eigen,
  NumPy and CuPy; `nodes` the node count of the batch job (1 outside one);
  `library_version` the revision the muGrid in use was compiled from, which
  need not be the checkout's (`version`, `commit`), and `build_options` its
  compiler flags, CPU tuning and instrumentation.
  They are read from the muGrid the data points import
  (`muGrid.build_info()`). Compare timings only between runs that agree in
  them.
- `host_mem_gb` is the peak resident set size of the solve's process(es):
  everything they hold in host memory, the interpreter included. `device_mem_gb`
  is the peak of what muGrid's device allocator handed out, CuPy's arrays
  included (the examples route CuPy through muGrid); it is blank for a run on
  the CPU. Points measured before the columns existed have blank cells.
- Several jobs may append to the database at the same time: writers take a
  lock on `results.csv.lock` (git-ignored), so that a job that migrates the
  header to new columns cannot drop the rows another one appends meanwhile.
  This needs a file system with working file locks; without them the writers
  run unlocked.
- A **run** is one invocation of a benchmark script: all its rows share one
  `timestamp`. Rendering selects the most recent run for a benchmark by default
  (`--timestamp <date-or-prefix>` picks an older one).

Current `benchmark`/`study` values:

| benchmark | study | series (`label`) |
|---|---|---|
| `poisson` | `time_vs_size` | config key: `cpu1`, `gpu1` |
| `homogenization` | `time_vs_size` | config key: `cpu1`, `cpuN`, `gpu1`, `gpuN` |
| `homogenization_preconditioner` | `iterations` | `none`, `reference` |
| `homogenization_preconditioner` | `reference_timing` | config key |

## Recorded metadata

Every rendered result states the provenance stored with its run: the run
timestamp, the code version (`version`, `commit`, `dirty`), the CPU model and
logical core count, the GPU model and count, the compiler and build type, the
MPI library, the GPU toolkit, the library versions, the node count, and the
run parameters (device, MPI rank count, grid size, preconditioner, precision,
iteration limit, tolerance), from which the pages reconstruct the command line
of each data point. Runs that predate the build and job columns have blank
cells there; the pages flag each with a
`<!-- TODO: benchmark metadata missing: ... -->` marker
(`benchmark_db.RUN_METADATA`). The database does **not** record the ranks per
node of a multi-node job or the versions of the FFT backend and pybind11.

## Workflow

Measuring (which appends a new dated run to the DB) and rendering the pages are
**separate steps**. The measurements are split into independent cases, one SLURM
job script each. The three homogenization cases each have a **double- (`_double`,
fp64) and a single-precision (`_single`, fp32) variant** that differ only in the
`--precision` they pass; both append to the same DB and the pages overlay the two
precisions. The Poisson case is a single (double-precision) script:

| case | script(s) | study appended |
|---|---|---|
| Poisson CG solve time, CPU core vs GPU | `job_poisson.sh` | `poisson` / `time_vs_size` |
| unpreconditioned vs reference, CG iteration count (1 CPU core) | `job_compare_preconditioner_{double,single}.sh` | `homogenization_preconditioner` / `iterations` |
| unpreconditioned solve time, device/MPI scaling | `job_scaling_unpreconditioned_{double,single}.sh` | `homogenization` / `time_vs_size` |
| reference-preconditioned solve time, device/MPI scaling | `job_scaling_preconditioned_{double,single}.sh` | `homogenization_preconditioner` / `reference_timing` |
| multigrid- (`-P heterogeneous-multigrid`) next to reference-preconditioned: CG iteration count and solve time | `job_scaling_multigrid_{double,single}.sh` | `homogenization_preconditioner` / `iterations` and `reference_timing` |
| host memory layout, array of structures vs structure of arrays: unpreconditioned solve time and time applying the operator, 1 CPU core and the full node | `job_host_layout_{double,single}.sh` | `host_layout` / `time_vs_size` |

```bash
# 1. Measure — submit any subset (each appends to the DB). Run both precisions
#    of a homogenization case to get both curves on the page; either alone
#    renders fine too:
sbatch benchmarks/job_poisson.sh
sbatch benchmarks/job_compare_preconditioner_double.sh
sbatch benchmarks/job_compare_preconditioner_single.sh
sbatch benchmarks/job_scaling_unpreconditioned_double.sh
sbatch benchmarks/job_scaling_unpreconditioned_single.sh
sbatch benchmarks/job_scaling_preconditioned_double.sh
sbatch benchmarks/job_scaling_preconditioned_single.sh
sbatch benchmarks/job_scaling_multigrid_double.sh
sbatch benchmarks/job_scaling_multigrid_single.sh

# 2. Render ALL pages and plots from the DB (no measuring; runs on the head
#    node). Each page combines the latest run of each of its studies AND each
#    precision, so the double/single jobs of a case can run separately:
benchmarks/make_docs.sh

# 3. Commit the updated database and pages:
git add benchmarks/results.csv docs/benchmark*.md docs/benchmark*.png
```

A page shows the latest run of each study, so the multigrid jobs measure the
reference preconditioner in the same run: after them, the page compares the
two. They use 16 MPI ranks on the CPU where the other jobs use 92: the
multigrid needs an even number of at least 4 grid points per axis on every
rank. The 2 × 2 × 23 split of 92 ranks never gives that, and the 2 × 2 × 16
split of 64 ranks only from 64³ on; the 2 × 2 × 4 split of 16 ranks does for
every size of the sweep.

The job scripts only collect data (they pass `--collect-only`, `--precision`, and
`--jobs`; the drivers can also restrict to a single `--studies` value). To
re-render a single page directly without `make_docs.sh`:

```bash
python examples/benchmark_homogenization.py --render-only \
    --doc-out docs/benchmark_homogenization.md
```

Shared SLURM/toolchain setup for all scripts lives in `benchmarks/_env.sh`
(sourced, not submitted). The shared Python helpers (schema, provenance capture,
CSV I/O, the per-point cache, device/MPI config vocabulary, per-study/precision
selection) live in `examples/benchmark_db.py`; new benchmarks should import it and
append rows with the same schema.

## Result cache & resumability

Every data point (one benchmark/study/config/size/precision/… combination) is an
independent measurement of one code version, reproducible up to timing noise. As
each point finishes, its result is written to its own JSON file under
`benchmarks/cache/`, keyed by the **commit**, the point's identity, the build
and the machine. A cached point is reused only by the build that measured it
(same compiled revision, build options, compiler, build type, MPI library, GPU
toolkit, library versions and node count) on the same CPU and GPU model: a
Debug build never replays the timings of a Release build of the same commit,
nor one node type those of another, and their records sit side by side. A
muGrid compiled from a modified or unknown revision is not cached at all. This
buys three things:

- **Resumability.** If a collection job hits its wall-clock limit or is killed,
  just **resubmit it**: the finished points replay from the cache in seconds and
  the sweep continues where it stopped. (The examples also write their JSON to a
  private `--json-out` file rather than stdout, so a point either lands in the
  cache intact or not at all.)
- **Cheap re-runs / partial sweeps.** Re-running a script recomputes nothing that
  is already cached at the current commit. `--force` recomputes and refreshes the
  cache anyway.
- **Safe fan-out.** Independent points can be measured concurrently — each writes
  its own file, so there are no shared-file races. `--jobs N` uses this to run the
  single-CPU-core sweep N points at a time (every point is one core); the MPI and
  GPU configs, which already saturate the node or a whole device per point, stay
  serial.

The cache is keyed by commit, so a measurement is only ever reused for the code
that produced it; bump the commit and the points recompute. **Dirty working trees
are never cached** (the commit alone would not identify the code) — so only
benchmark committed code, which you want for a keepable run anyway.

If a sweep is so large it cannot finish even one full pass within a single job's
wall clock, run the collection job(s) as many times as needed (each resubmit
extends the cache), then snapshot the cache into the DB without running anything:

```bash
python examples/benchmark_homogenization.py --aggregate-only   # append one run
benchmarks/make_docs.sh                                         # then render
```

The cache is regenerable and **git-ignored**; only `results.csv` (the aggregate)
and the rendered pages are committed.
