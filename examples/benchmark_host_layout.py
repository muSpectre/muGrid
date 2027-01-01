#!/usr/bin/env python3
"""
Benchmark: the two host memory layouts of the homogenization solve.

On the CPU the components of a pixel can sit next to each other (array of
structures, AoS: the default) or each component can form a block of its own
(structure of arrays, SoA: the order device memory always has). Nothing but
the memory the kernels walk through differs. This benchmark runs the same
fixed amount of work in both -- the unpreconditioned solve of
``homogenization.py`` with the fused stiffness kernel, at most ``--maxiter``
CG iterations per load case -- and records the solve time and the part of it
spent applying the operator (kernel and halo exchange), for a single core and
for the full node under MPI.

    python3 examples/benchmark_host_layout.py --collect-only --precision double
    python3 examples/benchmark_host_layout.py --render-only \\
        --doc-out docs/benchmark_host_layout.md

Results go to the benchmark database (examples/benchmark_db.py); finished
points are cached, so a job that is cut short resumes when resubmitted.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

import benchmark_db as db
from benchmark_homogenization import _looks_like_oom as looks_like_oom

HERE = os.path.dirname(os.path.abspath(__file__))
HOMOG = os.path.join(HERE, "homogenization.py")
BENCHMARK = "host_layout"
STUDY = "time_vs_size"
LAYOUTS = ("aos", "soa")
LAYOUT_NAME = {"aos": "AoS", "soa": "SoA"}


def run(n, nranks, layout, precision, maxiter):
    """One solve. Returns a metrics dict, ``db.OOM`` if it ran out of memory,
    or None for any other failure (not cached: worth another try)."""
    with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, "result.json")
        base = [HOMOG, "-n", f"{n},{n},{n}", "-d", "cpu", "-k", "fused",
                "-P", "none", "-i", str(maxiter), "--precision", precision,
                "--inclusion-type", "single", "--host-layout", layout,
                "--json-out", out_path]
        if nranks == 1:
            cmd, env = [sys.executable] + base, os.environ
        else:
            cmd = ["mpiexec", "-n", str(nranks), sys.executable] + base
            env = dict(os.environ, OMPI_MCA_rmaps_base_oversubscribe="1")
        try:
            out = subprocess.run(cmd, capture_output=True, text=True,
                                 timeout=7200, env=env)
        except subprocess.SubprocessError:
            return None
        try:
            with open(out_path) as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            if looks_like_oom(out):
                return db.OOM
            sys.stderr.write(f"  [{layout} n={n} ranks={nranks}] no JSON\n"
                             f"{out.stderr[-400:]}\n")
            return None
    r, c = d["results"], d["config"]
    assert c["host_layout"] == layout
    # Stopping at the iteration limit is the measurement here (a fixed amount
    # of work), not a failed solve: `converged` is not passed on
    return dict(npts=c["nb_grid_pts_total"], iters=r["total_cg_iterations"],
                secs=r["total_time_seconds"],
                apply_secs=r["apply_stiffness_time_seconds"],
                gbps=r.get("memory_throughput_GBps"), **db.memory_metrics(r))


def collect(args, prov):
    """Measure every point (through the cache) and return the database rows"""
    configs = [("cpu1", 1)]
    if args.mpi_cpu_ranks > 1:
        configs.append(("cpuN", args.mpi_cpu_ranks))
    rows = []
    for key, nranks in configs:
        cap = args.cpu1_max_size if key == "cpu1" else args.max_size
        for layout in LAYOUTS:
            for n in (s for s in args.sizes if s <= cap):
                fields = {"benchmark": BENCHMARK, "study": STUDY,
                          "label": key, "device": "cpu", "nranks": nranks,
                          "dim": 3, "n": n, "maxiter": args.maxiter,
                          "precision": args.precision, "host_layout": layout}
                r, cached = db.cached_point(
                    fields, prov,
                    lambda: run(n, nranks, layout, args.precision,
                                args.maxiter),
                    cache_dir=args.cache_dir, force=args.force)
                what = f"  {key} x{nranks} {LAYOUT_NAME[layout]} {n}^3"
                tag = " [cached]" if cached else ""
                if r is None:
                    sys.stderr.write(f"{what}: skipped (run failed)\n")
                    continue
                if r == db.OOM:
                    rows.append({**prov, **fields, "npts": n ** 3,
                                 "status": "oom"})
                    sys.stderr.write(f"{what}: OUT OF MEMORY{tag}\n")
                    break  # larger sizes of this series are not attempted
                rows.append({**prov, **fields, **db.result_columns(r)})
                sys.stderr.write(
                    f"{what}: solve {r['secs']:.3f} s, apply "
                    f"{r['apply_secs']:.3f} s, {r['iters']} it{tag}\n")
    return rows


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def series_from_rows(rows):
    """{(config key, precision, layout): {n: row}}"""
    series = {}
    for r in rows:
        if r["study"] != STUDY:
            continue
        key = (db.config_key(r), db.norm_precision(r),
               r.get("host_layout") or "aos")
        series.setdefault(key, {})[int(r["n"])] = r
    return series


def _cell(row, field):
    if row is None:
        return "—"
    if row.get("status") == "oom":
        return "OOM"
    value = row.get(field)
    return f"{value:.3g}" if isinstance(value, (int, float)) else "—"


def _ratio(soa, aos, field):
    values = [row.get(field) if row else None for row in (soa, aos)]
    if not all(isinstance(v, (int, float)) and v > 0 for v in values):
        return "—"
    return f"{values[0] / values[1]:.2f}"


def table_markdown(rows, field):
    """Times of `field` per series, and under each pair SoA divided by AoS"""
    series = series_from_rows(rows)
    sizes = sorted({n for points in series.values() for n in points})
    lines = ["| configuration | " + " | ".join(f"{n}³" for n in sizes) + " |",
             "|---|" + "---:|" * len(sizes)]
    for key, label, _style in db.render_configs(rows, STUDY):
        for precision in db.PRECISIONS:
            pair = {layout: series.get((key, precision, layout))
                    for layout in LAYOUTS}
            if not any(pair.values()):
                continue
            name = f"{label}, {db.PRECISION_LABEL[precision]}"
            for layout in LAYOUTS:
                points = pair[layout] or {}
                lines.append(f"| {name}, {LAYOUT_NAME[layout]} | " + " | ".join(
                    _cell(points.get(n), field) for n in sizes) + " |")
            lines.append(f"| {name}, **SoA / AoS** | " + " | ".join(
                _ratio((pair["soa"] or {}).get(n), (pair["aos"] or {}).get(n),
                       field) for n in sizes) + " |")
    return "\n".join(lines)


def make_plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = series_from_rows(rows)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, label, style in db.render_configs(rows, STUDY):
        for precision in db.PRECISIONS:
            for layout in LAYOUTS:
                points = series.get((key, precision, layout), {})
                data = sorted((n, r["secs"]) for n, r in points.items()
                              if isinstance(r.get("secs"), (int, float)))
                if not data:
                    continue
                line = dict(style)
                line["linestyle"] = "-" if layout == "aos" else "--"
                line["alpha"] = 1.0 if precision == "double" else 0.55
                ax.loglog([n ** 3 for n, _ in data], [t for _, t in data],
                          label=f"{label}, {db.PRECISION_LABEL[precision]}, "
                                f"{LAYOUT_NAME[layout]}", **line)
    ax.set_xlabel("grid points")
    ax.set_ylabel("solve time (s)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


DOC_TEMPLATE = """# Benchmark: host memory layout

## What is measured

On the CPU the components of a pixel can sit next to each other in memory
(array of structures, **AoS**, the default) or each component can form a
block of its own (structure of arrays, **SoA**, the order device memory
always has). The pixels are ordered the same way in both, first axis fastest,
and no result depends on the choice: only the memory the kernels walk through
differs.

The same fixed amount of work is timed in both layouts: the
[homogenization example](examples.md#homogenization)
(`examples/homogenization.py`) on 3D grids of $N^3$ points, fused
`IsotropicStiffnessOperator3D` matvec, no preconditioner, the 6 unit load
cases, at most `{maxiter}` CG iterations per load case. Unpreconditioned CG
needs more than that except on the smallest grids, so the work is essentially
fixed at $6 \\times {maxiter}$ iterations. The first table is the example's
`total_time_seconds` (the 6 solves, excluding setup), the second the part of
it spent applying the operator (kernel and halo exchange). Under each pair of
rows, **SoA / AoS** is the ratio of the two: below 1, SoA is faster. One
measurement per point.

The kernel is the same code in both layouts but for the address of a value.
How the compiler vectorizes it is not the same: in AoS the values of a node
are adjacent, in SoA those of neighbouring nodes are. The outcome therefore
depends on the compiler, its flags and the vector width of the CPU, all of
which are part of the provenance below.

## Provenance

{provenance}

## Solve time (s)

{solve_table}

## Time applying the operator (s)

{apply_table}

![solve time vs grid size]({plot_name})

## Reproducing

```bash
python3 examples/benchmark_host_layout.py --collect-only --precision double
python3 examples/benchmark_host_layout.py --collect-only --precision single
python3 examples/benchmark_host_layout.py --render-only \\
    --doc-out docs/benchmark_host_layout.md
```
"""


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+",
                    default=[16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512])
    ap.add_argument("--max-size", type=int, default=512,
                    help="Largest grid size for the full-node MPI series")
    ap.add_argument("--cpu1-max-size", type=int, default=128,
                    help="Largest grid size for the single-core series")
    ap.add_argument("--mpi-cpu-ranks", type=int, default=os.cpu_count(),
                    help="Ranks of the full-node series (1: none)")
    ap.add_argument("--precision", choices=db.PRECISIONS, default="double",
                    help="Precision to measure this run in; the page shows "
                         "the latest run of each")
    ap.add_argument("--maxiter", type=int, default=100)
    ap.add_argument("--cache-dir", default=db.CACHE_DIR)
    ap.add_argument("--force", action="store_true",
                    help="Recompute even on a cache hit")
    ap.add_argument("--collect-only", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="Append a run from the points already in the cache")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--timestamp", default=None)
    ap.add_argument("--db", default=db.DB_PATH)
    ap.add_argument("--doc-out", default=None)
    ap.add_argument("--plot-out", default=os.path.join(
        HERE, "..", "docs", "benchmark_host_layout.png"))
    args = ap.parse_args()

    select_ts = args.timestamp
    if args.aggregate_only:
        prov = db.run_provenance(db_path=args.db)
        rows = db.cache_rows(BENCHMARK, [STUDY], prov, args.cache_dir)
        if not rows:
            sys.exit("Nothing cached for the current commit and build.")
        # One iteration budget per run: the page compares the layouts on
        # the same amount of work
        budgets = sorted({int(row["maxiter"]) for row in rows})
        if len(budgets) > 1:
            rows = [row for row in rows
                    if int(row["maxiter"]) == args.maxiter]
            if not rows:
                sys.exit(f"The cache holds points for --maxiter {budgets}: "
                         "pass the one to aggregate.")
        db.append_rows(rows, args.db)
        sys.stderr.write(f"aggregated {len(rows)} cached points\n")
        return
    if not args.render_only:
        prov = db.run_provenance(db_path=args.db)
        rows = collect(args, prov)
        if not rows:
            sys.exit("No successful runs — nothing to record.")
        db.append_rows(rows, args.db)
        sys.stderr.write(f"appended {len(rows)} rows to {args.db}\n")
        if args.collect_only:
            return
        select_ts = prov["timestamp"]

    rows = db.select_precisions(db.load(args.db), BENCHMARK, [STUDY],
                                select_ts)
    if not rows:
        sys.exit("No matching rows in the database.")
    solve_table = table_markdown(rows, "secs")
    apply_table = table_markdown(rows, "apply_secs")
    print("\nSolve time (s)\n\n" + solve_table)
    print("\nTime applying the operator (s)\n\n" + apply_table)
    if args.doc_out:
        plot_out = os.path.abspath(args.plot_out)
        make_plot(rows, plot_out)
        maxiter = next(r["maxiter"] for r in rows)
        with open(args.doc_out, "w") as fh:
            fh.write(DOC_TEMPLATE.format(
                maxiter=int(maxiter), solve_table=solve_table,
                apply_table=apply_table,
                provenance=db.provenance_markdown(
                    rows, {STUDY: "time vs. grid size"}),
                plot_name=os.path.basename(plot_out)))
        sys.stderr.write(f"wrote {os.path.abspath(args.doc_out)}\n")


if __name__ == "__main__":
    main()
