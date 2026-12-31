#!/bin/bash
#SBATCH --job-name=muGrid-homog-scaling-mg-fp64
#SBATCH --partition=mi300a
#SBATCH --nodes=1
#SBATCH --ntasks=92
#SBATCH --cpus-per-task=1
#SBATCH --gpus=4
#SBATCH --mem=480G
#SBATCH --time=08:00:00
#SBATCH --account=bw17d009
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# DOUBLE PRECISION (fp64). The single-precision (fp32) counterpart is
# job_scaling_multigrid_single.sh; both append to the same DB and the docs
# overlay the two precisions.
#
# MULTIGRID-preconditioned solve, next to the reference (Fourier)
# preconditioner it is an alternative to. The multigrid is the V-cycle on the
# heterogeneous operator (`-P heterogeneous-multigrid`, muGrid.Multigrid),
# the one that also runs distributed; the V-cycle on the reference operator
# (`-P multigrid`) is serial only. Two studies:
#
# 1. CG iteration count vs grid size for no preconditioner, the reference and
#    the multigrid preconditioner, run to convergence on a single CPU core.
# 2. Solve time vs grid size for the reference and the multigrid
#    preconditioner, for a single CPU core, 64 CPU cores via MPI, a single
#    GPU, and all 4 GPUs via MPI. The multigrid cycle exchanges halos where
#    the reference preconditioner runs a forward/inverse FFT pair, so the two
#    exercise different communication paths.
#
# 16 ranks and not the 92 of the other jobs: the multigrid needs an even
# number of at least 4 grid points per axis on every rank. muGrid splits 92
# ranks into 2 x 2 x 23, which no grid size below satisfies, and 64 into
# 2 x 2 x 16, which the sizes below 64 do not; 16 ranks are split into
# 2 x 2 x 4, which all sizes satisfy (tests/python_benchmark_db_tests.py
# checks this). Both preconditioners run on the 16, so that their times
# compare; the reference points of the 92-rank job are therefore not reused.
#
# The timed solves run to convergence: their iteration limit of 100 per load
# case is far above the counts of study 1, where the preconditioned solves
# need about 10. (The example writes its timings also if a solve stops at
# the limit, so a limit near those counts would time truncated solves.)
#
# Both preconditioners are measured in ONE run of each study on purpose: a
# page shows the latest run of a study, so a run with the multigrid points
# alone would hide the reference points. Points of study 1 that
# job_compare_preconditioner_double.sh already measured at this commit, with
# this build, replay from the cache.
#
# Measures only: appends the `iterations` and `reference_timing` studies of
# the `homogenization_preconditioner` benchmark to benchmarks/results.csv.
# Generate the documentation page afterwards with `benchmarks/make_docs.sh`.

set -euo pipefail
source "$HOME/Software/muGrid/benchmarks/_env.sh"

SIZES="16 24 32 48 64 96 128 192 256 384 512 768 1024 1536 2048"
MAX_SIZE=2048        # cap for the MPI-CPU and GPU configs
MPI_CPU_RANKS=16     # 2 x 2 x 4, see above
CPU1_MAX_SIZE=128    # cap for the single CPU core (hopeless beyond this)

echo "=== Multigrid: CG iteration count, fp64 ==="
python3 examples/benchmark_homogenization_preconditioner.py \
    --collect-only \
    --jobs 8 \
    --precision double \
    --studies iterations \
    --iter-preconditioners none reference heterogeneous-multigrid \
    --iter-sizes 16 24 32 48 64 \
    --maxiter 20000 \
    --tol 1e-6

echo
echo "=== Multigrid: solve time vs grid size, fp64 ==="
python3 examples/benchmark_homogenization_preconditioner.py \
    --collect-only \
    --jobs 8 \
    --precision double \
    --studies reference_timing \
    --timing-preconditioners reference heterogeneous-multigrid \
    --sizes $SIZES \
    --max-size $MAX_SIZE \
    --cpu1-max-size $CPU1_MAX_SIZE \
    --mpi-cpu-ranks $MPI_CPU_RANKS \
    --maxiter 100 \
    --tol 1e-6

echo
echo "Done. Rows appended to benchmarks/results.csv"
echo "(studies: iterations, reference_timing)."
echo "If the job timed out, just resubmit — finished points replay from the cache."
echo "Render the page with: benchmarks/make_docs.sh"
