#!/bin/bash
#SBATCH --job-name=muGrid-host-layout-fp32
#SBATCH --partition=mi300a
#SBATCH --nodes=1
#SBATCH --ntasks=92
#SBATCH --cpus-per-task=1
#SBATCH --mem=480G
#SBATCH --time=04:00:00
#SBATCH --account=bw17d009
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# SINGLE PRECISION (fp32). The other precision is job_host_layout_double.sh; both
# append to the same DB and the page shows the two.
#
# HOST MEMORY LAYOUT: the same fixed amount of work -- the unpreconditioned
# homogenization solve at a fixed CG-iteration budget -- with the components
# of a pixel next to each other (array of structures, the default) and with
# each component in a block of its own (structure of arrays, the order
# device memory always has), for a single CPU core and for the full node via
# MPI. No GPU is used.
#
# The outcome depends on how the compiler vectorizes the kernel, so on the
# compiler, its flags and the CPU. Run it with the build the other
# benchmarks use, and, if that one is not built with MUGRID_NATIVE_ARCH=ON,
# once more with one that is: the build options are recorded with every row.
#
# Measures only: appends the `time_vs_size` study of the `host_layout`
# benchmark to benchmarks/results.csv. Generate the documentation page
# afterwards with `benchmarks/make_docs.sh`.

set -euo pipefail
source "$HOME/Software/muGrid/benchmarks/_env.sh"

SIZES="16 24 32 48 64 96 128 192 256 384 512"
MAX_SIZE=512         # cap for the full node (MPI)
CPU1_MAX_SIZE=128    # cap for the single CPU core

echo "=== Host memory layout, fp32 (AoS vs SoA, solve time vs grid size) ==="
python3 examples/benchmark_host_layout.py \
    --collect-only \
    --precision single \
    --sizes $SIZES \
    --max-size $MAX_SIZE \
    --cpu1-max-size $CPU1_MAX_SIZE \
    --mpi-cpu-ranks 92 \
    --maxiter 100

echo
echo "Done. Rows appended to benchmarks/results.csv (benchmark: host_layout)."
echo "If the job timed out, just resubmit — finished points replay from the cache."
echo "Render the page with: benchmarks/make_docs.sh"
