# µGrid

µGrid is a C++ library for discrete representation of fields on structured
grids, with Python bindings. It provides efficient data structures and
algorithms for solving partial differential equations on regular grids,
with support for MPI parallelization and GPU acceleration.

## Features

- **Field collections**: Manage scalar, vector, and tensor fields on structured
  grids with flexible memory layouts
- **Domain decomposition**: Cartesian decomposition with ghost cell communication
  for stencil operations
- **Linear operators**: Stencil convolutions, a hard-coded Laplacian, and FEM
  gradient/divergence operators for linear simplex (P1) and multilinear (Q1)
  elements
- **Fused matrix-free operators**: Problem-specific kernels that apply an
  operator, assemble its diagonal, or contract a sensitivity without ever
  forming a matrix or storing an intermediate field — for example isotropic
  linear elasticity on a regular grid
- **Iterative solvers**: Preconditioned conjugate gradients, in a standard and
  a pipelined variant that overlaps its reductions
- **Preconditioners**: Jacobi, Fourier (reference-stiffness/Green), its
  per-mode block form, and the combined Green-Jacobi preconditioner
- **Vector algebra**: BLAS-like kernels on host and device (dot products,
  norms, axpy, scaling), including fused variants that return a reduction and
  update a vector in one pass
- **FFT engine**: Built-in Fast Fourier Transform with MPI-parallel support
  (auto-selected slab or pencil decomposition) and native cuFFT/rocFFT N-D
  transforms on the GPU
- **GPU support**: Optional CUDA and HIP backends. Fields, operators, solvers
  and preconditioners all run on device, so a solve need not return to the
  host; the device allocator can be routed through CuPy's memory pool
- **NetCDF I/O**: Serial and parallel file I/O for checkpointing and analysis

µGrid is written in C++20 and has language bindings for
[Python](https://www.python.org/) via pybind11.

This README contains only a small quick start guide. Please refer to the
[full documentation](https://muspectre.github.io/muGrid/) for more help.

## Quick start

To install µGrid, run

    pip install muGrid

Note that on most platforms this will install a binary wheel that was
compiled with a minimal configuration. To compile for your specific platform
use

    pip install -v --no-binary muGrid muGrid

which will compile the code (see the
[installation guide](https://muspectre.github.io/muGrid/installation/) for
compiler requirements and build options). µGrid will autodetect
[MPI](https://www.mpi-forum.org/).
GPU support ([CUDA](https://developer.nvidia.com/cuda)/[ROCm](https://www.amd.com/en/developer/resources/rocm-hub.html))
is off by default and must be enabled explicitly at build time (see the
documentation); it is not autodetected.
For I/O, it will try to use
[Unidata NetCDF](https://www.unidata.ucar.edu/software/netcdf/)
for serial builds and
[PnetCDF](https://parallel-netcdf.github.io/) for MPI-parallel builds.
Monitor output to see which of these options were automatically detected.

## Releasing

The version number comes from the git tag
([setuptools-scm](https://setuptools-scm.readthedocs.io)); it is written
nowhere in the source. The change log is assembled from the fragments in
[`changelog.d/`](changelog.d/README.md) with
[towncrier](https://towncrier.readthedocs.io) and never edited by hand. To
release version `X.Y.Z`:

1. On a branch off the current `main`, collect the fragments into
   `CHANGELOG.md` (this also deletes them), using today's date:

       pip install towncrier
       towncrier build --version X.Y.Z --date 07Dec26

   `--draft` shows the result without writing anything.
2. Commit, open a pull request with the label `no-changelog` and merge it
   once CI is green.
3. Tag the merge commit on `main` with the bare version number (no `v`) and
   push the tag:

       git tag X.Y.Z
       git push origin X.Y.Z

4. The tag triggers the upload to [PyPI](https://pypi.org/project/muGrid/):
   the `Publish` workflow uploads the source package and the `Wheels`
   workflow builds and uploads the binary wheels. Wheels are only uploaded
   for tags of the exact form `X.Y.Z`. For such a tag the `Publish` workflow
   also creates the
   [release page](https://github.com/muSpectre/muGrid/releases) on GitHub
   from the section of the version in `CHANGELOG.md`; it stops before
   publishing anything if that section is missing. Check that both
   workflows succeeded, that the new version is on PyPI and that the
   release page is there.

## Funding

This development has received funding from the
[Swiss National Science Foundation](https://www.snf.ch/en),
the
[European Research Council](https://erc.europa.eu),
and the
[Deutsche Forschungsgemeinschaft](https://www.dfg.de/).
