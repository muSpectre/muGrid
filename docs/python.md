# Python API

This page is the reference for the public Python API of µGrid, grouped by
topic. Background and worked usage live on the topic pages —
[FFT](fft.md), [Operators](operators.md), [Linear algebra](linalg.md),
[GPU](gpu.md) — and on the [Examples](examples.md) page.

µGrid handles *field* quantities (scalars, vectors, tensors) that vary over a
uniform Cartesian grid of $\prod_\alpha N_\alpha$ points in $d = 2$ or $3$
dimensions. The discrete coordinates are **pixels** (voxels in 3D; *pixel* is
used throughout). Each pixel can be subdivided into logical **sub-points**
(e.g. quadrature points or elements), and each sub-point carries the field's
**components**. Fields are grouped into **field collections** that share the
same spatial discretization.

```python
import muGrid
```

## Field collections

A field collection holds the grid geometry (grid points, sub-points per pixel,
ghost layers) and the fields defined on it; individual fields may differ in
their number of sub-points and components. A **global** collection has values
at every pixel; a **local** collection has values only on a subset of pixels
(e.g. material data that exists only in part of the domain).

Fields are *named*, and names are unique within a collection. The accessor
methods (`real_field`, `complex_field`, `int_field`, `uint_field`) return the
existing field of that name or create it. The `register_*_field` methods of the
underlying C++ collection fail if the field already exists, and `get_field`
raises if it is missing.

### GlobalFieldCollection

```python
muGrid.GlobalFieldCollection(nb_grid_pts, nb_sub_pts=None,
                             nb_ghosts_left=None, nb_ghosts_right=None,
                             device=None, ghosts=None,
                             nb_subdomain_grid_pts=None)
```

All arguments after `nb_grid_pts` are keyword arguments.

| Parameter | Description |
|-----------|-------------|
| `nb_grid_pts` | Grid dimensions, e.g. `[64, 64]` (2D) or `[32, 32, 32]` (3D). |
| `nb_sub_pts` | Dict mapping sub-point type name to sub-points per pixel. Default `{}`. Alias `sub_pts`. |
| `nb_ghosts_left` | Ghost layers on the low-index side, per dimension. Default: none. |
| `nb_ghosts_right` | Ghost layers on the high-index side, per dimension. Default: none. |
| `ghosts` | Ghost specification, mutually exclusive with `nb_ghosts_left`/`nb_ghosts_right` (see [Ghost specification](#ghost-specification)). |
| `device` | Device string or `Device` (see [Device selection](#device-selection)). Default `"cpu"`. |
| `nb_subdomain_grid_pts` | Local subdomain size, if the collection holds only part of the grid. |

```python
fc = muGrid.GlobalFieldCollection([64, 64])
field = fc.real_field("temperature")
field.p[...] = 300.0

fc_gpu = muGrid.GlobalFieldCollection([64, 64], device="gpu")
```

### LocalFieldCollection

```python
muGrid.LocalFieldCollection(spatial_dim, name="", nb_sub_pts=None, device=None)
```

Manages fields on a subset of pixels, typically material-specific data in
heterogeneous simulations. The first argument is the spatial dimension
$d \in \{2, 3\}$; `device` behaves as above.

### Field creation methods

All collection types (`GlobalFieldCollection`, `LocalFieldCollection`,
`CartesianDecomposition`) expose:

```python
real_field(name, components=(), sub_pt="pixel", dtype=np.float64)
complex_field(name, components=(), sub_pt="pixel", dtype=np.complex128)
int_field(name, components=(), sub_pt="pixel")
uint_field(name, components=(), sub_pt="pixel")
```

| Parameter | Description |
|-----------|-------------|
| `name` | Unique field name. |
| `components` | Shape of the per-sub-point components. Default `()` (scalar). |
| `sub_pt` | Sub-point type name; must be declared in `nb_sub_pts` unless it is `"pixel"`. Default `"pixel"`. |
| `dtype` | `np.float64`/`np.float32` (real) or `np.complex128`/`np.complex64` (complex). Single precision halves the memory footprint. |

Each returns a [`Field`](#field). Pass `components` as a tuple for vector- or
tensor-valued fields, e.g. `(3,)` for a vector or `(2, 2)` for a 2×2 matrix.

!!! note
    A scalar field (`components=()`) and a single-component field
    (`components=(1,)`) differ: the single component appears as a leading
    axis of length 1 in the array views.

### Ghost specification

`GlobalFieldCollection`, `CartesianDecomposition` and `FFTEngine` accept a
`ghosts` argument that sizes the ghost layers:

- an operator (any object with a `ghost_requirement` attribute, which includes
  all µGrid stencil operators): the layers that operator needs for all of its
  operations;
- a sequence of operators: the elementwise maximum of their requirements;
- an int $n$: $n$ layers on both sides of every dimension;
- a pair `(left, right)`, each an int or a per-dimension sequence.

## Fields & array views

### Field

```python
muGrid.Field(cpp_field)
muGrid.wrap_field(cpp_field)   # same, for a raw C++ field
```

A `Field` wraps a C++ field and provides zero-copy array views of its data via
DLPack: NumPy arrays on the host, CuPy arrays on the GPU (see [GPU](gpu.md)).
Writing to a view writes the field. Attributes not defined by the wrapper are
forwarded to the C++ field (e.g. `name`, `components_shape`, `nb_sub_pts`,
`collection`, `set_zero()`).

The four views differ in **layout** (sub-points as a separate axis or folded
into the components) and in whether **ghost layers** are included. With
components shape $(c_1, \dots, c_m)$, $S$ sub-points and the spatial shape
$(n_1, \dots, n_d)$:

| View | Layout | Ghosts | Shape |
|------|--------|--------|-------|
| `s`  | SubPt | excluded | $(c_1, \dots, c_m, S, n_1, \dots, n_d)$ |
| `sg` | SubPt | included | same, with ghost-padded spatial axes |
| `p`  | Pixel | excluded | $(c_1, \dots, c_{m-1}, c_m S, n_1, \dots, n_d)$ |
| `pg` | Pixel | included | same, with ghost-padded spatial axes |

The SubPt views always carry the sub-point axis, even for $S = 1$. The Pixel
views fold the sub-points into the last component axis; a scalar field with
$S = 1$ has no leading axis in `p`/`pg`. For example, a 3×3 tensor on two
quadrature points of an 11×12 grid has `s.shape == (3, 3, 2, 11, 12)`, and a
scalar on the same points `s.shape == (1, 2, 11, 12)` and
`p.shape == (2, 11, 12)`. For fields without ghosts, `s`/`sg` (and `p`/`pg`)
have the same shape.

The folded Pixel axis runs sub-point fastest: entry $j = c\,S + s$ for the
last component index $c$ and sub-point $s$. That is the order of the entries in
memory, so `pg` is `sg` with two adjacent axes merged and `p` the same
without the ghosts, both views and never copies. Up to version 1.7 host
fields were arrays of structures and this axis ran component fastest
($j = c + C\,s$): for fields with more than one sub-point *and* a last
component axis longer than one, code that indexes the folded axis must be
adapted. `s`/`sg` index components and sub-points separately and are not
affected.

Field quantities come first in the index order, so NumPy broadcasting over the
spatial axes makes per-pixel operations natural:

```python
ux, uy, uz = displacement_field.s            # each shape (sub_pts, *spatial)
displacement_field.s[...] /= np.sqrt(ux**2 + uy**2 + uz**2)
```

Additional properties:

| Property | Description |
|----------|-------------|
| `is_on_gpu` | `True` if the field resides in GPU memory. |
| `device` | Device string of the field's memory, e.g. `'cpu'` or `'cuda:0'`. |
| `dtype` | NumPy dtype of the entries (`float64`, `float32`, `complex128`, …). |

## Domain decomposition

### CartesianDecomposition

```python
muGrid.CartesianDecomposition(communicator, nb_domain_grid_pts,
                              nb_subdivisions=None,
                              nb_ghosts_left=None, nb_ghosts_right=None,
                              nb_sub_pts=None, device=None, ghosts=None)
```

Splits the global grid across the $P$ ranks of `communicator` and manages the
ghost layers needed by stencil operations.

| Parameter | Description |
|-----------|-------------|
| `communicator` | `Communicator` (or an mpi4py communicator, which is wrapped). |
| `nb_domain_grid_pts` | Global grid dimensions. |
| `nb_subdivisions` | Ranks per dimension; their product must be $P$. Default: the prime factors of $P$, largest first, are assigned one at a time to the axis with the most grid points per rank, which keeps subdomains close to cubic. |
| `nb_ghosts_left` | Ghost layers on the low-index side. Default: none. |
| `nb_ghosts_right` | Ghost layers on the high-index side. Default: none. |
| `nb_sub_pts` | Dict of sub-points per pixel for each sub-point type. |
| `device` | Device string or `Device`. Default `"cpu"`. |
| `ghosts` | [Ghost specification](#ghost-specification), alternative to `nb_ghosts_*`. |

The decomposition exposes the [field creation methods](#field-creation-methods),
the wrapped `collection`, and `nb_grid_pts` (the local subdomain size, alias
for `nb_subdomain_grid_pts`; `nb_domain_grid_pts` is the global size).

```python
from muGrid import Communicator, CartesianDecomposition, LaplaceOperator

laplace = LaplaceOperator(2)
decomp = CartesianDecomposition(Communicator(), [128, 128], ghosts=laplace)
field = decomp.real_field("u")
```

Ghost-layer methods:

```python
set_nb_sub_pts(sub_pt_type, nb_sub_pts)   # declare a sub-point type
communicate_ghosts(field)                  # fill ghost layers from the owners
reduce_ghosts(field)                       # add ghost values to their owners
```

`communicate_ghosts` copies each owned value into the ghost layers that mirror
it (periodic wrap-around included). `reduce_ghosts` is its exact adjoint: it
adds every ghost value to the owned value it mirrors and then zeros the ghost
layers. It is needed only for code that scatters into ghost layers; the
transposes of µGrid's own operators gather from communicated input ghosts and
write owned points only, so their results must not be reduced. Both work for
ghost layers of any width: when a layer is wider than a neighbouring rank's
interior (or a rank owns no grid points), data is relayed through intermediate
ranks, so the ghost width can be chosen from the stencil alone.

### Memory layout

Fields are stored as a structure of arrays, on the CPU and on a GPU: each
entry of a field (one component on one sub-point) is a block of all pixels of
its own. The blocks follow each other with the sub-points fastest and the
component indices after them, the last component index fastest. Within a
block the pixels are ordered with their last index fastest.

The whole buffer is therefore one C-ordered array, which is what NumPy and
CuPy make by default: the views with ghosts, `.sg` and `.pg`, are
C-contiguous arrays of the buffer, and `.sg.reshape(-1)` is the buffer as a
flat view. The views without ghosts, `.s` and `.p`, are strided views of the
same memory that skip the ghost layers; without ghosts they are contiguous
too.

```python
a = field.sg
assert a.flags.c_contiguous
flat = a.reshape(-1)
assert np.shares_memory(flat, a)
```

Two things changed since version 1.7. Host fields were arrays of structures
(components of a pixel next to each other), and the pixels of all fields were
ordered with their first index fastest. Results, array shapes and NetCDF
files are the same; what changed is the memory behind the views, the order
of the folded `p` axis (see above), how several component indices are
flattened in the buffer, and the half-complex axis of Fourier fields, which
moved from the first to the last (see the FFT engine).

### Kokkos

```python
muGrid.has_kokkos          # whether this muGrid was built with Kokkos
muGrid.kokkos.state()      # "not built", "not started", "running", "finalized"
muGrid.kokkos.backend()       # backend the kernels run on: "Serial", "OpenMP", "Cuda", "HIP"
muGrid.kokkos.host_backend()  # backend for host fields in a GPU build
muGrid.kokkos.device_id()     # GPU Kokkos runs on; -1 before it starts or without one
muGrid.kokkos.laplace(u, f, scale)
muGrid.kokkos.vecdot(a, b)
muGrid.kokkos.linalg_enabled()          # whether muGrid.linalg runs on Kokkos
muGrid.kokkos.set_linalg_enabled(True)  # or MUGRID_LINALG_BACKEND=kokkos
```

A build with `-DMUGRID_ENABLE_KOKKOS=ON` has [Kokkos](https://kokkos.org)
built into muGrid (`-DMUGRID_KOKKOS_OPENMP=ON` adds its OpenMP backend to the
serial one). It is off by default. Two kernels are called directly: the
Laplace stencil and an interior dot product, which give what
`LaplaceOperator` and `linalg.vecdot` give. They exist to prove how Kokkos is
started and stopped:

- Kokkos is started by the first kernel that uses it, never by `import
  muGrid`. In a build with MPI, MPI is started first if nobody has.
- Kokkos is finalised by muGrid's runtime: at the start of `MPI_Finalize`,
  whoever calls it, or when the process exits. Fields that are still alive
  then are destroyed without touching Kokkos.
- Kokkos starts once per process. After the teardown the kernels raise a
  `RuntimeError`.
- muGrid's Kokkos is private to it: its symbols are hidden. A second copy of
  Kokkos loaded by another package is refused with a `RuntimeError` that
  names the library. Kernels of other packages reach muGrid fields through
  DLPack or raw pointers.
- With the OpenMP backend, an MPI that was started by somebody else needs at
  least the thread level `funneled`.

The linear algebra is the first family of kernels that Kokkos can take over:
all operations of `muGrid.linalg`, for the same fields as the native kernels
(real and complex, either precision, global and local collections), and the
per-mode kernels of the spectral preconditioners (the block-Thomas sweep, the
inverse symbol evaluated per mode, and on a GPU the products with a block per
mode and the cyclic reduction). They are one source for the host and the GPU.
`muGrid.linalg`, the solvers and the preconditioners use them after
`muGrid.kokkos.set_linalg_enabled(True)`, or when the environment variable
`MUGRID_LINALG_BACKEND` is `kokkos` at the first call; the native kernels are
the default. Results agree with the native kernels: the updates entry by entry
up to the rounding of a fused product, the sums to rounding. With the OpenMP
backend these operations run on all threads (`OMP_NUM_THREADS`), which the
native host kernels do not.

The kernels of the operators are the second family: the Laplacian, the generic
stencil (`GenericLinearOperator`), the variable stencil, the nodal moments,
the grid transfer, the FEM gradient with its transpose and the isotropic
stiffness operator (`apply` with fields or uniform constants, increments and
plane ranges, `apply_macro_rhs`, `assemble_diagonal`, `average_stress` and
`compute_sensitivity`), each written once for the host and the GPU. The
operators use them after `muGrid.kokkos.set_kernels_enabled(True)`. The
environment variable `MUGRID_KERNEL_BACKEND=kokkos` switches these and the
linear algebra above. The native kernels are the default. Native only is what
moves data: the ghost exchange and copies between buffers.
`muGrid.kokkos.nb_kernel_launches()` counts the operator kernels that went
through Kokkos.

In a build with `-DMUGRID_ENABLE_CUDA=ON` or `-DMUGRID_ENABLE_HIP=ON` Kokkos
gets the matching device backend, and the two kernels also take fields of a
device collection. Fields in one call live in one memory space.

- Kokkos runs on one GPU per process. It starts on the device of the first
  field that uses it (device 0 if that is a host field); a field on another
  device is refused with a `RuntimeError`. Ranks that use different GPUs are
  different processes.
- A process that puts its fields on another GPU than device 0 and uses a
  Kokkos kernel on a host field first calls
  `muGrid.kokkos.ensure_initialized(device_id)` before that.
- Kokkos with a device backend does not start in a process that sees no
  GPU (for example with `CUDA_VISIBLE_DEVICES=`), also not for host fields:
  the kernels raise a `RuntimeError`. muGrid's own kernels are not affected.
- Kokkos is compiled for exactly one GPU architecture, and with it all of
  muGrid's device code: `CMAKE_CUDA_ARCHITECTURES`/`CMAKE_HIP_ARCHITECTURES`
  are ignored for the muGrid library. Kokkos detects the architecture of the
  GPU of the machine it is configured on; elsewhere name it, for example
  `-DKokkos_ARCH_HOPPER90=ON` or `-DKokkos_ARCH_AMD_GFX942=ON`.
- This needs CMake 3.25.2, and CUDA 12.2 or ROCm 6.2, or newer.

Kokkos is fetched when the build is configured. Without network access,
unpack the Kokkos sources and pass
`-DFETCHCONTENT_SOURCE_DIR_KOKKOS=<directory>`.

### Communicator

```python
muGrid.Communicator(communicator=None)
```

The default is a serial communicator containing only the current process;
constructing it under a multi-rank MPI launcher emits a `RuntimeWarning`.
`Communicator.world()` is `MPI_COMM_WORLD` and starts MPI (with
`MPI_THREAD_SERIALIZED`) if nothing has yet; opening a NetCDF file in a
PnetCDF build does the same, since PnetCDF needs MPI running even for one
rank. Nothing else does: importing µGrid does not start MPI, and mpi4py is
not needed. µGrid finalises MPI at interpreter exit if it started it
(`muGrid.finalize_mpi()` does so earlier; `MUGRID_MPI_FINALIZE=0` leaves it to
the OS, for MPI stacks that misbehave once the GPU context is gone).

An MPI that somebody else started (mpi4py, typically) must grant at least
`MPI_THREAD_SERIALIZED`: µGrid releases the GIL around MPI calls, which may
then come from any Python thread, one at a time. mpi4py asks for
`MPI_THREAD_MULTIPLE` by default, which is fine. With a lower level
(`mpi4py.rc.thread_level = "single"` or `"funneled"`, or
`mpi4py.rc.threads = False`) µGrid raises an error when it first meets that
MPI, which is at `import muGrid` if MPI is already running then.

What must be gone before MPI is, is released in order whoever finalises MPI
and however the process ends: µGrid's runtime closes the NetCDF files that
are still open at interpreter exit or at the start of `MPI_Finalize`,
whichever comes first, also if their Python objects are still alive. A file
closed this way has `is_open == False`; `muGrid.runtime_state()` is
`"not started"`, `"running"` or `"torn down"`.

A communicator provides `rank`, `size`, `barrier()`, the reductions `sum`,
`max`, `min`, `all`, `any` and `cumulative_sum`, the array exchanges
`allreduce`, `allgather`, `allgatherv` and `sendrecv` (NumPy or CuPy arrays),
`split(color, key=0)`, `dup()`, `compare(other)`, and `node_rank`/`node_size`
(its rank among the ranks on this node, for choosing one GPU per rank).

`bcast(obj, root=0)`, `gather(obj, root=0)` and `allgather(obj)` follow
mpi4py's lower-case collectives: any Python object travels pickled, `gather`
returns a list on the root and `None` elsewhere, `allgather` a list on every
rank. Arrays are the exception and go as buffers: `bcast` of a NumPy or CuPy
array arrives as an array of the same kind, and `allgather` of an array (or a
NumPy scalar) comes back stacked along a new leading axis. `allreduce(a, op)`
takes `"sum"`, `"max"`, `"min"` or mpi4py's `MPI.SUM`/`MAX`/`MIN`, and returns a
Python number for a Python number.

```python
from muGrid import Communicator
comm = Communicator()          # serial
comm = Communicator.world()    # MPI-parallel: mpirun -np 4 python script.py
```

An mpi4py communicator is accepted too (`Communicator(MPI.COMM_WORLD)`), and
`comm.mpi4py_comm` hands a µGrid communicator to mpi4py when it is imported.
µGrid checks that mpi4py is linked against the same MPI library and raises
otherwise.

`muGrid.parprint(*args, comm=None, **kwargs)` prints on rank 0 only.
`muGrid.suggest_subdivisions(nb_dims, nb_ranks)` splits the ranks over the
axes for `CartesianDecomposition`: the prime factors of `nb_ranks`, smallest
first, one per leading axis, and the rest on the last axis (`[2, 6]` for 12
ranks in 2D).

## Operators

Stencil operators assume nothing about boundary conditions: periodicity and
parallelism come from ghost layers filled by `communicate_ghosts` beforehand.
Every operator reports the ghost layers it needs as `(left, right)` tuples via
`apply_ghost_requirement`, `transpose_ghost_requirement` and their elementwise
maximum `ghost_requirement`, and validates them once per call before the
kernel runs. Definitions, discretisations and usage are on the
[Operators](operators.md) page.

### GenericLinearOperator

```python
muGrid.GenericLinearOperator(offset, stencil)
```

| Parameter | Description |
|-----------|-------------|
| `offset` | Position of the stencil origin relative to the current pixel, one entry per dimension. |
| `stencil` | Stencil coefficients of shape `(nb_output, nb_quad, nb_input, *stencil_shape)`. Non-spatial axes may be left off from the right: $d$ axes mean one output, $d+1$ axes `(nb_output, *stencil_shape)`, $d+2$ axes `(nb_output, nb_quad, *stencil_shape)`; missing counts are 1. |

```python
apply(nodal_field, quadrature_point_field)
transpose(quadrature_point_field, nodal_field, weights=None)
```

Without `weights` the transpose is the plain matrix transpose
$\mathbf{B}^\top$; pass one weight per quadrature point (e.g.
`fem.quadrature_weights`) to obtain $\mathbf{B}^\top W$.

```python
import numpy as np

stencil = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
laplace = muGrid.GenericLinearOperator([-1, -1], stencil)
laplace.apply(input_field, output_field)
```

### LaplaceOperator

```python
muGrid.LaplaceOperator(spatial_dim, scale=1.0, grid_spacing=None)
```

The $(2d+1)$-point finite-difference Laplacian, multiplied by `scale`. With
`grid_spacing` $= (h_1, \dots, h_d)$ the neighbours along axis $\alpha$ are
weighted by $\mathrm{scale}/h_\alpha^2$; without it every axis uses unit
spacing.

```python
apply(input_field, output_field)
apply_increment(input_field, alpha, output_field)   # output += alpha * L input
transpose(input_field, output_field, weights=None)  # equal to apply
```

### FEMGradientOperator

```python
muGrid.FEMGradientOperator(spatial_dim, grid_spacing=None,
                           element=muGrid.FEMElement.q1, dtype=np.float64)
```

Finite-element gradient $\mathbf{B}$ from nodal values to quadrature points.
`element` is `FEMElement.q1` (bilinear/trilinear, one element per pixel,
$2^d$ Gauss points) or `FEMElement.p1` (linear simplices: 2 triangles per pixel
or 5 tetrahedra per voxel, one quadrature point each). `grid_spacing` defaults
to 1 along every axis; `dtype` (`np.float64` or `np.float32`) is the precision
of the fields it is applied to. Properties: `nb_quad_pts`,
`quadrature_weights`, `coefficients`, `grid_spacing`.

```python
apply(nodal_field, quadrature_point_field)
apply_increment(nodal_field, alpha, quadrature_point_field)
transpose(quadrature_point_field, nodal_field, weights=None)
transpose_increment(quadrature_point_field, alpha, nodal_field, weights=None)
```

With `weights=None` the transpose uses the physical quadrature weights $W$, so
`transpose(apply(u))` is $\mathbf{B}^\top W \mathbf{B} \mathbf{u}$.

### IsotropicStiffnessOperator

```python
muGrid.IsotropicStiffnessOperator(spatial_dim, grid_spacing,
                                  element=muGrid.FEMElement.q1)
muGrid.IsotropicStiffnessOperator2D(grid_spacing, element=muGrid.FEMElement.q1)
muGrid.IsotropicStiffnessOperator3D(grid_spacing, element=muGrid.FEMElement.q1)
```

Fused matrix-free stiffness $\mathbf{K}\mathbf{u} = \mathbf{B}^\top \mathbf{C}
\mathbf{B} \mathbf{u}$ for isotropic linear elasticity with per-pixel Lamé
fields $\lambda, \mu$, using $K_e = 2\mu G + \lambda V$ (see
[Operators](operators.md#isotropicstiffnessoperator)). `grid_spacing` is
$(h_1, \dots, h_d)$. Displacement/force and the Lamé fields live on the same
collection, with at least one ghost layer on every side; communicate the
ghosts of the displacement and of the Lamé fields before applying.

```python
apply(displacement, lambda_field, mu_field, force)              # f = K u
apply_increment(displacement, lambda_field, mu_field, alpha, force)
apply_uniform(displacement, lam, mu, force)                     # scalar λ, μ
apply_uniform_increment(displacement, lam, mu, alpha, force)
apply_macro_rhs(lambda_field, mu_field, E_macro, force)         # f = Bᵀ C E
average_stress(displacement, lambda_field, mu_field, E_macro)   # local ∫ σ dV
assemble_diagonal(lambda_field, mu_field, diagonal)             # diag(K)
compute_sensitivity(forward_disp, forward_macro, costate_disp,
                    costate_macro, g_shear, g_vol)
```

`E_macro` is the macroscopic strain flattened row-major ($d^2$ entries).
`average_stress` returns the un-reduced local volume integral of
$\sigma = \mathbf{C} : (E + \operatorname{sym}\nabla u)$; sum it across ranks
and divide by the cell volume. `compute_sensitivity` writes the per-pixel
contractions $a_e^\top G b_e$ and $a_e^\top V b_e$ of the total forward and
costate strains.

```python
stiffness = muGrid.IsotropicStiffnessOperator3D([0.1, 0.1, 0.1])
fc = muGrid.CartesianDecomposition(muGrid.Communicator(), [32, 32, 32],
                                   ghosts=stiffness)
u = fc.real_field("displacement", (3,))
f = fc.real_field("force", (3,))
lam = fc.real_field("lambda")
mu = fc.real_field("mu")
lam.p[...] = 1.0
mu.p[...] = 1.0
for field in (u, lam, mu):
    fc.communicate_ghosts(field)
stiffness.apply(u, lam, mu, f)
```

### NodalMomentOperator

```python
muGrid.NodalMomentOperator(dim, grid_spacing, element=muGrid.FEMElement.q1)
muGrid.NodalMomentOperator2D(grid_spacing, element=muGrid.FEMElement.q1)
muGrid.NodalMomentOperator3D(grid_spacing, element=muGrid.FEMElement.q1)
compute(rho, moments, moment_gradients)
```

For each Q1 cell $e$, computes the moments $M_k = \int_e \rho(\mathbf{x})^k\,
\mathrm{d}\mathbf{x}$, $k = 2, 3, 4$, of the finite-element interpolant of a
nodal scalar field $\rho$, and the derivatives of their sum with respect to the
nodal values, using 3-point Gauss–Legendre quadrature per axis (exact for the
quartic integrand). `rho` is a one-component field with communicated ghosts;
`moments` and `moment_gradients` are three-component fields on the same
collection. Properties: `cell_volume`, `nb_quad`.

### GridTransfer

```python
muGrid.GridTransfer(spatial_dim)
muGrid.GridTransfer2D()
muGrid.GridTransfer3D()
prolong(coarse, fine)
restrict(fine, coarse)
```

Transfer between nested nodal grids where the fine grid has twice the extent
of the coarse one. `prolong` is multilinear interpolation $P$; `restrict` is
its exact adjoint $P^\top$, the tensor product of the stencil
$[\tfrac12, 1, \tfrac12]$. Both act component-wise. Each rank's fine subdomain
must have twice the extent and twice the global offset of its coarse subdomain
(use the same power-of-two `nb_subdivisions` on every level). Communicate the
ghosts of the input field first; neither method writes ghosts. Both run on host
and device fields, in double and single precision.

### VariableStencilOperator

```python
muGrid.VariableStencilOperator(spatial_dim, nb_components)
apply(stencil, x, y)                 # y = A x
apply_increment(stencil, x, alpha, y)
```

- **What it is:** a nodal operator with its own symmetric $3^d$ stencil of $n_c \times n_c$ blocks at
  every node. It is the explicit form of a Galerkin coarse operator (see
  [Operators](operators.md#variablestenciloperator)).
- **The coefficients:** a field with `nb_entries` components on the collection of `x` and `y`.
- **Ghosts:** `x` and the stencil field need one ghost layer on each side, filled by
  `communicate_ghosts`. Only interior nodes of `y` are written.
- **Precision and device:** float64 and float32, host and device fields.
- **Properties:** `nb_components`, `nb_entries`, `spatial_dim`, `half_offsets` (the stored offsets, in
  storage order).

## FFT engine

### FFTEngine

```python
muGrid.FFTEngine(nb_domain_grid_pts, communicator=None,
                 nb_ghosts_left=None, nb_ghosts_right=None, nb_sub_pts=None,
                 device=None, ghosts=None, decomposition="auto")
```

Distributed real-to-complex FFT on a $d$-dimensional grid. The engine's
real-space collection is also a ghosted domain decomposition that other code
can build on. See [FFT](fft.md) for background.

| Parameter | Description |
|-----------|-------------|
| `nb_domain_grid_pts` | Global grid dimensions $(N_1, \dots, N_d)$. |
| `communicator` | `Communicator` or mpi4py communicator. Default: serial. |
| `nb_ghosts_left` | Real-space ghost layers on the low-index side. |
| `nb_ghosts_right` | Real-space ghost layers on the high-index side. |
| `nb_sub_pts` | Dict of sub-points per pixel. |
| `device` | `"cpu"` (PocketFFT), or a GPU device (cuFFT/rocFFT). Default `"cpu"`. |
| `ghosts` | [Ghost specification](#ghost-specification) for the real-space fields. |
| `decomposition` | `"auto"`, `"slab"` or `"pencil"` (see [FFT](fft.md#choosing-the-decomposition)). |

```python
engine = muGrid.FFTEngine([64, 64])
real_field = engine.real_space_field("displacement", components=(3,))
fourier_field = engine.fourier_space_field("displacement_k", components=(3,))
engine.fft(real_field, fourier_field)
engine.ifft(fourier_field, real_field)
real_field.s[...] *= engine.normalisation
```

!!! note
    The transforms are unnormalised: `ifft(fft(x))` returns
    $\prod_\alpha N_\alpha \, x$. Multiply by `normalisation`
    $= 1/\prod_\alpha N_\alpha$ to recover `x`.

Methods:

```python
fft(input_field, output_field)    # real space -> Fourier space
ifft(input_field, output_field)   # Fourier space -> real space
communicate_ghosts(field)         # real-space fields only
reduce_ghosts(field)

register_real_space_field(name, components=(), dtype=np.float64, sub_pt="pixel")
register_fourier_space_field(name, components=(), dtype=np.complex128, sub_pt="pixel")
real_space_field(name, components=(), dtype=np.float64, sub_pt="pixel")
fourier_space_field(name, components=(), dtype=np.complex128, sub_pt="pixel")
```

The `register_*` variants raise `RuntimeError` if the name exists; the others
get or create. A `float32`/`complex64` field pair selects a single-precision
transform. Input and output must have the same components and sub-points.

Attributes:

| Attribute | Description |
|-----------|-------------|
| `normalisation` | $1/\prod_\alpha N_\alpha$ (`float`). |
| `spatial_dim` | $d$ (`int`). |
| `nb_domain_grid_pts`, `nb_subdomain_grid_pts` | Global and local real-space grid size. |
| `nb_fourier_grid_pts`, `nb_fourier_subdomain_grid_pts` | Global and local Fourier grid size; the last axis has $\lfloor N/2 \rfloor + 1$ points, as the output of `numpy.fft.rfftn`. |
| `process_grid` | Process grid $(P_1, P_2)$; slab has $P_2 = 1$. |
| `communicator` | The wrapped communicator the engine was built with. |
| `real_space_collection`, `fourier_space_collection` | The two field collections. |
| `fftfreq` | Frequencies $q$ in cycles per grid point of the local Fourier subdomain, shape `[dim, *local]`; the last axis holds $[0, \tfrac12]$ (an even-$N$ Nyquist mode is $+\tfrac12$), the other axes $[-\tfrac12, \tfrac12)$. |
| `ifftfreq` | Integer frequency indices $q N_\alpha$ of the local Fourier subdomain. |
| `coords` | Fractional real-space coordinates $x_\alpha / (N_\alpha h_\alpha) \in [0, 1)$ of the local subdomain, no ghosts. |
| `icoords` | Integer real-space indices of the local subdomain, no ghosts. |
| `coordsg`, `icoordsg` | As above including ghost layers, wrapped periodically (the left ghost of index 0 reports $N - 1$, not $-1$). |

In MPI runs the frequency and coordinate arrays cover only the local rank's
portion. Multiply fractional coordinates by the domain length
$N_\alpha h_\alpha$ to obtain physical positions; the wavevector is
$k_\alpha = 2\pi q_\alpha / h_\alpha$.

### FFT utilities

```python
muGrid.fft_normalization(nb_grid_pts)      # -> 1 / prod(nb_grid_pts)
muGrid.get_hermitian_grid_pts(nb_grid_pts) # -> half-complex grid size (last axis halved)
```

## Memory plan

```python
muGrid.memory.plan()              # live buffers: [{"label", "space", "bytes"}, ...]
muGrid.memory.format_plan()       # the same as a table with totals
muGrid.memory.nb_bytes("cpu")     # bytes alive in a space ("cpu", "cuda:0", ...)
muGrid.memory.commit()            # end of the set-up
muGrid.memory.recommit(reason)    # context manager: change the problem
muGrid.memory.late_allocations()  # buffers asked for after the commit
muGrid.memory.set_strict(False)   # record them instead of raising
muGrid.memory.reset()             # back to the set-up
```

Every buffer of µGrid, on the host and on a GPU, is requested while the
problem is set up: the buffers of fields, and the work areas of operators,
exchanges and transforms. `plan()` lists them with the name of the field or
work area, so a job can be sized against the memory of a node.

After `commit()` a request for a new buffer raises a `MemoryError` that names
the buffer. Nothing is enforced before `commit()` is called, so interactive
work is not affected.

```python
decomposition = muGrid.CartesianDecomposition(...)
fields = ...
prepare(conjugate_gradients, decomposition, b, prec=prec)   # work fields
muGrid.memory.commit()
for step in steps:
    conjugate_gradients(...)      # allocates nothing; a new buffer raises
with muGrid.memory.recommit("refine the grid"):
    finer = muGrid.CartesianDecomposition(...)
```

Work areas whose size follows from the fields they act on are made during the
set-up by a `prepare`:

| Call | Makes |
|------|-------|
| `muGrid.Solvers.prepare(solver, fc, b, prec=None, depth=0)` | The work fields of `conjugate_gradients`, `conjugate_gradients_energy` or `conjugate_gradients_pipelined` for a right-hand side like `b`, on a device the scratch of their reductions, and what `prec` needs (its `prepare`). `depth=1` is for a solve inside the `hessp`, `prec` or `callback` of another. |
| `preconditioner.prepare(like)` | What a preconditioner needs for residuals like `like`: the inverse diagonal of `JacobiPreconditioner`, the Fourier work field of `FourierPreconditioner`, and the work areas of the engine for all preconditioners that transform. Others have all they need when they are constructed. |
| `engine.prepare(components=(), dtype=np.float64)` | The work areas of an FFT for fields of that shape (on the host, one process needs none). |

The staging buffers of the ghost exchange are not among them. They are needed
on several processes with fields on a device, if MPI cannot access device
memory, and the exchange belongs to the operator that is passed to the solver.
Exchange the ghosts of a field like `b` once (or apply the operator once)
before `commit()`; otherwise the first solve is refused the `halo-buffer`.

A first solve or transform does the same, and is how the optimizers
(`l_bfgs_subspace`, `tr_newton_bounded`) are prepared: run them once before
`commit()`. A solve that lacks a work field after the commit says which.

New code keeps to the rule by construction:
`.github/check_raw_allocations.py`, run by the tests, fails on `malloc`, the
device allocators and array `new` outside the two places that report to the
plan.

The kernels of an iteration (`muGrid.linalg`, the stencil, gradient and
stiffness operators, the ghost exchange) also take nothing from the heap
behind the plan: shapes and strides live in the object that asks for them,
and the stiffness kernel accumulates a row on the stack. A build with
`-DMUGRID_COUNT_HEAP_ALLOCATIONS=ON` counts allocations from the heap
(`muGrid.memory.nb_heap_allocations()`, `-1` otherwise), and the tests use it
to hold that line (not on Windows). Two things are outside it for now: the FFT backend takes
small work areas from the heap per transform, and pybind11 takes a few small
blocks to find a single-precision overload.

## File I/O

### FileIONetCDF

```python
muGrid.FileIONetCDF(file_name, open_mode="read", communicator=None)
```

Reads and writes frames of fields in
[NetCDF](https://en.wikipedia.org/wiki/NetCDF) files, through PnetCDF in MPI
builds and through Unidata NetCDF in serial builds. Both write the CDF-5
format, so a file does not depend on the build or on the number of processes
that wrote it.

| Parameter | Description |
|-----------|-------------|
| `file_name` | Path to the NetCDF file. |
| `open_mode` | `"read"`, `"write"`, `"overwrite"`, `"append"`, or an `OpenMode`. Default `"read"`. |
| `communicator` | `Communicator` for parallel I/O. Default: serial. |

```python
register_field_collection(collection, field_names=None, component_names=None)
register_frame_variable(name, shape, dtype, fill_value=None)
register_coordinate(axis, values, units="")
append_frame()               # -> FileFrame; call .write() on it
file[i]                      # FileFrame i; .read() / .write()
len(file)                    # number of frames
for frame in file: ...       # all frames
write_global_attribute(att_name, value)
update_global_attribute(old_att_name, new_att_name, value)
read_global_attribute(att_name)  # read_global_attributes() -> dict
sync()                       # frames written so far are on disk
close()                      # or: with muGrid.FileIONetCDF(...) as file:
staging_buffer_size          # bytes, see below
```

`register_field_collection` accepts a `GlobalFieldCollection`,
`LocalFieldCollection` or `CartesianDecomposition`; by default all fields of
the collection are registered. A global collection comes first: it defines the
grid. `OpenMode` is an enum with values `Read`, `Write`, `Overwrite`, `Append`.

```python
with muGrid.FileIONetCDF("output.nc", open_mode="overwrite") as file:
    file.register_field_collection(field_collection)
    file.register_coordinate(0, x_positions, units="m")
    file.append_frame().write()
```

#### How fields map to NetCDF

A field is one NetCDF variable of its name over the dimensions

```
(frame, <component axes>, <sub-point tag>, x, y, z)
```

in this order, which is the order of the entries in memory (see
[Memory layout](#memory-layout)). Dimensions are shared between variables by
name, as [xarray](https://xarray.dev) expects:

| Dimension | Named |
|-----------|-------|
| Frames (unlimited) | `frame` |
| Grid axes | `x`, `y`, `z` |
| Sub-points | the tag, e.g. `quad`; none for `pixel` |
| Component axis as long as the grid has dimensions | `i`, `j`, `k`, `l` by position |
| Any other component axis | `c<size>`, e.g. `c6`; `c6_0`, `c6_1` if a field has two of that size |
| Pixels of a local collection | the name of the collection |

`component_names` replaces the automatic names of a field, e.g.
`component_names={"stress": ("voigt",)}`. Two dimensions of one name and
different lengths are refused. A field with a physical unit gets a `units`
attribute, and so does a coordinate registered with `units`.

```python
import xarray
data = xarray.open_dataset("output.nc")
data.strain.sel(frame=-1, i=0, j=1).mean("quad")   # labelled by name
```

Ghost pixels are not written and the decomposition is not stored: a file can be
read with another number of processes than it was written with. Files written
by µGrid 1.7 and older (dimensions `nx`, `tensor_dim__...`) are read as before,
but for the fields of local collections.

A **local collection** is stored by the "compression by gathering" of the CF
conventions: its fields have one dimension for its pixels, and a variable of
that name holds the index of each pixel in the grid (attribute
`compress = "x y z"`). Reading finds the pixels by that index. If they are in
another order than in the file, every process reads the whole index once.

The file does not know **state fields**. The fields behind one are written
under their own names like any other field; which of them is the current one
is not recorded.

Complex fields cannot be stored; write the real and imaginary parts as two
fields. A field is read into a field of another type only if that loses
nothing (`float32` into `float64`), and appended to only with the type of the
file.

#### Memory

A field without ghosts is written from, and read into, its own buffer. Fields
with ghosts, fields on a GPU, and local fields read in another order than the
file has go through one staging buffer per file. It is allocated when fields
are registered, as large as the largest of these fields needs (its entries
without ghosts; for a field on a GPU, its whole buffer, and its entries without
ghosts in addition if it has ghosts or is reordered), and `staging_buffer_size`
reports it. Nothing is allocated when frames are written
or read.

#### Per-frame quantities

Besides grid fields, a frame can carry small **grid-less** quantities — a
scalar, vector or tensor with one value for the whole domain per frame (e.g.
an applied deformation gradient, the physical time, or a load parameter).
These are stored as NetCDF variables over the `frame` dimension and their
component axes, and are replicated (identical on every rank).

| Parameter | Description |
|-----------|-------------|
| `name` | Unique variable name. |
| `shape` | Shape of one frame's value, e.g. `[3, 3]` for a tensor (`[]`/`[n]` for a scalar/vector). |
| `dtype` | NumPy dtype of the elements (e.g. `np.float64`). |
| `fill_value` | Optional NetCDF fill value, a single value castable to `dtype`. |

`register_frame_variable` returns a NumPy array that **views** the variable's
buffer: write the current frame's value into it, then `write` it together with
any fields of that frame. A value can also be given to `write` as a keyword
argument (`frame.write(time=0.5)`); `None` stores the fill value, which NetCDF
readers take for missing. The view pins the file object, so call `file.close()`
to flush and release it (a plain `del file` does not close the file while the
view is alive). The component axes are named like those of fields, so a 3 x 3
variable on a three-dimensional grid has the dimensions `(frame, i, j)`. A
scalar variable named `time` is the `time(frame)` that other tools look for.

```python
file = muGrid.FileIONetCDF("output.nc", open_mode="overwrite")
file.register_field_collection(field_collection, field_names=["density"])
F = file.register_frame_variable("applied_deformation_gradient", [3, 3], np.float64)
for step in path:
    F[...] = deformation_gradient(step)
    field_collection.get_field("density").p[...] = density(step)
    file.append_frame().write(["density", "applied_deformation_gradient"])
file.close()
```

Reading mirrors writing: register the same variable, `read` a frame and inspect
the view. Under MPI, rank 0 writes the value (the other ranks take part in the
collective call with an empty request) and every rank reads the full value, so
the result is identical in serial and parallel.

For a value that does not vary per frame (e.g. the physical cell size), use a
global attribute (`write_global_attribute`/`read_global_attribute`), stored
once per file.

## Solvers

Matrix-free solvers for $\mathbf{A}\mathbf{x} = \mathbf{b}$ with $\mathbf{A}$
symmetric positive definite, built on the [Linear algebra](linalg.md) kernels.
They work for host and device fields and in MPI runs.

```python
from muGrid.Solvers import (conjugate_gradients,
                            conjugate_gradients_pipelined,
                            conjugate_gradients_energy, ConvergenceError)
```

### conjugate_gradients

```python
conjugate_gradients(comm, fc, b, x, hessp, prec=None, tol=None, maxiter=1000,
                    callback=None, timer=None, rtol=None, atol=0.0,
                    residual=None)
```

Preconditioned conjugate gradients. Convergence is declared on the true
residual $\mathbf{r} = \mathbf{b} - \mathbf{A}\mathbf{x}$ when
$\|\mathbf{r}\|_2 \le \max(\mathrm{rtol}\,\|\mathbf{b}\|_2, \mathrm{atol})$.

| Parameter | Description |
|-----------|-------------|
| `comm` | `Communicator` used for the global reductions. |
| `fc` | Collection (`GlobalFieldCollection`, `LocalFieldCollection` or `CartesianDecomposition`) holding the solver's work fields. They stay registered after the solve, so the next solve on the same collection reuses them instead of allocating anew; their names start with `cg-work`. |
| `b` | Right-hand side field. Its dtype sets the working precision. |
| `x` | Initial guess; overwritten with the solution. |
| `hessp` | Callable `hessp(x, Ax)` writing $\mathbf{A}\mathbf{x}$ into `Ax`. |
| `prec` | Optional callable `prec(r, z)` computing $\mathbf{z} = \mathbf{M}\mathbf{r}$, $\mathbf{M}$ symmetric positive definite. Default: none. |
| `rtol` | Relative tolerance. Default `1e-6`. |
| `atol` | Absolute tolerance. Default `0.0`. |
| `tol` | Alias for `atol` that also sets `rtol = 0` unless `rtol` is given; emits a `DeprecationWarning`. |
| `maxiter` | Maximum number of iterations. Default `1000`. |
| `callback` | Called as `callback(iteration, state)` before the first and after every iteration; `state` has keys `"x"`, `"r"`, `"p"`, `"z"`, `"rr"` ($\mathbf{r}^\top\mathbf{r}$) and `"rz"` ($\mathbf{r}^\top\mathbf{z}$). |
| `timer` | Optional `muTimer.Timer` recording the time spent per operation. |
| `residual` | Optional field that receives the final residual $\mathbf{b} - \mathbf{A}\mathbf{x}$. |

Returns `x`. Raises `ConvergenceError` (a subclass of `RuntimeError`) if
`maxiter` is reached, if the true residual stagnates above the tolerance (the
attainable accuracy of the working precision), if the operator or
preconditioner is found not to be positive definite, or if a residual becomes
NaN or infinite. With a `float32` right-hand side, an `rtol` below
`muGrid.Solvers.FLOAT32_RTOL_FLOOR` (`1e-6`) triggers a `RuntimeWarning`.

Since the work fields remain in `fc`, a `register_field_collection` of that
collection without `field_names` would write them to the file as well; name
the fields you want written.

### conjugate_gradients_pipelined

```python
conjugate_gradients_pipelined(comm, fc, b, x, hessp, prec=None, tol=None,
                              maxiter=1000, callback=None, timer=None,
                              rtol=None, atol=0.0, replacement_interval=None,
                              residual=None)
```

Pipelined CG (Ghysels–Vanroose) with one non-blocking global reduction per
iteration, overlapped with the operator and preconditioner applications, and
periodic residual replacement every `replacement_interval` iterations.
Parameters, return value and exceptions are as for `conjugate_gradients`.

### conjugate_gradients_energy

```python
conjugate_gradients_energy(comm, fc, b, x, hessp, prec=None, rtol=1e-6,
                           d_min=0, tau=0.25, maxiter=1000, callback=None,
                           timer=None, verify=False)
```

Preconditioned CG stopped on the energy-norm error instead of the residual:
the solve ends when an estimate of
$\|\mathbf{x} - \mathbf{x}_k\|_\mathbf{A}$ falls below
$\mathrm{rtol}\,\|\mathbf{x}\|_\mathbf{A}$, with $\mathbf{x}$ the solution of
$\mathbf{A}\mathbf{x} = \mathbf{b}$. The energy error is what CG
minimises and what matters when the solution enters an energy, such as a
homogenised stiffness or a compliance; the residual can differ from it by
orders of magnitude, depending on the conditioning.

The estimate is the sum of the squared energy lengths
$\alpha_j\,\mathbf{r}_j^T\mathbf{z}_j$ of the CG steps after iterate $k$
(Strakoš & Tichý 2002). It is a lower estimate, and it becomes available a
few iterations later; the delay is chosen adaptively from the same scalars
(Meurant, Papež & Tichý 2021). It costs nothing: compared with
`conjugate_gradients`, each iteration has one global reduction less and the
solve one operator product less.

The tolerance is relative to the energy norm of the solution for any start
vector $\mathbf{x}_0$. With
$\mathbf{r}_0 = \mathbf{b} - \mathbf{A}\mathbf{x}_0$,

$$
\|\mathbf{x}\|_\mathbf{A}^2 = \mathbf{x}_0^T\mathbf{A}\mathbf{x}_0
+ 2\,\mathbf{x}_0^T\mathbf{r}_0
+ \|\mathbf{x} - \mathbf{x}_0\|_\mathbf{A}^2 ,
$$

and the last term is the sum of all CG steps, taken as far as it is known.
This is a lower estimate of the energy of the solution, so the test is never
looser than stated. The first two terms cancel against the third when the
start vector has a much larger energy than the solution; the energy is then
known to about $\varepsilon\,\|\mathbf{x}_0\|_\mathbf{A}^2 /
\|\mathbf{x}\|_\mathbf{A}^2$ only ($\varepsilon$: round-off of the working
precision). A system with $\mathbf{b} = \mathbf{0}$ cannot meet a relative
tolerance from a nonzero start.

| Parameter | Description |
|-----------|-------------|
| `comm`, `fc`, `b`, `x`, `hessp`, `prec`, `maxiter`, `timer` | As for `conjugate_gradients`. The work fields' names start with `cg-energy-work`. |
| `rtol` | Energy-norm error, relative to the energy norm of the solution, at which the solve stops. Default `1e-6`. |
| `d_min` | Minimal number of CG steps in an error estimate. Default `0`: the adaptive rule alone. A larger value guards against stopping in a phase of stagnation. |
| `tau` | Targeted relative underestimation of the squared error, between 0 and 1. Default `0.25`. |
| `verify` | Check the estimate against the true residual before returning (below). Default `False`. |
| `callback` | `callback(iteration, state)`; `state` holds `x`, `r`, `p`, `z`, `rz`, and `energy_error_sq`, `energy_error_iteration`, `energy_sq`: the latest estimate (`None` before the first, and again after a restart from the true residual until the next one), the iterate it belongs to, numbered like `iteration`, and the squared energy it is compared with (the current lower estimate of $\|\mathbf{x}\|_\mathbf{A}^2$). |

The estimate is built from CG's recursively updated scalars, which keep
decreasing after the true error has stagnated at the accuracy of the working
precision. In double precision that is far below any tolerance in use and
nothing checks for it. In float32 it is within reach of common tolerances:
an `rtol` below `muGrid.Solvers.FLOAT32_ENERGY_RTOL_FLOOR` (`1e-5`)
triggers a `RuntimeWarning`, and on ill-conditioned systems the solve can
return above the tolerance already at looser ones (measured: 4 times at
`rtol = 1e-4` for a condition number of 1e6). With `verify=True` the solve
is checked before it returns: the true residual is computed (one operator
product), and if it is larger than the recursive residuals led to expect,
CG restarts from it and the estimate of the restarted iteration decides.
The solve raises `ConvergenceError` when the error so verified stops
decreasing. The check is off by default because close to the attainable
accuracy it also raises for solves whose result meets the tolerance.

Returns `x`. Raises `ConvergenceError` at `maxiter` and for an operator or
preconditioner that is not positive definite. The estimator is also available
on its own as `EnergyErrorEstimate`, fed with $\alpha_k$ and
$\mathbf{r}_k^T\mathbf{z}_k$ once per iteration.

## Preconditioners

`muGrid.Preconditioners` provides preconditioners $\mathbf{M} \approx
\mathbf{A}^{-1}$ for the solvers. Each is a callable `prec(r, z)` (subclass of
`Preconditioner` with an `apply(r, z)` method) that can be passed as `prec`.
Below, $\mathcal{F}$ is the unnormalised forward FFT, $\mathcal{F}^{-1}$ its
inverse including the factor $1/\prod_\alpha N_\alpha$, and $q$ the frequency.

```python
from muGrid.Preconditioners import (
    IdentityPreconditioner, JacobiPreconditioner, FourierPreconditioner,
    BlockFourierPreconditioner, GreenJacobiPreconditioner,
    make_reference_stiffness_preconditioner, make_green_jacobi_preconditioner,
)
```

| Class / factory | Signature | Action |
|-----------------|-----------|--------|
| `IdentityPreconditioner` | `()` | $\mathbf{z} = \mathbf{r}$ (same as `prec=None`). |
| `JacobiPreconditioner` | `(diagonal, name="jacobi-preconditioner", communicator=None)` | $\mathbf{z} = D^{-1}\mathbf{r}$, $D = \operatorname{diag}(\mathbf{A})$. |
| `FourierPreconditioner` | `(engine, kernel, name="fourier-preconditioner", timer=None, dtype=np.float64)` | $\mathbf{z} = \mathcal{F}^{-1}[k(q)\,\mathcal{F}\mathbf{r}]$ with a scalar kernel $k$ per mode. |
| `BlockFourierPreconditioner` | `(engine, blocks, name="block-fourier-preconditioner", timer=None, dtype=np.float64)` | $\mathbf{z} = \mathcal{F}^{-1}[\hat K(q)^{-1}\,\mathcal{F}\mathbf{r}]$ with a $n \times n$ block per mode for an $n$-component field. |
| `GreenJacobiPreconditioner` | `(green, diagonal, void_tol=0.0, name="green-jacobi-preconditioner", timer=None, communicator=None)` | $\mathbf{z} = J^{1/2} G J^{1/2}\mathbf{r}$, combining a Green preconditioner $G$ with a Jacobi scaling $J$. |
| `make_reference_stiffness_preconditioner` | `(engine, apply_reference_stiffness=None, nb_components=None, ..., element=None, grid_spacing=None, lambda_ref=None, mu_ref=None, evaluate_symbol=None)` | Inverse of the uniform reference stiffness $\mathbf{K}^\mathrm{ref}$ by FFT (Green's-function preconditioner). |
| `make_green_jacobi_preconditioner` | `(engine, stiffness_op, lambda_field, mu_field, nb_components, reference_lambda=None, reference_mu=None, element=None, grid_spacing=None, void_tol=0.0, ...)` | Green-Jacobi preconditioner for the fused `IsotropicStiffnessOperator`. |

The module also contains `MultigridReferencePreconditioner`,
`HybridFourierTridiagonalPreconditioner` and `AnalyticReferencePreconditioner`,
alternative approximations of $(\mathbf{K}^\mathrm{ref})^{-1}$; their
docstrings give the full parameter lists. Usage is shown on the
[Examples](linalg.md#preconditioners) page.

## Optimisation

`muGrid.Optimize` holds minimisers for nonlinear problems. Their vectors are
muGrid fields: they live on the host or the device with the fields of the
problem, are distributed under MPI like them, and are allocated once. Only
scalars reach the host.

```python
from muGrid.Optimize import LinearConstraint, l_bfgs_subspace
```

### l_bfgs_subspace

```python
result = l_bfgs_subspace(comm, fc, fun, x, lower=0.0, upper=1.0,
                         linear_constraint=None, precond=None, maxcor=20,
                         gtol=1e-5, xtol=0.0, ftol=0.0, maxiter=500,
                         c1=1e-4, max_halvings=40, callback=None, timer=None,
                         pair_store="device")
```

Limited-memory BFGS in the free subspace for
$\min f(\mathbf{x})$ subject to
$\mathrm{lower} \le \mathbf{x} \le \mathrm{upper}$ and, optionally, one
linear equality $\langle \mathbf{a}, \mathbf{x} \rangle = V$. A variable
is *pinned* when it sits on a bound and the projected gradient pushes it out
of the box; all others are *free*. The search direction is zero on the
pinned variables, and the two-loop recursion over the last `maxcor` pairs
$(\mathbf{s}, \mathbf{y})$ of steps and gradient differences sees only
their free parts. The Armijo condition is tested on the step actually taken,
$f(\mathbf{x}_t) \le f(\mathbf{x}) + c_1 \langle \mathbf{g},
\mathbf{x}_t - \mathbf{x} \rangle$ with the projected trial point
$\mathbf{x}_t$, so the line search accepts the first trial nearly always.
The algorithm is that of `NuMPI.Optimization.l_bfgs_subspace`; see
[L-BFGS on fields](lbfgs.md) for the method.

With `precond`, a symmetric positive definite operator $\mathbf{M}$, the
initial inverse Hessian of the recursion is
$\gamma\, \mathbf{P}\mathbf{M}\mathbf{P}$ in place of the scaled identity,
with $\mathbf{P}$ the projector onto the free variables. A smoother is a
good choice, e.g. a Helmholtz filter for the density of a topology
optimisation.

```python
weights = fc.real_field("weights")
weights.s[...] = 1 / nb_grid_pts            # the mean of x

result = l_bfgs_subspace(comm, fc, fun, x, lower=0.0, upper=1.0,
                         linear_constraint=LinearConstraint(weights, 0.4),
                         precond=smoother, gtol=1e-6)
```

| Parameter | Description |
|-----------|-------------|
| `comm` | `Communicator` for the global reductions. |
| `fc` | Collection of `x`; it also holds the work fields, named `lbfgs-subspace-work...`: 2 · (`maxcor` + 1) for the pairs and 6 more (8 with a preconditioner, 3 more with the equality). |
| `fun` | `fun(x, gradient)` writes the gradient at the field `x` into the field `gradient` and returns the objective, summed over all processes. Evaluate the objective in double precision also for `float32` fields. A point with a non-finite objective is never accepted. |
| `x` | Start (projected onto the feasible set); overwritten with the solution. |
| `lower`, `upper` | Scalars, fields with one bound per entry, or `None` for no bound. Scalar bounds use no field. A variable is fixed by `lower = upper` there. |
| `linear_constraint` | Optional `LinearConstraint(a, V)` with a field `a` of non-negative weights. |
| `precond` | Optional `precond(v, Mv)` writing $\mathbf{M}\mathbf{v}$, as `prec` of `conjugate_gradients`. |
| `maxcor` | Number of pairs kept. Default `20`. |
| `gtol` | Stop when the largest absolute entry of the projected gradient on the free variables is at most `gtol`. Default `1e-5`. |
| `xtol` | Stop when a quasi-Newton step changes no variable by more than `xtol` (not tested on a step made without pairs). Default `0`: off. |
| `ftol` | Stop when the objective changes by less than `ftol` · max(1, \|f\|) in a step. Default `0`: off. |
| `maxiter` | Maximum number of iterations. Default `500`. |
| `c1`, `max_halvings` | Armijo constant and maximal number of step halvings. Defaults `1e-4`, `40`. |
| `callback` | `callback(iteration, state)` after every accepted step; `state` holds `x`, `gradient`, `fun`, `step`. Returning `True` stops the run. |
| `pair_store` | `"device"` (default): the pairs are fields next to `x`. `"host"`: for fields on a GPU, the pairs are kept in page-locked host memory and copied to the device one at a time when the direction is formed; the device holds 2 pair fields, the iterates are the same. On the host both are the same. |

Returns an `OptimizeResult` with `success`, `message`, `fun`, `nit`, `nfev`,
`max_grad`, `x` and `gradient`. Reaching `maxiter`, a failed line search or
a direction that does not descend gives `success = False`; no exception is
raised, and the best iterate remains in `x`. A start with a non-finite
objective raises `ValueError`, an equality that cannot be met within the
bounds `RuntimeError`.

### Trust-region Newton-CG

`tr_newton_bounded` solves the box-constrained problem with Hessian-vector
products: Steihaug-Toint truncated conjugate gradients on the free variables,
a projected trial step and the usual update of the radius. It is the
algorithm of NuMPI's `tr_newton_bounded` on fields.

```python
from muGrid.Optimize import tr_newton_bounded

def hessp(x, v, Hv):
    """Write the Hessian at the field x applied to the field v into Hv."""
    ...

result = tr_newton_bounded(comm, fc, fun, x, hessp, lower=0.0, upper=1.0,
                           gtol=1e-6)
```

`fun`, `x` and the bounds are those of `l_bfgs_subspace`. With
`hessp_tol=True` the Hessian is called as `hessp(x, v, Hv, tol=...)` with the
forcing tolerance of the subproblem, for Hessians applied by an inner solve.
The result is an `OptimizeResult` with, in addition, `nb_hessp` and the
histories of the radius and of the ratio of actual to predicted reduction.
The 11 work fields are named `trn-work...`.

## Linear algebra

`muGrid.linalg` provides ghost-aware BLAS-1 kernels on fields (`vecdot`,
`norm_sq`, `axpy`, `scal`, `axpby`, `copy`, `axpy_norm_sq`,
`pipelined_cg_dots`, `cross`, `leray_project`) and the kernels of the
bound-constrained minimisers (`norm_inf`, `axpy_clip`, `mask_bound_active`,
`masked_axpy`, `masked_pair_dots`, `block_outward`);
see [Linear algebra](linalg.md).

## Device selection

### Device strings

Every `device` argument accepts a `Device` or one of the strings

| String | Device |
|--------|--------|
| `"cpu"`, `"host"`, `None` | Host memory. |
| `"gpu"`, `"device"`, `"gpu:N"` | The compiled GPU backend (CUDA, else ROCm), device `N` (default 0). |
| `"cuda"`, `"cuda:N"` | CUDA device `N`. |
| `"rocm"`, `"rocm:N"` | ROCm device `N`. |

A GPU string raises `RuntimeError` if µGrid was built without GPU support.

### Device

```python
Device.cpu()                  # host
Device.cuda(device_id=0)      # CUDA GPU
Device.rocm(device_id=0)      # ROCm GPU
Device.gpu(device_id=0)       # compiled GPU backend: CUDA, else ROCm, else CPU
```

Read-only properties:

| Property | Description |
|----------|-------------|
| `is_host` | `True` for host memory. |
| `is_device` | `True` for device (GPU) memory. |
| `device_type` | The `DeviceType` value. |
| `device_id` | Device index (0 for the host). |

### DeviceType

Values follow the DLPack conventions:

| Value | Description |
|-------|-------------|
| `CPU` | Host (1). |
| `CUDA` | NVIDIA CUDA GPU (2). |
| `CUDAHost` | CUDA pinned host memory (3). |
| `ROCm` | AMD ROCm GPU (10). |
| `ROCmHost` | ROCm pinned host memory (11). |

### Device memory allocators

`use_cupy_allocator()`, `route_cupy_through_mugrid(pooled=True,
label="<cupy>")`, `restore_default_cupy_allocator()`,
`set_device_allocator(...)` and `clear_device_allocator()` control which
allocator serves device memory; see [GPU](gpu.md#device-memory-allocation).

## Enumerations

### IterUnit

Iteration unit: `Pixel` (iterate over pixels) or `SubPt` (iterate over
sub-points).

### FEMElement

`FEMElement.q1` (bilinear/trilinear) or `FEMElement.p1` (linear simplices),
selecting the element of the FE operators.

## Module constants and diagnostics

| Name | Meaning |
|------|---------|
| `muGrid.has_mpi` | Built with MPI. |
| `muGrid.has_cuda` | Built with CUDA. |
| `muGrid.has_rocm` | Built with ROCm/HIP. |
| `muGrid.has_gpu` | Built with any GPU backend. |
| `muGrid.has_netcdf` | Built with NetCDF I/O. |
| `muGrid.netcdf_backend` | `"PnetCDF"` (MPI) or `"NetCDF"` (serial); `None` without NetCDF. |
| `muGrid.netcdf_version` | NetCDF/PnetCDF library version string; `None` without NetCDF. |
| `muGrid.host_arch`, `muGrid.device_arch` | CPU and GPU architectures the library was compiled for. |
| `muGrid.__version__` | µGrid version string. |
| `muGrid.is_gpu_available()` | `True` if a GPU can actually be allocated on at run time (cached). |

```python
muGrid.version_string(communicator=None, device=None)
```

Returns a one-line summary of the build and the current run, e.g.

```text
muGrid 1.1.0 (MPI: ON, rank 0/4; CUDA: ON, device cuda:2; PnetCDF 1.14.1)
```

Pass the run's `communicator` to report rank and size, and the `Device` in use
to report the GPU device. Disabled features are shown as `OFF` (`MPI: OFF`,
`GPU: OFF`, `NetCDF: OFF`).

```python
muGrid.build_info()
```

Returns how the library was built, as a dict of strings:

| Key | Value |
| --- | --- |
| `version` | µGrid version, as `muGrid.__version__`. |
| `compiler` | C++ compiler and its version, e.g. `GNU 13.3.0`. |
| `build_type` | CMake build type, e.g. `Release`. |
| `gpu_runtime` | GPU toolkit and its version, e.g. `CUDA 12.6.85`; empty without GPU support. |
| `eigen` | Version of Eigen. |
| `options` | What else changes the generated code: the C++ flags given to CMake and those of the build type, whether the code is tuned for the CPU of the build machine (`MUGRID_NATIVE_ARCH`), and whether the build is instrumented for coverage. |
| `mpi` | MPI library, e.g. `Open MPI v4.1.6`; empty without MPI. |
| `netcdf` | NetCDF backend and version; empty without NetCDF. |

Timings are comparable only between builds that agree in these values; the
benchmark database stores them with every run. Calling the function does not
start MPI.

## Timer

The solvers and preconditioners accept a `timer` from the separate
[muTimer](https://pypi.org/project/muTimer/) package (`import muTimer`), which
the examples depend on. It is not part of µGrid.

```python
import muTimer
timer = muTimer.Timer()
with timer("outer"):
    with timer("inner"):
        ...
timer.print_summary()
```
