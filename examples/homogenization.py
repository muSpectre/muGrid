"""
Micromechanical homogenization example.

This example computes the effective elastic properties of a periodic volume
element with material microstructure using the linear FEM gradient operator.

The governing equation is the Lippmann-Schwinger equation for linear elasticity:
    K u = -B^T : C : E_macro
where:
    K = B^T : C : B is the stiffness operator
    B is the FEM gradient operator (strain from displacement)
    B^T is the divergence operator (equilibrium)
    C is the material stiffness tensor at each quadrature point
    E_macro is the applied macroscopic strain

After solving, the homogenized stress is computed as:
    Σ = (1/|Ω|) ∫ C : (E_macro + ε(u)) dΩ

For a 2D problem, we compute all 3 independent stiffness components (xx, yy, xy).
For a 3D problem, we compute all 6 independent stiffness components
  (xx, yy, zz, yz, xz, xy).
"""

import argparse
import json

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None

import muTimer
import numpy as np

import muGrid
from muGrid import parprint
from muGrid.Multigrid import MultigridPreconditioner, ScaledLocalMatrices
from muGrid.Preconditioners import (
    HybridFourierTridiagonalPreconditioner,
    MultigridReferencePreconditioner,
    make_green_jacobi_preconditioner,
    make_reference_stiffness_preconditioner,
)
from muGrid.Solvers import conjugate_gradients

try:
    from mpi4py import MPI

    comm = muGrid.Communicator(MPI.COMM_WORLD)
except ImportError:
    comm = muGrid.Communicator()

from muGrid import suggest_subdivisions

# Voigt notation mappings
# 2D: [xx, yy, xy] -> indices 0, 1, 2
# 3D: [xx, yy, zz, yz, xz, xy] -> indices 0, 1, 2, 3, 4, 5


def voigt_index_2d(i, j):
    """Convert 2D tensor indices to Voigt notation index."""
    if i == j:
        return i
    return 2


def voigt_index_3d(i, j):
    """Convert 3D tensor indices to Voigt notation index.

    Voigt ordering: xx=0, yy=1, zz=2, yz=3, xz=4, xy=5
    """
    if i == j:
        return i
    # Off-diagonal: map (i,j) to Voigt index
    # (1,2) or (2,1) -> yz -> 3
    # (0,2) or (2,0) -> xz -> 4
    # (0,1) or (1,0) -> xy -> 5
    pair = tuple(sorted([i, j]))
    mapping = {(1, 2): 3, (0, 2): 4, (0, 1): 5}
    return mapping[pair]


def voigt_index(dim, i, j):
    """Convert tensor indices to Voigt notation index for given dimension."""
    if dim == 2:
        return voigt_index_2d(i, j)
    else:
        return voigt_index_3d(i, j)


def isotropic_stiffness_2d(E, nu):
    """
    Create 2D plane strain isotropic stiffness tensor in Voigt notation.
    Returns C[3, 3] where [xx, yy, xy] ordering is used.
    """
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))

    C = np.zeros((3, 3))
    C[0, 0] = lam + 2 * mu  # C_xxxx
    C[1, 1] = lam + 2 * mu  # C_yyyy
    C[2, 2] = mu  # C_xyxy
    C[0, 1] = C[1, 0] = lam  # C_xxyy
    return C


def isotropic_stiffness_3d(E, nu):
    """
    Create 3D isotropic stiffness tensor in Voigt notation.
    Returns C[6, 6] where [xx, yy, zz, yz, xz, xy] ordering is used.
    """
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))

    C = np.zeros((6, 6))
    # Diagonal: normal components
    C[0, 0] = lam + 2 * mu  # C_xxxx
    C[1, 1] = lam + 2 * mu  # C_yyyy
    C[2, 2] = lam + 2 * mu  # C_zzzz
    # Diagonal: shear components
    C[3, 3] = mu  # C_yzyz
    C[4, 4] = mu  # C_xzxz
    C[5, 5] = mu  # C_xyxy
    # Off-diagonal: coupling between normal components
    C[0, 1] = C[1, 0] = lam  # C_xxyy
    C[0, 2] = C[2, 0] = lam  # C_xxzz
    C[1, 2] = C[2, 1] = lam  # C_yyzz
    return C


def isotropic_stiffness(dim, E, nu):
    """Create isotropic stiffness tensor for given dimension."""
    if dim == 2:
        return isotropic_stiffness_2d(E, nu)
    else:
        return isotropic_stiffness_3d(E, nu)


def create_microstructure(coords, inclusion_type="single", inclusion_radius=0.25):
    """
    Create a phase field (0=matrix, 1=inclusion) based on coordinates.
    """
    dim = len(coords)

    if inclusion_type == "single":
        center = [0.5] * dim
        r2 = sum((c - center[i]) ** 2 for i, c in enumerate(coords))
        phase = np.where(r2 < inclusion_radius**2, 1.0, 0.0)
    elif inclusion_type == "checkerboard":
        if dim == 2:
            x, y = coords
            phase = ((x > 0.5).astype(float) + (y > 0.5).astype(float)) % 2
        else:
            x, y, z = coords
            phase = (
                (x > 0.5).astype(float)
                + (y > 0.5).astype(float)
                + (z > 0.5).astype(float)
            ) % 2
    elif inclusion_type == "random":
        np.random.seed(42)
        shape = coords[0].shape
        phase = (np.random.random(shape) < 0.3).astype(float)
    else:
        raise ValueError(f"Unknown inclusion type: {inclusion_type}")

    return phase


parser = argparse.ArgumentParser(
    prog="Homogenization",
    description="Compute effective elastic properties via FEM-based homogenization",
)

parser.add_argument(
    "-n",
    "--nb-grid-pts",
    default=[16, 16],
    type=lambda s: [int(x) for x in s.split(",")],
    help="Grid points as nx,ny or nx,ny,nz (default: 16,16)",
)

_devices = {
    "cpu": muGrid.Device.cpu(),
    "gpu": muGrid.Device.gpu(),  # Auto-detect CUDA or ROCm
}

parser.add_argument(
    "-d",
    "--device",
    choices=_devices,
    default="cpu",
    help="Device for computation: 'cpu' or 'gpu' (auto-detect CUDA/ROCm) "
    "(default: cpu)",
)

parser.add_argument(
    "-i",
    "--maxiter",
    type=int,
    default=500,
    help="Maximum number of CG iterations (default: 500)",
)

parser.add_argument(
    "-t",
    "--tol",
    type=float,
    default=1e-6,
    help="Relative CG convergence tolerance, |r| <= tol * |b| (default: 1e-6)",
)

parser.add_argument(
    "--E-matrix",
    type=float,
    default=1.0,
    help="Young's modulus of matrix (default: 1.0)",
)

parser.add_argument(
    "--E-inclusion",
    type=float,
    default=10.0,
    help="Young's modulus of inclusion (default: 10.0)",
)

parser.add_argument(
    "--nu",
    type=float,
    default=0.3,
    help="Poisson's ratio (same for both phases, default: 0.3)",
)

parser.add_argument(
    "--inclusion-type",
    choices=["single", "checkerboard", "random", "file"],
    default="single",
    help="Type of inclusion pattern; 'file' reads a material scale per voxel "
    "from --scale-file (default: single)",
)

parser.add_argument(
    "--scale-file",
    default=None,
    help="With --inclusion-type file: a .npy array of the global grid's shape "
    "holding the material scale s >= 0 of every voxel; the material is "
    "s * C(E_matrix, nu), i.e. lambda = s lambda_matrix, mu = s mu_matrix "
    "(fused kernel only)",
)

parser.add_argument(
    "--inclusion-radius",
    type=float,
    default=0.25,
    help="Radius of inclusion for 'single' type (default: 0.25)",
)

parser.add_argument(
    "-p",
    "--plot",
    action="store_true",
    help="Show plot of microstructure and stress fields (default: off, 2D only)",
)

parser.add_argument(
    "-q",
    "--quiet",
    action="store_true",
    help="Suppress per-iteration output (default: off)",
)

parser.add_argument(
    "--json",
    action="store_true",
    help="Output results in JSON format on stdout (implies --quiet)",
)

parser.add_argument(
    "--json-out",
    default=None,
    metavar="FILE",
    help="Write the JSON results to FILE (rank 0 only). Robust alternative to "
    "scraping stdout; implies --quiet",
)

parser.add_argument(
    "--mg-nu",
    type=int,
    default=2,
    help="Pre- and post-smoothing steps per level for '-P multigrid'. The two "
    "are always equal, because M-inverse has to stay symmetric for plain CG. "
    "Raising it costs (2*nu+1) matvecs per level and buys fewer CG iterations; "
    "the two do not trade evenly, so it is worth measuring (default: 2)",
)

parser.add_argument(
    "--mg-cycles",
    type=int,
    default=1,
    help="V-cycles per '-P multigrid' apply. The right knob to reach for if "
    "the cycle is too weak, since unlike an inner convergence test it keeps "
    "the preconditioner linear and symmetric (default: 1)",
)

parser.add_argument(
    "--decomposition",
    choices=["auto", "cartesian", "fft"],
    default="auto",
    help="Domain decomposition: 'auto' follows the preconditioner (FFT engine "
    "for 'reference', 3D Cartesian otherwise), 'cartesian' forces a genuine 3D "
    "split, 'fft' forces the FFT engine's, in which the transformed axis is "
    "never distributed. Use the explicit forms to measure what the "
    "decomposition alone costs, independently of the preconditioner "
    "(default: auto)",
)

parser.add_argument(
    "--sync-timers",
    action="store_true",
    help="Synchronise the device at both ends of every timed region, so that "
    "the per-region breakdown attributes GPU work to the region that issued "
    "it. Without this, host-side timers around asynchronous kernel launches "
    "measure the launch only, and the work is charged to whichever region is "
    "open at the next implicit synchronisation. Slows the run down and is "
    "meant for attribution, not for quoting throughput (default: off)",
)

parser.add_argument(
    "--profile-memory",
    action="store_true",
    help="Print a GPU memory breakdown at the end: muGrid Fields (per buffer) "
    "plus the cupy pool and physical device usage (default: off)",
)

parser.add_argument(
    "-k",
    "--kernel",
    choices=["fused", "generic"],
    default="fused",
    help="Kernel implementation: 'fused' (IsotropicStiffnessOperator) or "
    "'generic' (gradient/stress/divergence) (default: fused)",
)

parser.add_argument(
    "--host-layout",
    choices=["aos", "soa"],
    default="aos",
    help="Where the components of a pixel sit in host (CPU) memory: 'aos' "
    "(next to each other) or 'soa' (each component as a block of its own, "
    "the order device memory always has). Changes no result, only the memory "
    "the kernels walk through. Needs the plain Cartesian decomposition, i.e. "
    "no FFT preconditioner (default: aos)",
)

parser.add_argument(
    "--element",
    choices=["p1", "q1"],
    default="q1",
    help="Finite element for the fused kernel: 'p1' (linear triangles/tets) or "
    "'q1' (bilinear quad / trilinear hex) (default: q1)",
)

parser.add_argument(
    "--precision",
    choices=["double", "single"],
    default="double",
    help="Floating-point precision for all solver fields: 'double' (float64) or "
    "'single' (float32). Single precision halves the per-field memory and is "
    "selected purely through the field dtype -- the fused operator, the linalg "
    "primitives and the CG solver all pick it up from the fields (default: double)",
)

parser.add_argument(
    "-P",
    "--preconditioner",
    choices=["none", "reference", "multigrid", "hybrid", "green-jacobi",
             "heterogeneous-multigrid"],
    default="none",
    help="Preconditioner for the PCG solver. 'green-jacobi' scales the "
    "reference preconditioner symmetrically by the Jacobi diagonal of the "
    "actual operator (J-FFT). 'heterogeneous-multigrid' is a V-cycle on the "
    "heterogeneous operator itself (Galerkin coarse levels, Chebyshev-Jacobi "
    "smoothing with a guaranteed eigenvalue bound, no FFT; muGrid.Multigrid). "
    "Both need the fused kernel. Otherwise: 'none', 'reference' or "
    "'multigrid'. 'reference' is the reference-material Green's-function "
    "preconditioner of Ladecky et al. (2023), applied in Fourier space; it "
    "makes the iteration count nearly independent of grid size. 'multigrid' "
    "approximates the same operator's inverse by a V-cycle, replacing the "
    "fine-grid FFT (and its all-to-all transposes) by halo exchange, with an "
    "exact FFT solve only on the coarsest grid. Both pair with either matvec "
    "kernel, except that 'multigrid' needs the per-pixel Lame fields of the "
    "'fused' kernel. 'hybrid' applies the same reference operator exactly, by "
    "transforming only the rank-local axes and solving tridiagonally along the "
    "distributed one -- so it costs 'reference' iteration counts with no "
    "all-to-all. It also needs the fused kernel, and forces a slab "
    "decomposition (default: none)",
)

parser.add_argument(
    "--preconditioner-precision",
    choices=["double", "single"],
    default=None,
    help="Precision of the preconditioner (reference, green-jacobi, "
    "heterogeneous-multigrid): a single-precision preconditioner between "
    "double-precision CG vectors halves its memory and bytes moved "
    "(default: the solver's --precision)",
)

args = parser.parse_args()

# JSON output (to stdout or a file) implies quiet mode
if args.json or args.json_out:
    args.quiet = True

# The V-cycle drives the *uniform* reference operator from two scalar Lame
# parameters, which only the fused kernel's per-pixel Lame fields provide; the
# generic kernel carries the full C tensor instead.
if args.preconditioner in ("multigrid", "hybrid", "green-jacobi",
                           "heterogeneous-multigrid") and args.kernel != "fused":
    parser.error(
        f"--preconditioner {args.preconditioner} requires --kernel fused")
if args.inclusion_type == "file" and (args.scale_file is None
                                      or args.kernel != "fused"):
    parser.error("--inclusion-type file needs --scale-file and --kernel fused")

# Select array library based on memory location
if args.device == "cpu":
    import numpy as arr

    device = _devices["cpu"]
else:
    import cupy as arr

    # Multi-GPU MPI: bind each rank to a distinct GPU (round-robin), so that an
    # `mpiexec -n N` GPU run spreads ranks across the available devices. With a
    # single GPU (or a serial run) this selects device 0, matching the previous
    # behaviour. The cupy default device and the muGrid Device must agree so the
    # field allocations and the array library land on the same GPU.
    nb_gpus = arr.cuda.runtime.getDeviceCount()
    gpu_id = comm.rank % nb_gpus
    arr.cuda.Device(gpu_id).use()
    device = muGrid.Device.gpu(gpu_id)

    # Make muGrid the single owner of device memory: route cupy's allocations
    # through muGrid (the inverse of use_cupy_allocator). Then the library
    # fields, the cupy work arrays and any library scratch all draw from one
    # allocator and appear together in the allocation profiler (cupy arrays
    # show up under the "<cupy>" label), giving full, observable control over
    # the device budget.
    muGrid.route_cupy_through_mugrid()

# Start recording muGrid Field allocations before anything is allocated. A
# run that reports JSON records them too: its peak device memory is a result.
if args.profile_memory or args.json or args.json_out:
    muGrid.memory_profiler.reset()
    muGrid.memory_profiler.enable()

# Parse grid dimensions
dim = len(args.nb_grid_pts)
if dim not in (2, 3):
    raise ValueError("Only 2D and 3D grids are supported")

# Solver-field precision. Single precision is selected purely through the field
# dtype: every field below is created with `dtype=dtype`, and the fused operator,
# the CG solver and (for the reference preconditioner) the FFT engine all pick up
# the precision from the fields they are handed -- no separate code path.
dtype = np.float32 if args.precision == "single" else np.float64
# The preconditioner may run in another precision than the CG vectors (a
# float32 preconditioner between float64 vectors is the usual pairing).
prec_dtype = (dtype if args.preconditioner_precision is None
              else np.float32 if args.preconditioner_precision == "single"
              else np.float64)

# Physical domain size (unit cell)
domain_size = np.ones(dim)
grid_spacing = domain_size / np.array(args.nb_grid_pts)

# Number of Voigt components
nb_voigt = 3 if dim == 2 else 6  # 2D: xx, yy, xy; 3D: xx, yy, zz, yz, xz, xy

# Voigt component labels for output
if dim == 2:
    voigt_labels = ["xx", "yy", "xy"]
else:
    voigt_labels = ["xx", "yy", "zz", "yz", "xz", "xy"]

# Create the FEM gradient operator first to get accurate quadrature info
gradient_op = muGrid.FEMGradientOperator(dim, tuple(grid_spacing))

# Number of quadrature points from the operator
# Number of nodes per element: 4 for 2D (corners of pixel), 8 for 3D (corners of voxel)
nb_quad = gradient_op.nb_quad_pts
nb_nodes = 2**dim

# Quadrature weights (area/volume of each element)
quad_weights = np.array(gradient_op.quadrature_weights)

# The reference-material preconditioner pairs with either matvec kernel: it is
# applied in Fourier space and is assembled (once) from the generic Dᵀ W Cʳᵉᶠ D
# operator, independently of the kernel used for the CG matvec. The fused
# isotropic kernel's material fields are placed on the same collection as the
# solver fields (below), so the fast fused matvec runs together with the
# preconditioner.

# Determine the MPI decomposition
s = suggest_subdivisions(dim, comm.size)

# The hybrid preconditioner needs the same slab the FFT engine picks: every axis
# but the last held whole by each rank, so those can be transformed without
# communication and only the last needs a distributed solve.
if args.preconditioner == "hybrid":
    s = [1] * (dim - 1) + [comm.size]

# 'auto' ties the decomposition to the preconditioner, which is what every run
# wants except a baseline measurement that is trying to tell the two apart.
_FFT_PRECONDITIONERS = ("reference", "green-jacobi")
if args.decomposition == "auto":
    use_fft_decomposition = args.preconditioner in _FFT_PRECONDITIONERS
else:
    use_fft_decomposition = args.decomposition == "fft"
    if (args.preconditioner in _FFT_PRECONDITIONERS
            and not use_fft_decomposition):
        parser.error("--preconditioner reference needs the FFT engine's "
                     "decomposition; --decomposition cartesian cannot provide "
                     "the transforms it applies")

# Create the decomposition for ghost handling. The FEM gradient kernel requires
# ghosts on BOTH sides (left and right) for accessing neighbour nodes, so that
# interior nodes receive all element contributions directly (no ghost reduction).
#
# Without a preconditioner we use a plain CartesianDecomposition. With the
# reference-material preconditioner the solver fields must be FFT-transformable,
# so we use an FFTEngine instead: it *is* a CartesianDecomposition (same
# communicate_ghosts / coords / ghosts), but additionally provides the forward
# and inverse transforms the preconditioner applies. The solver work fields are
# then created on the engine's real-space collection (`fc`).
#
# --decomposition overrides that coupling. The FFT engine does not merely add
# transforms: it also dictates how the domain is split, and its split is not a
# 3D one -- the transformed axis is never distributed. So an FFT preconditioner
# costs both an all-to-all *and* a worse surface-to-volume ratio for every halo
# exchange in the matvec, and a measurement that swaps the preconditioner alone
# cannot say which of the two it moved. Forcing '-P none' onto each
# decomposition in turn separates them.
if use_fft_decomposition and args.host_layout != "aos":
    raise SystemExit(
        "--host-layout soa needs the Cartesian decomposition: the FFT engine "
        "lays out its host fields itself (use -P none, or --decomposition "
        "cartesian)"
    )
if use_fft_decomposition:
    decomposition = muGrid.FFTEngine(
        args.nb_grid_pts,
        comm,
        nb_ghosts_left=(1,) * dim,
        nb_ghosts_right=(1,) * dim,
        nb_sub_pts={"quad": nb_quad},
        device=device,
    )
    fc = decomposition.real_space_collection
else:
    decomposition = muGrid.CartesianDecomposition(
        comm,
        args.nb_grid_pts,
        nb_subdivisions=s,  # MPI-aware domain decomposition
        nb_ghosts_left=(1,) * dim,
        nb_ghosts_right=(1,) * dim,
        nb_sub_pts={"quad": nb_quad},  # Use actual quad count from operator
        device=device,
        storage_order=args.host_layout,
    )
    fc = decomposition

# Get local grid dimensions from the decomposition
# For MPI runs, this is the local subdomain shape, not the global grid
local_grid_shape = decomposition.nb_subdomain_grid_pts

# Get coordinates for microstructure generation from the decomposition
# This returns only the local portion of coordinates for this MPI rank
# Shape: [dim, *local_grid_shape] with values in [0, 1)
local_coords = decomposition.coords
coords = [local_coords[d] for d in range(dim)]

# Create the microstructure (phase field) - only for local portion
if args.inclusion_type == "file":
    # The material scale of every voxel, read whole by every rank and cut to
    # its subdomain; the phase is only used for the reported volume fraction.
    _scale_global = np.load(args.scale_file)
    if tuple(_scale_global.shape) != tuple(args.nb_grid_pts):
        parser.error(f"--scale-file holds a {_scale_global.shape} grid, the "
                     f"run is {tuple(args.nb_grid_pts)}")
    scale_local = np.ascontiguousarray(_scale_global[tuple(
        slice(int(o), int(o) + int(n)) for o, n in zip(
            decomposition.subdomain_locations, local_grid_shape))])
    del _scale_global
    phase = (scale_local >= 0.5).astype(float)
else:
    scale_local = None
    phase = create_microstructure(coords, args.inclusion_type,
                                  args.inclusion_radius)

# Create the material stiffness tensor at each pixel
C_matrix = isotropic_stiffness(dim, args.E_matrix, args.nu)
C_inclusion = isotropic_stiffness(dim, args.E_inclusion, args.nu)

if not args.quiet:
    parprint(f"Grid size: {args.nb_grid_pts}", comm=comm)
    parprint(f"Dimensions: {dim}D", comm=comm)
    parprint(f"Grid spacing: {grid_spacing}", comm=comm)
    parprint(f"Device: {device.device_string}", comm=comm)
    parprint(f"Precision: {args.precision} ({np.dtype(dtype).name})", comm=comm)
    parprint(f"Number of quadrature points per pixel: {nb_quad}", comm=comm)
    parprint(f"Number of nodal points per pixel: {nb_nodes}", comm=comm)
    parprint(f"Quadrature weights: {quad_weights}", comm=comm)
    # Compute global volume fraction via MPI reduction
    local_sum = np.sum(phase)
    local_count = phase.size
    global_sum = comm.sum(local_sum)
    global_count = comm.sum(local_count)
    v_f_print = global_sum / global_count
    parprint(f"Inclusion volume fraction: {v_f_print:.4f}", comm=comm)
    parprint(comm=comm)

# Create muGrid fields for gradient operations.
# The FEM gradient operator now supports multi-component fields:
# - Input: vector field with (dim,) components -> shape (dim, sub_pts, pixels)
# - Output: tensor field with (dim, dim) components at quad pts
#   (dim input components × dim operators)
#
# Tensor fields for gradient/stress at quadrature points. These are the two
# largest arrays (dim*dim*nb_quad doubles/voxel each: ~16/pt in 2D, ~90/pt in
# 3D) and dominate the resident memory. The fused kernel never materialises
# them -- it computes strain/stress element-locally inside apply, the macro RHS
# (apply_macro_rhs) and the homogenized stress (average_stress) -- so they are
# allocated only for the generic correctness-reference kernel.
if args.kernel == "generic":
    grad_u = fc.real_field(
        "grad_u", (dim, dim), "quad", dtype=dtype
    )  # displacement gradient tensor
    stress_field = fc.real_field(
        "stress_field", (dim, dim), "quad", dtype=dtype
    )  # stress tensor
else:
    grad_u = None
    stress_field = None

# Vector fields for CG solver (displacement and force vectors)
u_field = fc.real_field("u_field", (dim,), dtype=dtype)
f_field = fc.real_field("f_field", (dim,), dtype=dtype)
rhs_field = fc.real_field("rhs_field", (dim,), dtype=dtype)

# Material stiffness at each quadrature point [voigt, voigt, quad, *grid].
# The full C tensor (nb_voigt² × nb_quad per pixel) is only needed for the
# generic matvec kernel and for assembling the reference-material
# preconditioner. The fused isotropic kernel works from the per-pixel Lamé
# fields (lambda, mu) alone -- so skip this (largest) array, on both host and
# device, in that case. compute_stress() derives the stress directly from the
# Lamé fields when C is absent.
# The full per-pixel C tensor is needed only by the generic matvec kernel. The
# fused kernel works from the per-pixel Lamé fields alone -- and the reference
# preconditioner, when paired with the fused kernel, gets its uniform reference
# stiffness from the Lamé *means* via apply_uniform (no full C tensor, no Voigt
# einsum). The generic kernel still assembles the reference stress from C.
need_C_tensor = args.kernel == "generic"
if need_C_tensor:
    C_field_shape = (nb_voigt, nb_voigt, nb_quad) + local_grid_shape
    C_field_np = np.zeros(C_field_shape)
    for q in range(nb_quad):
        for i in range(nb_voigt):
            for j in range(nb_voigt):
                C_field_np[i, j, q] = (
                    C_matrix[i, j] * (1 - phase) + C_inclusion[i, j] * phase
                )
    # Convert to device array if using GPU (in the solver precision)
    C_field = arr.asarray(C_field_np.astype(dtype))
else:
    C_field_np = None
    C_field = None

# For fused kernel: create Lamé parameter fields
if args.kernel == "fused":
    # Compute Lamé parameters from Young's modulus and Poisson's ratio
    lam_matrix = args.E_matrix * args.nu / ((1 + args.nu) * (1 - 2 * args.nu))
    mu_matrix = args.E_matrix / (2 * (1 + args.nu))
    lam_inclusion = args.E_inclusion * args.nu / ((1 + args.nu) * (1 - 2 * args.nu))
    mu_inclusion = args.E_inclusion / (2 * (1 + args.nu))

    # Create the Lamé (element/pixel) fields on the *same* collection as the
    # solver fields (`fc`). This keeps the fused operator's material aligned
    # with the displacement field for both the plain CartesianDecomposition
    # (no preconditioner) and the FFTEngine (reference preconditioner) paths,
    # so the fast fused matvec works together with the preconditioner — and it
    # stays consistent under MPI, where the FFTEngine's decomposition would not
    # match a separately constructed CartesianDecomposition.
    lambda_field = fc.real_field("lambda", dtype=dtype)
    mu_field = fc.real_field("mu", dtype=dtype)

    # Set spatially varying material properties based on phase
    # Phase is defined at grid points, element properties taken at grid points
    # (for element (i,j), use material at grid point (i,j))
    # phase is already local (from decomposition.coords), so no slicing needed
    if scale_local is not None:                     # s * C(E_matrix, nu)
        lambda_field.p[...] = arr.asarray(lam_matrix * scale_local)
        mu_field.p[...] = arr.asarray(mu_matrix * scale_local)
    else:
        lambda_field.p[...] = arr.asarray(
            lam_matrix * (1 - phase) + lam_inclusion * phase)
        mu_field.p[...] = arr.asarray(
            mu_matrix * (1 - phase) + mu_inclusion * phase)

    # Fill ghost cells for material fields (only needs to be done once)
    decomposition.communicate_ghosts(lambda_field)
    decomposition.communicate_ghosts(mu_field)

    # Create the fused isotropic stiffness operator
    if dim == 2:
        _elem = (muGrid.FEMElement.q1 if args.element == "q1"
                 else muGrid.FEMElement.p1)
        fused_stiffness_op = muGrid.IsotropicStiffnessOperator2D(
            tuple(grid_spacing), _elem)
    else:
        _elem = (muGrid.FEMElement.q1 if args.element == "q1"
                 else muGrid.FEMElement.p1)
        fused_stiffness_op = muGrid.IsotropicStiffnessOperator3D(
            tuple(grid_spacing), _elem)

    if not args.quiet:
        parprint(f"Using fused IsotropicStiffnessOperator{dim}D", comm=comm)
        parprint(f"  Lambda (matrix): {lam_matrix:.4f}, "
                 f"Mu (matrix): {mu_matrix:.4f}", comm=comm)
        parprint(
            f"  Lambda (incl.):  {lam_inclusion:.4f}, Mu (incl.):  {mu_inclusion:.4f}",
            comm=comm,
        )

# Create global timer for hierarchical timing (MPI-aware: prints on rank 0)
timer = muTimer.Timer(comm=comm)


class _SyncRegion:
    """One timed region, with a device synchronisation at each end."""

    def __init__(self, region, sync):
        self._region = region
        self._sync = sync

    def __enter__(self):
        self._sync()
        return self._region.__enter__()

    def __exit__(self, *exc_info):
        self._sync()
        return self._region.__exit__(*exc_info)


class _SyncTimer:
    """A timer that brackets every region with a device synchronisation.

    GPU kernel launches are asynchronous, so a host-side clock around a region
    that only launches work measures the launch, not the work. The totals still
    come out right -- something eventually synchronises, usually the next dot
    product pulling a scalar back to the host -- but the *breakdown* does not:
    the time lands in whichever region happens to be open when that implicit
    synchronisation occurs. The symptom is a sub-timer that stops growing with
    the grid, or shrinks.

    Synchronising removes the overlap between regions, so the total gets
    slower and more honest. Use this to attribute cost, not to quote a
    throughput.
    """

    def __init__(self, timer, sync):
        self._timer = timer
        self._sync = sync

    def __call__(self, *args, **kwargs):
        return _SyncRegion(self._timer(*args, **kwargs), self._sync)

    def __getattr__(self, name):
        return getattr(self._timer, name)


if args.sync_timers:
    if device.is_host:
        parprint("--sync-timers has no effect on the CPU; ignoring", comm=comm)
    else:
        timer = _SyncTimer(timer, arr.cuda.runtime.deviceSynchronize)

# Performance counters
nb_grid_pts_total = np.prod(args.nb_grid_pts)


def compute_strain(u_vec, strain_out):
    """
    Compute strain from displacement field.

    The gradient operator directly handles vector input:
    - Input: vector field u with (dim,) components
    - Output: tensor field ∂u_i/∂x_j with (dim, dim) components
    - Strain: ε_ij = 0.5 * (∂u_i/∂x_j + ∂u_j/∂x_i)

    Parameters
    ----------
    u_vec : Field
        Vector displacement field with shape (dim, nb_nodes, pixels)
    strain_out : ndarray
        Output strain array with shape (dim, dim, quad, *grid_shape)
    """
    with timer("communicate_ghosts"):
        # Fill ghost values for periodic BC
        decomposition.communicate_ghosts(u_vec)

    with timer("gradient_apply"):
        # Compute gradient tensor: grad_u.s[i, j, ...] = ∂u_i/∂x_j
        gradient_op.apply(u_vec, grad_u)

    # Symmetrise in place: ε_ij = 0.5 * (∂u_i/∂x_j + ∂u_j/∂x_i). strain_out is
    # grad_u.s (the gradient just written above), so we cannot use a self-
    # aliased `out=` over the transpose; instead average only the off-diagonal
    # pairs (the diagonal ε_ii = ∂u_i/∂x_i is already symmetric). Each `t` is a
    # tiny (quad, *grid) temporary, not a full tensor.
    g = strain_out
    for i in range(dim):
        for j in range(i + 1, dim):
            t = 0.5 * (g[i, j] + g[j, i])
            g[i, j] = t
            g[j, i] = t


def strain_to_voigt(strain):
    """
    Convert strain tensor to Voigt notation.

    Parameters
    ----------
    strain : ndarray
        Strain tensor with shape (dim, dim, quad, *grid_shape)

    Returns
    -------
    eps_voigt : ndarray
        Strain in Voigt notation with shape (nb_voigt, quad, *grid_shape)
    """
    voigt_shape = (nb_voigt, nb_quad) + local_grid_shape
    eps_voigt = arr.zeros(voigt_shape)

    if dim == 2:
        eps_voigt[0, ...] = strain[0, 0, ...]  # exx
        eps_voigt[1, ...] = strain[1, 1, ...]  # eyy
        eps_voigt[2, ...] = 2 * strain[0, 1, ...]  # 2*exy (engineering shear)
    else:  # dim == 3
        eps_voigt[0, ...] = strain[0, 0, ...]  # exx
        eps_voigt[1, ...] = strain[1, 1, ...]  # eyy
        eps_voigt[2, ...] = strain[2, 2, ...]  # ezz
        eps_voigt[3, ...] = 2 * strain[1, 2, ...]  # 2*eyz (engineering shear)
        eps_voigt[4, ...] = 2 * strain[0, 2, ...]  # 2*exz (engineering shear)
        eps_voigt[5, ...] = 2 * strain[0, 1, ...]  # 2*exy (engineering shear)

    return eps_voigt


def voigt_to_stress(sig_voigt, stress):
    """
    Convert stress from Voigt notation to tensor.

    Parameters
    ----------
    sig_voigt : ndarray
        Stress in Voigt notation with shape (nb_voigt, quad, *grid_shape)
    stress : ndarray
        Output stress tensor with shape (dim, dim, quad, *grid_shape)
    """
    if dim == 2:
        stress[0, 0, ...] = sig_voigt[0, ...]  # sxx
        stress[1, 1, ...] = sig_voigt[1, ...]  # syy
        stress[0, 1, ...] = sig_voigt[2, ...]  # sxy
        stress[1, 0, ...] = sig_voigt[2, ...]  # syx
    else:  # dim == 3
        stress[0, 0, ...] = sig_voigt[0, ...]  # sxx
        stress[1, 1, ...] = sig_voigt[1, ...]  # syy
        stress[2, 2, ...] = sig_voigt[2, ...]  # szz
        stress[1, 2, ...] = sig_voigt[3, ...]  # syz
        stress[2, 1, ...] = sig_voigt[3, ...]  # szy
        stress[0, 2, ...] = sig_voigt[4, ...]  # sxz
        stress[2, 0, ...] = sig_voigt[4, ...]  # szx
        stress[0, 1, ...] = sig_voigt[5, ...]  # sxy
        stress[1, 0, ...] = sig_voigt[5, ...]  # syx


def compute_stress(strain, stress, C):
    """
    Compute stress from strain using Voigt notation.

    Parameters
    ----------
    strain : ndarray
        Strain tensor with shape (dim, dim, quad, *grid_shape)
    stress : ndarray
        Output stress tensor with shape (dim, dim, quad, *grid_shape)
    C : ndarray
        Material stiffness in Voigt notation (nb_voigt, nb_voigt, quad, *grid_shape)
    """
    with timer("compute_stress"):
        if C is None:
            # Isotropic stress straight from the per-pixel Lamé fields (fused
            # kernel): sigma = lam * tr(eps) * I + 2 mu * eps. This equals
            # C : eps for an isotropic C, but needs no full C tensor and no
            # Voigt round-trip (so no per-call eps_voigt/sig_voigt temporaries).
            # lambda/mu are per pixel; they broadcast over the quad axis.
            lam = lambda_field.p
            mu = mu_field.p
            tr = strain[0, 0]
            for d in range(1, dim):
                tr = tr + strain[d, d]
            arr.multiply(strain, 2.0 * mu, out=stress)  # stress = 2 mu eps
            diag = lam * tr
            for d in range(dim):
                stress[d, d] += diag  # add lam tr(eps) on the diagonal
            return

        # Generic path: full Voigt einsum with the material stiffness tensor.
        eps_voigt = strain_to_voigt(strain)
        if device.is_host:
            sig_voigt = np.einsum("ijq...,jq...->iq...", C, eps_voigt)
        else:
            # CuPy einsum
            sig_voigt = arr.einsum("ijq...,jq...->iq...", C, eps_voigt)

        # Convert back to tensor
        voigt_to_stress(sig_voigt, stress)


def compute_divergence(f_vec):
    """
    Compute divergence of the stress tensor held in the module-level
    ``stress_field``.

    The transpose of the gradient operator directly handles tensor input:
    - Input: stress tensor with (dim, dim) components
    - Output: force vector with (dim,) components
    - f_i = Σ_j ∂σ_ij/∂x_j (divergence of stress)

    The caller must have written the stress into ``stress_field`` first (the
    ``stress_arr`` scratch *is* ``stress_field.s``, so compute_stress /
    reference_stress already do this). With two-sided ghosts:
    1. We fill ghost pixel stresses via communicate_ghosts (periodic copies)
    2. The transpose reads stress from ALL pixels (interior + ghost)
    3. Ghost elements contribute directly to interior nodes
    4. No ghost reduction needed

    Parameters
    ----------
    f_vec : Field
        Output vector force field with shape (dim, nb_nodes, *grid_shape)
    """
    # Stress already lives in stress_field (no copy); just fill ghost values.
    with timer("communicate_ghosts"):
        decomposition.communicate_ghosts(stress_field)

    with timer("gradient_transpose"):
        # Apply transpose (divergence) with quadrature weights
        # The transpose sums over operators (j direction) for each input component (i)
        f_vec.pg[...] = 0.0
        gradient_op.transpose(stress_field, f_vec, list(quad_weights))


# Strain and stress scratch [dim, dim, quad, *local_grid_shape]. Rather than
# allocating two more device arrays, alias them onto the Fields that already
# hold this data: the strain is symmetrised in place inside the gradient output
# `grad_u`, and the stress is written straight into `stress_field`, which the
# divergence transpose consumes. This removes the strain/stress double-storage
# (2 * dim^2 * nb_quad doubles per point: ~16/pt in 2D, ~90/pt in 3D).
strain_arr = grad_u.s if grad_u is not None else None
stress_arr = stress_field.s if stress_field is not None else None


def apply_stiffness_generic(u_in, f_out):
    """
    Apply K = B^T C B to displacement vector using generic gradient/stress/divergence.

    Parameters
    ----------
    u_in : Field
        Input displacement field with (dim, nb_nodes) components
    f_out : Field
        Output force field with (dim, nb_nodes) components (modified in place)
    """
    with timer("apply_stiffness"):
        with timer("strain"):
            # Compute strain eps = B * u
            compute_strain(u_in, strain_arr)

        with timer("stress"):
            # Compute stress sig = C : eps
            compute_stress(strain_arr, stress_arr, C_field)

        with timer("divergence"):
            # Compute force f = B^T * sig
            compute_divergence(f_out)


def apply_stiffness_fused(u_in, f_out):
    """
    Apply K = B^T C B to displacement vector using fused isotropic stiffness operator.

    This is more memory-efficient for isotropic materials as it only stores
    two Lamé parameters (λ, μ) per element instead of the full stiffness tensor.

    Parameters
    ----------
    u_in : Field
        Input displacement field with (dim, nb_nodes) components
    f_out : Field
        Output force field with (dim, nb_nodes) components (modified in place)
    """
    with timer("apply_stiffness"):
        with timer("communicate_ghosts"):
            # Fill ghost values for periodic BC
            decomposition.communicate_ghosts(u_in)

        with timer("fused_kernel"):
            # Apply fused stiffness operator: f = K @ u
            fused_stiffness_op.apply(u_in, lambda_field, mu_field, f_out)


# Select the stiffness application method
if args.kernel == "fused":
    apply_stiffness = apply_stiffness_fused
else:
    apply_stiffness = apply_stiffness_generic


def compute_rhs(E_macro, rhs_out):
    """
    Compute RHS: f = -B^T C E_macro

    Parameters
    ----------
    E_macro : ndarray
        Macroscopic strain tensor [dim, dim]
    rhs_out : Field
        Output field for RHS (modified in place)
    """
    if args.kernel == "fused":
        # Fused, streaming RHS: assemble f = Bᵀ C(λ, μ) E_macro directly from
        # the per-pixel Lamé fields (material ghosts already filled at setup),
        # with no global strain/stress field. The RHS is the negative of this.
        E_flat = [float(E_macro[i, j]) for i in range(dim) for j in range(dim)]
        fused_stiffness_op.apply_macro_rhs(
            lambda_field, mu_field, E_flat, rhs_out
        )
        rhs_out.s[...] *= -1.0
        return

    # Generic path: build the uniform macroscopic strain field in the strain
    # scratch buffer (reused -- it is overwritten by the solve afterwards), and
    # the resulting stress in the stress scratch buffer, instead of allocating
    # two more (dim, dim, quad, *grid) arrays here.
    strain_arr[...] = 0.0
    for i in range(dim):
        for j in range(dim):
            strain_arr[i, j, ...] = E_macro[i, j]

    # Compute stress from macroscopic strain
    compute_stress(strain_arr, stress_arr, C_field)

    # Compute divergence (with negative sign for RHS)
    compute_divergence(rhs_out)
    rhs_out.s[...] *= -1.0


# ---------------------------------------------------------------------------
# Reference-material (Green's function) preconditioner of Ladecky et al. (2023)
# ---------------------------------------------------------------------------
#
# The preconditioner is M = Kʳᵉᶠ = Dᵀ W Cʳᵉᶠ D, built from a *spatially uniform*
# reference stiffness Cʳᵉᶠ. Because every pixel carries the same FE stencil, Kʳᵉᶠ
# is block-circulant, hence block-diagonal in Fourier space: at each Fourier mode
# q it is a small dim×dim block K̂(q). Applying M⁻¹ is therefore FFT → per-mode
# dim×dim solve → inverse FFT. This is the matrix-valued generalization of the
# scalar 1/symbol Fourier preconditioner used in the Poisson example.
prec = None
if args.preconditioner == "reference":
    # Reference material: the volume-averaged (mean) stiffness, which the paper
    # reports as the best-performing choice (Section 7.2). The reference
    # stiffness is *spatially uniform* by construction -- that uniformity is
    # what makes Kʳᵉᶠ block-circulant and FFT-diagonalisable -- so it needs only
    # a single uniform material, never a per-pixel field.
    if args.kernel == "fused":
        # Fused path: the uniform reference stiffness is the isotropic C of the
        # mean Lamé parameters. Because isotropic C is linear in (λ, μ),
        # mean(C) = C(mean λ, mean μ), so the volume average reduces to two
        # scalar reductions over the existing Lamé fields -- no C tensor, no
        # Voigt einsum. The fused operator applies Kʳᵉᶠ = Dᵀ W Cʳᵉᶠ D directly
        # from those two scalars via apply_uniform.
        n_global = comm.sum(int(lambda_field.p.size))
        lam_ref = comm.sum(float(lambda_field.p.sum())) / n_global
        mu_ref = comm.sum(float(mu_field.p.sum())) / n_global

        def apply_reference_stiffness(u_in, f_out):
            with timer("communicate_ghosts"):
                decomposition.communicate_ghosts(u_in)
            with timer("fused_kernel"):
                fused_stiffness_op.apply_uniform(u_in, lam_ref, mu_ref, f_out)
    else:
        # Generic path: assemble the reference stress from the volume-averaged
        # full C tensor (needed by the generic kernel anyway).
        C_ref = comm.sum(
            np.asfortranarray(
                C_field_np.reshape(nb_voigt, nb_voigt, -1).sum(axis=2))
        )
        C_ref = np.ascontiguousarray(C_ref) / comm.sum(C_field_np[0, 0].size)
        C_ref_dev = arr.asarray(C_ref)

        # Uniform-stiffness stress: sig = Cʳᵉᶠ : eps (Voigt), constant in space.
        def reference_stress(strain, stress):
            eps_voigt = strain_to_voigt(strain)
            if device.is_host:
                sig_voigt = np.einsum("ij,jq...->iq...", C_ref, eps_voigt)
            else:
                sig_voigt = arr.einsum("ij,jq...->iq...", C_ref_dev, eps_voigt)
            voigt_to_stress(sig_voigt, stress)

        # The gradient and stress buffers have the solver's precision; a
        # preconditioner of another precision probes through a pair of
        # scratch fields of the solver's.
        _ref_cast = np.dtype(prec_dtype) != np.dtype(dtype)
        if _ref_cast:
            _u_ref = fc.real_field("reference-u", (dim,), dtype=dtype)
            _f_ref = fc.real_field("reference-f", (dim,), dtype=dtype)

        # Apply Kʳᵉᶠ = Dᵀ W Cʳᵉᶠ D to a displacement field.
        def apply_reference_stiffness(u_in, f_out):
            u, f = (_u_ref, _f_ref) if _ref_cast else (u_in, f_out)
            if _ref_cast:
                u.sg[...] = u_in.sg
            compute_strain(u, strain_arr)
            reference_stress(strain_arr, stress_arr)
            compute_divergence(f)
            if _ref_cast:
                f_out.sg[...] = f.sg

    with timer("preconditioner_setup"):
        # The generic assembly (impulse response -> per-mode symbol -> block
        # inverse, zero mode projected) lives in muGrid.Preconditioners; here we
        # only supply the action of the reference stiffness Kʳᵉᶠ.
        prec = make_reference_stiffness_preconditioner(
            decomposition, apply_reference_stiffness, dim, timer=timer,
            dtype=prec_dtype
        )

    if not args.quiet:
        parprint("Using reference-material Fourier preconditioner", comm=comm)
        if args.kernel == "fused":
            parprint(f"  Reference Lamé (mean): λ = {lam_ref:.4f}, "
                     f"μ = {mu_ref:.4f}", comm=comm)
        else:
            parprint(f"  Reference stiffness Cʳᵉᶠ (mean): diag = "
                     f"{np.diag(C_ref)}", comm=comm)
elif args.preconditioner == "hybrid":
    # Same operator M = Kʳᵉᶠ again, and unlike the V-cycle this applies it
    # *exactly* -- so it costs the same CG iterations as `-P reference` while
    # never transforming the distributed axis, hence no all-to-all.
    n_global = comm.sum(int(lambda_field.p.size))
    lam_ref = comm.sum(float(lambda_field.p.sum())) / n_global
    mu_ref = comm.sum(float(mu_field.p.sum())) / n_global

    with timer("preconditioner_setup"):
        prec = HybridFourierTridiagonalPreconditioner(
            decomposition, grid_spacing, lam_ref, mu_ref,
            communicator=comm, element=_elem, timer=timer, dtype=dtype,
        )

    if not args.quiet:
        parprint("Using hybrid Fourier/tridiagonal preconditioner", comm=comm)
        parprint(f"  Reference Lamé (mean): λ = {lam_ref:.4f}, "
                 f"μ = {mu_ref:.4f}", comm=comm)
        parprint(f"  Slab: {comm.size} rank(s) along the last axis, "
                 f"{prec.nz_local} planes each", comm=comm)
elif args.preconditioner == "multigrid":
    # Same operator M = Kʳᵉᶠ as above, same uniform reference material -- only
    # the way M⁻¹ is applied changes: a V-cycle over rediscretised levels
    # instead of one fine-grid FFT pair. The cycle needs nothing but the two
    # reference Lamé scalars, because every level rebuilds Kʳᵉᶠ at its own
    # spacing rather than restricting a material field.
    n_global = comm.sum(int(lambda_field.p.size))
    lam_ref = comm.sum(float(lambda_field.p.sum())) / n_global
    mu_ref = comm.sum(float(mu_field.p.sum())) / n_global

    with timer("preconditioner_setup"):
        prec = MultigridReferencePreconditioner(
            decomposition, grid_spacing, lam_ref, mu_ref,
            communicator=comm, element=_elem, timer=timer, dtype=dtype,
            nu=args.mg_nu, nb_cycles=args.mg_cycles,
        )

    if not args.quiet:
        parprint("Using multigrid reference-stiffness preconditioner", comm=comm)
        parprint(f"  Reference Lamé (mean): λ = {lam_ref:.4f}, "
                 f"μ = {mu_ref:.4f}", comm=comm)
        parprint(f"  Levels: {prec.nb_levels}, ν = {prec.nu}, "
                 f"ω = {prec.omega:.4f}, cycles = {prec.nb_cycles}", comm=comm)

elif args.preconditioner == "green-jacobi":
    # Green-Jacobi (J-FFT): the reference preconditioner above, scaled
    # symmetrically by the Jacobi diagonal of the actual operator. The
    # reference Lame parameters default to the volume means, as above.
    lam_prec, mu_prec = lambda_field, mu_field
    if np.dtype(prec_dtype) != np.dtype(dtype):
        lam_prec = fc.real_field("lambda-prec", dtype=prec_dtype)
        mu_prec = fc.real_field("mu-prec", dtype=prec_dtype)
        lam_prec.sg[...] = lambda_field.sg
        mu_prec.sg[...] = mu_field.sg
    with timer("preconditioner_setup"):
        prec = make_green_jacobi_preconditioner(
            decomposition, fused_stiffness_op, lam_prec, mu_prec, dim,
            element=_elem, grid_spacing=list(grid_spacing), timer=timer,
            dtype=prec_dtype)
    if not args.quiet:
        parprint("Using Green-Jacobi preconditioner", comm=comm)
elif args.preconditioner == "heterogeneous-multigrid":
    # Multigrid on the heterogeneous operator itself (muGrid.Multigrid): the
    # coarse levels are the Galerkin products R A P, probed from the operator,
    # and the Chebyshev smoother uses a guaranteed bound of lambda_max(D^-1 A).
    # The bound is constant per level when the material is a scaled reference,
    # lambda = s lambda_0, mu = s mu_0 with s >= 0 -- the case here whenever
    # both phases share nu; otherwise it is computed from the operator's
    # entries. The cycle gets its own (un-instrumented) fused applies, so the
    # matvec statistics below count CG's matvecs only.
    def _mg_fields(field_dtype):
        if np.dtype(field_dtype) == np.dtype(dtype):
            return lambda_field, mu_field
        lam_f = fc.real_field(f"lambda-{np.dtype(field_dtype).name}",
                              dtype=field_dtype)
        mu_f = fc.real_field(f"mu-{np.dtype(field_dtype).name}",
                             dtype=field_dtype)
        if scaled and np.dtype(field_dtype) == np.dtype(np.float64):
            # float32 Lame fields are rounded one by one, so they are a
            # multiple of (lam0, mu0) to 1e-7 only: the double setup operator
            # takes the scaled reference of local_matrices itself (below)
            lam_f.sg[...] = mg_scale.sg * lam0
            mu_f.sg[...] = mg_scale.sg * mu0
        else:
            lam_f.sg[...] = lambda_field.sg
            mu_f.sg[...] = mu_field.sg
        return lam_f, mu_f

    def _mg_operator(field_dtype):
        lam_f, mu_f = _mg_fields(field_dtype)

        def apply(u_in, f_out):
            decomposition.communicate_ghosts(u_in)
            fused_stiffness_op.apply(u_in, lam_f, mu_f, f_out)
        return apply

    single_prec = np.dtype(prec_dtype) == np.dtype(np.float32)
    lam0, mu0 = lam_matrix, mu_matrix
    # Scaled reference? |mu lam0 - lam mu0| = 0 everywhere (global verdict).
    _lam_host = arr.asnumpy(lambda_field.p) if hasattr(arr, "asnumpy") \
        else np.asarray(lambda_field.p)
    _mu_host = arr.asnumpy(mu_field.p) if hasattr(arr, "asnumpy") \
        else np.asarray(mu_field.p)
    scaled = comm.max(float(np.abs(_mu_host * lam0 - _lam_host * mu0).max()
                            if _lam_host.size else 0.0)) <= 1e-6 * max(
        comm.max(float(np.abs(_mu_host).max() * lam0
                       if _mu_host.size else 0.0)), 1e-300)
    local_matrices = None
    if scaled:
        mg_scale = fc.real_field("mg-scale", dtype=np.float64)
        # from mu: lam0 = 0 for nu = 0
        mg_scale.sg[...] = mu_field.sg / mu0
        local_matrices = ScaledLocalMatrices.isotropic_stiffness(
            fused_stiffness_op, lam0, mu0, mg_scale)
    with timer("preconditioner_setup"):
        prec = MultigridPreconditioner(
            _mg_operator(np.float64), decomposition, dim,
            local_matrices=local_matrices,
            precision="single" if single_prec else "double",
            operator_single=_mg_operator(np.float32) if single_prec else None,
            communicator=comm, timer=timer)
        prec.setup()
    if not args.quiet:
        parprint("Using heterogeneous multigrid preconditioner", comm=comm)
        parprint(f"  Levels: {[lvl.nb_grid_pts for lvl in prec.levels]}, "
                 f"bounds {[round(b, 3) for _, b, _ in prec.level_summary()]}",
                 comm=comm)

# A preconditioner in another precision than the CG vectors: copy r in and z
# out through a pair of fields of its own precision (the multigrid does this
# itself, but only for a float32 cycle between float64 vectors).
if (prec is not None and np.dtype(prec_dtype) != np.dtype(dtype)
        and (args.preconditioner in ("reference", "green-jacobi")
             or (args.preconditioner == "heterogeneous-multigrid"
                 and not single_prec))):
    _prec_inner = prec
    _r_prec = fc.real_field("prec-r", (dim,), dtype=prec_dtype)
    _z_prec = fc.real_field("prec-z", (dim,), dtype=prec_dtype)

    def prec(r, z):
        _r_prec.sg[...] = r.sg
        _prec_inner(_r_prec, _z_prec)
        z.sg[...] = _z_prec.sg


# Storage for homogenized stiffness
C_eff = np.zeros((nb_voigt, nb_voigt))

# Macroscopic strain cases
if dim == 2:
    strain_cases = [
        (0, 0),  # xx
        (1, 1),  # yy
        (0, 1),  # xy
    ]
else:  # dim == 3
    strain_cases = [
        (0, 0),  # xx
        (1, 1),  # yy
        (2, 2),  # zz
        (1, 2),  # yz
        (0, 2),  # xz
        (0, 1),  # xy
    ]

if not args.quiet:
    parprint("=" * 60, comm=comm)
    parprint("Computing homogenized stiffness tensor", comm=comm)
    parprint("=" * 60, comm=comm)

total_iterations = 0
all_converged = True

with timer("total_solve"):
    for case_idx, (i, j) in enumerate(strain_cases):
        # Create unit macroscopic strain
        E_macro = arr.zeros((dim, dim))
        E_macro[i, j] = 1.0
        if i != j:
            E_macro[j, i] = 1.0  # Symmetric

        voigt_col = voigt_index(dim, i, j)

        if not args.quiet:
            parprint(f"\nCase {case_idx + 1}: E_macro[{i},{j}] = 1", comm=comm)

        # Compute RHS into rhs_field
        compute_rhs(E_macro, rhs_field)

        # Initialize displacement to zero
        u_field.s[...] = 0.0

        # CG callback
        iteration_count = [0]  # Use list to allow modification in nested function

        def callback(iteration, state):
            iteration_count[0] = iteration
            if not args.quiet and iteration % 10 == 0:
                res_norm = float(arr.sqrt(state["rr"]))
                parprint(f"  CG iteration {iteration}: |r| = {res_norm:.6e}", comm=comm)

        # Solve K u = f using conjugate_gradients from Solvers.py
        try:
            conjugate_gradients(
                comm,
                fc,
                rhs_field,
                u_field,
                hessp=apply_stiffness,
                prec=prec,
                rtol=args.tol,
                callback=callback,
                maxiter=args.maxiter,
                timer=timer,
            )
            converged = True
        except RuntimeError as e:
            if "did not converge" in str(e):
                converged = False
            else:
                raise

        total_iterations += iteration_count[0]
        all_converged = all_converged and converged

        if not args.quiet:
            if converged:
                parprint(f"  CG converged in {iteration_count[0]} "
                         "iterations", comm=comm)
            else:
                parprint(f"  CG did not converge after {args.maxiter} "
                         "iterations", comm=comm)

        if args.kernel == "fused":
            # Fused, streaming homogenized stress: the operator computes the
            # local volume integral ∫ σ dV of σ = C:(E_macro + sym ∇u)
            # element-locally, with no global strain/stress field. Fill the
            # displacement ghosts the kernel reads, then reduce across ranks
            # and divide by the total volume.
            decomposition.communicate_ghosts(u_field)
            E_flat = [
                float(E_macro[ii, jj]) for ii in range(dim) for jj in range(dim)
            ]
            local_int = fused_stiffness_op.average_stress(
                u_field, lambda_field, mu_field, E_flat
            )
            sig_avg = np.zeros((dim, dim))
            for k in range(dim):
                for L in range(dim):
                    sig_avg[k, L] = comm.sum(local_int[k * dim + L])
            total_volume = np.prod(domain_size)
            sig_avg /= total_volume
        else:
            # Compute strain from solution
            compute_strain(u_field, strain_arr)

            # Add macroscopic strain to get total strain
            for ii in range(dim):
                for jj in range(dim):
                    strain_arr[ii, jj, ...] += E_macro[ii, jj]

            # Compute stress from total strain
            compute_stress(strain_arr, stress_arr, C_field)

            # Compute average stress (homogenized stress)
            # Σ_kl = (1/V) ∫ σ_kl dV = (1/V) Σ_q w_q * σ_kl(q)
            sig_avg = np.zeros((dim, dim))
            for k in range(dim):
                for L in range(dim):
                    local_sum = 0.0
                    for q in range(nb_quad):
                        if device.is_host:
                            local_sum += quad_weights[q] * np.sum(
                                stress_arr[k, L, q, ...])
                        else:
                            local_sum += quad_weights[q] * float(
                                arr.sum(stress_arr[k, L, q, ...])
                            )
                    sig_avg[k, L] = comm.sum(local_sum)

            # Normalize by total volume
            total_volume = np.prod(domain_size)
            sig_avg /= total_volume

        # Store in homogenized stiffness (column voigt_col)
        for k in range(dim):
            for L in range(dim):
                voigt_row = voigt_index(dim, k, L)
                # Only store unique components (upper triangle in tensor, all in Voigt)
                if k <= L:
                    C_eff[voigt_row, voigt_col] = sig_avg[k, L]

        if not args.quiet:
            if dim == 2:
                parprint(
                    f"  Average stress: xx={sig_avg[0, 0]:.6f}, "
                    f"yy={sig_avg[1, 1]:.6f}, xy={sig_avg[0, 1]:.6f}",
                    comm=comm,
                )
            else:
                parprint(
                    f"  Average stress: xx={sig_avg[0, 0]:.6f}, "
                    f"yy={sig_avg[1, 1]:.6f}, zz={sig_avg[2, 2]:.6f}",
                    comm=comm,
                )
                parprint(
                    f"                  yz={sig_avg[1, 2]:.6f}, "
                    f"xz={sig_avg[0, 2]:.6f}, xy={sig_avg[0, 1]:.6f}",
                    comm=comm,
                )

# Get timing information
elapsed_time = timer.get_time("total_solve")
# Stiffness is called in both startup and iteration phases
nb_stiffness_calls_startup = timer.get_calls("total_solve/startup/apply_stiffness")
nb_stiffness_calls_iter = timer.get_calls("total_solve/iteration/hessp/apply_stiffness")
nb_stiffness_calls = nb_stiffness_calls_startup + nb_stiffness_calls_iter
apply_stiffness_time_startup = timer.get_time("total_solve/startup/apply_stiffness")
apply_stiffness_time_iter = timer.get_time(
    "total_solve/iteration/hessp/apply_stiffness"
)
apply_stiffness_time = apply_stiffness_time_startup + apply_stiffness_time_iter

# Lattice updates per second (LUPS)
# One "lattice update" = one grid point processed in one stiffness call
total_lattice_updates = nb_grid_pts_total * nb_stiffness_calls
lups = total_lattice_updates / elapsed_time if elapsed_time > 0 else 0
apply_lups = (
    total_lattice_updates / apply_stiffness_time if apply_stiffness_time > 0 else 0
)

# Performance metrics
# Memory throughput estimate:
# - FEM gradient: reads neighbor values, writes gradient
# - Stress computation: reads strain, writes stress
# - Divergence: reads stress, writes force
# Approximate: 2 * dim * dim * nb_quad + dim values per grid point, each of the
# solver precision (8 bytes for double, 4 for single).
bytes_per_call = (
    nb_grid_pts_total * (2 * dim * dim * nb_quad + dim) * np.dtype(dtype).itemsize
)
total_bytes = nb_stiffness_calls * bytes_per_call
memory_throughput = total_bytes / elapsed_time if elapsed_time > 0 else 0

# FLOPS estimate (rough)
# - Gradient: ~dim * dim * nb_stencil_pts * 2 FLOPs per grid point
# - Stress: ~nb_voigt * nb_voigt * nb_quad FLOPs per grid point
# - Divergence: similar to gradient
flops_per_call = nb_grid_pts_total * (
    dim * dim * 10 + nb_voigt * nb_voigt * nb_quad * 2
)
total_flops = nb_stiffness_calls * flops_per_call
flops_rate = total_flops / elapsed_time if elapsed_time > 0 else 0

# Analytical bounds
# Compute global volume fraction via MPI reduction
local_phase_sum = np.sum(phase)
local_phase_count = phase.size
global_phase_sum = comm.sum(local_phase_sum)
global_phase_count = comm.sum(local_phase_count)
v_f = float(global_phase_sum / global_phase_count)  # Volume fraction of inclusion
E_m, E_i = args.E_matrix, args.E_inclusion
nu = args.nu
E_voigt = v_f * E_i + (1 - v_f) * E_m
E_reuss = 1.0 / (v_f / E_i + (1 - v_f) / E_m)
E_eff_approx = C_eff[0, 0] * (1 - nu**2)

if args.json or args.json_out:
    # JSON output
    # Timer's to_dict() includes PAPI data when available
    import benchmark_db

    peak_memory = benchmark_db.peak_memory_bytes(comm)
    results = {
        "config": {
            "nb_grid_pts": [int(x) for x in args.nb_grid_pts],
            "nb_grid_pts_total": int(nb_grid_pts_total),
            "dimensions": int(dim),
            "device": device.device_string,
            "maxiter": int(args.maxiter),
            "tolerance": float(args.tol),
            "E_matrix": float(args.E_matrix),
            "E_inclusion": float(args.E_inclusion),
            "nu": float(args.nu),
            "inclusion_type": args.inclusion_type,
            "inclusion_radius": float(args.inclusion_radius),
            "volume_fraction": float(v_f),
            "kernel": args.kernel,
            "preconditioner": args.preconditioner,
            "precision": args.precision,
            "host_layout": ("soa" if device.is_device else args.host_layout),
            "preconditioner_precision": np.dtype(prec_dtype).name,
            "scale_file": args.scale_file,
            # How the domain was actually split, not how it was asked for: the
            # FFT engine picks its own split and ignores suggest_subdivisions.
            "decomposition": "fft" if use_fft_decomposition else "cartesian",
            "mg_nu": int(args.mg_nu),
            "mg_cycles": int(args.mg_cycles),
            "nb_ranks": int(comm.size),
            "nb_subdivisions": [int(x) for x in decomposition.nb_subdivisions],
            "nb_subdomain_grid_pts": [
                int(x) for x in decomposition.nb_subdomain_grid_pts],
        },
        "results": {
            "total_cg_iterations": int(total_iterations),
            # False if a load case stopped at the iteration limit: the times
            # below are then not those of a solve
            "converged": bool(all_converged),
            "stiffness_calls": int(nb_stiffness_calls),
            "total_time_seconds": float(elapsed_time),
            "apply_stiffness_time_seconds": float(apply_stiffness_time),
            "total_lattice_updates": int(total_lattice_updates),
            "MLUPS": float(lups / 1e6),
            "GLUPS": float(lups / 1e9),
            "apply_MLUPS": float(apply_lups / 1e6),
            "apply_GLUPS": float(apply_lups / 1e9),
            "bytes_per_call": int(bytes_per_call),
            "total_bytes": int(total_bytes),
            "memory_throughput_GBps": float(memory_throughput / 1e9),
            # Peak memory, summed over the ranks. Host: resident set size.
            # Device: what muGrid's allocator handed out, CuPy's arrays
            # included (null on the CPU).
            "peak_host_memory_bytes": peak_memory["host"],
            "peak_device_memory_bytes": (
                peak_memory["device"] if device.is_device else None),
            "flops_per_call_estimated": int(flops_per_call),
            "total_flops_estimated": int(total_flops),
            "flops_rate_GFLOPs_estimated": float(flops_rate / 1e9),
            "C_eff": [
                [float(C_eff[i, j]) for j in range(nb_voigt)] for i in range(nb_voigt)
            ],
            "E_effective_approx": float(E_eff_approx),
            "E_voigt_bound": float(E_voigt),
            "E_reuss_bound": float(E_reuss),
        },
        "timing": timer.to_dict(),
    }
    payload = json.dumps(results, indent=2)
    if args.json:
        parprint(payload, comm=comm)
    if args.json_out and comm.rank == 0:
        with open(args.json_out, "w") as fh:
            fh.write(payload)
else:
    # Text output
    parprint("\n" + "=" * 60, comm=comm)
    parprint("Homogenized stiffness tensor (Voigt notation)", comm=comm)
    parprint("=" * 60, comm=comm)

    # Print header
    header = "      " + "".join(f"{lbl:>10}" for lbl in voigt_labels)
    parprint(header, comm=comm)

    # Print matrix
    for i, row_label in enumerate(voigt_labels):
        row = f"{row_label:>4}  " + "".join(
            f"{C_eff[i, j]:10.6f}" for j in range(nb_voigt)
        )
        parprint(row, comm=comm)

    parprint("\n" + "=" * 60, comm=comm)
    parprint("Comparison with analytical bounds", comm=comm)
    parprint("=" * 60, comm=comm)
    parprint(f"Volume fraction of inclusion: {v_f:.4f}", comm=comm)
    parprint(f"Voigt bound (upper): E = {E_voigt:.4f}", comm=comm)
    parprint(f"Reuss bound (lower): E = {E_reuss:.4f}", comm=comm)
    parprint(f"Effective E (approx from C_xxxx): E ≈ {E_eff_approx:.4f}", comm=comm)

    parprint("\n" + "=" * 60, comm=comm)
    parprint("Performance Summary", comm=comm)
    parprint("=" * 60, comm=comm)
    parprint(
        f"Grid size: {' x '.join(map(str, args.nb_grid_pts))} = "
        f"{nb_grid_pts_total:,} points",
        comm=comm,
    )
    parprint(f"Dimensions: {dim}D", comm=comm)
    parprint(f"Device: {device.device_string}", comm=comm)
    parprint(f"Total CG iterations: {total_iterations}", comm=comm)
    parprint(f"Stiffness operator calls: {nb_stiffness_calls}", comm=comm)
    parprint(f"Total time: {elapsed_time:.4f} seconds", comm=comm)

    parprint("\nLattice updates per second:", comm=comm)
    parprint(f"  Total lattice updates: {total_lattice_updates:,}", comm=comm)
    parprint(f"  LUPS: {lups / 1e6:.2f} MLUPS ({lups / 1e9:.4f} GLUPS)", comm=comm)

    parprint("\nMemory throughput (estimated):", comm=comm)
    parprint(f"  Bytes per stiffness call: {bytes_per_call / 1e6:.2f} MB", comm=comm)
    parprint(f"  Total bytes transferred: {total_bytes / 1e9:.2f} GB", comm=comm)
    parprint(f"  Throughput: {memory_throughput / 1e9:.2f} GB/s", comm=comm)

    parprint("\nFLOPS (estimated):", comm=comm)
    parprint(f"  FLOPs per stiffness call: {flops_per_call / 1e6:.2f} MFLOP", comm=comm)
    parprint(f"  Total FLOPs: {total_flops / 1e9:.2f} GFLOP", comm=comm)
    parprint(f"  FLOP rate: {flops_rate / 1e9:.2f} GFLOP/s", comm=comm)
    parprint("=" * 60, comm=comm)

    # Print hierarchical timing breakdown (includes PAPI data when enabled)
    timer.print_summary()

# Memory breakdown: muGrid Fields (per buffer) and, since use_cupy_allocator()
# routes fields through cupy's pool, the cupy pool live/reserved bytes (which
# include the fields) and the physical device usage. cupy-array bytes are thus
# (cupy pool live − muGrid Fields peak).
if args.profile_memory:
    rep = muGrid.memory_profiler.report(include_cupy_pool=True)
    parprint("\n" + "=" * 60, comm=comm)
    parprint("Memory profile", comm=comm)
    parprint("=" * 60, comm=comm)
    parprint(muGrid.memory_profiler.summary(), comm=comm)
    for name, s in rep.get("cupy_pool", {}).items():
        used = (s["device_total_bytes"] - s["device_free_bytes"]) / 1e6
        parprint(
            f"cupy pool [{name}]: live {s['used_bytes'] / 1e6:.1f} MB, "
            f"reserved {s['reserved_bytes'] / 1e6:.1f} MB  |  device used "
            f"{used:.1f} MB of {s['device_total_bytes'] / 1e6:.0f} MB",
            comm=comm,
        )

# Optional plotting (2D only)
if args.plot:
    if dim == 3:
        parprint("Warning: Plotting not supported for 3D grids", comm=comm)
    elif plt is None:
        parprint("Warning: matplotlib not available, cannot show plot", comm=comm)
    elif comm.rank == 0:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        # Microstructure
        ax = axes[0]
        im = ax.imshow(phase.T, origin="lower", cmap="viridis")
        ax.set_title("Microstructure (0=matrix, 1=inclusion)")
        plt.colorbar(im, ax=ax)

        # Stress xx from last load case (convert to numpy if on device). Only
        # the generic kernel keeps a resident stress field; the fused kernel
        # streams stress and never stores it, so there is nothing to plot.
        ax = axes[1]
        if stress_arr is not None:
            if device.is_host:
                sig_xx_avg = np.mean(stress_arr[0, 0, ...], axis=0)
            else:
                sig_xx_avg = np.mean(arr.asnumpy(stress_arr[0, 0, ...]), axis=0)
            im = ax.imshow(sig_xx_avg.T, origin="lower", cmap="RdBu_r")
            ax.set_title(r"$\sigma_{xx}$ (last load case)")
            plt.colorbar(im, ax=ax)
        else:
            ax.set_title(r"$\sigma_{xx}$ unavailable (fused kernel)")
            ax.text(0.5, 0.5, "run with -k generic\nto plot stress",
                    ha="center", va="center", transform=ax.transAxes)

        # Displacement magnitude from last load case
        ax = axes[2]
        if device.is_host:
            u_mag = np.sqrt(u_field.s[0, 0, ...] ** 2 + u_field.s[1, 0, ...] ** 2)
        else:
            u_s = arr.asnumpy(u_field.s)
            u_mag = np.sqrt(u_s[0, 0, ...] ** 2 + u_s[1, 0, ...] ** 2)
        im = ax.imshow(u_mag.T, origin="lower", cmap="viridis")
        ax.set_title("|u| (last load case)")
        plt.colorbar(im, ax=ax)

        plt.tight_layout()
        plt.show()
