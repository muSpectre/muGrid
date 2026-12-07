/**
 * @file   linalg.hh
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   29 Dec 2024
 *
 * @brief  Linear algebra operations for muGrid fields
 *
 * This module provides efficient linear algebra operations that operate
 * directly on muGrid fields, avoiding the overhead of creating non-contiguous
 * views. Operations follow the Array API specification where applicable:
 * https://data-apis.org/array-api/latest/
 *
 * Notation used throughout: a field holds, per pixel, `n_c` scalar entries
 * (components times sub-points). Its buffer covers the local subdomain
 * including ghost layers; the *interior* `Ω` is the set of pixels of the
 * local subdomain without ghosts. Reductions (vecdot, norm_sq, axpy_norm_sq,
 * pipelined_cg_dots) sum over `Ω` only, so that summing the local results
 * over all MPI ranks counts every grid point exactly once -- ghost pixels
 * duplicate data owned by a neighbouring rank. Updates (axpy, scal, axpby,
 * copy, cross, leray_project) act on the whole buffer: the buffer is
 * contiguous, so a single flat loop is cheaper than skipping ghosts, and the
 * ghost entries are refilled by the next ghost communication anyway. Every
 * operation is O(N) in the number of buffer entries and streams each operand
 * once (except where noted).
 *
 * Copyright © 2024 Lars Pastewka
 *
 * µGrid is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License as
 * published by the Free Software Foundation, either version 3, or (at
 * your option) any later version.
 *
 * µGrid is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with µGrid; see the file COPYING. If not, write to the
 * Free Software Foundation, Inc., 59 Temple Place - Suite 330,
 * Boston, MA 02111-1307, USA.
 *
 * Additional permission under GNU GPL version 3 section 7
 *
 * If you modify this Program, or any covered work, by linking or combining it
 * with proprietary FFT implementations or numerical libraries, containing parts
 * covered by the terms of those libraries' licenses, the licensors of this
 * Program grant you additional permission to convey the resulting work.
 *
 */

#ifndef SRC_LIBMUGRID_LINALG_LINALG_HH_
#define SRC_LIBMUGRID_LINALG_LINALG_HH_

#include "field/field_typed.hh"
#include "grid/strides.hh"

#include <array>
#include <string>

namespace muGrid {
namespace linalg {

/**
 * Result type of a reduction (vecdot, norm_sq, axpy_norm_sq,
 * pipelined_cg_dots) over a field of scalar type `T`: `Real32 -> Real`,
 * `Complex32 -> Complex`, every other type to itself.
 *
 * Single-precision reductions accumulate in double so a long running sum does
 * not lose its small-magnitude tail, and they *return* that double. Narrowing
 * back to `T` on return would overflow to infinity whenever the true value
 * exceeds the float32 range (~3.4e38), which a single-precision solve reaches
 * routinely on a large grid: the threshold on the field entries tightens as
 * `1/sqrt(N)` with the summation and again as `h^2` with the operator norm, so
 * it is some 500x tighter at 512^3 than at 64^3. The resulting `inf` is not a
 * loud failure -- in CG it appears as `pAp`, makes `alpha = rz/pAp` exactly
 * zero, and stalls the solve silently on an unmoving iterate. Returning the
 * accumulator type costs nothing (both narrow to a Python float at the binding
 * boundary anyway) and removes that failure mode entirely.
 */
template <typename T>
struct reduction_result {
    using type = T;
};
//! Single-precision real reductions return double precision.
template <>
struct reduction_result<Real32> {
    using type = Real;
};
//! Single-precision complex reductions return double precision.
template <>
struct reduction_result<Complex32> {
    using type = Complex;
};
//! Convenience alias for reduction_result<T>::type.
template <typename T>
using reduction_result_t = typename reduction_result<T>::type;

/**
 * Fused interior reduction for pipelined conjugate gradients.
 *
 * In a single pass over the interior region (reading r, u and w once each),
 * returns the three inner products needed per pipelined-CG iteration:
 *   {0} = Σ_{i∈Ω} r_i u_i   {1} = Σ_{i∈Ω} w_i u_i   {2} = Σ_{i∈Ω} r_i²
 * as local (not MPI-reduced) values, accumulated in double. On the GPU this
 * is one kernel launch and one device->host copy, where three separate
 * reductions would cost three launches and three blocking copies; the
 * copies are synchronisation points, so fusing them is what makes the
 * pipelined variant cheaper per iteration.
 *
 * Ghost regions are excluded, matching vecdot()/norm_sq(). Fields on a
 * LocalFieldCollection (which has no ghosts) are summed over their whole
 * buffer.
 *
 * @tparam T Scalar type (Real or Real32; there is no complex variant)
 * @tparam MemorySpace Memory space (HostSpace, CUDASpace, ROCmSpace)
 * @return The three products in reduction_result_t<T> (double precision for a
 *         single-precision field; see reduction_result)
 */
template <typename T, typename MemorySpace>
std::array<reduction_result_t<T>, 3> pipelined_cg_dots(
    const TypedField<T, MemorySpace>& r, const TypedField<T, MemorySpace>& u,
    const TypedField<T, MemorySpace>& w);

/**
 * Vector dot product on interior pixels only (excludes ghost regions).
 * Computes `Σ_{i∈Ω} Σ_c conj(a[c, i]) b[c, i]` over all interior pixels and
 * all components; `conj` is the identity for real fields, so the product is
 * bilinear for real and sesquilinear (conjugate-linear in `a`) for complex
 * fields, as in the Array API.
 *
 * The sum runs over the interior directly, never as full-buffer sum minus
 * ghost contribution: ghost pixels may hold large stale values (stencil
 * operators write into them), and the subtraction would then cancel
 * catastrophically, leaving an absolute error of order
 * `eps · ||ghosts||²` that can exceed a small converged residual and even
 * make a squared norm negative. Single-precision entries are widened to
 * double before they are multiplied, and the sum is accumulated in double
 * (see reduction_result).
 *
 * This function iterates only over the interior region of the field,
 * excluding ghost cells. This is essential for MPI-parallel computations
 * where ghost values are duplicated across processes.
 *
 * Following Array API vecdot semantics:
 * https://data-apis.org/array-api/latest/API_specification/generated/array_api.vecdot.html
 *
 * @tparam T Scalar type (Real, Complex, etc.)
 * @tparam MemorySpace Memory space (HostSpace, CUDASpace, ROCmSpace)
 * @param a First field
 * @param b Second field (must have same shape as a)
 * @return Scalar dot product (local, not MPI-reduced) in
 *         reduction_result_t<T> -- double precision for a single-precision
 *         field (see reduction_result)
 * @throws FieldError if fields have incompatible shapes or collections
 */
template <typename T, typename MemorySpace>
reduction_result_t<T> vecdot(const TypedField<T, MemorySpace>& a,
                             const TypedField<T, MemorySpace>& b);

/**
 * AXPY operation: y = alpha * x + y
 *
 * Operates on the FULL buffer (including ghost regions) for efficiency,
 * as the underlying memory is contiguous. Ghost values will typically
 * be overwritten by subsequent ghost communication anyway.
 *
 * @tparam T Scalar type (Real, Complex, etc.)
 * @tparam MemorySpace Memory space (HostSpace, CUDASpace, ROCmSpace)
 * @param alpha Scalar multiplier
 * @param x Input field
 * @param y Input/output field (modified in place)
 * @throws FieldError if fields have incompatible shapes
 */
template <typename T, typename MemorySpace>
void axpy(T alpha,
          const TypedField<T, MemorySpace>& x,
          TypedField<T, MemorySpace>& y);

/**
 * Scale operation: x = alpha * x
 *
 * Operates on the FULL buffer for efficiency.
 *
 * @tparam T Scalar type (Real, Complex, etc.)
 * @tparam MemorySpace Memory space (HostSpace, CUDASpace, ROCmSpace)
 * @param alpha Scalar multiplier
 * @param x Input/output field (modified in place)
 */
template <typename T, typename MemorySpace>
void scal(T alpha, TypedField<T, MemorySpace>& x);

/**
 * AXPBY operation: y = alpha * x + beta * y
 *
 * Combined scale-and-add that is more efficient than separate scal + axpy
 * because it reads and writes each element only once.
 *
 * Operates on the FULL buffer (including ghost regions) for efficiency.
 *
 * @tparam T Scalar type (Real, Complex, etc.)
 * @tparam MemorySpace Memory space (HostSpace, CUDASpace, ROCmSpace)
 * @param alpha Scalar multiplier for x
 * @param x Input field
 * @param beta Scalar multiplier for y
 * @param y Input/output field (modified in place)
 * @throws FieldError if fields have incompatible shapes
 */
template <typename T, typename MemorySpace>
void axpby(T alpha,
           const TypedField<T, MemorySpace>& x,
           T beta,
           TypedField<T, MemorySpace>& y);

/**
 * Copy operation: dst = src
 *
 * Operates on the FULL buffer.
 *
 * @tparam T Scalar type (Real, Complex, etc.)
 * @tparam MemorySpace Memory space (HostSpace, CUDASpace, ROCmSpace)
 * @param src Source field
 * @param dst Destination field (modified in place)
 * @throws FieldError if fields have incompatible shapes
 */
template <typename T, typename MemorySpace>
void copy(const TypedField<T, MemorySpace>& src,
          TypedField<T, MemorySpace>& dst);

/**
 * Squared L2 norm on interior pixels: `Σ_{i∈Ω} Σ_c |x[c, i]|²`
 *
 * Convenience function, equivalent to vecdot(x, x). Only iterates over the
 * interior region (excludes ghosts). For complex fields the result is
 * returned as a Complex whose imaginary part is zero (or rounding-level).
 *
 * @tparam T Scalar type (Real, Complex, etc.)
 * @tparam MemorySpace Memory space (HostSpace, CUDASpace, ROCmSpace)
 * @param x Input field
 * @return Squared norm (local, not MPI-reduced) in reduction_result_t<T> --
 *         double precision for a single-precision field (see
 *         reduction_result)
 */
template <typename T, typename MemorySpace>
reduction_result_t<T> norm_sq(const TypedField<T, MemorySpace>& x);

/**
 * Fused AXPY + norm_sq: y = alpha * x + y, returns `Σ_{i∈Ω} |y_i|²`
 * (interior only)
 *
 * Where the update and the reduction cover the same entries -- device
 * fields without ghosts -- both are done in a single pass through memory:
 * - axpy + norm_sq: 1 read of x, 2 reads of y, 1 write of y
 * - axpy_norm_sq:   1 read of x, 1 read of y, 1 write of y
 * On the host (Eigen's vectorised AXPY followed by the reduction) and for
 * fields with ghosts (full-buffer update, interior-only reduction) the two
 * steps are separate passes, with the same result.
 *
 * The AXPY operates on the FULL buffer, while the norm is computed only
 * over interior pixels (excludes ghost regions for MPI correctness).
 *
 * @tparam T Scalar type (Real, Complex, etc.)
 * @tparam MemorySpace Memory space (HostSpace, CUDASpace, ROCmSpace)
 * @param alpha Scalar multiplier
 * @param x Input field
 * @param y Input/output field (modified in place)
 * @return Squared norm of y after update (local, not MPI-reduced) in
 *         reduction_result_t<T> -- double precision for a single-precision
 *         field (see reduction_result). Note `alpha` stays `T`: it scales the
 *         field data, it is not part of the reduction.
 * @throws FieldError if fields have incompatible shapes
 */
template <typename T, typename MemorySpace>
reduction_result_t<T> axpy_norm_sq(T alpha,
                                   const TypedField<T, MemorySpace>& x,
                                   TypedField<T, MemorySpace>& y);

/* ---------------------------------------------------------------------- */
/* Kernels for bound-constrained optimisation                              */
/*                                                                         */
/* A box-constrained minimiser (muGrid.Optimize.l_bfgs_bounded) needs      */
/* three operations beyond the BLAS-like ones above. Each is one pass over */
/* the fields. The bounds are either two scalars or two fields; the scalar */
/* form needs no bound fields at all. Real and Real32 fields only.         */
/* ---------------------------------------------------------------------- */

/**
 * A variable counts as sitting on a bound when it is within this distance
 * of it. Zero: the minimisers clip their iterates, which puts a variable
 * exactly on its bound, and an absolute distance would pin variables of a
 * problem whose values are themselves that small.
 */
constexpr Real BOUND_TOLERANCE = 0.0;

/**
 * Largest absolute value `max_{i∈Ω} |x_i|` over the interior (ghosts
 * excluded), 0 for an empty field and NaN if an entry is NaN.
 *
 * @return the local maximum (not MPI-reduced), in double precision
 */
template <typename T, typename MemorySpace>
Real norm_inf(const TypedField<T, MemorySpace>& x);

/**
 * Step along a direction, projected onto the box:
 * `out = min(max(x + alpha * d, lower), upper)`, entry by entry.
 *
 * Operates on the full buffer. `out` may be one of the inputs.
 *
 * @param alpha step length
 * @param d direction
 * @param x start of the step
 * @param lower,upper the bounds; ±infinity for no bound
 * @param out the projected point
 */
template <typename T, typename MemorySpace>
void axpy_clip(T alpha,
               const TypedField<T, MemorySpace>& d,
               const TypedField<T, MemorySpace>& x,
               T lower, T upper,
               TypedField<T, MemorySpace>& out);

//! axpy_clip with one lower and one upper bound per entry.
template <typename T, typename MemorySpace>
void axpy_clip(T alpha,
               const TypedField<T, MemorySpace>& d,
               const TypedField<T, MemorySpace>& x,
               const TypedField<T, MemorySpace>& lower,
               const TypedField<T, MemorySpace>& upper,
               TypedField<T, MemorySpace>& out);

/**
 * Restrict a vector to the free variables of a box-constrained problem:
 * `out = 0` where the variable is bound-active, `out = v` elsewhere.
 *
 * A variable is bound-active when it sits on a bound and the objective
 * decreases only by leaving the box there:
 *
 *     x <= lower and gradient >= 0, or
 *     x >= upper and gradient <= 0.
 *
 * With `v = gradient` the result is the projected gradient, whose norm
 * measures how far `x` is from a constrained minimiser. With any other `v`
 * it applies the 0/1 projector onto the free variables. The set is
 * recomputed from `gradient` and `x` on every call, so no mask is stored.
 *
 * Operates on the full buffer. `out` may be `v`.
 *
 * @param gradient gradient of the objective at `x`
 * @param x current point
 * @param lower,upper the bounds; ±infinity for no bound
 * @param v vector to restrict
 * @param out the restricted vector
 */
template <typename T, typename MemorySpace>
void mask_bound_active(const TypedField<T, MemorySpace>& gradient,
                       const TypedField<T, MemorySpace>& x,
                       T lower, T upper,
                       const TypedField<T, MemorySpace>& v,
                       TypedField<T, MemorySpace>& out);

//! mask_bound_active with one lower and one upper bound per entry.
template <typename T, typename MemorySpace>
void mask_bound_active(const TypedField<T, MemorySpace>& gradient,
                       const TypedField<T, MemorySpace>& x,
                       const TypedField<T, MemorySpace>& lower,
                       const TypedField<T, MemorySpace>& upper,
                       const TypedField<T, MemorySpace>& v,
                       TypedField<T, MemorySpace>& out);

/* ---------------------------------------------------------------------- */
/* Kernels for L-BFGS in the free subspace                                 */
/*                                                                         */
/* muGrid.Optimize.l_bfgs_subspace keeps the set of free variables as a    */
/* field `mask` of the scalar type of the unknowns: 1 on a free variable,  */
/* 0 on a pinned one. The two-loop recursion then needs the curvature      */
/* pairs restricted to the free variables, without masked copies of them.  */
/* Real and Real32 fields only.                                            */
/* ---------------------------------------------------------------------- */

/**
 * Masked AXPY: `y += alpha * mask * x`, entry by entry.
 *
 * With a 0/1 `mask` this adds `alpha * x` on the entries where the mask is
 * one and leaves the others untouched. Operates on the full buffer.
 *
 * @param alpha scalar multiplier
 * @param mask field of weights (0 or 1 for a projector)
 * @param x input field
 * @param y input/output field
 */
template <typename T, typename MemorySpace>
void masked_axpy(T alpha,
                 const TypedField<T, MemorySpace>& mask,
                 const TypedField<T, MemorySpace>& x,
                 TypedField<T, MemorySpace>& y);

/**
 * Fused interior reduction for the first loop of the two-loop recursion in
 * the free subspace. In one pass over `mask`, `s`, `y` and `q` it returns
 *
 *     {0} = Σ mask s y    {1} = Σ mask s s    {2} = Σ mask y y    {3} = Σ s q
 *
 * over the interior (ghosts excluded), as local (not MPI-reduced) values
 * accumulated in double. The first three are the curvature of the pair
 * `(s, y)` on the free variables; the fourth is the plain inner product
 * (`q` is zero on the pinned variables already).
 */
template <typename T, typename MemorySpace>
std::array<Real, 4> masked_pair_dots(const TypedField<T, MemorySpace>& mask,
                                     const TypedField<T, MemorySpace>& s,
                                     const TypedField<T, MemorySpace>& y,
                                     const TypedField<T, MemorySpace>& q);

/**
 * Pin the free variables that sit on a bound while the direction `d` points
 * out of the box there:
 *
 *     mask != 0 and (x <= lower and d < 0, or
 *                    x >= upper and d > 0)
 *
 * On these entries `mask` and `d` are set to zero; all other entries are
 * left as they are. Operates on the full buffer. The number of entries
 * pinned follows from the sum of `mask` before and after.
 *
 * @param x current point
 * @param lower,upper the bounds; ±infinity for no bound
 * @param d direction (modified in place)
 * @param mask 0/1 field of the free variables (modified in place)
 */
template <typename T, typename MemorySpace>
void block_outward(const TypedField<T, MemorySpace>& x,
                   T lower, T upper,
                   TypedField<T, MemorySpace>& d,
                   TypedField<T, MemorySpace>& mask);

//! block_outward with one lower and one upper bound per entry.
template <typename T, typename MemorySpace>
void block_outward(const TypedField<T, MemorySpace>& x,
                   const TypedField<T, MemorySpace>& lower,
                   const TypedField<T, MemorySpace>& upper,
                   TypedField<T, MemorySpace>& d,
                   TypedField<T, MemorySpace>& mask);

/**
 * Scale operation with per-pixel multiplier: x[c, i] *= alpha[c, i].
 *
 * Overload of scal() where alpha generalizes from a scalar to a real
 * field on the same collection. A single-component alpha is broadcast
 * over the components of x (e.g. the inverse symbol of an operator in a
 * Fourier-space preconditioner); an alpha with the same number of
 * components as x is applied elementwise (e.g. a per-component Jacobi
 * diagonal). Operates on the FULL buffer; entries of alpha in ghost
 * pixels scale the corresponding ghost entries of x.
 *
 * @tparam MemorySpace Memory space (HostSpace, CUDASpace, ROCmSpace)
 * @param alpha Real field of multipliers (1 or x's number of components)
 * @param x Complex input/output field (modified in place)
 */
template <typename MemorySpace>
void scal(const TypedField<Real, MemorySpace>& alpha,
          TypedField<Complex, MemorySpace>& x);

/**
 * Scale operation with per-pixel multiplier: x[c, i] *= alpha[c, i].
 *
 * Real-field variant of the overload above, with the same broadcast
 * rules; together with copy() this runs a Jacobi preconditioner
 * entirely on the device.
 *
 * @tparam MemorySpace Memory space (HostSpace, CUDASpace, ROCmSpace)
 * @param alpha Real field of multipliers (1 or x's number of components)
 * @param x Real input/output field (modified in place)
 */
template <typename MemorySpace>
void scal(const TypedField<Real, MemorySpace>& alpha,
          TypedField<Real, MemorySpace>& x);

/**
 * Per-pixel three-vector cross product: out = a × b.
 *
 * Fused, single-pass kernel for three-component fields (e.g. the vorticity
 * `ik × û` and the Lamb vector `u × ω` of a pseudo-spectral solver). Computing
 * the cross product this way avoids the temporaries and the several array
 * passes that an `a[1]*b[2] - a[2]*b[1]`-style expression on field views would
 * allocate. Operates on the FULL buffer (ghosts included), matching the other
 * update operations. Honours both SoA and AoS storage orders.
 *
 * `out` must be a distinct field from `a` and `b`: a three-vector cross
 * product cannot be computed safely in place (the first written component
 * would be read back while forming the others).
 *
 * @tparam T Scalar type (Real or Complex)
 * @tparam MemorySpace Memory space (HostSpace, CUDASpace, ROCmSpace)
 * @param a First field (exactly 3 components)
 * @param b Second field (3 components, same collection as a)
 * @param out Output field (3 components, modified in place)
 * @throws FieldError on shape mismatch, wrong component count, or aliasing
 */
template <typename T, typename MemorySpace>
void cross(const TypedField<T, MemorySpace>& a,
           const TypedField<T, MemorySpace>& b,
           TypedField<T, MemorySpace>& out);

/**
 * Fused Leray (Helmholtz) projection update: out[c] -= k[c] * Σ_d invk[d] N[d].
 *
 * Removes the longitudinal (compressible) part of a Fourier-space vector field
 * in a single pass: with `k` the wavevector and `invk = k/|k|²`, subtracting
 * `k (k·N)/|k|²` projects `out` onto the divergence-free subspace. `k` and
 * `invk` are real per-pixel coefficient fields (three components); `N` and
 * `out` are the complex vector fields. Because the coefficients are real, the
 * real and imaginary parts are updated independently, so this also runs on the
 * device by operating on the underlying reals (cf. the field-valued `scal`).
 *
 * Computing the contraction and the rank-1 update together avoids the
 * intermediate `(invk·N)` scalar field and the broadcast multiply that the
 * array form allocates. Operates on the FULL buffer; `out` may alias `N`.
 *
 * @tparam MemorySpace Memory space (HostSpace, CUDASpace, ROCmSpace)
 * @param k Real wavevector field (3 components)
 * @param invk Real field k/|k|² (3 components, k=0 mode regularised by caller)
 * @param N Complex source vector field (3 components)
 * @param out Complex field updated in place (3 components)
 * @throws FieldError on shape mismatch or wrong component count
 */
template <typename MemorySpace>
void leray_project(const TypedField<Real, MemorySpace>& k,
                   const TypedField<Real, MemorySpace>& invk,
                   const TypedField<Complex, MemorySpace>& N,
                   TypedField<Complex, MemorySpace>& out);

//! Single-precision (Real32/Complex32) overloads of the field-valued scal and
//! the Leray projection (the spectral-solver / preconditioner kernels). The
//! Leray contraction `Σ_d invk[d] N[d]` is formed in double on host and
//! device; the field-valued scal is a plain elementwise product.
template <typename MemorySpace>
void scal(const TypedField<Real32, MemorySpace>& alpha,
          TypedField<Complex32, MemorySpace>& x);
template <typename MemorySpace>
void scal(const TypedField<Real32, MemorySpace>& alpha,
          TypedField<Real32, MemorySpace>& x);
template <typename MemorySpace>
void leray_project(const TypedField<Real32, MemorySpace>& k,
                   const TypedField<Real32, MemorySpace>& invk,
                   const TypedField<Complex32, MemorySpace>& N,
                   TypedField<Complex32, MemorySpace>& out);

namespace internal {

    //! Throw unless `f`'s pixels are stored densely. Every kernel that walks
    //! a field's buffer as a flat array -- the device's full-buffer
    //! operations, the field-valued scal, cross and leray_project -- takes
    //! element i for pixel i; on a collection with padded pixel strides it
    //! would silently read and write the padding. (The host's Eigen-based
    //! operations refuse such fields through eigen_vec().)
    template <typename AnyField>
    void check_contiguous(const char* op, const AnyField& f) {
        const auto& coll{f.get_collection()};
        if (!CcoordOps::is_buffer_contiguous(coll.get_pixels_shape(),
                                             coll.get_pixels_strides())) {
            throw FieldError(std::string(op) + ": field '" + f.get_name() +
                             "' does not have contiguous pixel storage, "
                             "which this operation requires");
        }
    }

    //! Validate the operands of pipelined_cg_dots against `r`: one
    //! collection, the same components and sub-points, dense storage. Shared
    //! by every precision and memory space, so none of them can skip it.
    template <typename AnyField>
    void check_pipelined_cg_operands(const AnyField& r, const AnyField& u,
                                     const AnyField& w) {
        for (const auto* other : {&u, &w}) {
            if (&other->get_collection() != &r.get_collection()) {
                throw FieldError(
                    "pipelined_cg_dots: fields must belong to the same "
                    "collection");
            }
            if (other->get_nb_components() != r.get_nb_components() ||
                other->get_nb_sub_pts() != r.get_nb_sub_pts()) {
                throw FieldError(
                    "pipelined_cg_dots: fields must have the same number of "
                    "components and sub-points");
            }
        }
        for (const auto* f : {&r, &u, &w}) {
            check_contiguous("pipelined_cg_dots", *f);
        }
    }

    //! Validate a field-valued alpha for scal(): same collection, same
    //! number of entries, and one or x's number of components
    template <typename AlphaField, typename XField>
    void check_field_alpha(const AlphaField& alpha, const XField& x) {
        check_contiguous("scal", alpha);
        check_contiguous("scal", x);
        if (&x.get_collection() != &alpha.get_collection()) {
            throw FieldError(
                "scal: fields must belong to the same collection");
        }
        if (alpha.get_nb_entries() != x.get_nb_entries()) {
            throw FieldError(
                "scal: fields must have the same number of entries");
        }
        if (alpha.get_nb_components() != 1 &&
            alpha.get_nb_components() != x.get_nb_components()) {
            throw FieldError(
                "scal: the field-valued alpha must have a single component "
                "(broadcast) or the same number of components as x");
        }
    }

    //! Validate that a field lives on the collection of `ref`, carries
    //! exactly three components and as many sub-points as `ref`, and is
    //! stored densely; used by cross() / leray_project(). They take the
    //! number of three-vectors from one operand, so a sub-point mismatch
    //! would read and write past the end of the others.
    template <typename AnyField, typename RefField>
    void check_three_vector(const char* op, const AnyField& f,
                            const RefField& ref) {
        if (&f.get_collection() != &ref.get_collection()) {
            throw FieldError(std::string(op) +
                             ": fields must belong to the same collection");
        }
        if (f.get_nb_components() != 3) {
            throw FieldError(std::string(op) +
                             ": fields must have exactly three components");
        }
        if (f.get_nb_sub_pts() != ref.get_nb_sub_pts()) {
            throw FieldError(std::string(op) +
                             ": fields must have the same number of "
                             "sub-points");
        }
        check_contiguous(op, f);
    }

}  // namespace internal

}  // namespace linalg
}  // namespace muGrid

#endif  // SRC_LIBMUGRID_LINALG_LINALG_HH_
