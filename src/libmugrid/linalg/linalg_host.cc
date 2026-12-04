/**
 * @file   linalg_host.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   29 Dec 2025
 *
 * @brief  CPU implementations of linear algebra operations for fields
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

#include "linalg/linalg.hh"
#include "collection/field_collection.hh"
#include "collection/field_collection_global.hh"
#include "core/exception.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <sstream>

namespace muGrid {
namespace linalg {

namespace internal {

// Sesquilinear product: conj(a)*b for complex, a*b for real.
template <typename T>
inline T conj_product(T a, T b) {
    if constexpr (std::is_same_v<T, Complex> ||
                  std::is_same_v<T, Complex32>) {
        return std::conj(a) * b;
    } else {
        return a * b;
    }
}

/**
 * Accumulator type for reductions: single-precision sums are promoted to
 * double precision (Real32 -> Real, Complex32 -> Complex) so a long running
 * sum does not lose its small-magnitude tail. For CG this keeps rr/rz/pAp
 * accurate enough that a float32 solve converges in the same number of
 * iterations as a float64 one.
 *
 * The accumulator is also what the reductions *return* — do not narrow back
 * to T on the way out. See linalg::reduction_result in linalg.hh for why:
 * the narrowing overflows to infinity on large single-precision solves, and
 * an infinite pAp stalls CG silently rather than reporting divergence. This
 * is an alias of that public trait so the two cannot drift apart.
 */
template <typename T>
using promoted_t = reduction_result_t<T>;

/**
 * True if the collection carries ghost buffers in any direction.
 */
inline bool has_ghosts(const GlobalFieldCollection& coll) {
    const auto& nb_ghosts_left = coll.get_nb_ghosts_left();
    const auto& nb_ghosts_right = coll.get_nb_ghosts_right();
    for (Dim_t d = 0; d < coll.get_spatial_dim(); ++d) {
        if (nb_ghosts_left[d] != 0 || nb_ghosts_right[d] != 0) {
            return true;
        }
    }
    return false;
}

/**
 * Throw unless the interior traversal of interior_vecdot and
 * interior_three_dots is valid for this layout. The traversal addresses
 * dofs as pixel_offset * nb_components_per_pixel + c, which is only valid
 * for array-of-structures storage. Scalar fields are layout-independent.
 */
inline void check_interior_reduction_layout(const GlobalFieldCollection& coll,
                                            Index_t nb_components_per_pixel,
                                            const char* name) {
    if (nb_components_per_pixel > 1 &&
        coll.get_storage_order() != StorageOrder::ArrayOfStructures) {
        std::stringstream error{};
        error << name
              << ": interior (ghost-skipping) reductions over fields with "
                 "more than one degree of freedom per pixel require "
                 "array-of-structures storage, but the field collection uses "
              << coll.get_storage_order() << " storage order";
        throw FieldError(error.str());
    }
}

/**
 * Dot product `Σ_{i∈Ω} Σ_c conj(a[c, i]) b[c, i]` over the interior
 * (non-ghost) region Ω, summed directly over the interior.
 *
 * It must not be computed as full-buffer product minus ghost contribution:
 * the ghost buffers can hold large stale data (stencil operators write
 * results into ghost pixels), so the subtraction cancels catastrophically
 * once the interior values are small. The result would carry an absolute
 * error of order eps * ||ghosts||^2, which swamps a converged CG residual
 * and can make a squared norm negative.
 *
 * Accumulates in promoted_t<T> (double for single-precision fields).
 */
template <typename T>
promoted_t<T> interior_vecdot(const T* a_data, const T* b_data,
                              const GlobalFieldCollection& coll,
                              Index_t nb_components_per_pixel) {
    const auto spatial_dim = coll.get_spatial_dim();
    const auto& nb_pts = coll.get_nb_subdomain_grid_pts_with_ghosts();
    const auto& nb_ghosts_left = coll.get_nb_ghosts_left();
    const auto& nb_ghosts_right = coll.get_nb_ghosts_right();
    const auto& strides = coll.get_pixels_with_ghosts().get_strides();

    if (spatial_dim < 1 || spatial_dim > 3) {
        throw FieldError("interior_vecdot only supports 1D, 2D and 3D fields");
    }
    check_interior_reduction_layout(coll, nb_components_per_pixel,
                                    "interior_vecdot");

    // Interior bounds; unused trailing dimensions degenerate to one pass
    Index_t start[3]{0, 0, 0};
    Index_t end[3]{1, 1, 1};
    Index_t stride[3]{0, 0, 0};
    for (Dim_t d = 0; d < spatial_dim; ++d) {
        start[d] = nb_ghosts_left[d];
        end[d] = nb_pts[d] - nb_ghosts_right[d];
        stride[d] = strides[d];
    }

    using Acc = promoted_t<T>;
    Acc result{0};
    if (stride[0] == 1) {
        // x fastest with unit pixel stride: the interior of one grid row is a
        // single contiguous segment of nnx * nb_components_per_pixel values.
        // Reduce it with a vectorized Eigen dot (promoted accumulation) and
        // sum the per-row results in the promoted type — the scalar
        // pixel-by-pixel loop below runs ~4x under memory bandwidth.
        const Index_t row_len = (end[0] - start[0]) * nb_components_per_pixel;
        for (Index_t iz = start[2]; iz < end[2]; ++iz) {
            for (Index_t iy = start[1]; iy < end[1]; ++iy) {
                const Index_t offset =
                    (start[0] + iy * stride[1] + iz * stride[2]) *
                    nb_components_per_pixel;
                Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>> row_a(
                    a_data + offset, row_len);
                Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>> row_b(
                    b_data + offset, row_len);
                if constexpr (std::is_same_v<Acc, T>) {
                    result += row_a.dot(row_b);
                } else {
                    result += row_a.template cast<Acc>().dot(
                        row_b.template cast<Acc>());
                }
            }
        }
        return result;
    }
    for (Index_t iz = start[2]; iz < end[2]; ++iz) {
        for (Index_t iy = start[1]; iy < end[1]; ++iy) {
            for (Index_t ix = start[0]; ix < end[0]; ++ix) {
                const Index_t offset =
                    (ix * stride[0] + iy * stride[1] + iz * stride[2]) *
                    nb_components_per_pixel;
                for (Index_t c = 0; c < nb_components_per_pixel; ++c) {
                    // Widen *before* multiplying: conj_product returns T, so
                    // multiplying first would round each product to fp32 and
                    // reintroduce the very error the promoted accumulator is
                    // here to avoid (and can overflow fp32 for large entries).
                    result += conj_product(static_cast<Acc>(a_data[offset + c]),
                                           static_cast<Acc>(b_data[offset + c]));
                }
            }
        }
    }
    return result;
}

/**
 * Fused interior reduction: {(r,u), (w,u), (r,r)} in a single pass, reading
 * r, u and w once each. Mirrors interior_vecdot's bounds/stride handling.
 */
template <typename T>
std::array<promoted_t<T>, 3> interior_three_dots(
    const T* r_data, const T* u_data, const T* w_data,
    const GlobalFieldCollection& coll, Index_t nb_components_per_pixel) {
    const auto spatial_dim = coll.get_spatial_dim();
    const auto& nb_pts = coll.get_nb_subdomain_grid_pts_with_ghosts();
    const auto& nb_ghosts_left = coll.get_nb_ghosts_left();
    const auto& nb_ghosts_right = coll.get_nb_ghosts_right();
    const auto& strides = coll.get_pixels_with_ghosts().get_strides();

    if (spatial_dim < 1 || spatial_dim > 3) {
        throw FieldError("interior_three_dots only supports 1D, 2D and 3D fields");
    }
    check_interior_reduction_layout(coll, nb_components_per_pixel,
                                    "interior_three_dots");

    Index_t start[3]{0, 0, 0};
    Index_t end[3]{1, 1, 1};
    Index_t stride[3]{0, 0, 0};
    for (Dim_t d = 0; d < spatial_dim; ++d) {
        start[d] = nb_ghosts_left[d];
        end[d] = nb_pts[d] - nb_ghosts_right[d];
        stride[d] = strides[d];
    }

    using Acc = promoted_t<T>;
    Acc ru{0}, wu{0}, rr{0};
    for (Index_t iz = start[2]; iz < end[2]; ++iz) {
        for (Index_t iy = start[1]; iy < end[1]; ++iy) {
            for (Index_t ix = start[0]; ix < end[0]; ++ix) {
                const Index_t offset =
                    (ix * stride[0] + iy * stride[1] + iz * stride[2]) *
                    nb_components_per_pixel;
                for (Index_t c = 0; c < nb_components_per_pixel; ++c) {
                    // Widen before multiplying — see interior_vecdot.
                    const Acc rv = static_cast<Acc>(r_data[offset + c]);
                    const Acc uv = static_cast<Acc>(u_data[offset + c]);
                    const Acc wv = static_cast<Acc>(w_data[offset + c]);
                    ru += conj_product(rv, uv);
                    wu += conj_product(wv, uv);
                    rr += conj_product(rv, rv);
                }
            }
        }
    }
    return {ru, wu, rr};
}

/**
 * Full contiguous-buffer reductions with promoted accumulation (see
 * promoted_t<T>): Eigen evaluates the cast lazily, so a single-precision
 * reduction still streams fp32 from memory but accumulates in double.
 */
template <typename T>
promoted_t<T> full_vecdot(const TypedField<T, HostSpace>& a,
                          const TypedField<T, HostSpace>& b) {
    using Acc = promoted_t<T>;
    if constexpr (std::is_same_v<Acc, T>) {
        return a.eigen_vec().dot(b.eigen_vec());
    } else {
        return a.eigen_vec().template cast<Acc>().dot(
            b.eigen_vec().template cast<Acc>());
    }
}

template <typename T>
promoted_t<T> full_norm_sq(const TypedField<T, HostSpace>& x) {
    using Acc = promoted_t<T>;
    if constexpr (std::is_same_v<Acc, T>) {
        return x.eigen_vec().squaredNorm();
    } else {
        return x.eigen_vec().template cast<Acc>().squaredNorm();
    }
}

/* ---------------------------------------------------------------------- */
/* Host operation bodies.                                                  */
/*                                                                         */
/* Each operation is written once as a function template over the scalar   */
/* type; the public <T, HostSpace> entry points below are thin delegators.  */
/* The Real and Complex paths differ only in the scalar type and the        */
/* sesquilinear product (interior_vecdot/conj_product handle the latter),   */
/* so a single body serves both — there is no per-type copy to keep in      */
/* sync. This mirrors the cross_host<T> pattern further down.               */
/* ---------------------------------------------------------------------- */

template <typename T>
promoted_t<T> vecdot_host(const TypedField<T, HostSpace>& a,
                          const TypedField<T, HostSpace>& b) {
    if (&a.get_collection() != &b.get_collection()) {
        throw FieldError("vecdot: fields must belong to the same collection");
    }
    if (a.get_nb_components() != b.get_nb_components()) {
        throw FieldError("vecdot: fields must have the same number of components");
    }
    if (a.get_nb_sub_pts() != b.get_nb_sub_pts()) {
        throw FieldError("vecdot: fields must have the same number of sub-points");
    }

    const auto& coll = a.get_collection();
    if (coll.get_domain() == FieldCollection::ValidityDomain::Global) {
        const auto& global_coll = static_cast<const GlobalFieldCollection&>(coll);
        if (!has_ghosts(global_coll)) {
            return full_vecdot(a, b);
        }
        const Index_t nb_components_per_pixel =
            a.get_nb_components() * a.get_nb_sub_pts();
        // Sum the interior directly; full-buffer-minus-ghosts cancels
        // catastrophically when the interior values are small
        return interior_vecdot(a.data(), b.data(), global_coll,
                               nb_components_per_pixel);
    }
    // LocalFieldCollection: no ghosts, use Eigen
    return full_vecdot(a, b);
}

template <typename T>
void axpy_host(T alpha, const TypedField<T, HostSpace>& x,
               TypedField<T, HostSpace>& y) {
    if (&x.get_collection() != &y.get_collection()) {
        throw FieldError("axpy: fields must belong to the same collection");
    }
    if (x.get_nb_entries() != y.get_nb_entries() ||
        x.get_nb_components() != y.get_nb_components()) {
        throw FieldError("axpy: fields must have the same number of entries");
    }
    // Operate on full buffer using Eigen (contiguous, fast)
    y.eigen_vec() += alpha * x.eigen_vec();
}

template <typename T>
void scal_host(T alpha, TypedField<T, HostSpace>& x) {
    // Operate on full buffer using Eigen
    x.eigen_vec() *= alpha;
}

template <typename T>
void axpby_host(T alpha, const TypedField<T, HostSpace>& x, T beta,
                TypedField<T, HostSpace>& y) {
    if (&x.get_collection() != &y.get_collection()) {
        throw FieldError("axpby: fields must belong to the same collection");
    }
    if (x.get_nb_entries() != y.get_nb_entries() ||
        x.get_nb_components() != y.get_nb_components()) {
        throw FieldError("axpby: fields must have the same number of entries");
    }
    // Operate on full buffer using Eigen (contiguous, fast): y = a*x + b*y
    y.eigen_vec() = alpha * x.eigen_vec() + beta * y.eigen_vec();
}

template <typename T>
void copy_host(const TypedField<T, HostSpace>& src,
               TypedField<T, HostSpace>& dst) {
    if (&src.get_collection() != &dst.get_collection()) {
        throw FieldError("copy: fields must belong to the same collection");
    }
    if (src.get_nb_entries() != dst.get_nb_entries() ||
        src.get_nb_components() != dst.get_nb_components()) {
        throw FieldError("copy: fields must have the same number of entries");
    }
    // Operate on full buffer using Eigen
    dst.eigen_vec() = src.eigen_vec();
}

template <typename T>
promoted_t<T> norm_sq_host(const TypedField<T, HostSpace>& x) {
    const auto& coll = x.get_collection();
    if (coll.get_domain() == FieldCollection::ValidityDomain::Global) {
        const auto& global_coll = static_cast<const GlobalFieldCollection&>(coll);
        if (!has_ghosts(global_coll)) {
            return full_norm_sq(x);
        }
        const Index_t nb_components_per_pixel =
            x.get_nb_components() * x.get_nb_sub_pts();
        // Sum the interior directly; full-buffer-minus-ghosts cancels
        // catastrophically when the interior values are small. For complex
        // fields x^H x is real, but the summed conj products can carry a
        // rounding imaginary part (FMA contraction); drop it.
        const auto sum{interior_vecdot(x.data(), x.data(), global_coll,
                                       nb_components_per_pixel)};
        if constexpr (std::is_same_v<promoted_t<T>, std::complex<double>>) {
            return promoted_t<T>{std::real(sum), 0};
        } else {
            return sum;
        }
    }
    // LocalFieldCollection: no ghosts, use Eigen
    return full_norm_sq(x);
}

template <typename T>
promoted_t<T> axpy_norm_sq_host(T alpha, const TypedField<T, HostSpace>& x,
                                TypedField<T, HostSpace>& y) {
    if (&x.get_collection() != &y.get_collection()) {
        throw FieldError("axpy_norm_sq: fields must belong to the same collection");
    }
    if (x.get_nb_entries() != y.get_nb_entries() ||
        x.get_nb_components() != y.get_nb_components()) {
        throw FieldError("axpy_norm_sq: fields must have the same number of entries");
    }

    // Two passes: Eigen's vectorised AXPY, then the reduction. A single-pass
    // fusion would need a hand-written loop in place of Eigen's
    // vectorised expression.
    y.eigen_vec() += alpha * x.eigen_vec();

    const auto& coll = x.get_collection();
    // For GlobalFieldCollection, sum the interior directly; computing the
    // full-buffer norm and subtracting the ghost contribution cancels
    // catastrophically when the interior values are small
    if (coll.get_domain() == FieldCollection::ValidityDomain::Global) {
        const auto& global_coll = static_cast<const GlobalFieldCollection&>(coll);
        if (!has_ghosts(global_coll)) {
            return full_norm_sq(y);
        }
        const Index_t nb_components_per_pixel =
            x.get_nb_components() * x.get_nb_sub_pts();
        return interior_vecdot(y.data(), y.data(), global_coll,
                               nb_components_per_pixel);
    }
    return full_norm_sq(y);
}

// Field-valued scal: x[c, i] *= alpha[c, i], templated on x's scalar type.
// alpha is always Real; a single-component alpha broadcasts over components.
template <typename TA, typename TX>
void scal_field_host(const TypedField<TA, HostSpace>& alpha,
                     TypedField<TX, HostSpace>& x) {
    check_field_alpha(alpha, x);

    const Index_t npix = x.get_nb_entries();
    const Index_t ncomp = x.get_nb_components();
    TX* xd = x.view().data();
    const TA* ad = alpha.view().data();

    if (alpha.get_nb_components() == ncomp) {
        // Elementwise: alpha and x share the same buffer layout
        for (Index_t i{0}; i < npix * ncomp; ++i) {
            xd[i] *= ad[i];
        }
    } else if (x.get_storage_order() == StorageOrder::StructureOfArrays) {
        for (Index_t c{0}; c < ncomp; ++c) {
            TX* xc = xd + c * npix;
            for (Index_t i{0}; i < npix; ++i) {
                xc[i] *= ad[i];
            }
        }
    } else {
        for (Index_t i{0}; i < npix; ++i) {
            for (Index_t c{0}; c < ncomp; ++c) {
                xd[i * ncomp + c] *= ad[i];
            }
        }
    }
}

}  // namespace internal

/* ---------------------------------------------------------------------- */
/* Public entry points: thin <T, HostSpace> delegators to the bodies above.*/
/* These specializations are the host ABI surface that linalg.hh declares. */
/* ---------------------------------------------------------------------- */

template <>
Real vecdot<Real, HostSpace>(const TypedField<Real, HostSpace>& a,
                             const TypedField<Real, HostSpace>& b) {
    return internal::vecdot_host(a, b);
}
template <>
Complex vecdot<Complex, HostSpace>(const TypedField<Complex, HostSpace>& a,
                                   const TypedField<Complex, HostSpace>& b) {
    return internal::vecdot_host(a, b);
}

template <>
void axpy<Real, HostSpace>(Real alpha, const TypedField<Real, HostSpace>& x,
                           TypedField<Real, HostSpace>& y) {
    internal::axpy_host(alpha, x, y);
}
template <>
void axpy<Complex, HostSpace>(Complex alpha,
                              const TypedField<Complex, HostSpace>& x,
                              TypedField<Complex, HostSpace>& y) {
    internal::axpy_host(alpha, x, y);
}

template <>
void scal<Real, HostSpace>(Real alpha, TypedField<Real, HostSpace>& x) {
    internal::scal_host(alpha, x);
}
template <>
void scal<Complex, HostSpace>(Complex alpha, TypedField<Complex, HostSpace>& x) {
    internal::scal_host(alpha, x);
}

template <>
void axpby<Real, HostSpace>(Real alpha, const TypedField<Real, HostSpace>& x,
                            Real beta, TypedField<Real, HostSpace>& y) {
    internal::axpby_host(alpha, x, beta, y);
}
template <>
void axpby<Complex, HostSpace>(Complex alpha,
                               const TypedField<Complex, HostSpace>& x,
                               Complex beta, TypedField<Complex, HostSpace>& y) {
    internal::axpby_host(alpha, x, beta, y);
}

template <>
void copy<Real, HostSpace>(const TypedField<Real, HostSpace>& src,
                           TypedField<Real, HostSpace>& dst) {
    internal::copy_host(src, dst);
}
template <>
void copy<Complex, HostSpace>(const TypedField<Complex, HostSpace>& src,
                              TypedField<Complex, HostSpace>& dst) {
    internal::copy_host(src, dst);
}

template <>
Real norm_sq<Real, HostSpace>(const TypedField<Real, HostSpace>& x) {
    return internal::norm_sq_host(x);
}
template <>
Complex norm_sq<Complex, HostSpace>(const TypedField<Complex, HostSpace>& x) {
    return internal::norm_sq_host(x);
}

template <>
std::array<Real, 3> pipelined_cg_dots<Real, HostSpace>(
    const TypedField<Real, HostSpace>& r, const TypedField<Real, HostSpace>& u,
    const TypedField<Real, HostSpace>& w) {
    internal::check_pipelined_cg_operands(r, u, w);
    const auto& coll = r.get_collection();
    const Index_t nb_components_per_pixel =
        r.get_nb_components() * r.get_nb_sub_pts();
    if (coll.get_domain() == FieldCollection::ValidityDomain::Global) {
        const auto& global_coll = static_cast<const GlobalFieldCollection&>(coll);
        return internal::interior_three_dots(r.data(), u.data(), w.data(),
                                             global_coll,
                                             nb_components_per_pixel);
    }
    // LocalFieldCollection: no ghosts, use the per-pair Eigen reductions
    return {r.eigen_vec().dot(u.eigen_vec()), w.eigen_vec().dot(u.eigen_vec()),
            r.eigen_vec().squaredNorm()};
}

template <>
Real axpy_norm_sq<Real, HostSpace>(Real alpha,
                                   const TypedField<Real, HostSpace>& x,
                                   TypedField<Real, HostSpace>& y) {
    return internal::axpy_norm_sq_host(alpha, x, y);
}
template <>
Complex axpy_norm_sq<Complex, HostSpace>(Complex alpha,
                                         const TypedField<Complex, HostSpace>& x,
                                         TypedField<Complex, HostSpace>& y) {
    return internal::axpy_norm_sq_host(alpha, x, y);
}

/* -- Single-precision (Real32 / Complex32) generic-op specializations ------ */
#define MUGRID_LINALG_HOST_SPECIALIZATIONS(T)                                  \
    template <>                                                                \
    reduction_result_t<T> vecdot<T, HostSpace>(                                \
        const TypedField<T, HostSpace>& a,                                     \
        const TypedField<T, HostSpace>& b) {                                   \
        return internal::vecdot_host(a, b);                                    \
    }                                                                          \
    template <>                                                                \
    reduction_result_t<T> norm_sq<T, HostSpace>(                               \
        const TypedField<T, HostSpace>& x) {                                   \
        return internal::norm_sq_host(x);                                      \
    }                                                                          \
    template <>                                                                \
    void axpy<T, HostSpace>(T alpha, const TypedField<T, HostSpace>& x,        \
                            TypedField<T, HostSpace>& y) {                     \
        internal::axpy_host(alpha, x, y);                                      \
    }                                                                          \
    template <>                                                                \
    void scal<T, HostSpace>(T alpha, TypedField<T, HostSpace>& x) {            \
        internal::scal_host(alpha, x);                                         \
    }                                                                          \
    template <>                                                                \
    void axpby<T, HostSpace>(T alpha, const TypedField<T, HostSpace>& x,       \
                             T beta, TypedField<T, HostSpace>& y) {            \
        internal::axpby_host(alpha, x, beta, y);                              \
    }                                                                          \
    template <>                                                                \
    void copy<T, HostSpace>(const TypedField<T, HostSpace>& src,               \
                            TypedField<T, HostSpace>& dst) {                   \
        internal::copy_host(src, dst);                                         \
    }                                                                          \
    template <>                                                                \
    reduction_result_t<T> axpy_norm_sq<T, HostSpace>(                          \
        T alpha, const TypedField<T, HostSpace>& x,                            \
        TypedField<T, HostSpace>& y) {                                         \
        return internal::axpy_norm_sq_host(alpha, x, y);                       \
    }
MUGRID_LINALG_HOST_SPECIALIZATIONS(Real32)
MUGRID_LINALG_HOST_SPECIALIZATIONS(Complex32)
#undef MUGRID_LINALG_HOST_SPECIALIZATIONS

// pipelined_cg_dots: single-precision real path (mirrors the Real body).
template <>
std::array<Real, 3> pipelined_cg_dots<Real32, HostSpace>(
    const TypedField<Real32, HostSpace>& r,
    const TypedField<Real32, HostSpace>& u,
    const TypedField<Real32, HostSpace>& w) {
    // The same operand checks as every other precision: the traversal takes
    // its extent from r, so a u or w with fewer entries would be read past
    // its end.
    internal::check_pipelined_cg_operands(r, u, w);
    const auto& coll = r.get_collection();
    const Index_t nb_components_per_pixel =
        r.get_nb_components() * r.get_nb_sub_pts();
    if (coll.get_domain() == FieldCollection::ValidityDomain::Global) {
        const auto& global_coll = static_cast<const GlobalFieldCollection&>(coll);
        return internal::interior_three_dots(r.data(), u.data(), w.data(),
                                             global_coll,
                                             nb_components_per_pixel);
    }
    // LocalFieldCollection: no ghosts. Cast to double *before* the dots —
    // an fp32 Eigen reduction here would lose the very accuracy the interior
    // path is careful to keep.
    const auto rd{r.eigen_vec().template cast<Real>()};
    const auto ud{u.eigen_vec().template cast<Real>()};
    const auto wd{w.eigen_vec().template cast<Real>()};
    return {rd.dot(ud), wd.dot(ud), rd.squaredNorm()};
}

template <>
void scal<HostSpace>(const TypedField<Real, HostSpace>& alpha,
                     TypedField<Complex, HostSpace>& x) {
    internal::scal_field_host(alpha, x);
}
template <>
void scal<HostSpace>(const TypedField<Real, HostSpace>& alpha,
                     TypedField<Real, HostSpace>& x) {
    internal::scal_field_host(alpha, x);
}
template <>
void scal<HostSpace>(const TypedField<Real32, HostSpace>& alpha,
                     TypedField<Complex32, HostSpace>& x) {
    internal::scal_field_host(alpha, x);
}
template <>
void scal<HostSpace>(const TypedField<Real32, HostSpace>& alpha,
                     TypedField<Real32, HostSpace>& x) {
    internal::scal_field_host(alpha, x);
}

/* ---------------------------------------------------------------------- */
/* Fused per-pixel vector kernels                                          */
/* ---------------------------------------------------------------------- */

namespace internal {

// out = a x b for the npix three-vectors held by the buffers. `soa` selects
// the storage order: SoA keeps each component in a contiguous block of npix
// values, AoS interleaves the three components of a pixel.
template <typename T>
void cross_buffers(const T* a, const T* b, T* out, Index_t npix, bool soa) {
    if (soa) {
        const T* a0 = a; const T* a1 = a + npix; const T* a2 = a + 2 * npix;
        const T* b0 = b; const T* b1 = b + npix; const T* b2 = b + 2 * npix;
        T* o0 = out; T* o1 = out + npix; T* o2 = out + 2 * npix;
        for (Index_t i{0}; i < npix; ++i) {
            o0[i] = a1[i] * b2[i] - a2[i] * b1[i];
            o1[i] = a2[i] * b0[i] - a0[i] * b2[i];
            o2[i] = a0[i] * b1[i] - a1[i] * b0[i];
        }
    } else {
        for (Index_t i{0}; i < npix; ++i) {
            const T* A = a + 3 * i; const T* B = b + 3 * i; T* O = out + 3 * i;
            O[0] = A[1] * B[2] - A[2] * B[1];
            O[1] = A[2] * B[0] - A[0] * B[2];
            O[2] = A[0] * B[1] - A[1] * B[0];
        }
    }
}

// out[c] -= k[c] * sum_d(invk[d] * N[d]) for the npix three-vectors. The
// projection is formed in double whatever the field precision, as on the
// device, so host and device agree and the contraction keeps double
// accuracy for single-precision fields.
template <typename RT, typename CT>
void leray_buffers(const RT* k, const RT* invk, const CT* N,
                   CT* out, Index_t npix, bool soa) {
    using Acc = std::complex<double>;
    auto project = [](const RT* K, const RT* IK, const CT* const NN[3],
                      CT* const O[3]) {
        const Acc s{static_cast<double>(IK[0]) * Acc(NN[0][0]) +
                    static_cast<double>(IK[1]) * Acc(NN[1][0]) +
                    static_cast<double>(IK[2]) * Acc(NN[2][0])};
        for (int c{0}; c < 3; ++c) {
            O[c][0] = CT(Acc(O[c][0]) - static_cast<double>(K[c]) * s);
        }
    };
    if (soa) {
        for (Index_t i{0}; i < npix; ++i) {
            const RT K[3]{k[i], k[npix + i], k[2 * npix + i]};
            const RT IK[3]{invk[i], invk[npix + i], invk[2 * npix + i]};
            const CT* const NN[3]{N + i, N + npix + i, N + 2 * npix + i};
            CT* const O[3]{out + i, out + npix + i, out + 2 * npix + i};
            project(K, IK, NN, O);
        }
    } else {
        for (Index_t i{0}; i < npix; ++i) {
            const CT* const NN[3]{N + 3 * i, N + 3 * i + 1, N + 3 * i + 2};
            CT* const O[3]{out + 3 * i, out + 3 * i + 1, out + 3 * i + 2};
            project(k + 3 * i, invk + 3 * i, NN, O);
        }
    }
}

}  // namespace internal

/* ---------------------------------------------------------------------- */
template <typename T>
static void cross_host(const TypedField<T, HostSpace>& a,
                       const TypedField<T, HostSpace>& b,
                       TypedField<T, HostSpace>& out) {
    internal::check_three_vector("cross", a, a);
    internal::check_three_vector("cross", b, a);
    internal::check_three_vector("cross", out, a);
    const Index_t npix = a.get_nb_entries();
    // An empty subdomain (e.g. an MPI rank with no local pixels) has nothing to
    // compute. Skip it, including the aliasing check below: empty fields share a
    // null data pointer, so that check would otherwise fire spuriously.
    if (npix == 0) {
        return;
    }
    if (out.view().data() == a.view().data() ||
        out.view().data() == b.view().data()) {
        throw FieldError(
            "cross: output must be a field distinct from both inputs");
    }
    const bool soa =
        (out.get_storage_order() == StorageOrder::StructureOfArrays);
    internal::cross_buffers<T>(a.view().data(), b.view().data(),
                               out.view().data(), npix, soa);
}

template <>
void cross<Real, HostSpace>(const TypedField<Real, HostSpace>& a,
                            const TypedField<Real, HostSpace>& b,
                            TypedField<Real, HostSpace>& out) {
    cross_host(a, b, out);
}

template <>
void cross<Complex, HostSpace>(const TypedField<Complex, HostSpace>& a,
                               const TypedField<Complex, HostSpace>& b,
                               TypedField<Complex, HostSpace>& out) {
    cross_host(a, b, out);
}

template <>
void cross<Real32, HostSpace>(const TypedField<Real32, HostSpace>& a,
                              const TypedField<Real32, HostSpace>& b,
                              TypedField<Real32, HostSpace>& out) {
    cross_host(a, b, out);
}
template <>
void cross<Complex32, HostSpace>(const TypedField<Complex32, HostSpace>& a,
                                 const TypedField<Complex32, HostSpace>& b,
                                 TypedField<Complex32, HostSpace>& out) {
    cross_host(a, b, out);
}

/* ---------------------------------------------------------------------- */
template <>
void leray_project<HostSpace>(const TypedField<Real, HostSpace>& k,
                              const TypedField<Real, HostSpace>& invk,
                              const TypedField<Complex, HostSpace>& N,
                              TypedField<Complex, HostSpace>& out) {
    internal::check_three_vector("leray_project", k, out);
    internal::check_three_vector("leray_project", invk, out);
    internal::check_three_vector("leray_project", N, out);
    internal::check_three_vector("leray_project", out, out);
    // k, invk, N and out share a collection, hence a storage order.
    const Index_t npix = out.get_nb_entries();
    const bool soa =
        (out.get_storage_order() == StorageOrder::StructureOfArrays);
    internal::leray_buffers(k.view().data(), invk.view().data(),
                            N.view().data(), out.view().data(), npix, soa);
}

template <>
void leray_project<HostSpace>(const TypedField<Real32, HostSpace>& k,
                              const TypedField<Real32, HostSpace>& invk,
                              const TypedField<Complex32, HostSpace>& N,
                              TypedField<Complex32, HostSpace>& out) {
    internal::check_three_vector("leray_project", k, out);
    internal::check_three_vector("leray_project", invk, out);
    internal::check_three_vector("leray_project", N, out);
    internal::check_three_vector("leray_project", out, out);
    const Index_t npix = out.get_nb_entries();
    const bool soa =
        (out.get_storage_order() == StorageOrder::StructureOfArrays);
    internal::leray_buffers(k.view().data(), invk.view().data(),
                            N.view().data(), out.view().data(), npix, soa);
}

/* ---------------------------------------------------------------------- */
/* Kernels for bound-constrained optimisation                              */
/* ---------------------------------------------------------------------- */

namespace internal {

//! Throw unless `other` has the collection and the size of `reference`.
template <typename T>
void check_same_layout(const char* op,
                       const TypedField<T, HostSpace>& reference,
                       const TypedField<T, HostSpace>& other) {
    if (&reference.get_collection() != &other.get_collection()) {
        throw FieldError(std::string(op) +
                         ": fields must belong to the same collection");
    }
    if (reference.get_nb_entries() != other.get_nb_entries() ||
        reference.get_nb_components() != other.get_nb_components()) {
        throw FieldError(std::string(op) +
                         ": fields must have the same number of entries");
    }
}

//! The larger of `largest` and `value`, and NaN if either is NaN: std::max
//! would drop a NaN `value`.
inline Real max_or_nan(Real largest, Real value) {
    return (value > largest || value != value) ? value : largest;
}

/**
 * `max |a_i|` of values added in contiguous pieces: 0 for none, NaN if one
 * is NaN. A vectorised maximum keeps or drops a NaN depending on where it
 * sits (so does Eigen's maxCoeff, whose NaN-propagating variant is three
 * times slower). Hence the magnitudes are summed along with it: their sum
 * is NaN exactly if an entry is. Both in 64 bytes of independent lanes.
 */
template <typename T>
class MaxAbs {
   public:
    void add(const T* a, Index_t n) {
        // local copies: `a` could alias the members, as far as the
        // compiler knows, and would keep them out of the registers
        Lanes largest_so_far{this->largest};
        Lanes sum_so_far{this->sum};
        Index_t i{0};
        for (; i + nb_lanes <= n; i += nb_lanes) {
            Eigen::Map<const Lanes> values(a + i);
            largest_so_far = largest_so_far.max(values.abs());
            sum_so_far += values.abs();
        }
        this->largest = largest_so_far;
        this->sum = sum_so_far;
        for (; i < n; ++i) {
            this->rest =
                max_or_nan(this->rest, static_cast<Real>(std::abs(a[i])));
        }
    }

    Real result() const {
        if (std::isnan(this->sum.sum())) {
            return std::numeric_limits<Real>::quiet_NaN();
        }
        return max_or_nan(this->rest,
                          static_cast<Real>(this->largest.maxCoeff()));
    }

   private:
    static constexpr Index_t nb_lanes = 64 / sizeof(T);
    using Lanes = Eigen::Array<T, nb_lanes, 1>;
    Lanes largest{Lanes::Zero()};
    Lanes sum{Lanes::Zero()};
    Real rest{0};  // the entries that do not fill the lanes
};

/**
 * `max |a|` over the interior (non-ghost) region, NaN if an entry is NaN.
 * The bounds and strides are those of interior_vecdot.
 */
template <typename T>
Real interior_max_abs(const T* a_data, const GlobalFieldCollection& coll,
                      Index_t nb_components_per_pixel) {
    const auto spatial_dim = coll.get_spatial_dim();
    const auto& nb_pts = coll.get_nb_subdomain_grid_pts_with_ghosts();
    const auto& nb_ghosts_left = coll.get_nb_ghosts_left();
    const auto& nb_ghosts_right = coll.get_nb_ghosts_right();
    const auto& strides = coll.get_pixels_with_ghosts().get_strides();

    if (spatial_dim < 1 || spatial_dim > 3) {
        throw FieldError("norm_inf only supports 1D, 2D and 3D fields");
    }
    check_interior_reduction_layout(coll, nb_components_per_pixel, "norm_inf");

    // Interior bounds; unused trailing dimensions degenerate to one pass
    Index_t start[3]{0, 0, 0};
    Index_t end[3]{1, 1, 1};
    Index_t stride[3]{0, 0, 0};
    for (Dim_t d = 0; d < spatial_dim; ++d) {
        start[d] = nb_ghosts_left[d];
        end[d] = nb_pts[d] - nb_ghosts_right[d];
        stride[d] = strides[d];
    }

    MaxAbs<T> max_abs{};
    Real result{0};
    for (Index_t iz = start[2]; iz < end[2]; ++iz) {
        for (Index_t iy = start[1]; iy < end[1]; ++iy) {
            if (stride[0] == 1) {
                // x fastest with unit stride: the interior of one grid row
                // is contiguous, so Eigen can vectorise it
                const Index_t row_len =
                    (end[0] - start[0]) * nb_components_per_pixel;
                if (row_len <= 0) {
                    continue;
                }
                const Index_t offset =
                    (start[0] + iy * stride[1] + iz * stride[2]) *
                    nb_components_per_pixel;
                max_abs.add(a_data + offset, row_len);
                continue;
            }
            for (Index_t ix = start[0]; ix < end[0]; ++ix) {
                const Index_t offset =
                    (ix * stride[0] + iy * stride[1] + iz * stride[2]) *
                    nb_components_per_pixel;
                for (Index_t c = 0; c < nb_components_per_pixel; ++c) {
                    result = max_or_nan(
                        result,
                        static_cast<Real>(std::abs(a_data[offset + c])));
                }
            }
        }
    }
    return max_or_nan(result, max_abs.result());
}

template <typename T>
Real norm_inf_host(const TypedField<T, HostSpace>& x) {
    const auto& coll = x.get_collection();
    if (coll.get_domain() == FieldCollection::ValidityDomain::Global) {
        const auto& global_coll =
            static_cast<const GlobalFieldCollection&>(coll);
        if (has_ghosts(global_coll)) {
            return interior_max_abs(
                x.data(), global_coll,
                x.get_nb_components() * x.get_nb_sub_pts());
        }
    }
    // No ghosts: the whole buffer is interior
    MaxAbs<T> max_abs{};
    max_abs.add(x.data(), static_cast<Index_t>(x.eigen_vec().size()));
    return max_abs.result();
}

// The scalar and the field form of the bounds share one body: `lower` and
// `upper` are either scalars or Eigen array expressions of the bound fields.
template <typename T, typename Lower, typename Upper>
void axpy_clip_host(T alpha, const TypedField<T, HostSpace>& d,
                    const TypedField<T, HostSpace>& x, const Lower& lower,
                    const Upper& upper, TypedField<T, HostSpace>& out) {
    check_same_layout("axpy_clip", x, d);
    check_same_layout("axpy_clip", x, out);
    out.eigen_vec().array() =
        (x.eigen_vec().array() + alpha * d.eigen_vec().array())
            .max(lower)
            .min(upper);
}

// `lower_at(i)` and `upper_at(i)` return the bounds of entry i: a constant for
// scalar bounds, the entry of a bound field otherwise.
template <typename T, typename LowerAt, typename UpperAt>
void mask_bound_active_host(const TypedField<T, HostSpace>& gradient,
                            const TypedField<T, HostSpace>& x,
                            const LowerAt& lower_at, const UpperAt& upper_at,
                            const TypedField<T, HostSpace>& v,
                            TypedField<T, HostSpace>& out) {
    check_same_layout("mask_bound_active", x, gradient);
    check_same_layout("mask_bound_active", x, v);
    check_same_layout("mask_bound_active", x, out);
    const T tolerance{static_cast<T>(BOUND_TOLERANCE)};
    const T zero{0};
    const Index_t n{static_cast<Index_t>(x.eigen_vec().size())};
    const T* x_values{x.data()};
    const T* g_values{gradient.data()};
    const T* v_values{v.data()};
    T* out_values{out.data()};
    // Entry i of the output depends on entry i of the inputs only, so the
    // loop may be vectorised even when `out` is `v`. Without the hint the
    // compiler emits a scalar loop with a branch that random data
    // mispredicts half of the time (17 ns per value instead of about 1).
#if defined(_MSC_VER)
    #pragma loop(ivdep)
#elif defined(__clang__)
    #pragma clang loop vectorize(enable) interleave(enable)
#elif defined(__GNUC__) && !defined(__NVCOMPILER)
    #pragma GCC ivdep
#endif
    for (Index_t i = 0; i < n; ++i) {
        // on the lower bound and pushed further down, or on the upper bound
        // and pushed further up
        const T x_i{x_values[i]};
        const T g_i{g_values[i]};
        const int on_lower{x_i <= lower_at(i) + tolerance};
        const int on_upper{x_i >= upper_at(i) - tolerance};
        const int pushed_down{g_i >= zero};
        const int pushed_up{g_i <= zero};
        const int active{(on_lower & pushed_down) | (on_upper & pushed_up)};
        out_values[i] = active ? zero : v_values[i];
    }
}

}  // namespace internal

#define MUGRID_LINALG_HOST_BOUND_KERNELS(T)                                    \
    template <>                                                                \
    Real norm_inf<T, HostSpace>(const TypedField<T, HostSpace>& x) {           \
        return internal::norm_inf_host(x);                                     \
    }                                                                          \
    template <>                                                                \
    void axpy_clip<T, HostSpace>(T alpha, const TypedField<T, HostSpace>& d,   \
                                 const TypedField<T, HostSpace>& x, T lower,   \
                                 T upper, TypedField<T, HostSpace>& out) {     \
        internal::axpy_clip_host(alpha, d, x, lower, upper, out);              \
    }                                                                          \
    template <>                                                                \
    void axpy_clip<T, HostSpace>(T alpha, const TypedField<T, HostSpace>& d,   \
                                 const TypedField<T, HostSpace>& x,            \
                                 const TypedField<T, HostSpace>& lower,        \
                                 const TypedField<T, HostSpace>& upper,        \
                                 TypedField<T, HostSpace>& out) {              \
        internal::check_same_layout("axpy_clip", x, lower);                    \
        internal::check_same_layout("axpy_clip", x, upper);                    \
        internal::axpy_clip_host(alpha, d, x, lower.eigen_vec().array(),       \
                                 upper.eigen_vec().array(), out);              \
    }                                                                          \
    template <>                                                                \
    void mask_bound_active<T, HostSpace>(                                      \
        const TypedField<T, HostSpace>& gradient,                              \
        const TypedField<T, HostSpace>& x, T lower, T upper,                   \
        const TypedField<T, HostSpace>& v, TypedField<T, HostSpace>& out) {    \
        internal::mask_bound_active_host(                                      \
            gradient, x, [lower](Index_t) { return lower; },                   \
            [upper](Index_t) { return upper; }, v, out);                       \
    }                                                                          \
    template <>                                                                \
    void mask_bound_active<T, HostSpace>(                                      \
        const TypedField<T, HostSpace>& gradient,                              \
        const TypedField<T, HostSpace>& x,                                     \
        const TypedField<T, HostSpace>& lower,                                 \
        const TypedField<T, HostSpace>& upper,                                 \
        const TypedField<T, HostSpace>& v, TypedField<T, HostSpace>& out) {    \
        internal::check_same_layout("mask_bound_active", x, lower);            \
        internal::check_same_layout("mask_bound_active", x, upper);            \
        const T* lower_values{lower.data()};                                   \
        const T* upper_values{upper.data()};                                   \
        internal::mask_bound_active_host(                                      \
            gradient, x,                                                       \
            [lower_values](Index_t i) { return lower_values[i]; },             \
            [upper_values](Index_t i) { return upper_values[i]; }, v, out);    \
    }
MUGRID_LINALG_HOST_BOUND_KERNELS(Real)
MUGRID_LINALG_HOST_BOUND_KERNELS(Real32)
#undef MUGRID_LINALG_HOST_BOUND_KERNELS

/* ---------------------------------------------------------------------- */
/* Kernels for L-BFGS in the free subspace                                 */
/* ---------------------------------------------------------------------- */

namespace internal {

/**
 * Call `run(offset, length)` for contiguous runs of buffer values that
 * together cover the interior of `f` exactly once. With ghosts and x as the
 * fastest index a run is the interior of one grid row; without ghosts it is
 * the whole buffer.
 */
template <typename T, typename Run>
void for_interior_runs(const TypedField<T, HostSpace>& f, const char* name,
                       const Run& run) {
    const auto& coll = f.get_collection();
    const Index_t nb_components_per_pixel{f.get_nb_components() *
                                          f.get_nb_sub_pts()};
    if (coll.get_domain() == FieldCollection::ValidityDomain::Global) {
        const auto& global_coll =
            static_cast<const GlobalFieldCollection&>(coll);
        if (has_ghosts(global_coll)) {
            const auto spatial_dim = global_coll.get_spatial_dim();
            const auto& nb_pts =
                global_coll.get_nb_subdomain_grid_pts_with_ghosts();
            const auto& nb_ghosts_left = global_coll.get_nb_ghosts_left();
            const auto& nb_ghosts_right = global_coll.get_nb_ghosts_right();
            const auto& strides =
                global_coll.get_pixels_with_ghosts().get_strides();
            if (spatial_dim < 1 || spatial_dim > 3) {
                throw FieldError(std::string(name) +
                                 " only supports 1D, 2D and 3D fields");
            }
            check_interior_reduction_layout(global_coll,
                                            nb_components_per_pixel, name);
            Index_t start[3]{0, 0, 0};
            Index_t end[3]{1, 1, 1};
            Index_t stride[3]{0, 0, 0};
            for (Dim_t d = 0; d < spatial_dim; ++d) {
                start[d] = nb_ghosts_left[d];
                end[d] = nb_pts[d] - nb_ghosts_right[d];
                stride[d] = strides[d];
            }
            for (Index_t iz = start[2]; iz < end[2]; ++iz) {
                for (Index_t iy = start[1]; iy < end[1]; ++iy) {
                    if (stride[0] == 1) {
                        const Index_t row_len{(end[0] - start[0]) *
                                              nb_components_per_pixel};
                        if (row_len > 0) {
                            run((start[0] + iy * stride[1] + iz * stride[2]) *
                                    nb_components_per_pixel,
                                row_len);
                        }
                        continue;
                    }
                    for (Index_t ix = start[0]; ix < end[0]; ++ix) {
                        run((ix * stride[0] + iy * stride[1] +
                             iz * stride[2]) *
                                nb_components_per_pixel,
                            nb_components_per_pixel);
                    }
                }
            }
            return;
        }
    }
    // No ghosts: the whole buffer is interior
    const Index_t n{static_cast<Index_t>(f.eigen_vec().size())};
    if (n > 0) {
        run(0, n);
    }
}

template <typename T>
void masked_axpy_host(T alpha, const TypedField<T, HostSpace>& mask,
                      const TypedField<T, HostSpace>& x,
                      TypedField<T, HostSpace>& y) {
    check_same_layout("masked_axpy", y, mask);
    check_same_layout("masked_axpy", y, x);
    y.eigen_vec().array() +=
        alpha * mask.eigen_vec().array() * x.eigen_vec().array();
}

template <typename T>
std::array<Real, 4> masked_pair_dots_host(
    const TypedField<T, HostSpace>& mask, const TypedField<T, HostSpace>& s,
    const TypedField<T, HostSpace>& y, const TypedField<T, HostSpace>& q) {
    check_same_layout("masked_pair_dots", mask, s);
    check_same_layout("masked_pair_dots", mask, y);
    check_same_layout("masked_pair_dots", mask, q);
    const T* mask_values{mask.data()};
    const T* s_values{s.data()};
    const T* y_values{y.data()};
    const T* q_values{q.data()};
    // One pass with LANES independent partial sums per product: the inner
    // loop has a fixed trip count and no dependence between its iterations,
    // so the compiler vectorises it without reordering a floating-point sum
    // on its own. Single-precision values are widened before they are
    // multiplied.
    constexpr Index_t LANES{8};
    Real partial[4][LANES] = {};
    Real tail[4] = {0, 0, 0, 0};
    for_interior_runs(
        mask, "masked_pair_dots", [&](Index_t offset, Index_t length) {
            const T* m_run{mask_values + offset};
            const T* s_run{s_values + offset};
            const T* y_run{y_values + offset};
            const T* q_run{q_values + offset};
            Index_t i{0};
            for (; i + LANES <= length; i += LANES) {
                for (Index_t lane = 0; lane < LANES; ++lane) {
                    const Real m_i{static_cast<Real>(m_run[i + lane])};
                    const Real s_i{static_cast<Real>(s_run[i + lane])};
                    const Real y_i{static_cast<Real>(y_run[i + lane])};
                    const Real q_i{static_cast<Real>(q_run[i + lane])};
                    const Real masked_s{m_i * s_i};
                    partial[0][lane] += masked_s * y_i;
                    partial[1][lane] += masked_s * s_i;
                    partial[2][lane] += m_i * y_i * y_i;
                    partial[3][lane] += s_i * q_i;
                }
            }
            for (; i < length; ++i) {
                const Real m_i{static_cast<Real>(m_run[i])};
                const Real s_i{static_cast<Real>(s_run[i])};
                const Real y_i{static_cast<Real>(y_run[i])};
                const Real q_i{static_cast<Real>(q_run[i])};
                tail[0] += m_i * s_i * y_i;
                tail[1] += m_i * s_i * s_i;
                tail[2] += m_i * y_i * y_i;
                tail[3] += s_i * q_i;
            }
        });
    std::array<Real, 4> result{tail[0], tail[1], tail[2], tail[3]};
    for (int product = 0; product < 4; ++product) {
        for (Index_t lane = 0; lane < LANES; ++lane) {
            result[product] += partial[product][lane];
        }
    }
    return result;
}

// `lower_at(i)` and `upper_at(i)` return the bounds of entry i, as in
// mask_bound_active_host.
template <typename T, typename LowerAt, typename UpperAt>
void block_outward_host(const TypedField<T, HostSpace>& x,
                        const LowerAt& lower_at, const UpperAt& upper_at,
                        TypedField<T, HostSpace>& d,
                        TypedField<T, HostSpace>& mask) {
    check_same_layout("block_outward", x, d);
    check_same_layout("block_outward", x, mask);
    const T tolerance{static_cast<T>(BOUND_TOLERANCE)};
    const T zero{0};
    const Index_t n{static_cast<Index_t>(x.eigen_vec().size())};
    const T* x_values{x.data()};
    T* d_values{d.data()};
    T* mask_values{mask.data()};
#if defined(_MSC_VER)
    #pragma loop(ivdep)
#elif defined(__clang__)
    #pragma clang loop vectorize(enable) interleave(enable)
#elif defined(__GNUC__) && !defined(__NVCOMPILER)
    #pragma GCC ivdep
#endif
    for (Index_t i = 0; i < n; ++i) {
        const T x_i{x_values[i]};
        const T d_i{d_values[i]};
        const T m_i{mask_values[i]};
        const int is_free{m_i != zero};
        const int on_lower{x_i <= lower_at(i) + tolerance};
        const int on_upper{x_i >= upper_at(i) - tolerance};
        const int points_down{d_i < zero};
        const int points_up{d_i > zero};
        const int blocked{is_free &
                          ((on_lower & points_down) | (on_upper & points_up))};
        d_values[i] = blocked ? zero : d_i;
        mask_values[i] = blocked ? zero : m_i;
    }
}

}  // namespace internal

#define MUGRID_LINALG_HOST_SUBSPACE_KERNELS(T)                                 \
    template <>                                                                \
    void masked_axpy<T, HostSpace>(T alpha,                                    \
                                   const TypedField<T, HostSpace>& mask,       \
                                   const TypedField<T, HostSpace>& x,          \
                                   TypedField<T, HostSpace>& y) {              \
        internal::masked_axpy_host(alpha, mask, x, y);                         \
    }                                                                          \
    template <>                                                                \
    std::array<Real, 4> masked_pair_dots<T, HostSpace>(                        \
        const TypedField<T, HostSpace>& mask,                                  \
        const TypedField<T, HostSpace>& s, const TypedField<T, HostSpace>& y,  \
        const TypedField<T, HostSpace>& q) {                                   \
        return internal::masked_pair_dots_host(mask, s, y, q);                 \
    }                                                                          \
    template <>                                                                \
    void block_outward<T, HostSpace>(const TypedField<T, HostSpace>& x,        \
                                     T lower, T upper,                         \
                                     TypedField<T, HostSpace>& d,              \
                                     TypedField<T, HostSpace>& mask) {         \
        internal::block_outward_host(                                          \
            x, [lower](Index_t) { return lower; },                             \
            [upper](Index_t) { return upper; }, d, mask);                      \
    }                                                                          \
    template <>                                                                \
    void block_outward<T, HostSpace>(const TypedField<T, HostSpace>& x,        \
                                     const TypedField<T, HostSpace>& lower,    \
                                     const TypedField<T, HostSpace>& upper,    \
                                     TypedField<T, HostSpace>& d,              \
                                     TypedField<T, HostSpace>& mask) {         \
        internal::check_same_layout("block_outward", x, lower);                \
        internal::check_same_layout("block_outward", x, upper);                \
        const T* lower_values{lower.data()};                                   \
        const T* upper_values{upper.data()};                                   \
        internal::block_outward_host(                                          \
            x, [lower_values](Index_t i) { return lower_values[i]; },          \
            [upper_values](Index_t i) { return upper_values[i]; }, d, mask);   \
    }
MUGRID_LINALG_HOST_SUBSPACE_KERNELS(Real)
MUGRID_LINALG_HOST_SUBSPACE_KERNELS(Real32)
#undef MUGRID_LINALG_HOST_SUBSPACE_KERNELS

}  // namespace linalg
}  // namespace muGrid
