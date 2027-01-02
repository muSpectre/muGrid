/**
 * @file   fem_gradient.hh
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   26 Jun 2026
 *
 * @brief  Element-templated hard-coded FEM gradient operator (2D/3D)
 *
 * A single `template <class Element, typename T> FEMGradientOperator` serves
 * every element of fem_element.hh: linear triangles (P1Tri2D, 4 nodes /
 * 2 quad points), linear tetrahedra (P1Tet3D, 8 nodes / 5 quad points) and
 * the Q1 quad/hex elements (4 / 8 quad points). The apply/transpose
 * interface, device dispatch and field validation are shared; the element
 * enters only through its shape-function-gradient table B and quadrature
 * weights, and the dimension through `if constexpr` stride selection. The
 * host kernels are the element-generic templates in this header; the device
 * kernels are in fem_gradient_gpu.cc. `FEMGradientOperator2D` /
 * `FEMGradientOperator3D` are type aliases for the P1 instantiations; the
 * Python bindings use these names.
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

#ifndef SRC_LIBMUGRID_OPERATORS_FEM_GRADIENT_HH_
#define SRC_LIBMUGRID_OPERATORS_FEM_GRADIENT_HH_

#include "core/types.hh"
#include "field/field_typed.hh"
#include "collection/field_collection_global.hh"
#include "memory/memory_space.hh"
#include "operators/linear.hh"
#include "operators/fem_element.hh"
#include "kokkos/kokkos_operators.hh"

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
#include "memory/gpu_runtime.hh"
#include "memory/device_alloc.hh"
#endif

#include <array>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace muGrid {

    // Kernel implementations. The host kernels are the element-generic
    // templates defined below; the device launch wrappers are declared here
    // and defined in fem_gradient_gpu.cc. Element data (B, weights, node
    // layout) lives in fem_element.hh.
    namespace fem_gradient_kernels {

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
        // Element-generic device launch wrappers (defined and explicitly
        // instantiated in fem_gradient_gpu.cc). Strides are passed as length-Dim
        // arrays, matching the host kernels, so the same call site serves 2D and
        // 3D. `nb` are the with-ghost grid points, `gsq`/`gsd` the gradient
        // quad/dim strides, `h` the grid spacing.
        template <class Element, typename T>
        void fem_gradient_gpu(const T * nodal, T * grad,
                              const Index_t * nb, const Index_t * nstride,
                              const Index_t * gstride, Index_t gsq, Index_t gsd,
                              const T * h, T alpha, bool increment);
        // `lo` is the first owned node (the left ghost count) and `nb` the
        // owned nodes per axis: the divergence writes only those.
        template <class Element, typename T>
        void fem_divergence_gpu(const T * grad, T * nodal, const Index_t * lo,
                                const Index_t * nb, const Index_t * nstride,
                                const Index_t * gstride, Index_t gsq,
                                Index_t gsd, const T * h,
                                const T * quad_weights, T alpha,
                                bool increment);
#endif


        // ===================================================================
        // Generic, element-templated host kernels
        // ===================================================================
        // The element supplies B[q][d][n] and the node count. NbQuad, NbNodes
        // and Dim are compile-time constants and B is constexpr, so the loops
        // are fully unrolled and, for a P1 simplex, B's ±1 entries and
        // structural zeros fold away: the generated code has no table loads
        // or multiplications by 0/±1. Any element (e.g. Q1) works without
        // kernel changes.

        //! Gradient (nodal → quadrature): for every pixel (element) e with
        //! 0 <= e_d < nb_grid_pts[d] - 1 (all elements whose 2^Dim corner
        //! nodes lie inside the ghosted buffer),
        //!     grad_e[q][d] [+]= alpha (Σ_n B[q][d][n] u[e + o_n]) / h_d,
        //! with o_n the binary corner offset of node n. Cost
        //! O(NbQuad · Dim · NbNodes) per element; each element writes only
        //! its own quadrature values.
        //! Templated on the field scalar type @p T (Real or Real32); the
        //! element's B table stays `double` constexpr and is read into @p T.
        template <class Element, typename T>
        void fem_gradient_host_generic(
            const T * MUGRID_RESTRICT nodal_input,
            T * MUGRID_RESTRICT gradient_output, const Index_t * nb_grid_pts,
            const Index_t * nodal_stride, const Index_t * grad_stride,
            Index_t grad_stride_q, Index_t grad_stride_d,
            const T * grid_spacing, T alpha, bool increment) {
            constexpr Dim_t Dim = Element::SpatialDim;
            constexpr Index_t NbNodes = Element::NbNodes;
            constexpr Index_t NbQuad = Element::NbQuad;

            Index_t node_lin[NbNodes];
            for (Index_t n = 0; n < NbNodes; ++n) {
                Index_t off = 0;
                for (Dim_t d = 0; d < Dim; ++d) {
                    off += fem_node_offset(n, d) * nodal_stride[d];
                }
                node_lin[n] = off;
            }
            T inv_h[Dim];
            for (Dim_t d = 0; d < Dim; ++d) {
                inv_h[d] = alpha / grid_spacing[d];
            }

            auto pixel = [&](Index_t nodal_base, Index_t grad_base) {
                T u[NbNodes];
                for (Index_t n = 0; n < NbNodes; ++n) {
                    u[n] = nodal_input[nodal_base + node_lin[n]];
                }
                // Contract first, then write with a single branch — keeps the
                // strided stores out of the increment test, so the increment
                // flag is tested once per pixel rather than once per store.
                // Trip counts are compile-time constants and Element::B is
                // constexpr, so the optimizer unrolls these loops and folds
                // B's structural zeros / ±1.
                T out[NbQuad][Dim];
                for (Index_t q = 0; q < NbQuad; ++q) {
                    for (Dim_t d = 0; d < Dim; ++d) {
                        T acc = T(0);
                        for (Index_t n = 0; n < NbNodes; ++n) {
                            acc += static_cast<T>(Element::B[q][d][n]) * u[n];
                        }
                        out[q][d] = acc * inv_h[d];
                    }
                }
                if (increment) {
                    for (Index_t q = 0; q < NbQuad; ++q) {
                        for (Dim_t d = 0; d < Dim; ++d) {
                            gradient_output[grad_base + q * grad_stride_q +
                                            d * grad_stride_d] += out[q][d];
                        }
                    }
                } else {
                    for (Index_t q = 0; q < NbQuad; ++q) {
                        for (Dim_t d = 0; d < Dim; ++d) {
                            gradient_output[grad_base + q * grad_stride_q +
                                            d * grad_stride_d] = out[q][d];
                        }
                    }
                }
            };

            // The last axis is the contiguous one: innermost
            if constexpr (Dim == 2) {
                for (Index_t ix = 0; ix < nb_grid_pts[0] - 1; ++ix) {
                    for (Index_t iy = 0; iy < nb_grid_pts[1] - 1; ++iy) {
                        pixel(ix * nodal_stride[0] + iy * nodal_stride[1],
                              ix * grad_stride[0] + iy * grad_stride[1]);
                    }
                }
            } else {
                for (Index_t ix = 0; ix < nb_grid_pts[0] - 1; ++ix) {
                    for (Index_t iy = 0; iy < nb_grid_pts[1] - 1; ++iy) {
                        for (Index_t iz = 0; iz < nb_grid_pts[2] - 1; ++iz) {
                            pixel(ix * nodal_stride[0] + iy * nodal_stride[1] +
                                      iz * nodal_stride[2],
                                  ix * grad_stride[0] + iy * grad_stride[1] +
                                      iz * grad_stride[2]);
                        }
                    }
                }
            }
        }

        //! Divergence / transpose (quadrature → nodal) with weights:
        //! f[n] = alpha Σ_e Σ_q w_q Σ_d B[q][d][n] g_e[q][d] / h_d over the
        //! elements e sharing node n, i.e. f = alpha Bᵀ W g. Writes only the
        //! owned nodes `[lo, lo + nb)` of each axis, from the elements
        //! `[lo - 1, lo + nb - 1]`: the element below an owned node lives in
        //! the left ghost layer, so the caller must have communicated the
        //! gradient's ghosts. Every owned node thus gathers all 2^Dim element
        //! contributions locally and is complete; ghost nodes are not
        //! written, so the result never needs a ghost reduction (which would
        //! double-count). Cost O(NbQuad · Dim · NbNodes) per element.
        //! Templated on the field scalar type @p T (Real or Real32).
        template <class Element, typename T>
        void fem_divergence_host_generic(
            const T * MUGRID_RESTRICT gradient_input,
            T * MUGRID_RESTRICT nodal_output, const Index_t * lo,
            const Index_t * nb_grid_pts,
            const Index_t * grad_stride, Index_t grad_stride_q,
            Index_t grad_stride_d, const Index_t * nodal_stride,
            const T * grid_spacing, const T * quad_weights, T alpha,
            bool increment) {
            constexpr Dim_t Dim = Element::SpatialDim;
            constexpr Index_t NbNodes = Element::NbNodes;
            constexpr Index_t NbQuad = Element::NbQuad;

            Index_t node_lin[NbNodes];
            for (Index_t n = 0; n < NbNodes; ++n) {
                Index_t off = 0;
                for (Dim_t d = 0; d < Dim; ++d) {
                    off += kernel_node_offset<Dim>(n, d) * nodal_stride[d];
                }
                node_lin[n] = off;
            }
            // Precompute the per-(quad, dim) coefficient w_q · α / h_d once,
            // hoisting the quadrature-weight and 1/h loads out of the pixel
            // loop. B folds against this at compile time, dropping the zero
            // entries.
            T coeff[NbQuad][Dim];
            for (Index_t q = 0; q < NbQuad; ++q) {
                for (Dim_t d = 0; d < Dim; ++d) {
                    coeff[q][d] = alpha * quad_weights[q] / grid_spacing[d];
                }
            }

            for (Dim_t d = 0; d < Dim; ++d) {
                if (nb_grid_pts[d] == 0) {
                    return;  // empty subdomain
                }
            }
            // Owned-node index ranges along each axis; elements run one
            // further down, into the left ghost layer.
            Index_t node_hi[3]{1, 1, 1}, elem_lo[3]{0, 0, 0},
                elem_hi[3]{1, 1, 1};
            for (Dim_t d = 0; d < Dim; ++d) {
                node_hi[d] = lo[d] + nb_grid_pts[d];
                elem_lo[d] = lo[d] - 1;
                elem_hi[d] = node_hi[d];
            }
            const Index_t lo2{Dim == 3 ? lo[2] : 0};

            // The scatter accumulates into shared nodes, so zero the owned
            // nodes first unless incrementing.
            if (!increment) {
                // The last axis is the contiguous one: innermost (in 2-D
                // the z loop has one pass)
                for (Index_t ix = lo[0]; ix < node_hi[0]; ++ix) {
                    for (Index_t iy = lo[1]; iy < node_hi[1]; ++iy) {
                        for (Index_t iz = lo2; iz < node_hi[2]; ++iz) {
                            Index_t idx = ix * nodal_stride[0] +
                                          iy * nodal_stride[1];
                            if constexpr (Dim == 3) {
                                idx += iz * nodal_stride[2];
                            }
                            nodal_output[idx] = T(0);
                        }
                    }
                }
            }

            // Node n of an element is owned unless the element is the first
            // along an axis where n sits at offset 0 (that node is the left
            // ghost) or the last along an axis where n sits at offset 1 (the
            // right ghost). Only the elements on the subdomain faces can drop
            // a node, so `edge` is false almost everywhere.
            auto pixel = [&](Index_t grad_base, Index_t nodal_base,
                             const Index_t (&e)[3]) {
                // Accumulate each node's contribution quad-point by quad-point
                // (B folds, so only the nodes touched by quad q contribute),
                // then scatter once, so each nodal value is read-modified-
                // written once per element instead of once per quad point.
                // Trip counts are compile-time constants and Element::B is
                // constexpr, so the optimizer unrolls and folds B.
                T fa[NbNodes] = {};
                for (Index_t q = 0; q < NbQuad; ++q) {
                    T cg[Dim];
                    for (Dim_t d = 0; d < Dim; ++d) {
                        cg[d] = coeff[q][d] *
                                gradient_input[grad_base + q * grad_stride_q +
                                               d * grad_stride_d];
                    }
                    for (Index_t n = 0; n < NbNodes; ++n) {
                        for (Dim_t d = 0; d < Dim; ++d) {
                            fa[n] += static_cast<T>(Element::B[q][d][n]) * cg[d];
                        }
                    }
                }
                bool first[Dim], last[Dim], edge{false};
                for (Dim_t d = 0; d < Dim; ++d) {
                    first[d] = e[d] == elem_lo[d];
                    last[d] = e[d] == elem_hi[d] - 1;
                    edge = edge || first[d] || last[d];
                }
                for (Index_t n = 0; n < NbNodes; ++n) {
                    bool owned{true};
                    if (edge) {
                        for (Dim_t d = 0; d < Dim; ++d) {
                            const bool upper{
                                kernel_node_offset<Dim>(n, d) != 0};
                            owned = owned && !(upper ? last[d] : first[d]);
                        }
                    }
                    if (owned) {
                        nodal_output[nodal_base + node_lin[n]] += fa[n];
                    }
                }
            };

            const Index_t elem_lo2{Dim == 3 ? elem_lo[2] : 0};
            for (Index_t ix = elem_lo[0]; ix < elem_hi[0]; ++ix) {
                for (Index_t iy = elem_lo[1]; iy < elem_hi[1]; ++iy) {
                    for (Index_t iz = elem_lo2; iz < elem_hi[2]; ++iz) {
                        Index_t gb = ix * grad_stride[0] + iy * grad_stride[1];
                        Index_t nbase =
                            ix * nodal_stride[0] + iy * nodal_stride[1];
                        if constexpr (Dim == 3) {
                            gb += iz * grad_stride[2];
                            nbase += iz * nodal_stride[2];
                        }
                        const Index_t e[3]{ix, iy, iz};
                        pixel(gb, nbase, e);
                    }
                }
            }
        }

    }  // namespace fem_gradient_kernels

    /**
     * @class FEMGradientOperator
     * @brief FEM gradient operator templated on the element type.
     *
     * `apply()` computes the (unweighted) gradient `B` (nodal → quadrature
     * points),
     *
     *     (B u)_{e,q,d} = (1/h_d) Σ_n B[q][d][n] u_{e + o_n},
     *
     * where e is a pixel/voxel (element), q a quadrature point, d a spatial
     * direction, n one of the 2^Dim corner nodes at binary offset o_n, and
     * B[q][d][n] the element's reference shape-function gradient.
     * `transpose()` computes the **quadrature-weighted** transpose
     * `Bᵀ W` (quadrature → nodal points),
     *
     *     (Bᵀ W g)_m = Σ_{e,n : e + o_n = m} Σ_q w_q Σ_d B[q][d][n] g_{e,q,d} / h_d,
     *
     * i.e. the discretised divergence / Galerkin (L²) adjoint — **not** the
     * bare matrix transpose `Bᵀ`. Both cost O(NbQuad · Dim · 2^Dim) per
     * pixel and are applied independently to every component of a
     * multi-component nodal field.
     *
     * Weighting convention (important):
     * - With no `weights` argument, `transpose()` uses the element's *physical*
     *   quadrature weights `W` (`Wfrac · cell_volume`, see
     *   get_quadrature_weights()). It is therefore the adjoint of `apply()` with
     *   respect to the L² inner product on quadrature space and the plain inner
     *   product on nodal space:  `⟨W · apply(u), v⟩ = ⟨u, transpose(v)⟩`.
     * - Consequently `transpose(apply(u)) = Bᵀ W B u` is the FE stiffness /
     *   (scalar) FE-Laplacian action — assemble energies/forces this way, do not
     *   insert `W` yourself as well (that would apply the weights twice).
     * - Pass an explicit `weights` vector (length NB_QUAD) to override `W`, e.g.
     *   to fold per-quadrature-point material or stress coefficients into the
     *   assembly.
     *
     * Ghost protocol (both host and device): **communicate the input's ghosts
     * first, never reduce the output's.**
     * - `apply()` reads the nodal field's right ghost layer (one per axis):
     *   call `communicate_ghosts` on the nodal field first.
     * - `transpose()` writes only the owned nodes. An owned node also collects
     *   the element below it, which lives in the left ghost layer of the
     *   quadrature field: call `communicate_ghosts` on that field first. The
     *   output's ghost nodes are not written, so `reduce_ghosts` on it would
     *   add stale values to the neighbours -- do not call it.
     * So apply() needs one right ghost layer and transpose() one left ghost
     * layer; `get_ghost_requirement()` reports both.
     *
     * The element-specific data (shape-function-gradient table B, quadrature
     * weights, node count) comes from the @p Element traits (see
     * fem_element.hh); the kernels are generic over it. Supported elements:
     * `P1Tri2D`/`P1Tet3D` (triangles/tets) and `Q1Quad2D`/`Q1Hex3D`. @p T is
     * the field scalar type (Real or Real32).
     */
    template <class Element, typename T = Real>
    class FEMGradientOperator : public LinearOperator {
        static_assert(Element::SpatialDim == 2 || Element::SpatialDim == 3,
                      "FEMGradientOperator is only implemented for 2D and 3D");
        static_assert(std::is_same_v<T, Real> || std::is_same_v<T, Real32>,
                      "FEMGradientOperator scalar type must be Real or Real32");

       public:
        using Parent = LinearOperator;
        //! Scalar type the operator and its fields use.
        using Scalar = T;

        // This operator overrides only the overloads matching its scalar type
        // T; keep the other-precision base overloads (which throw) visible so
        // they are not hidden by name lookup.
        using Parent::apply;
        using Parent::apply_increment;
        using Parent::transpose;
        using Parent::transpose_increment;

        //! Spatial dimension of the element.
        static constexpr Dim_t Dim = Element::SpatialDim;
        //! Number of nodes per pixel/voxel (4 in 2D, 8 in 3D)
        static constexpr Index_t NB_NODES = Element::NbNodes;
        //! Number of quadrature points per pixel/voxel
        static constexpr Index_t NB_QUAD = Element::NbQuad;
        //! Spatial dimension
        static constexpr Dim_t DIM = Dim;

        /**
         * @brief Construct a FEM gradient operator.
         * @param grid_spacing Grid spacing in each direction (default: all 1.0)
         */
        explicit FEMGradientOperator(std::vector<Real> grid_spacing = {})
            : Parent{}, grid_spacing{std::move(grid_spacing)} {
            if (this->grid_spacing.empty()) {
                this->grid_spacing.resize(Dim, 1.0);
            }
            if (static_cast<Index_t>(this->grid_spacing.size()) != Dim) {
                std::stringstream err;
                err << "Grid spacing must have " << Dim
                    << " components for " << Dim << "D operator";
                throw RuntimeError(err.str());
            }
        }

        //! Default constructor is deleted
        FEMGradientOperator() = delete;
        //! Copy constructor is deleted
        FEMGradientOperator(const FEMGradientOperator & other) = delete;
        //! Move constructor
        FEMGradientOperator(FEMGradientOperator && other) = default;
        //! Destructor
        ~FEMGradientOperator() override = default;
        //! Copy assignment operator is deleted
        FEMGradientOperator & operator=(const FEMGradientOperator & other) = delete;
        //! Move assignment operator
        FEMGradientOperator & operator=(FEMGradientOperator && other) = default;

        // ---- Host interface ----
        //! Gradient `B`: nodal field → quadrature-point gradients (unweighted).
        void apply(const TypedFieldBase<T> & nodal_field,
                   TypedFieldBase<T> & gradient_field) const override {
            this->apply_impl(nodal_field, gradient_field, T(1), false);
        }
        void apply_increment(const TypedFieldBase<T> & nodal_field,
                             const T & alpha,
                             TypedFieldBase<T> & gradient_field)
            const override {
            this->apply_impl(nodal_field, gradient_field, alpha, true);
        }
        //! Weighted transpose `Bᵀ W`: quadrature-point field → nodal field (the
        //! discretised divergence / Galerkin adjoint). With empty @p weights the
        //! element's physical quadrature weights are used, so
        //! `⟨W apply(u), v⟩ = ⟨u, transpose(v)⟩` and
        //! `transpose(apply(u)) = Bᵀ W B u` (the FE stiffness action). Pass
        //! @p weights (length NB_QUAD) to override the quadrature weights.
        void transpose(const TypedFieldBase<T> & gradient_field,
                       TypedFieldBase<T> & nodal_field,
                       const std::vector<Real> & weights = {}) const override {
            this->transpose_impl(gradient_field, nodal_field, T(1), false,
                                 weights);
        }
        void transpose_increment(const TypedFieldBase<T> & gradient_field,
                                 const T & alpha,
                                 TypedFieldBase<T> & nodal_field,
                                 const std::vector<Real> & weights = {})
            const override {
            this->transpose_impl(gradient_field, nodal_field, alpha, true,
                                 weights);
        }

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
        // ---- Device interface ----
        void apply(const TypedFieldBase<T, DefaultDeviceSpace> & nodal_field,
                   TypedFieldBase<T, DefaultDeviceSpace> & gradient_field)
            const {
            this->apply_impl(nodal_field, gradient_field, T(1), false);
        }
        void apply_increment(
            const TypedFieldBase<T, DefaultDeviceSpace> & nodal_field,
            const T & alpha,
            TypedFieldBase<T, DefaultDeviceSpace> & gradient_field) const {
            this->apply_impl(nodal_field, gradient_field, alpha, true);
        }
        void transpose(
            const TypedFieldBase<T, DefaultDeviceSpace> & gradient_field,
            TypedFieldBase<T, DefaultDeviceSpace> & nodal_field,
            const std::vector<Real> & weights = {}) const {
            this->transpose_impl(gradient_field, nodal_field, T(1), false,
                                 weights);
        }
        void transpose_increment(
            const TypedFieldBase<T, DefaultDeviceSpace> & gradient_field,
            const T & alpha,
            TypedFieldBase<T, DefaultDeviceSpace> & nodal_field,
            const std::vector<Real> & weights = {}) const {
            this->transpose_impl(gradient_field, nodal_field, alpha, true,
                                 weights);
        }
#endif

        //! Number of output components (gradient components = spatial dim).
        Index_t get_nb_output_components() const override { return DIM; }
        //! Number of quadrature points per pixel/voxel.
        Index_t get_nb_quad_pts() const override { return NB_QUAD; }
        //! Number of input components (one scalar per grid point).
        Index_t get_nb_input_components() const override { return 1; }
        //! Spatial dimension.
        Dim_t get_spatial_dim() const override { return DIM; }

        //! Grid spacing.
        const std::vector<Real> & get_grid_spacing() const {
            return grid_spacing;
        }

        //! Quadrature weights (one per quadrature point): the element's
        //! fractional weights scaled by the cell volume.
        std::vector<Real> get_quadrature_weights() const {
            Real cell_volume = 1.0;
            for (Dim_t d = 0; d < Dim; ++d) {
                cell_volume *= grid_spacing[d];
            }
            std::vector<Real> weights(NB_QUAD);
            for (Index_t q = 0; q < NB_QUAD; ++q) {
                weights[q] = Element::Wfrac[q] * cell_volume;
            }
            return weights;
        }

        //! Stencil offset in pixels (the element spans [0, +1] in each axis).
        Shape_t get_offset() const override {
            if constexpr (Dim == 2) {
                return Shape_t{0, 0};
            } else {
                return Shape_t{0, 0, 0};
            }
        }

        //! Stencil shape in pixels (2 in every direction).
        Shape_t get_stencil_shape() const override {
            if constexpr (Dim == 2) {
                return Shape_t{2, 2};
            } else {
                return Shape_t{2, 2, 2};
            }
        }

        //! Shape function gradients as a flat (Fortran-order) array, scaled by
        //! the inverse grid spacing. Shape (DIM, NB_QUAD, 1, [2]*Dim). Node
        //! order is the binary corner index (x fastest), matching the stencil
        //! layout, and the data comes from the element traits (single source).
        std::vector<Real> get_coefficients() const {
            std::vector<Real> result;
            result.reserve(NB_QUAD * DIM * NB_NODES);
            for (Index_t node = 0; node < NB_NODES; ++node) {
                for (Index_t q = 0; q < NB_QUAD; ++q) {
                    for (Dim_t d = 0; d < DIM; ++d) {
                        result.push_back(Element::B[q][d][node] /
                                         grid_spacing[d]);
                    }
                }
            }
            return result;
        }

       private:
        std::vector<Real> grid_spacing;

        //! Operator name used in validation error messages.
        static const char * operator_name() {
            return Dim == 2 ? "FEMGradientOperator2D" : "FEMGradientOperator3D";
        }

        //! Common validation plus the operator-specific component-count check.
        const GlobalFieldCollection &
        validate_fields(const Field & nodal_field, const Field & gradient_field,
                        Index_t & nb_components,
                        const bool is_transpose = false) const {
            // Same collection, global, matching dimension, ghost layers for
            // the operation at hand.
            const auto & global_fc =
                this->check_fields(nodal_field, gradient_field,
                                   operator_name(), is_transpose);

            // The kernels address the nodal field with one sub-point per
            // pixel and the gradient field with NB_QUAD. A field with another
            // number would be addressed with the wrong strides and, with
            // fewer sub-points, written past its end (e.g. the full element
            // on the one-point field of the reduced one).
            if (nodal_field.get_nb_sub_pts() !=
                this->get_nb_input_components()) {
                std::stringstream err_msg;
                err_msg << operator_name()
                        << ": sub-point mismatch: the operator reads "
                        << this->get_nb_input_components()
                        << " nodal point(s) per pixel, but the nodal field '"
                        << nodal_field.get_name() << "' has "
                        << nodal_field.get_nb_sub_pts()
                        << " sub-point(s) per pixel.";
                throw RuntimeError(err_msg.str());
            }
            if (gradient_field.get_nb_sub_pts() != NB_QUAD) {
                std::stringstream err_msg;
                err_msg << operator_name()
                        << ": sub-point mismatch: the element has " << NB_QUAD
                        << " quadrature point(s) per pixel, but the gradient "
                           "field '"
                        << gradient_field.get_name() << "' has "
                        << gradient_field.get_nb_sub_pts()
                        << " sub-point(s) per pixel.";
                throw RuntimeError(err_msg.str());
            }

            const Index_t nb_nodal_components = nodal_field.get_nb_components();
            const Index_t nb_grad_components =
                gradient_field.get_nb_components();
            const Index_t expected_grad_components =
                this->get_nb_output_components() * nb_nodal_components;
            if (nb_grad_components != expected_grad_components) {
                std::stringstream err_msg;
                err_msg << "Component mismatch: Expected gradient field with "
                        << expected_grad_components << " components ("
                        << this->get_nb_output_components()
                        << " output components × " << nb_nodal_components
                        << " nodal components) but got " << nb_grad_components
                        << " components.";
                throw RuntimeError(err_msg.str());
            }
            nb_components = nb_nodal_components;
            return global_fc;
        }

        //! Where the host kernels find a value: strides along the axes, of
        //! the quadrature point, of the derivative direction and of the
        //! nodal component, for the layout of the collection.
        struct HostStrides {
            std::array<Index_t, Dim> nodal{}, grad{};
            Index_t grad_q{}, grad_d{}, nodal_c{}, grad_c{};
        };

        HostStrides host_strides(const GlobalFieldCollection & collection,
                                 const Index_t nb_components) const {
            const auto nb_grid_pts =
                collection.get_nb_subdomain_grid_pts_with_ghosts();
            const Index_t nb_sub = this->get_nb_input_components();
            HostStrides strides{};
            Index_t span = 1;
            for (Dim_t d = Dim - 1; d >= 0; --d) {
                // The axes fastest, the last one first, then sub-points,
                // then components
                strides.nodal[d] = span;
                strides.grad[d] = span;
                span *= nb_grid_pts[d];
            }
            // The gradient field has the components (nodal component,
            // direction) on the quadrature points. The buffer runs through
            // these indices last to first, so the nodal component is the
            // slowest index.
            strides.grad_q = span;
            strides.grad_d = span * NB_QUAD;
            strides.grad_c = span * NB_QUAD * DIM;
            strides.nodal_c = span * nb_sub;
            return strides;
        }

        //! Host apply/gradient with optional increment.
        void apply_impl(const TypedFieldBase<T> & nodal_field,
                        TypedFieldBase<T> & gradient_field, T alpha,
                        bool increment) const {
            Index_t nb_components;
            const auto & collection =
                this->validate_fields(nodal_field, gradient_field,
                                      nb_components);
            const auto nb_grid_pts =
                collection.get_nb_subdomain_grid_pts_with_ghosts();
            const T * nodal = nodal_field.data();
            T * gradient = gradient_field.data();
            const auto strides{this->host_strides(collection, nb_components)};
            std::array<Index_t, Dim> nbg{};
            std::array<T, Dim> h{};
            for (Dim_t d = 0; d < Dim; ++d) {
                nbg[d] = nb_grid_pts[d];
                h[d] = static_cast<T>(grid_spacing[d]);
            }

            if (kokkos::kernels_enabled()) {
                for (Index_t comp = 0; comp < nb_components; ++comp) {
                    kokkos::raw::fem_gradient<Element, T>(
                        -1, nodal + comp * strides.nodal_c,
                        gradient + comp * strides.grad_c, nbg.data(),
                        strides.nodal.data(), strides.grad.data(),
                        strides.grad_q, strides.grad_d, h.data(), alpha,
                        increment);
                }
                return;
            }
            for (Index_t comp = 0; comp < nb_components; ++comp) {
                fem_gradient_kernels::fem_gradient_host_generic<Element, T>(
                    nodal + comp * strides.nodal_c,
                    gradient + comp * strides.grad_c, nbg.data(),
                    strides.nodal.data(), strides.grad.data(), strides.grad_q,
                    strides.grad_d, h.data(), alpha, increment);
            }
        }

        //! Host transpose/divergence with optional increment.
        void transpose_impl(const TypedFieldBase<T> & gradient_field,
                            TypedFieldBase<T> & nodal_field, T alpha,
                            bool increment,
                            const std::vector<Real> & weights) const {
            Index_t nb_components;
            const auto & collection =
                this->validate_fields(nodal_field, gradient_field,
                                      nb_components, true);
            const auto nb_grid_pts =
                collection.get_nb_subdomain_grid_pts_with_ghosts();
            const auto nb_owned =
                collection.get_nb_subdomain_grid_pts_without_ghosts();
            const auto & nb_ghosts_left = collection.get_nb_ghosts_left();
            const T * gradient = gradient_field.data();
            T * nodal = nodal_field.data();
            this->check_transpose_weights(weights, operator_name());
            // The weights of the element scaled by the cell volume, or those
            // given (check_transpose_weights: one per quadrature point), in
            // the scalar type of the kernel. On the stack: nothing is
            // allocated per call.
            std::array<T, NB_QUAD> quad_weights;
            Real cell_volume{1.0};
            for (Dim_t d = 0; d < Dim; ++d) {
                cell_volume *= grid_spacing[d];
            }
            for (Index_t q = 0; q < NB_QUAD; ++q) {
                quad_weights[q] = static_cast<T>(
                    weights.empty() ? Element::Wfrac[q] * cell_volume
                                    : weights[q]);
            }
            const auto strides{this->host_strides(collection, nb_components)};
            std::array<Index_t, Dim> lo{}, own{};
            std::array<T, Dim> h{};
            for (Dim_t d = 0; d < Dim; ++d) {
                lo[d] = nb_ghosts_left[d];
                own[d] = nb_owned[d];
                h[d] = static_cast<T>(grid_spacing[d]);
            }

            if (kokkos::kernels_enabled()) {
                for (Index_t comp = 0; comp < nb_components; ++comp) {
                    kokkos::raw::fem_divergence<KernelElement<Element>, T>(
                        -1, gradient + comp * strides.grad_c,
                        nodal + comp * strides.nodal_c, lo.data(), own.data(),
                        strides.nodal.data(), strides.grad.data(),
                        strides.grad_q, strides.grad_d, h.data(),
                        quad_weights.data(), alpha, increment);
                }
                return;
            }
            for (Index_t comp = 0; comp < nb_components; ++comp) {
                fem_gradient_kernels::fem_divergence_host_generic<
                    KernelElement<Element>, T>(
                    gradient + comp * strides.grad_c,
                    nodal + comp * strides.nodal_c, lo.data(), own.data(),
                    strides.grad.data(), strides.grad_q, strides.grad_d,
                    strides.nodal.data(), h.data(), quad_weights.data(),
                    alpha, increment);
            }
        }

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
        //! Device apply/gradient with optional increment.
        void apply_impl(
            const TypedFieldBase<T, DefaultDeviceSpace> & nodal_field,
            TypedFieldBase<T, DefaultDeviceSpace> & gradient_field,
            T alpha, bool increment) const {
            DeviceGuard device_guard{nodal_field.get_device_id()};
            Index_t nb_components;
            const auto & collection =
                this->validate_fields(nodal_field, gradient_field,
                                      nb_components);
            const auto nb_grid_pts =
                collection.get_nb_subdomain_grid_pts_with_ghosts();
            const T * nodal = nodal_field.view().data();
            T * gradient = gradient_field.view().data();
            const Index_t nb_input = this->get_nb_input_components();

            // SoA layout: spatial axes fastest, then sub-pts/quad/dim, then
            // components. Build per-axis strides as arrays so one call site
            // serves 2D and 3D (the kernel is element-generic).
            std::array<Index_t, Dim> nbg{}, nstride{}, gstride{};
            std::array<T, Dim> h{};
            Index_t span = 1;
            for (Dim_t d = Dim - 1; d >= 0; --d) {
                nbg[d] = nb_grid_pts[d];
                nstride[d] = span;
                gstride[d] = span;
                h[d] = static_cast<T>(grid_spacing[d]);
                span *= nb_grid_pts[d];
            }
            const Index_t gsq = span;
            const Index_t gsd = span * NB_QUAD;
            const Index_t nodal_stride_c = span * nb_input;
            const Index_t grad_stride_c = span * NB_QUAD * DIM;
            if (kokkos::kernels_enabled()) {
                for (Index_t comp = 0; comp < nb_components; ++comp) {
                    kokkos::raw::fem_gradient<Element, T>(
                        nodal_field.get_device_id(),
                        nodal + comp * nodal_stride_c,
                        gradient + comp * grad_stride_c, nbg.data(),
                        nstride.data(), gstride.data(), gsq, gsd, h.data(),
                        alpha, increment);
                }
                return;
            }
            for (Index_t comp = 0; comp < nb_components; ++comp) {
                fem_gradient_kernels::fem_gradient_gpu<Element, T>(
                    nodal + comp * nodal_stride_c,
                    gradient + comp * grad_stride_c, nbg.data(),
                    nstride.data(), gstride.data(), gsq, gsd, h.data(), alpha,
                    increment);
            }
        }

        //! Device transpose/divergence with optional increment.
        void transpose_impl(
            const TypedFieldBase<T, DefaultDeviceSpace> & gradient_field,
            TypedFieldBase<T, DefaultDeviceSpace> & nodal_field, T alpha,
            bool increment, const std::vector<Real> & weights) const {
            DeviceGuard device_guard{gradient_field.get_device_id()};
            Index_t nb_components;
            const auto & collection =
                this->validate_fields(nodal_field, gradient_field,
                                      nb_components, true);
            const auto nb_grid_pts =
                collection.get_nb_subdomain_grid_pts_with_ghosts();
            const auto nb_owned =
                collection.get_nb_subdomain_grid_pts_without_ghosts();
            const auto & nb_ghosts_left = collection.get_nb_ghosts_left();
            const T * gradient = gradient_field.view().data();
            T * nodal = nodal_field.view().data();
            this->check_transpose_weights(weights, operator_name());
            // The weights of the element scaled by the cell volume, or those
            // given (check_transpose_weights: one per quadrature point), in
            // the scalar type of the kernel. On the stack: nothing is
            // allocated per call.
            std::array<T, NB_QUAD> quad_weights;
            Real cell_volume{1.0};
            for (Dim_t d = 0; d < Dim; ++d) {
                cell_volume *= grid_spacing[d];
            }
            for (Index_t q = 0; q < NB_QUAD; ++q) {
                quad_weights[q] = static_cast<T>(
                    weights.empty() ? Element::Wfrac[q] * cell_volume
                                    : weights[q]);
            }
            const Index_t nb_input = this->get_nb_input_components();

            std::array<Index_t, Dim> nstride{}, gstride{}, lo{}, own{};
            std::array<T, Dim> h{};
            Index_t span = 1;
            for (Dim_t d = Dim - 1; d >= 0; --d) {
                lo[d] = nb_ghosts_left[d];
                own[d] = nb_owned[d];
                nstride[d] = span;
                gstride[d] = span;
                h[d] = static_cast<T>(grid_spacing[d]);
                span *= nb_grid_pts[d];
            }
            const Index_t gsq = span;
            const Index_t gsd = span * NB_QUAD;
            const Index_t nodal_stride_c = span * nb_input;
            const Index_t grad_stride_c = span * NB_QUAD * DIM;
            // The wrapper folds the quadrature weights into per-(quad, dim)
            // coefficients on the host, so no device staging is needed.
            if (kokkos::kernels_enabled()) {
                for (Index_t comp = 0; comp < nb_components; ++comp) {
                    kokkos::raw::fem_divergence<KernelElement<Element>, T>(
                        gradient_field.get_device_id(),
                        gradient + comp * grad_stride_c,
                        nodal + comp * nodal_stride_c, lo.data(), own.data(),
                        nstride.data(), gstride.data(), gsq, gsd, h.data(),
                        quad_weights.data(), alpha, increment);
                }
                return;
            }
            for (Index_t comp = 0; comp < nb_components; ++comp) {
                fem_gradient_kernels::fem_divergence_gpu<
                    KernelElement<Element>, T>(
                    gradient + comp * grad_stride_c,
                    nodal + comp * nodal_stride_c, lo.data(), own.data(),
                    nstride.data(),
                    gstride.data(), gsq, gsd, h.data(), quad_weights.data(),
                    alpha, increment);
            }
        }
#endif
    };

    //! 2D linear-triangle FEM gradient (name used by the bindings).
    using FEMGradientOperator2D = FEMGradientOperator<P1Tri2D>;
    //! 3D linear-tetrahedra FEM gradient (name used by the bindings).
    using FEMGradientOperator3D = FEMGradientOperator<P1Tet3D>;
    //! 2D bilinear-quad (Q1) FEM gradient.
    using FEMGradientOperatorQ1_2D = FEMGradientOperator<Q1Quad2D>;
    //! 3D trilinear-hex (Q1) FEM gradient.
    using FEMGradientOperatorQ1_3D = FEMGradientOperator<Q1Hex3D>;
    //! 3D trilinear-hex FEM gradient with one quadrature point per voxel.
    using FEMGradientOperatorQ1Reduced_3D =
        FEMGradientOperator<Q1Hex3DReduced>;

    //! Single-precision (Real32) variants of the FEM gradient operators.
    using FEMGradientOperator2D_32 = FEMGradientOperator<P1Tri2D, Real32>;
    using FEMGradientOperator3D_32 = FEMGradientOperator<P1Tet3D, Real32>;
    using FEMGradientOperatorQ1_2D_32 = FEMGradientOperator<Q1Quad2D, Real32>;
    using FEMGradientOperatorQ1_3D_32 = FEMGradientOperator<Q1Hex3D, Real32>;
    using FEMGradientOperatorQ1Reduced_3D_32 =
        FEMGradientOperator<Q1Hex3DReduced, Real32>;

}  // namespace muGrid

#endif  // SRC_LIBMUGRID_OPERATORS_FEM_GRADIENT_HH_
