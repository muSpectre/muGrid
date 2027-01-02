/**
 * @file   nodal_moments.hh
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   16 Sep 2026
 *
 * @brief  Fused element moments of a nodal scalar field: the integrals
 *         M_k = ∫_e rho(x)^k dx of the FE interpolant over each cell, and
 *         their derivatives with respect to the nodal values.
 *
 * Why moments and not a named energy
 * ----------------------------------
 * The consumer is the phase-field regularisation of a topology optimisation,
 * whose double well W(rho) = rho^2 (1-rho)^2 expands as rho^2 - 2 rho^3 + rho^4.
 * Its cell integral is therefore M_2 - 2 M_3 + M_4 and its nodal gradient the
 * same combination of the moment gradients. Keeping the moments as the
 * interface leaves the *energy* to the caller, exactly as
 * IsotropicStiffnessOperator::compute_sensitivity leaves the material model to
 * the caller: any other polynomial well is a change of coefficients, with no
 * kernel change and nothing material-specific compiled into µGrid.
 *
 * Why it is one fused pass
 * ------------------------
 * Evaluated in array-at-a-time form (e.g. with NumPy), this computation
 * materialises the interpolant at every quadrature point of every cell at
 * once -- for the 3x3x3 rule a 27-fold copy of the grid, plus a temporary per
 * term of the polynomial, far more memory than the solver it regularises.
 * Here every quadrature point is an intermediate consumed in registers and
 * the pass is O(1) in scratch memory. Arithmetic cost is
 * O(2^Dim · NbQuad · NbNodes) per node (each cell is evaluated once per
 * corner; see the kernels).
 *
 * Layout
 * ------
 * On the periodic grid µGrid uses there is exactly one node per cell (the
 * cell's lower-left corner), so nodal and cell fields have the same shape and
 * thread `i` owns both node `i` and cell `i`. `moments` are cell quantities,
 * `moment_gradients` nodal ones; both are written only on the interior
 * (owned) region, and the caller must have communicated the ghosts of `rho`
 * beforehand. Because each thread writes only its own entries, there are no
 * atomics and no scatter/ghost-reduction pass -- the same property that makes
 * the fused stiffness kernel cheap.
 *
 * Copyright © 2026 Lars Pastewka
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

#ifndef SRC_LIBMUGRID_OPERATORS_NODAL_MOMENTS_HH_
#define SRC_LIBMUGRID_OPERATORS_NODAL_MOMENTS_HH_

#include <array>
#include <string>

#include "collection/field_collection_global.hh"
#include "core/exception.hh"
#include "core/types.hh"
#include "field/field_typed.hh"
#include "operators/fem_element.hh"
#include "kokkos/kokkos_operators.hh"
#include "operators/solids/isotropic_stiffness.hh"

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
#include "memory/gpu_runtime.hh"
#endif

namespace muGrid {

    //! Moments computed by NodalMomentOperator: k = 2, 3, 4, the powers the
    //! quartic double well needs. k = 0 is the cell volume and k = 1 the
    //! element average, both already available elsewhere.
    constexpr Index_t NB_NODAL_MOMENTS = 3;
    //! Lowest power computed (M_2); moment j corresponds to k = j + FIRST.
    constexpr Index_t FIRST_NODAL_MOMENT = 2;

    namespace nodal_moment_kernels {

        //! Host kernel, 2D. `rho` and the outputs point at the *ghosted*
        //! buffers; (nx, ny) is the interior (owned) extent and the pointers
        //! are pre-offset to its first entry.
        template <typename T, class Element>
        void nodal_moments_2d_host(const T * rho, T * moments,
                                   T * moment_gradients, Index_t nx,
                                   Index_t ny, Index_t rho_stride_x,
                                   Index_t rho_stride_y, Index_t mom_stride_x,
                                   Index_t mom_stride_y, Index_t mom_stride_c,
                                   T cell_volume);

        //! Host kernel, 3D.
        template <typename T, class Element>
        void nodal_moments_3d_host(const T * rho, T * moments,
                                   T * moment_gradients, Index_t nx,
                                   Index_t ny, Index_t nz,
                                   Index_t rho_stride_x, Index_t rho_stride_y,
                                   Index_t rho_stride_z, Index_t mom_stride_x,
                                   Index_t mom_stride_y, Index_t mom_stride_z,
                                   Index_t mom_stride_c, T cell_volume);

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
        template <typename T, class Element>
        void nodal_moments_2d_gpu(const T * rho, T * moments,
                                  T * moment_gradients, Index_t nx, Index_t ny,
                                  Index_t rho_stride_x, Index_t rho_stride_y,
                                  Index_t mom_stride_x, Index_t mom_stride_y,
                                  Index_t mom_stride_c, T cell_volume);

        template <typename T, class Element>
        void nodal_moments_3d_gpu(const T * rho, T * moments,
                                  T * moment_gradients, Index_t nx, Index_t ny,
                                  Index_t nz, Index_t rho_stride_x,
                                  Index_t rho_stride_y, Index_t rho_stride_z,
                                  Index_t mom_stride_x, Index_t mom_stride_y,
                                  Index_t mom_stride_z, Index_t mom_stride_c,
                                  T cell_volume);
#endif

    }  // namespace nodal_moment_kernels

    /**
     * @class NodalMomentOperator
     * @brief Cell moments ∫_e rho^k dx (k = 2, 3, 4) of a nodal scalar field
     *        and their nodal gradients, in one fused pass.
     *
     * For each cell e and k = 2, 3, 4,
     *
     *     M_k(e) = ∫_e rho^k dx = V Σ_q w_q rho_q^k,  rho_q = Σ_n N_n(x_q) rho_n,
     *
     * and for each node i the gradient of Σ_e M_k(e),
     *
     *     ∂/∂rho_i Σ_e M_k(e) = V Σ_{e ∋ i} Σ_q w_q k rho_q^(k-1) N_i(x_q),
     *
     * with V = h_x h_y [h_z]. The element (FEMElementKind) selects the rule
     * of MomentQuadrature: for Q1 the 3-point-per-axis tensor Gauss rule,
     * for P1 a Gauss-Jacobi rule on each sub-simplex (the simplex
     * interpolant is only piecewise linear over the cell). Both are exact
     * for the quartic integrand.
     */
    template <Dim_t Dim>
    class NodalMomentOperator {
        static_assert(Dim == 2 || Dim == 3,
                      "NodalMomentOperator is only implemented for 2D and 3D");

    public:
        //! The two element families, selected at construction. Both put one
        //! node on each of the cell's 2^Dim corners; they differ only in the
        //! interpolant, hence in the moment quadrature.
        using Q1 = std::conditional_t<Dim == 2, Q1Quad2D, Q1Hex3D>;
        using P1 = std::conditional_t<Dim == 2, P1Tri2D, P1Tet3D>;
        static constexpr Index_t NB_NODES = MomentQuadrature<Q1>::NbNodes;

        /**
         * @brief Construct from the grid spacing.
         *
         * Only the cell volume enters: the moments integrate a function of the
         * interpolant, which carries no derivative and hence no 1/h factors.
         *
         * @param grid_spacing Positive spacing h_d per axis
         * @param element      Element family (default Q1)
         * @throws RuntimeError if a spacing is not positive
         */
        explicit NodalMomentOperator(
            const std::array<Real, Dim> & grid_spacing,
            FEMElementKind element = FEMElementKind::Q1)
            : element{element} {
            if (element == FEMElementKind::Q1Reduced) {
                throw RuntimeError{
                    operator_name() +
                    ": the one-point element q1_reduced is not supported; "
                    "moments of the interpolant need the full quadrature"};
            }
            Real vol{1.0};
            for (Dim_t d = 0; d < Dim; ++d) {
                if (not(grid_spacing[d] > 0.0)) {
                    throw RuntimeError{operator_name() +
                                       ": grid spacing must be positive"};
                }
                vol *= grid_spacing[d];
            }
            this->cell_volume = vol;
        }

        NodalMomentOperator() = delete;
        NodalMomentOperator(const NodalMomentOperator &) = delete;
        NodalMomentOperator(NodalMomentOperator &&) = default;
        ~NodalMomentOperator() = default;
        NodalMomentOperator & operator=(const NodalMomentOperator &) = delete;
        NodalMomentOperator & operator=(NodalMomentOperator &&) = default;

        static std::string operator_name() {
            return "NodalMomentOperator" + std::to_string(Dim) + "D";
        }

        //! Cell volume h_x h_y [h_z].
        Real get_cell_volume() const { return this->cell_volume; }

        //! Element family this operator integrates.
        FEMElementKind get_element() const { return this->element; }

        //! Number of quadrature points per cell, for the chosen element.
        Index_t get_nb_quad() const {
            return this->element == FEMElementKind::Q1
                       ? MomentQuadrature<Q1>::NbQuad
                       : MomentQuadrature<P1>::NbQuad;
        }

        /**
         * @brief Compute the moments and their nodal gradients.
         *
         * @param rho               nodal scalar field, ghosts already
         *                          communicated
         * @param moments           cell field with NB_NODAL_MOMENTS
         *                          components; component j receives
         *                          ∫_e rho^(j+2) dx
         * @param moment_gradients  nodal field with NB_NODAL_MOMENTS
         *                          components; component j receives
         *                          Σ_e ∂(∫_e rho^(j+2) dx)/∂rho_n
         */
        void compute(const TypedFieldBase<Real> & rho,
                     TypedFieldBase<Real> & moments,
                     TypedFieldBase<Real> & moment_gradients) const {
            this->compute_impl<Real>(rho, moments, moment_gradients);
        }

        //! Single-precision (Real32) overload.
        void compute(const TypedFieldBase<Real32> & rho,
                     TypedFieldBase<Real32> & moments,
                     TypedFieldBase<Real32> & moment_gradients) const {
            this->compute_impl<Real32>(rho, moments, moment_gradients);
        }

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
        //! Device overloads.
        void compute(const TypedFieldBase<Real, DefaultDeviceSpace> & rho,
                     TypedFieldBase<Real, DefaultDeviceSpace> & moments,
                     TypedFieldBase<Real, DefaultDeviceSpace> & grads) const {
            this->compute_impl<Real>(rho, moments, grads);
        }
        void compute(const TypedFieldBase<Real32, DefaultDeviceSpace> & rho,
                     TypedFieldBase<Real32, DefaultDeviceSpace> & moments,
                     TypedFieldBase<Real32, DefaultDeviceSpace> & grads) const {
            this->compute_impl<Real32>(rho, moments, grads);
        }
#endif

    protected:
        /**
         * @brief Validate the three fields and return the interior extent.
         *
         * The kernel reads, for its own node, the cells at offset -1 and their
         * nodes at offset +1, so one ghost layer on each side of every axis is
         * required -- the same stencil as the fused stiffness operator.
         */
        template <typename T, typename Space>
        std::array<Index_t, Dim>
        validate(const TypedFieldBase<T, Space> & rho,
                 const TypedFieldBase<T, Space> & moments,
                 const TypedFieldBase<T, Space> & grads,
                 std::array<Index_t, Dim> & nb_with_ghosts) const {
            const auto op{[]() { return std::string{operator_name()}; }};
            auto * fc = dynamic_cast<const GlobalFieldCollection *>(
                &rho.get_collection());
            if (!fc) {
                throw RuntimeError{op() + " requires GlobalFieldCollection"};
            }
            if (&moments.get_collection() != &rho.get_collection() ||
                &grads.get_collection() != &rho.get_collection()) {
                throw RuntimeError{
                    op() + ": rho, moments and moment_gradients must live on the "
                         "same field collection"};
            }
            const auto left = fc->get_nb_ghosts_left();
            const auto right = fc->get_nb_ghosts_right();
            const auto with_ghosts = fc->get_nb_subdomain_grid_pts_with_ghosts();
            std::array<Index_t, Dim> interior{};
            for (Dim_t d = 0; d < Dim; ++d) {
                if (left[d] < 1 || right[d] < 1) {
                    throw RuntimeError{
                        op() + " requires at least 1 ghost cell on each side of "
                             "every axis"};
                }
                // Handed out per axis of the kernels: the grid axes in
                // reverse order, so that their x is the contiguous last one
                nb_with_ghosts[Dim - 1 - d] = with_ghosts[d];
                interior[Dim - 1 - d] = with_ghosts[d] - 2;
            }
            auto check_components = [&op](const TypedFieldBase<T, Space> & f,
                                          const char * what) {
                if (f.get_nb_components() != NB_NODAL_MOMENTS) {
                    throw RuntimeError{
                        op() + ": " + what + " must have " +
                        std::to_string(NB_NODAL_MOMENTS) + " components, got " +
                        std::to_string(f.get_nb_components())};
                }
                if (f.get_nb_sub_pts() != 1) {
                    throw RuntimeError{
                        op() + ": " + what + " must have one sub-point per "
                        "pixel, got " + std::to_string(f.get_nb_sub_pts())};
                }
            };
            if (rho.get_nb_components() != 1 || rho.get_nb_sub_pts() != 1) {
                throw RuntimeError{op() +
                                   ": rho must be a scalar (1-component) field "
                                   "on one sub-point per pixel"};
            }
            check_components(moments, "moments");
            check_components(grads, "moment_gradients");
            return interior;
        }

        /**
         * @brief Spatial strides, component stride and interior offset of a
         *        field.
         *
         * Fields are stored as a structure of arrays in every memory space:
         * spatial stride 1 along the first axis of the kernels (the last
         * grid axis; `nb_with_ghosts` is per kernel axis), one component a whole
         * (ghosted) grid apart, which is what makes a warp's access to one
         * component contiguous on a device.
         */
        struct Strides {
            std::array<Index_t, Dim> spatial;
            Index_t component;
            Index_t offset;  //!< buffer origin to the first interior entry
        };

        static Strides
        strides_of(const std::array<Index_t, Dim> & nb_with_ghosts) {
            Strides s{};
            Index_t nb_pts{1};
            for (Dim_t d = 0; d < Dim; ++d) { nb_pts *= nb_with_ghosts[d]; }
            Index_t stride{1};
            s.component = nb_pts;
            s.offset = 0;
            for (Dim_t d = 0; d < Dim; ++d) {
                s.spatial[d] = stride;
                // one ghost on the low side of every axis
                s.offset += stride;
                stride *= nb_with_ghosts[d];
            }
            return s;
        }

        template <typename T>
        void compute_impl(const TypedFieldBase<T> & rho,
                          TypedFieldBase<T> & moments,
                          TypedFieldBase<T> & grads) const {
            std::array<Index_t, Dim> ng{};
            const auto n = this->validate(rho, moments, grads, ng);
            const auto rs = strides_of(ng);
            const auto ms = strides_of(ng);
            const T * r = rho.data() + rs.offset;
            T * m = moments.data() + ms.offset;
            T * g = grads.data() + ms.offset;
            const T vol{static_cast<T>(this->cell_volume)};
            const bool q1{this->element == FEMElementKind::Q1};
            if (kokkos::kernels_enabled()) {
                const bool three_d{Dim == 3};
                auto call = [&](auto tag) {
                    kokkos::raw::nodal_moments<
                        T, typename decltype(tag)::type>(
                        -1, r, m, g, n[0], n[1], three_d ? n[Dim - 1] : 1,
                        rs.spatial[0], rs.spatial[1],
                        three_d ? rs.spatial[Dim - 1] : 0, ms.spatial[0],
                        ms.spatial[1], three_d ? ms.spatial[Dim - 1] : 0,
                        ms.component, vol);
                };
                if (q1) { call(Tag<Q1>{}); } else { call(Tag<P1>{}); }
                return;
            }
            if constexpr (Dim == 2) {
                auto call = [&](auto tag) {
                    nodal_moment_kernels::nodal_moments_2d_host<
                        T, typename decltype(tag)::type>(
                        r, m, g, n[0], n[1], rs.spatial[0], rs.spatial[1],
                        ms.spatial[0], ms.spatial[1], ms.component, vol);
                };
                if (q1) { call(Tag<Q1>{}); } else { call(Tag<P1>{}); }
            } else {
                auto call = [&](auto tag) {
                    nodal_moment_kernels::nodal_moments_3d_host<
                        T, typename decltype(tag)::type>(
                        r, m, g, n[0], n[1], n[2], rs.spatial[0],
                        rs.spatial[1], rs.spatial[2], ms.spatial[0],
                        ms.spatial[1], ms.spatial[2], ms.component, vol);
                };
                if (q1) { call(Tag<Q1>{}); } else { call(Tag<P1>{}); }
            }
        }

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
        template <typename T>
        void compute_impl(const TypedFieldBase<T, DefaultDeviceSpace> & rho,
                          TypedFieldBase<T, DefaultDeviceSpace> & moments,
                          TypedFieldBase<T, DefaultDeviceSpace> & grads) const {
            DeviceGuard device_guard{rho.get_device_id()};
            std::array<Index_t, Dim> ng{};
            const auto n = this->validate(rho, moments, grads, ng);
            const auto rs = strides_of(ng);
            const auto ms = strides_of(ng);
            const T * r = rho.view().data() + rs.offset;
            T * m = moments.view().data() + ms.offset;
            T * g = grads.view().data() + ms.offset;
            const T vol{static_cast<T>(this->cell_volume)};
            const bool q1{this->element == FEMElementKind::Q1};
            if (kokkos::kernels_enabled()) {
                const bool three_d{Dim == 3};
                auto call = [&](auto tag) {
                    kokkos::raw::nodal_moments<
                        T, typename decltype(tag)::type>(
                        rho.get_device_id(), r, m, g, n[0], n[1], three_d ? n[Dim - 1] : 1,
                        rs.spatial[0], rs.spatial[1],
                        three_d ? rs.spatial[Dim - 1] : 0, ms.spatial[0],
                        ms.spatial[1], three_d ? ms.spatial[Dim - 1] : 0,
                        ms.component, vol);
                };
                if (q1) { call(Tag<Q1>{}); } else { call(Tag<P1>{}); }
                return;
            }
            if constexpr (Dim == 2) {
                auto call = [&](auto tag) {
                    nodal_moment_kernels::nodal_moments_2d_gpu<
                        T, typename decltype(tag)::type>(
                        r, m, g, n[0], n[1], rs.spatial[0], rs.spatial[1],
                        ms.spatial[0], ms.spatial[1], ms.component, vol);
                };
                if (q1) { call(Tag<Q1>{}); } else { call(Tag<P1>{}); }
            } else {
                auto call = [&](auto tag) {
                    nodal_moment_kernels::nodal_moments_3d_gpu<
                        T, typename decltype(tag)::type>(
                        r, m, g, n[0], n[1], n[2], rs.spatial[0],
                        rs.spatial[1], rs.spatial[2], ms.spatial[0],
                        ms.spatial[1], ms.spatial[2], ms.component, vol);
                };
                if (q1) { call(Tag<Q1>{}); } else { call(Tag<P1>{}); }
            }
        }
#endif

        //! Carries an element type into a generic lambda.
        template <class E>
        struct Tag { using type = E; };

        Real cell_volume;
        FEMElementKind element;
    };

    //! 2D alias.
    using NodalMomentOperator2D = NodalMomentOperator<2>;
    //! 3D alias.
    using NodalMomentOperator3D = NodalMomentOperator<3>;

}  // namespace muGrid

#endif  // SRC_LIBMUGRID_OPERATORS_NODAL_MOMENTS_HH_
