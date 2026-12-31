/**
 * @file   isotropic_stiffness_2d.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   31 Dec 2025
 *
 * @brief  Host (2D) implementation of the fused isotropic stiffness
 *         operator: geometry precomputation (G, V, D̄) and the CPU kernels
 *         for K u, the macro RHS, the stress integral, diag(K) and the
 *         sensitivity contractions.
 *
 * Copyright © 2025 Lars Pastewka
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

#include "isotropic_stiffness.hh"
#include "collection/field_collection_global.hh"
#include "core/exception.hh"

#include <cassert>

namespace muGrid {

    // Forward declarations of the (templated) host kernels defined at the
    // bottom of this file, so the operator's impl methods below can call them.
    namespace isotropic_stiffness_kernels {
        template <typename T>
        void isotropic_stiffness_2d_host(
            const T *, const T *, const T *, T *, Index_t, Index_t, Index_t,
            Index_t, Index_t, Index_t, Index_t, Index_t, Index_t, Index_t,
            Index_t, Index_t, const T *, const T *, T, bool);
        template <typename T>
        void isotropic_stiffness_2d_host_uniform(
            const T *, T, T, T *, Index_t, Index_t, Index_t, Index_t, Index_t,
            Index_t, Index_t, Index_t, const T *, const T *, T, bool);
        template <typename T>
        void isotropic_stiffness_2d_host_macro_rhs(
            const T *, const T *, T *, Index_t, Index_t, Index_t, Index_t,
            Index_t, Index_t, Index_t, const T *, const T *, T, bool);
        template <typename T>
        void isotropic_stiffness_2d_host_average(
            const T *, const T *, const T *, Index_t, Index_t, Index_t, Index_t,
            Index_t, Index_t, Index_t, const T *, const T *, Real, Real *);
        template <typename T>
        void isotropic_stiffness_2d_host_sensitivity(
            const T *, const T *, T *, T *, Index_t, Index_t, Index_t, Index_t,
            Index_t, Index_t, Index_t, const T *, const T *, const T *,
            const T *);
    }  // namespace isotropic_stiffness_kernels

    // ============================================================================
    // 2D Implementation
    // ============================================================================

    // Shape-function gradients and quadrature weights come from the element
    // traits (fem_element.hh) via the operator's runtime element data; only
    // the precompute below reads them, so the per-element kernels are
    // element-agnostic.

    template <>
    void IsotropicStiffnessOperator<2>::precompute_matrices() {
        // Initialize matrices to zero
        std::fill(G_matrix.begin(), G_matrix.end(), 0.0);
        std::fill(V_matrix.begin(), V_matrix.end(), 0.0);

        const Real hx = grid_spacing[0];
        const Real hy = grid_spacing[1];
        const Real scale[2] = {1.0 / hx, 1.0 / hy};

        // Selected element's reference shape-function gradient B[q][d][n].
        auto B = [this](Index_t q, Index_t d, Index_t n) {
            return elem_B[(q * NB_DOFS_PER_NODE + d) * NB_NODES + n];
        };

        // G = Σ_q w_q B_q^T I_sym B_q (shear/μ geometry) and
        // V = Σ_q w_q (B_q^T m)(m^T B_q) (volumetric/λ geometry), m = [1,1,0]^T.
        // Component-wise, with physical gradients ∂_a N_I = B[q][a][I] / h_a and
        // DOF index (I, a) -> I·Dim + a:
        //   G_(Ia)(Jb) = ½ Σ_q w_q (δ_ab ∇N_I·∇N_J + ∂_b N_I ∂_a N_J),
        //   V_(Ia)(Jb) =   Σ_q w_q ∂_a N_I ∂_b N_J,
        // so uᵀ G v = Σ_q w_q ε(u):ε(v) and uᵀ V v = Σ_q w_q tr ε(u) tr ε(v).
        // The Voigt shear rows carry engineering strains 2ε_ab, hence the ½.
        for (Index_t q = 0; q < elem_nb_quad; ++q) {
            Real w = elem_Wfrac[q] * hx * hy;  // weight includes element area
            for (Index_t I = 0; I < NB_NODES; ++I) {
                for (Index_t J = 0; J < NB_NODES; ++J) {
                    for (Index_t a = 0; a < NB_DOFS_PER_NODE; ++a) {
                        for (Index_t b = 0; b < NB_DOFS_PER_NODE; ++b) {
                            Real g_contrib = 0.0;
                            // Normal strain terms (εxx, εyy).
                            if (a == b) {
                                g_contrib += B(q, a, I) * scale[a] *
                                             B(q, a, J) * scale[a];
                            }
                            // Engineering-shear coupling (2εxy), factor 1/2.
                            if (a == 0 && b == 0) {
                                g_contrib += 0.5 * B(q, 1, I) * scale[1] *
                                             B(q, 1, J) * scale[1];
                            } else if (a == 1 && b == 1) {
                                g_contrib += 0.5 * B(q, 0, I) * scale[0] *
                                             B(q, 0, J) * scale[0];
                            } else if (a == 0 && b == 1) {
                                g_contrib += 0.5 * B(q, 1, I) * scale[1] *
                                             B(q, 0, J) * scale[0];
                            } else if (a == 1 && b == 0) {
                                g_contrib += 0.5 * B(q, 0, I) * scale[0] *
                                             B(q, 1, J) * scale[1];
                            }
                            // V: (B^T m)(m^T B), trace(ε) = εxx + εyy.
                            Real BtmI =
                                (a == 0 ? B(q, 0, I) * scale[0] : 0.0) +
                                (a == 1 ? B(q, 1, I) * scale[1] : 0.0);
                            Real BtmJ =
                                (b == 0 ? B(q, 0, J) * scale[0] : 0.0) +
                                (b == 1 ? B(q, 1, J) * scale[1] : 0.0);
                            Index_t idx =
                                (I * NB_DOFS_PER_NODE + a) * NB_ELEMENT_DOFS +
                                (J * NB_DOFS_PER_NODE + b);
                            G_matrix[idx] += w * g_contrib;
                            V_matrix[idx] += w * BtmI * BtmJ;
                        }
                    }
                }
            }
        }

        // Element-averaged gradient operator: Dbar[j*NB_NODES+n] =
        // scale[j] Σ_q Wfrac_q B[q][j][n] (fractional weights, summing to 1).
        std::fill(Dbar_matrix.begin(), Dbar_matrix.end(), 0.0);
        for (Index_t j = 0; j < NB_DOFS_PER_NODE; ++j) {
            for (Index_t n = 0; n < NB_NODES; ++n) {
                Real s = 0.0;
                for (Index_t q = 0; q < elem_nb_quad; ++q) {
                    s += elem_Wfrac[q] * B(q, j, n);
                }
                Dbar_matrix[j * NB_NODES + n] = scale[j] * s;
            }
        }
    }

    template <>
    template <typename T>
    void IsotropicStiffnessOperator<2>::apply_impl(
        const TypedFieldBase<T> & displacement,
        const TypedFieldBase<T> & lambda, const TypedFieldBase<T> & mu,
        T alpha, TypedFieldBase<T> & force, bool increment,
        Index_t plane_begin, Index_t plane_end) const {

        // Validate field collections and ghosts; the dimension-generic checks
        // live in internal::validate_stiffness_fields (isotropic_stiffness.hh).
        internal::check_stiffness_field_shapes<2>(
            {&displacement, &force}, {&lambda, &mu});
        const auto info = internal::validate_stiffness_fields<2>(
            displacement.get_collection(), lambda.get_collection());
        const auto * disp_global_fc = info.disp_fc;
        const auto * mat_global_fc = info.mat_fc;

        // Computable region (node field == material field, guaranteed above).
        const Index_t nnx = info.nb_computable[0];
        const Index_t nny = info.nb_computable[1];
        const Index_t nelx = nnx;
        const Index_t nely = nny;

        // Stencil offset: one ghost cell on each side (see validation helper).
        constexpr Index_t STENCIL_LEFT = 1;

        // Node dimensions (for displacement/force fields with ghosts)
        auto nb_nodes = disp_global_fc->get_nb_subdomain_grid_pts_with_ghosts();
        Index_t nx = nb_nodes[0];

        // Offset to first computable node (based on stencil requirements, not ghost size)
        // This allows computing in ghost regions where stencil has valid data
        Index_t disp_offset_x = STENCIL_LEFT;
        Index_t disp_offset_y = STENCIL_LEFT;
        Index_t mat_offset_x = STENCIL_LEFT;
        Index_t mat_offset_y = STENCIL_LEFT;

        // Strides of the node fields in the host layout of their
        // collection (see internal::nodal_strides)
        const auto disp_strides{
            internal::nodal_strides(displacement, NB_DOFS_PER_NODE, nx, 1)};
        Index_t disp_stride_d = disp_strides.d;
        Index_t disp_stride_x = disp_strides.x;
        Index_t disp_stride_y = disp_strides.y;

        // Material field strides (with ghosts if present)
        auto mat_nb_pts_with_ghosts =
            mat_global_fc->get_nb_subdomain_grid_pts_with_ghosts();
        Index_t mat_nx = mat_nb_pts_with_ghosts[0];
        Index_t mat_stride_x = 1;
        Index_t mat_stride_y = mat_nx;

        const auto force_strides{
            internal::nodal_strides(force, NB_DOFS_PER_NODE, nx, 1)};
        Index_t force_stride_d = force_strides.d;
        Index_t force_stride_x = force_strides.x;
        Index_t force_stride_y = force_strides.y;

        // Offset data pointers to point to first computable node
        Index_t disp_offset = disp_offset_x * disp_stride_x +
                              disp_offset_y * disp_stride_y;
        Index_t force_offset = disp_offset_x * force_stride_x +
                               disp_offset_y * force_stride_y;
        Index_t mat_offset = mat_offset_x * mat_stride_x +
                             mat_offset_y * mat_stride_y;

        // Only the planes [plane_begin, plane_end) of the last axis (see
        // apply_planes): start that many planes in, compute fewer.
        const auto planes = internal::plane_range(nny, plane_begin, plane_end);
        if (planes.second == 0) {
            return;
        }
        disp_offset += planes.first * disp_stride_y;
        force_offset += planes.first * force_stride_y;
        mat_offset += planes.first * mat_stride_y;

        const T * disp_data = displacement.data() + disp_offset;
        const T * lambda_data = lambda.data() + mat_offset;
        const T * mu_data = mu.data() + mat_offset;
        T * force_data = force.data() + force_offset;

        // The geometry matrices are stored in double; for the double
        // instantiation they pass straight through, otherwise they are
        // converted to T once into the scratch arrays.
        std::array<T, NB_ELEMENT_DOFS * NB_ELEMENT_DOFS> G_s, V_s;
        const T * G_ptr = geometry_as<T>(G_matrix, G_s);
        const T * V_ptr = geometry_as<T>(V_matrix, V_s);

        isotropic_stiffness_kernels::isotropic_stiffness_2d_host<T>(
            disp_data, lambda_data, mu_data, force_data, nnx,
            planes.second,         // Number of interior nodes
            nelx, planes.second,   // Number of elements
            disp_stride_x, disp_stride_y, disp_stride_d, mat_stride_x,
            mat_stride_y, force_stride_x, force_stride_y, force_stride_d,
            G_ptr, V_ptr, alpha, increment);
    }

    template <>
    template <typename T>
    void IsotropicStiffnessOperator<2>::apply_uniform_impl(
        const TypedFieldBase<T> & displacement, T lambda, T mu,
        T alpha, TypedFieldBase<T> & force, bool increment) const {
    internal::check_stiffness_field_shapes<2>(
        {&displacement, &force}, {});


        // Uniform Lamé scalars: no material field. Mirrors apply_impl<2> minus
        // all material-field discovery and validation.
        auto & disp_coll = displacement.get_collection();
        auto * disp_global_fc =
            dynamic_cast<const GlobalFieldCollection *>(&disp_coll);
        if (!disp_global_fc) {
            throw RuntimeError(
                "IsotropicStiffnessOperator2D requires GlobalFieldCollection");
        }

        auto nb_ghosts_left = disp_global_fc->get_nb_ghosts_left();
        auto nb_ghosts_right = disp_global_fc->get_nb_ghosts_right();
        if (nb_ghosts_left[0] < 1 || nb_ghosts_left[1] < 1 ||
            nb_ghosts_right[0] < 1 || nb_ghosts_right[1] < 1) {
            throw RuntimeError("IsotropicStiffnessOperator2D requires at least "
                               "1 ghost cell on both sides of "
                               "displacement/force fields");
        }

        constexpr Index_t STENCIL_LEFT = 1;
        constexpr Index_t STENCIL_RIGHT = 1;

        auto nb_with_ghosts =
            disp_global_fc->get_nb_subdomain_grid_pts_with_ghosts();
        Index_t nnx = nb_with_ghosts[0] - STENCIL_LEFT - STENCIL_RIGHT;
        Index_t nny = nb_with_ghosts[1] - STENCIL_LEFT - STENCIL_RIGHT;

        Index_t nx = nb_with_ghosts[0];

        const auto disp_strides{
            internal::nodal_strides(displacement, NB_DOFS_PER_NODE, nx, 1)};
        Index_t disp_stride_d = disp_strides.d;
        Index_t disp_stride_x = disp_strides.x;
        Index_t disp_stride_y = disp_strides.y;
        const auto force_strides{
            internal::nodal_strides(force, NB_DOFS_PER_NODE, nx, 1)};
        Index_t force_stride_d = force_strides.d;
        Index_t force_stride_x = force_strides.x;
        Index_t force_stride_y = force_strides.y;

        Index_t disp_offset =
            STENCIL_LEFT * disp_stride_x + STENCIL_LEFT * disp_stride_y;
        Index_t force_offset =
            STENCIL_LEFT * force_stride_x + STENCIL_LEFT * force_stride_y;

        std::array<T, NB_ELEMENT_DOFS * NB_ELEMENT_DOFS> G_s, V_s;
        const T * G_ptr = geometry_as<T>(G_matrix, G_s);
        const T * V_ptr = geometry_as<T>(V_matrix, V_s);

        isotropic_stiffness_kernels::isotropic_stiffness_2d_host_uniform<T>(
            displacement.data() + disp_offset, lambda, mu,
            force.data() + force_offset, nnx, nny, disp_stride_x, disp_stride_y,
            disp_stride_d, force_stride_x, force_stride_y, force_stride_d,
            G_ptr, V_ptr, alpha, increment);
    }

    template <>
    template <typename T>
    void IsotropicStiffnessOperator<2>::apply_macro_rhs_impl(
        const TypedFieldBase<T> & lambda, const TypedFieldBase<T> & mu,
        const std::array<Real, 4> & E_macro,
        TypedFieldBase<T> & force) const {

        // The force field plays the role of the node field for geometry; the
        // displacement is the constant affine pattern folded into Gu, Vu.
        internal::check_stiffness_field_shapes<2>(
            {&force}, {&lambda, &mu});
        const auto info = internal::validate_stiffness_fields<2>(
            force.get_collection(), lambda.get_collection());
        const auto * node_global_fc = info.disp_fc;
        const auto * mat_global_fc = info.mat_fc;

        const Index_t nnx = info.nb_computable[0];
        const Index_t nny = info.nb_computable[1];
        constexpr Index_t STENCIL_LEFT = 1;

        auto nb_nodes = node_global_fc->get_nb_subdomain_grid_pts_with_ghosts();
        Index_t nx = nb_nodes[0];
        auto mat_nb = mat_global_fc->get_nb_subdomain_grid_pts_with_ghosts();
        Index_t mat_nx = mat_nb[0];

        Index_t mat_stride_x = 1;
        Index_t mat_stride_y = mat_nx;
        const auto force_strides{
            internal::nodal_strides(force, NB_DOFS_PER_NODE, nx, 1)};
        Index_t force_stride_d = force_strides.d;
        Index_t force_stride_x = force_strides.x;
        Index_t force_stride_y = force_strides.y;

        Index_t force_offset =
            STENCIL_LEFT * force_stride_x + STENCIL_LEFT * force_stride_y;
        Index_t mat_offset =
            STENCIL_LEFT * mat_stride_x + STENCIL_LEFT * mat_stride_y;

        ElementMatrix Gu{}, Vu{};
        this->macro_rhs_vectors(E_macro, Gu, Vu);
        std::array<T, NB_ELEMENT_DOFS * NB_ELEMENT_DOFS> Gu_s, Vu_s;
        const T * Gu_ptr = geometry_as<T>(Gu, Gu_s);
        const T * Vu_ptr = geometry_as<T>(Vu, Vu_s);

        isotropic_stiffness_kernels::isotropic_stiffness_2d_host_macro_rhs<T>(
            lambda.data() + mat_offset, mu.data() + mat_offset,
            force.data() + force_offset, nnx, nny, mat_stride_x, mat_stride_y,
            force_stride_x, force_stride_y, force_stride_d, Gu_ptr,
            Vu_ptr, static_cast<T>(1), false);
    }

    template <>
    template <typename T>
    void IsotropicStiffnessOperator<2>::assemble_diagonal_impl(
        const TypedFieldBase<T> & lambda, const TypedFieldBase<T> & mu,
        TypedFieldBase<T> & diagonal) const {

        // diag(K) = Σ_e (2μ_e diag(G) + λ_e diag(V)); this is the macro-RHS
        // gather with the constant per-element vectors Gu, Vu replaced by the
        // diagonals of the element matrices G, V. The diagonal field plays the
        // role of the node (force) field.
        internal::check_stiffness_field_shapes<2>(
            {&diagonal}, {&lambda, &mu});
        const auto info = internal::validate_stiffness_fields<2>(
            diagonal.get_collection(), lambda.get_collection());
        const auto * node_global_fc = info.disp_fc;
        const auto * mat_global_fc = info.mat_fc;

        const Index_t nnx = info.nb_computable[0];
        const Index_t nny = info.nb_computable[1];
        constexpr Index_t STENCIL_LEFT = 1;

        auto nb_nodes = node_global_fc->get_nb_subdomain_grid_pts_with_ghosts();
        Index_t nx = nb_nodes[0];
        auto mat_nb = mat_global_fc->get_nb_subdomain_grid_pts_with_ghosts();
        Index_t mat_nx = mat_nb[0];

        Index_t mat_stride_x = 1;
        Index_t mat_stride_y = mat_nx;
        const auto force_strides{
            internal::nodal_strides(diagonal, NB_DOFS_PER_NODE, nx, 1)};
        Index_t force_stride_d = force_strides.d;
        Index_t force_stride_x = force_strides.x;
        Index_t force_stride_y = force_strides.y;

        Index_t force_offset =
            STENCIL_LEFT * force_stride_x + STENCIL_LEFT * force_stride_y;
        Index_t mat_offset =
            STENCIL_LEFT * mat_stride_x + STENCIL_LEFT * mat_stride_y;

        // Diagonals of the element matrices (only the first NB_ELEMENT_DOFS
        // entries are read by the macro-RHS kernel, indexed by local DOF row).
        ElementMatrix Gd{}, Vd{};
        for (Index_t r = 0; r < NB_ELEMENT_DOFS; ++r) {
            Gd[r] = G_matrix[r * NB_ELEMENT_DOFS + r];
            Vd[r] = V_matrix[r * NB_ELEMENT_DOFS + r];
        }
        std::array<T, NB_ELEMENT_DOFS * NB_ELEMENT_DOFS> Gd_s, Vd_s;
        const T * Gd_ptr = geometry_as<T>(Gd, Gd_s);
        const T * Vd_ptr = geometry_as<T>(Vd, Vd_s);

        isotropic_stiffness_kernels::isotropic_stiffness_2d_host_macro_rhs<T>(
            lambda.data() + mat_offset, mu.data() + mat_offset,
            diagonal.data() + force_offset, nnx, nny, mat_stride_x,
            mat_stride_y, force_stride_x, force_stride_y, force_stride_d,
            Gd_ptr, Vd_ptr, static_cast<T>(1), false);
    }

    template <>
    template <typename T>
    void IsotropicStiffnessOperator<2>::compute_sensitivity_impl(
        const TypedFieldBase<T> & forward_disp,
        const std::array<Real, 4> & forward_macro,
        const TypedFieldBase<T> & costate_disp,
        const std::array<Real, 4> & costate_macro,
        TypedFieldBase<T> & g_shear, TypedFieldBase<T> & g_vol) const {

        // g_shear = aₑᵀ G bₑ, g_vol = aₑᵀ V bₑ, with aₑ, bₑ the total (macro +
        // fluctuation) element DOF vectors of the forward and costate fields.
        // Iterate the owned elements (one per pixel), exactly like
        // average_stress, so FFT-padded pixels are not double-counted; the
        // per-pixel output lives on the material (g_shear) collection.
        internal::check_stiffness_field_shapes<2>(
            {&forward_disp, &costate_disp}, {&g_shear, &g_vol});
        const auto info = internal::validate_stiffness_fields<2>(
            forward_disp.get_collection(), g_shear.get_collection());
        const auto * disp_fc = info.disp_fc;
        const auto * out_fc = info.mat_fc;

        auto disp_gl = disp_fc->get_nb_ghosts_left();
        auto disp_gr = disp_fc->get_nb_ghosts_right();
        auto disp_wg = disp_fc->get_nb_subdomain_grid_pts_with_ghosts();
        auto out_gl = out_fc->get_nb_ghosts_left();
        auto out_wg = out_fc->get_nb_subdomain_grid_pts_with_ghosts();

        const Index_t nelx = disp_wg[0] - disp_gl[0] - disp_gr[0];
        const Index_t nely = disp_wg[1] - disp_gl[1] - disp_gr[1];

        Index_t nx = disp_wg[0];
        Index_t out_nx = out_wg[0];

        const auto disp_strides{
            internal::nodal_strides(forward_disp, NB_DOFS_PER_NODE, nx, 1)};
        Index_t disp_stride_d = disp_strides.d;
        Index_t disp_stride_x = disp_strides.x;
        Index_t disp_stride_y = disp_strides.y;
        Index_t out_stride_x = 1;
        Index_t out_stride_y = out_nx;

        Index_t disp_offset =
            disp_gl[0] * disp_stride_x + disp_gl[1] * disp_stride_y;
        Index_t out_offset =
            out_gl[0] * out_stride_x + out_gl[1] * out_stride_y;

        std::array<Real, NB_ELEMENT_DOFS> ustar_f{}, ustar_c{};
        this->affine_element_dofs(forward_macro, ustar_f);
        this->affine_element_dofs(costate_macro, ustar_c);

        std::array<T, NB_ELEMENT_DOFS * NB_ELEMENT_DOFS> G_s, V_s;
        std::array<T, NB_ELEMENT_DOFS> uf_s, uc_s;
        const T * G_ptr = geometry_as<T>(G_matrix, G_s);
        const T * V_ptr = geometry_as<T>(V_matrix, V_s);
        const T * uf_ptr = geometry_as<T>(ustar_f, uf_s);
        const T * uc_ptr = geometry_as<T>(ustar_c, uc_s);

        isotropic_stiffness_kernels::isotropic_stiffness_2d_host_sensitivity<T>(
            forward_disp.data() + disp_offset,
            costate_disp.data() + disp_offset, g_shear.data() + out_offset,
            g_vol.data() + out_offset, nelx, nely, disp_stride_x, disp_stride_y,
            disp_stride_d, out_stride_x, out_stride_y, G_ptr, V_ptr, uf_ptr,
            uc_ptr);
    }

    template <>
    template <typename T>
    std::array<Real, 4> IsotropicStiffnessOperator<2>::average_stress_impl(
        const TypedFieldBase<T> & displacement,
        const TypedFieldBase<T> & lambda, const TypedFieldBase<T> & mu,
        const std::array<Real, 4> & E_macro) const {

        internal::check_stiffness_field_shapes<2>(
            {&displacement}, {&lambda, &mu});
        const auto info = internal::validate_stiffness_fields<2>(
            displacement.get_collection(), lambda.get_collection());
        const auto * disp_global_fc = info.disp_fc;
        const auto * mat_global_fc = info.mat_fc;

        // Integrate over exactly the *owned* pixels (one element per pixel),
        // not the stencil-computable region: the latter (with_ghosts - 2) can
        // include ghost/padding elements -- e.g. the FFTEngine real-space
        // collection pads one axis beyond the requested ghosts -- which carry
        // nonzero periodic material and would double-count into the integral.
        auto disp_gl = disp_global_fc->get_nb_ghosts_left();
        auto disp_gr = disp_global_fc->get_nb_ghosts_right();
        auto disp_wg = disp_global_fc->get_nb_subdomain_grid_pts_with_ghosts();
        auto mat_gl = mat_global_fc->get_nb_ghosts_left();
        auto mat_wg = mat_global_fc->get_nb_subdomain_grid_pts_with_ghosts();

        const Index_t nelx = disp_wg[0] - disp_gl[0] - disp_gr[0];
        const Index_t nely = disp_wg[1] - disp_gl[1] - disp_gr[1];

        Index_t nx = disp_wg[0];
        Index_t mat_nx = mat_wg[0];

        const auto disp_strides{
            internal::nodal_strides(displacement, NB_DOFS_PER_NODE, nx, 1)};
        Index_t disp_stride_d = disp_strides.d;
        Index_t disp_stride_x = disp_strides.x;
        Index_t disp_stride_y = disp_strides.y;
        Index_t mat_stride_x = 1;
        Index_t mat_stride_y = mat_nx;

        Index_t disp_offset =
            disp_gl[0] * disp_stride_x + disp_gl[1] * disp_stride_y;
        Index_t mat_offset =
            mat_gl[0] * mat_stride_x + mat_gl[1] * mat_stride_y;

        const Real vol_elem = grid_spacing[0] * grid_spacing[1];

        std::array<T, NB_DOFS_PER_NODE * NB_NODES> Dbar_s;
        std::array<T, 4> E_s;
        const T * Dbar_ptr = geometry_as<T>(Dbar_matrix, Dbar_s);
        const T * E_ptr = geometry_as<T>(E_macro, E_s);

        std::array<Real, 4> accum{};
        isotropic_stiffness_kernels::isotropic_stiffness_2d_host_average<T>(
            displacement.data() + disp_offset, lambda.data() + mat_offset,
            mu.data() + mat_offset, nelx, nely, disp_stride_x, disp_stride_y,
            disp_stride_d, mat_stride_x, mat_stride_y, Dbar_ptr,
            E_ptr, vol_elem, accum.data());
        return accum;
    }

    // ============================================================================
    // Host Kernel Implementations
    // ============================================================================

    namespace isotropic_stiffness_kernels {

        // Node offsets for 2D [node][dim]
        [[maybe_unused]] static const Index_t NODE_OFFSET_2D[4][2] = {
            {0, 0}, {1, 0}, {0, 1}, {1, 1}};

        // Vectorized shared kernel body for the per-pixel (Uniform == false)
        // and spatially-uniform (Uniform == true) stiffness apply.
        //
        // The nodal fields have the x-strides of one of the two host
        // layouts, chosen at compile time: array of structures (Soa == false:
        // component stride 1, node stride NB_DOFS) or structure of arrays
        // (Soa == true: node stride 1, component c of a row
        // `disp_stride_d`·c values further on, i.e. in its own block). The
        // material stride is 1 in both, and the two share every line but the
        // address of a value. Only the row pitches and the component stride
        // are runtime. Within one grid row
        // every address is therefore affine in ix with a small constant
        // offset, so the whole per-node computation — the four-element
        // gather, the row contractions and the force write — is straight-line
        // code the compiler vectorizes across ix (pragma below). The row
        // contraction is factored as f += 2μ·(G_row·u) + λ·(V_row·u), which
        // keeps the geometry coefficients loop-invariant broadcasts and
        // halves the per-lane multiplies compared with forming
        // (2μG + λV)[row][j] per pixel. Different ix are independent nodes,
        // so vectorization reorders no floating-point sum; within a node the
        // contraction is reassociated relative to the scalar kernel (a
        // few-ulp difference on an 8-term sum).
        template <typename T, bool Uniform, bool Increment, bool Soa>
        static void isotropic_stiffness_2d_row_kernel(
            const T * MUGRID_RESTRICT displacement,
            const T * MUGRID_RESTRICT lambda,
            const T * MUGRID_RESTRICT mu, T * MUGRID_RESTRICT force,
            Index_t nnx, Index_t nny, Index_t disp_stride_y,
            Index_t disp_stride_d, Index_t mat_stride_y,
            Index_t force_stride_y, Index_t force_stride_d,
            const T * MUGRID_RESTRICT G, const T * MUGRID_RESTRICT V, T alpha,
            T lam_u, T mu_u) {

            constexpr Index_t NB_DOFS = 2;
            constexpr Index_t NB_ELEM_DOFS = 8;

            // Signed strides: ghost rows/columns sit at negative offsets.
            using SIndex_t = std::ptrdiff_t;
            const SIndex_t dy = static_cast<SIndex_t>(disp_stride_y);
            const SIndex_t my = static_cast<SIndex_t>(mat_stride_y);
            const SIndex_t fy = static_cast<SIndex_t>(force_stride_y);
            // Between the components of a node (structure of arrays only)
            [[maybe_unused]] const SIndex_t dd =
                static_cast<SIndex_t>(disp_stride_d);
            [[maybe_unused]] const SIndex_t fd =
                static_cast<SIndex_t>(force_stride_d);

            // One element's contribution to its local node `ln` (rows
            // r0 = 2·ln, r0+1 of K_e = 2μG + λV applied to the element's
            // gathered displacement). rowA/rowB are the nodal rows below and
            // above the element. Array of structures: the element's four
            // nodes occupy 2·NB_DOFS consecutive values in each row, from
            // xb = NB_DOFS·(ix + element x-offset), so the gather is two
            // small contiguous loads. Structure of arrays: 2 consecutive
            // values in each of the NB_DOFS component blocks, from
            // xb = ix + element x-offset.
            const auto elem_contrib =
                [G, V, dd](const T * MUGRID_RESTRICT rowA,
                           const T * MUGRID_RESTRICT rowB, SIndex_t xb,
                           Index_t r0, T two_mu, T lam, T & f0,
                           T & f1) MUGRID_ALWAYS_INLINE {
                    (void)dd;
                    // u[NB_DOFS·node + component] of row A, then of row B
                    T u[NB_ELEM_DOFS];
                    if constexpr (Soa) {
                        // Written out: within a node the values are a block
                        // apart, and the loop over the nodes of the row
                        // vectorizes only with a straight-line body
                        u[0] = rowA[xb];
                        u[1] = rowA[xb + dd];
                        u[2] = rowA[xb + 1];
                        u[3] = rowA[xb + 1 + dd];
                        u[4] = rowB[xb];
                        u[5] = rowB[xb + dd];
                        u[6] = rowB[xb + 1];
                        u[7] = rowB[xb + 1 + dd];
                    } else {
                        for (Index_t d = 0; d < 2 * NB_DOFS; ++d) {
                            u[d] = rowA[xb + d];
                            u[2 * NB_DOFS + d] = rowB[xb + d];
                        }
                    }
                    const T * MUGRID_RESTRICT Gr = G + r0 * NB_ELEM_DOFS;
                    const T * MUGRID_RESTRICT Vr = V + r0 * NB_ELEM_DOFS;
                    T g0{0}, v0{0}, g1{0}, v1{0};
                    for (Index_t j = 0; j < NB_ELEM_DOFS; ++j) {
                        g0 += Gr[j] * u[j];
                        v0 += Vr[j] * u[j];
                        g1 += Gr[NB_ELEM_DOFS + j] * u[j];
                        v1 += Vr[NB_ELEM_DOFS + j] * u[j];
                    }
                    f0 += two_mu * g0 + lam * v0;
                    f1 += two_mu * g1 + lam * v1;
                };

            for (SIndex_t iy = 0; iy < static_cast<SIndex_t>(nny); ++iy) {
                // Nodal rows iy-1, iy, iy+1 and material rows iy-1, iy; the
                // out-of-range rows are ghost rows guaranteed by the stencil
                // requirement (one ghost cell on each side).
                const T * MUGRID_RESTRICT dm = displacement + (iy - 1) * dy;
                const T * MUGRID_RESTRICT dc = displacement + iy * dy;
                const T * MUGRID_RESTRICT dp = displacement + (iy + 1) * dy;
                const T * lm{nullptr};
                const T * lc{nullptr};
                const T * mm{nullptr};
                const T * mc{nullptr};
                if constexpr (!Uniform) {
                    lm = lambda + (iy - 1) * my;
                    lc = lambda + iy * my;
                    mm = mu + (iy - 1) * my;
                    mc = mu + iy * my;
                }
                T * MUGRID_RESTRICT f_row = force + iy * fy;

                #if defined(_MSC_VER)
                #pragma loop(ivdep)
                #elif defined(__clang__)
                #pragma clang loop vectorize(enable) interleave(enable)
                #elif defined(__GNUC__) && !defined(__NVCOMPILER)
                #pragma GCC ivdep
                #endif
                for (SIndex_t ix = 0; ix < static_cast<SIndex_t>(nnx); ++ix) {
                    // Lamé parameters of the four incident elements
                    // (x-offset -1/0 × y-offset -1/0).
                    T l00, m00, l10, m10, l01, m01, l11, m11;
                    if constexpr (Uniform) {
                        l00 = l10 = l01 = l11 = lam_u;
                        m00 = m10 = m01 = m11 = mu_u;
                    } else {
                        l00 = lm[ix - 1];
                        m00 = mm[ix - 1];
                        l10 = lm[ix];
                        m10 = mm[ix];
                        l01 = lc[ix - 1];
                        m01 = mc[ix - 1];
                        l11 = lc[ix];
                        m11 = mc[ix];
                    }

                    // Where the values of nodes ix-1 and ix start in a row
                    const SIndex_t xm = Soa ? ix - 1 : NB_DOFS * (ix - 1);
                    const SIndex_t xc = Soa ? ix : NB_DOFS * ix;

                    // The node (ix, iy) is local node 3/2/1/0 of the elements
                    // at (ix-1, iy-1), (ix, iy-1), (ix-1, iy), (ix, iy).
                    T f0{0}, f1{0};
                    elem_contrib(dm, dc, xm, 6, static_cast<T>(2) * m00, l00,
                                 f0, f1);
                    elem_contrib(dm, dc, xc, 4, static_cast<T>(2) * m10, l10,
                                 f0, f1);
                    elem_contrib(dc, dp, xm, 2, static_cast<T>(2) * m01, l01,
                                 f0, f1);
                    elem_contrib(dc, dp, xc, 0, static_cast<T>(2) * m11, l11,
                                 f0, f1);

                    // Component 1 of the node: next to component 0, or in
                    // its own block
                    const SIndex_t x1 = Soa ? xc + fd : xc + 1;
                    if constexpr (Increment) {
                        f_row[xc] += alpha * f0;
                        f_row[x1] += alpha * f1;
                    } else {
                        f_row[xc] = alpha * f0;
                        f_row[x1] = alpha * f1;
                    }
                }
            }
        }

        // Shared dispatcher for the per-pixel (Uniform == false) and the
        // spatially-uniform (Uniform == true) stiffness apply: resolves the
        // runtime `increment` flag and the host layout, which it reads from
        // the x- and component strides, to compile-time branches so the row
        // kernel stays branch-free (loop-unswitched by construction); only
        // the row pitches and the component stride reach the kernel.
        template <typename T, bool Uniform>
        static void isotropic_stiffness_2d_host_tmpl(
            const T * MUGRID_RESTRICT displacement,
            const T * MUGRID_RESTRICT lambda,
            const T * MUGRID_RESTRICT mu, T * MUGRID_RESTRICT force,
            Index_t nnx, Index_t nny, Index_t disp_stride_x,
            Index_t disp_stride_y, Index_t disp_stride_d, Index_t mat_stride_x,
            Index_t mat_stride_y, Index_t force_stride_x,
            Index_t force_stride_y, Index_t force_stride_d, const T * G,
            const T * V, T alpha, bool increment, T lam_u,
            T mu_u) {
            constexpr Index_t NB_DOFS = 2;
            assert(Uniform || mat_stride_x == 1);
            (void)mat_stride_x;
            const bool aos{disp_stride_d == 1 && force_stride_d == 1 &&
                           disp_stride_x == NB_DOFS &&
                           force_stride_x == NB_DOFS};
            const bool soa{disp_stride_x == 1 && force_stride_x == 1 &&
                           !aos};
            if (!aos && !soa) {
                throw RuntimeError(
                    "the host stiffness kernel needs the displacement and "
                    "the force in the same host layout, array of structures "
                    "or structure of arrays, with the first axis fastest");
            }
            const auto run = [&](auto kernel) {
                kernel(displacement, lambda, mu, force, nnx, nny,
                       disp_stride_y, disp_stride_d, mat_stride_y,
                       force_stride_y, force_stride_d, G, V, alpha, lam_u,
                       mu_u);
            };
            if (soa) {
                if (increment) {
                    run(isotropic_stiffness_2d_row_kernel<T, Uniform, true,
                                                          true>);
                } else {
                    run(isotropic_stiffness_2d_row_kernel<T, Uniform, false,
                                                          true>);
                }
            } else if (increment) {
                run(isotropic_stiffness_2d_row_kernel<T, Uniform, true,
                                                      false>);
            } else {
                run(isotropic_stiffness_2d_row_kernel<T, Uniform, false,
                                                      false>);
            }
        }

        // Per-pixel material entry point. Takes the full stride set so the
        // impl methods pass layout explicitly; the x-strides say which host
        // layout it is and the element counts are unused (one element
        // per node in the computable region).
        template <typename T>
        void isotropic_stiffness_2d_host(
            const T * MUGRID_RESTRICT displacement,
            const T * MUGRID_RESTRICT lambda,
            const T * MUGRID_RESTRICT mu, T * MUGRID_RESTRICT force,
            Index_t nnx, Index_t nny, Index_t /*nelx*/, Index_t /*nely*/,
            Index_t disp_stride_x, Index_t disp_stride_y, Index_t disp_stride_d,
            Index_t mat_stride_x, Index_t mat_stride_y, Index_t force_stride_x,
            Index_t force_stride_y, Index_t force_stride_d, const T * G,
            const T * V, T alpha, bool increment) {
            isotropic_stiffness_2d_host_tmpl<T, false>(
                displacement, lambda, mu, force, nnx, nny, disp_stride_x,
                disp_stride_y, disp_stride_d, mat_stride_x, mat_stride_y,
                force_stride_x, force_stride_y, force_stride_d, G, V, alpha,
                increment, T(0), T(0));
        }

        // Uniform Lamé scalars: no material pointers, no material strides.
        template <typename T>
        void isotropic_stiffness_2d_host_uniform(
            const T * MUGRID_RESTRICT displacement, T lambda, T mu,
            T * MUGRID_RESTRICT force, Index_t nnx, Index_t nny,
            Index_t disp_stride_x, Index_t disp_stride_y, Index_t disp_stride_d,
            Index_t force_stride_x, Index_t force_stride_y,
            Index_t force_stride_d, const T * G, const T * V, T alpha,
            bool increment) {
            isotropic_stiffness_2d_host_tmpl<T, true>(
                displacement, nullptr, nullptr, force, nnx, nny, disp_stride_x,
                disp_stride_y, disp_stride_d, 0, 0, force_stride_x,
                force_stride_y, force_stride_d, G, V, alpha, increment, lambda,
                mu);
        }

        // Macro RHS: assemble force = Bᵀ C E_macro = K @ u* with the affine
        // u* folded into the constant per-element vectors Gu = G u*, Vu = V u*.
        // Same gather-by-node assembly as the apply kernel, but the per-element
        // K_e u* is the precomputed 2μ_e Gu + λ_e Vu (no displacement gather).
        template <typename T>
        void isotropic_stiffness_2d_host_macro_rhs(
            const T * MUGRID_RESTRICT lambda, const T * MUGRID_RESTRICT mu,
            T * MUGRID_RESTRICT force, Index_t nnx, Index_t nny,
            Index_t mat_stride_x, Index_t mat_stride_y, Index_t force_stride_x,
            Index_t force_stride_y, Index_t force_stride_d, const T * Gu,
            const T * Vu, T alpha, bool increment) {

            constexpr Index_t NB_DOFS = 2;
            using SIndex_t = std::ptrdiff_t;
            SIndex_t s_mat_stride_x = static_cast<SIndex_t>(mat_stride_x);
            SIndex_t s_mat_stride_y = static_cast<SIndex_t>(mat_stride_y);
            SIndex_t s_force_stride_x = static_cast<SIndex_t>(force_stride_x);
            SIndex_t s_force_stride_y = static_cast<SIndex_t>(force_stride_y);
            SIndex_t s_force_stride_d = static_cast<SIndex_t>(force_stride_d);

            static const SIndex_t ELEM_OFFSETS[4][3] = {
                {-1, -1, 3}, {0, -1, 2}, {-1, 0, 1}, {0, 0, 0}};

            for (SIndex_t iy = 0; iy < static_cast<SIndex_t>(nny); ++iy) {
                for (SIndex_t ix = 0; ix < static_cast<SIndex_t>(nnx); ++ix) {
                    T f[NB_DOFS] = {0, 0};
                    for (Index_t elem = 0; elem < 4; ++elem) {
                        SIndex_t ex = ix + ELEM_OFFSETS[elem][0];
                        SIndex_t ey = iy + ELEM_OFFSETS[elem][1];
                        Index_t local_node = ELEM_OFFSETS[elem][2];
                        SIndex_t mat_idx =
                            ex * s_mat_stride_x + ey * s_mat_stride_y;
                        T lam = lambda[mat_idx];
                        T mu_val = mu[mat_idx];
                        for (Index_t d = 0; d < NB_DOFS; ++d) {
                            Index_t row = local_node * NB_DOFS + d;
                            f[d] += static_cast<T>(2) * mu_val * Gu[row] +
                                    lam * Vu[row];
                        }
                    }
                    SIndex_t base =
                        ix * s_force_stride_x + iy * s_force_stride_y;
                    if (increment) {
                        for (Index_t d = 0; d < NB_DOFS; ++d) {
                            force[base + d * s_force_stride_d] += alpha * f[d];
                        }
                    } else {
                        for (Index_t d = 0; d < NB_DOFS; ++d) {
                            force[base + d * s_force_stride_d] = alpha * f[d];
                        }
                    }
                }
            }
        }

        // Stress average: loop over local elements, compute the element-
        // averaged strain ḡ = Dbar u, form σ = C(λ,μ):(E_macro + sym ḡ), and
        // accumulate the local volume integral vol_elem Σ_e σ_e into accum_out.
        template <typename T>
        void isotropic_stiffness_2d_host_average(
            const T * MUGRID_RESTRICT displacement,
            const T * MUGRID_RESTRICT lambda, const T * MUGRID_RESTRICT mu,
            Index_t nelx, Index_t nely, Index_t disp_stride_x,
            Index_t disp_stride_y, Index_t disp_stride_d, Index_t mat_stride_x,
            Index_t mat_stride_y, const T * Dbar, const T * E_macro,
            Real vol_elem, Real * accum_out) {

            constexpr Index_t NB_NODES = 4;
            constexpr Index_t NB_DOFS = 2;
            constexpr Index_t DIM = 2;
            using SIndex_t = std::ptrdiff_t;
            SIndex_t s_disp_stride_x = static_cast<SIndex_t>(disp_stride_x);
            SIndex_t s_disp_stride_y = static_cast<SIndex_t>(disp_stride_y);
            SIndex_t s_disp_stride_d = static_cast<SIndex_t>(disp_stride_d);
            SIndex_t s_mat_stride_x = static_cast<SIndex_t>(mat_stride_x);
            SIndex_t s_mat_stride_y = static_cast<SIndex_t>(mat_stride_y);

            static const SIndex_t NODE_OFFSET[4][2] = {
                {0, 0}, {1, 0}, {0, 1}, {1, 1}};

            // The per-element stress is formed in working precision T, but the
            // volume integral is accumulated in double: a recursive sum of N
            // terms has a rounding-error bound ~N·ε, which in float (ε ≈ 6e-8)
            // becomes significant for large grids, and the result feeds a
            // cross-rank reduction that is carried out in double.
            Real acc[DIM * DIM] = {0.0, 0.0, 0.0, 0.0};

            for (SIndex_t ey = 0; ey < static_cast<SIndex_t>(nely); ++ey) {
                for (SIndex_t ex = 0; ex < static_cast<SIndex_t>(nelx); ++ex) {
                    T u[NB_NODES * NB_DOFS];
                    for (Index_t node = 0; node < NB_NODES; ++node) {
                        SIndex_t nx_pos = ex + NODE_OFFSET[node][0];
                        SIndex_t ny_pos = ey + NODE_OFFSET[node][1];
                        SIndex_t disp_idx =
                            nx_pos * s_disp_stride_x + ny_pos * s_disp_stride_y;
                        for (Index_t d = 0; d < NB_DOFS; ++d) {
                            u[node * NB_DOFS + d] =
                                displacement[disp_idx + d * s_disp_stride_d];
                        }
                    }
                    SIndex_t mat_idx = ex * s_mat_stride_x + ey * s_mat_stride_y;
                    T lam = lambda[mat_idx];
                    T mu_val = mu[mat_idx];

                    // ḡ_ij = Σ_n Dbar[j*NB_NODES+n] u[n,i]
                    T g[DIM][DIM];
                    for (Index_t i = 0; i < DIM; ++i) {
                        for (Index_t j = 0; j < DIM; ++j) {
                            T s = 0;
                            for (Index_t n = 0; n < NB_NODES; ++n) {
                                s += Dbar[j * NB_NODES + n] * u[n * NB_DOFS + i];
                            }
                            g[i][j] = s;
                        }
                    }
                    // E = E_macro + sym(ḡ); σ = 2μ E + λ tr(E) δ.
                    T E[DIM][DIM];
                    for (Index_t i = 0; i < DIM; ++i) {
                        for (Index_t j = 0; j < DIM; ++j) {
                            E[i][j] = E_macro[i * DIM + j] +
                                      static_cast<T>(0.5) * (g[i][j] + g[j][i]);
                        }
                    }
                    T trE = E[0][0] + E[1][1];
                    for (Index_t i = 0; i < DIM; ++i) {
                        for (Index_t j = 0; j < DIM; ++j) {
                            T sig = static_cast<T>(2) * mu_val * E[i][j] +
                                    (i == j ? lam * trE : T(0));
                            acc[i * DIM + j] += static_cast<Real>(sig);
                        }
                    }
                }
            }
            for (Index_t k = 0; k < DIM * DIM; ++k) {
                accum_out[k] = acc[k] * vol_elem;
            }
        }

        // Sensitivity contraction: per owned element, form the total forward
        // and costate element DOF vectors a = u* + gather(fwd), b = u* +
        // gather(cos), then write g_shear = aᵀ G b and g_vol = aᵀ V b to the
        // per-pixel output fields. Same element gather as average, but a
        // bilinear DOF-matrix contraction (exact for P1 and Q1) and per-pixel
        // output rather than a global reduction.
        //
        // The x-strides are those of one of the two host layouts, chosen at
        // compile time (Soa, see the apply kernel); only the row pitches and
        // the component stride are runtime.
        template <typename T, bool Soa>
        static void isotropic_stiffness_2d_host_sensitivity_tmpl(
            const T * MUGRID_RESTRICT fwd, const T * MUGRID_RESTRICT cos,
            T * MUGRID_RESTRICT g_shear, T * MUGRID_RESTRICT g_vol,
            Index_t nelx, Index_t nely, Index_t disp_stride_y,
            Index_t disp_stride_d, Index_t out_stride_y, const T * G,
            const T * V, const T * ustar_f, const T * ustar_c) {

            constexpr Index_t NB_NODES = 4;
            constexpr Index_t NB_DOFS = 2;
            constexpr Index_t NB_ELEM_DOFS = NB_NODES * NB_DOFS;
            using SIndex_t = std::ptrdiff_t;
            const SIndex_t dy = static_cast<SIndex_t>(disp_stride_y);
            const SIndex_t oy = static_cast<SIndex_t>(out_stride_y);
            [[maybe_unused]] const SIndex_t dd =
                static_cast<SIndex_t>(disp_stride_d);

            for (SIndex_t ey = 0; ey < static_cast<SIndex_t>(nely); ++ey) {
                // The element's nodes live on nodal rows ey and ey+1, DOFs
                // r = 0..3 / 4..7, at 2·NB_DOFS consecutive values per row.
                const T * MUGRID_RESTRICT f0 = fwd + ey * dy;
                const T * MUGRID_RESTRICT f1 = fwd + (ey + 1) * dy;
                const T * MUGRID_RESTRICT c0 = cos + ey * dy;
                const T * MUGRID_RESTRICT c1 = cos + (ey + 1) * dy;
                T * MUGRID_RESTRICT gs_row = g_shear + ey * oy;
                T * MUGRID_RESTRICT gv_row = g_vol + ey * oy;

                #if defined(_MSC_VER)
                #pragma loop(ivdep)
                #elif defined(__clang__)
                #pragma clang loop vectorize(enable) interleave(enable)
                #elif defined(__GNUC__) && !defined(__NVCOMPILER)
                #pragma GCC ivdep
                #endif
                for (SIndex_t ex = 0; ex < static_cast<SIndex_t>(nelx); ++ex) {
                    T a[NB_ELEM_DOFS], b[NB_ELEM_DOFS];
                    if constexpr (Soa) {
                        // Value NB_DOFS·node + component of a row: node
                        // ex + node of the component's block. Written out so
                        // that the loop body is straight-line.
                        const SIndex_t at[2 * NB_DOFS]{ex, ex + dd, ex + 1,
                                                       ex + 1 + dd};
                        a[0] = ustar_f[0] + f0[at[0]];
                        a[1] = ustar_f[1] + f0[at[1]];
                        a[2] = ustar_f[2] + f0[at[2]];
                        a[3] = ustar_f[3] + f0[at[3]];
                        a[4] = ustar_f[4] + f1[at[0]];
                        a[5] = ustar_f[5] + f1[at[1]];
                        a[6] = ustar_f[6] + f1[at[2]];
                        a[7] = ustar_f[7] + f1[at[3]];
                        b[0] = ustar_c[0] + c0[at[0]];
                        b[1] = ustar_c[1] + c0[at[1]];
                        b[2] = ustar_c[2] + c0[at[2]];
                        b[3] = ustar_c[3] + c0[at[3]];
                        b[4] = ustar_c[4] + c1[at[0]];
                        b[5] = ustar_c[5] + c1[at[1]];
                        b[6] = ustar_c[6] + c1[at[2]];
                        b[7] = ustar_c[7] + c1[at[3]];
                    } else {
                        const SIndex_t xb = NB_DOFS * ex;
                        for (Index_t d = 0; d < 2 * NB_DOFS; ++d) {
                            a[d] = ustar_f[d] + f0[xb + d];
                            a[2 * NB_DOFS + d] = ustar_f[2 * NB_DOFS + d] +
                                                 f1[xb + d];
                            b[d] = ustar_c[d] + c0[xb + d];
                            b[2 * NB_DOFS + d] = ustar_c[2 * NB_DOFS + d] +
                                                 c1[xb + d];
                        }
                    }
                    T gs = 0, gv = 0;
                    for (Index_t r = 0; r < NB_ELEM_DOFS; ++r) {
                        T Gr = 0, Vr = 0;
                        for (Index_t c = 0; c < NB_ELEM_DOFS; ++c) {
                            Gr += G[r * NB_ELEM_DOFS + c] * b[c];
                            Vr += V[r * NB_ELEM_DOFS + c] * b[c];
                        }
                        gs += a[r] * Gr;
                        gv += a[r] * Vr;
                    }
                    gs_row[ex] = gs;
                    gv_row[ex] = gv;
                }
            }
        }

        // Entry point: reads the host layout from the x- and component
        // strides
        template <typename T>
        void isotropic_stiffness_2d_host_sensitivity(
            const T * MUGRID_RESTRICT fwd, const T * MUGRID_RESTRICT cos,
            T * MUGRID_RESTRICT g_shear, T * MUGRID_RESTRICT g_vol,
            Index_t nelx, Index_t nely, Index_t disp_stride_x,
            Index_t disp_stride_y, Index_t disp_stride_d, Index_t out_stride_x,
            Index_t out_stride_y, const T * G, const T * V,
            const T * ustar_f, const T * ustar_c) {
            constexpr Index_t NB_DOFS = 2;
            assert(out_stride_x == 1);
            (void)out_stride_x;
            if (disp_stride_d == 1 && disp_stride_x == NB_DOFS) {
                isotropic_stiffness_2d_host_sensitivity_tmpl<T, false>(
                    fwd, cos, g_shear, g_vol, nelx, nely, disp_stride_y,
                    disp_stride_d, out_stride_y, G, V, ustar_f, ustar_c);
            } else if (disp_stride_x == 1) {
                isotropic_stiffness_2d_host_sensitivity_tmpl<T, true>(
                    fwd, cos, g_shear, g_vol, nelx, nely, disp_stride_y,
                    disp_stride_d, out_stride_y, G, V, ustar_f, ustar_c);
            } else {
                throw RuntimeError(
                    "the host sensitivity kernel needs the displacements in "
                    "a host layout, array of structures or structure of "
                    "arrays, with the first axis fastest");
            }
        }

    }  // namespace isotropic_stiffness_kernels

    // Explicit instantiations of the per-precision host impls. The (templated)
    // kernels above are instantiated implicitly through these.
#define MUGRID_INSTANTIATE_STIFFNESS_2D(T)                                     \
    template void IsotropicStiffnessOperator<2>::apply_impl<T>(                \
        const TypedFieldBase<T> &, const TypedFieldBase<T> &,                  \
        const TypedFieldBase<T> &, T, TypedFieldBase<T> &, bool, Index_t,      \
        Index_t) const;                                                        \
    template void IsotropicStiffnessOperator<2>::apply_uniform_impl<T>(        \
        const TypedFieldBase<T> &, T, T, T, TypedFieldBase<T> &, bool) const;  \
    template void IsotropicStiffnessOperator<2>::apply_macro_rhs_impl<T>(      \
        const TypedFieldBase<T> &, const TypedFieldBase<T> &,                  \
        const std::array<Real, 4> &, TypedFieldBase<T> &) const;               \
    template std::array<Real, 4>                                               \
    IsotropicStiffnessOperator<2>::average_stress_impl<T>(                     \
        const TypedFieldBase<T> &, const TypedFieldBase<T> &,                  \
        const TypedFieldBase<T> &, const std::array<Real, 4> &) const;         \
    template void IsotropicStiffnessOperator<2>::assemble_diagonal_impl<T>(    \
        const TypedFieldBase<T> &, const TypedFieldBase<T> &,                  \
        TypedFieldBase<T> &) const;                                            \
    template void IsotropicStiffnessOperator<2>::compute_sensitivity_impl<T>(  \
        const TypedFieldBase<T> &, const std::array<Real, 4> &,                \
        const TypedFieldBase<T> &, const std::array<Real, 4> &,                \
        TypedFieldBase<T> &, TypedFieldBase<T> &) const;
    MUGRID_INSTANTIATE_STIFFNESS_2D(Real)
    MUGRID_INSTANTIATE_STIFFNESS_2D(Real32)
#undef MUGRID_INSTANTIATE_STIFFNESS_2D

}  // namespace muGrid
