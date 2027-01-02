/**
 * @file   isotropic_stiffness.hh
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   26 Jun 2026
 *
 * @brief  Dimension-templated fused isotropic linear-elastic stiffness operator
 *
 * Computes f = K u = Bᵀ C B u for isotropic linear elastic materials with
 * per-pixel Lamé fields λ(x), μ(x) on a regular grid of d-dimensional pixels
 * (d = 2, 3), each pixel being one finite element with 2^d corner nodes.
 * For an isotropic material C = 2μ I_sym + λ (δ ⊗ δ) the element stiffness
 * splits as
 *
 *     K_e = 2μ_e G + λ_e V,
 *     G = Σ_q w_q B_qᵀ I_sym B_q,       (uᵀ G v = Σ_q w_q ε(u)_q : ε(v)_q)
 *     V = Σ_q w_q (B_qᵀ m)(mᵀ B_q),     (uᵀ V v = Σ_q w_q tr ε(u)_q tr ε(v)_q)
 *
 * where B_q is the strain-displacement matrix at quadrature point q, w_q the
 * physical quadrature weight and m the Voigt identity. G and V depend only on
 * the grid spacing h_α and the element, so they are identical for every pixel
 * and precomputed once; a spatially varying material then needs two scalars
 * per pixel instead of a full (2^d·d)² element matrix, i.e. O(N) material
 * storage for N pixels, and one application costs O(N (2^d·d)²) flops.
 *
 * The operator is a single `template <Dim_t Dim> IsotropicStiffnessOperator`
 * implementing the `MaterialOperator` interface, so the λ/μ-carrying signature
 * and the stencil/ghost metadata are declared once. The dimension-specific
 * operations (`precompute_matrices` and the `*_impl` kernels, host and device)
 * are explicit specializations in isotropic_stiffness_2d.cc,
 * isotropic_stiffness_3d.cc and isotropic_stiffness_gpu.cc. The names
 * IsotropicStiffnessOperator2D/3D are type aliases of the two instantiations.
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

#ifndef SRC_LIBMUGRID_OPERATORS_SOLIDS_ISOTROPIC_STIFFNESS_HH_
#define SRC_LIBMUGRID_OPERATORS_SOLIDS_ISOTROPIC_STIFFNESS_HH_

#include "core/types.hh"
#include "kokkos/kokkos_operators.hh"
#include "core/exception.hh"
#include "field/field_typed.hh"
#include "memory/memory_space.hh"
#include "operators/linear.hh"
#include "operators/fem_element.hh"
#include "collection/field_collection_global.hh"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <utility>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace muGrid {

    //! Return a `const T*` view of a double-valued geometry array (G, V, Dbar
    //! or E_macro): for T == Real this is `src.data()` with no copy; otherwise
    //! the values are converted to T once into the caller-provided `scratch`
    //! and its data() returned. Keeps the double-precision path zero-overhead
    //! while letting the single-precision kernels run monomorphically in T.
    template <typename T, typename SrcArray, typename ScratchArray>
    const T * geometry_as(const SrcArray & src,
                          [[maybe_unused]] ScratchArray & scratch) {
        if constexpr (std::is_same_v<T, Real>) {
            return src.data();
        } else {
            for (std::size_t i = 0; i < src.size(); ++i) {
                scratch[i] = static_cast<T>(src[i]);
            }
            return scratch.data();
        }
    }

    /**
     * @class MaterialOperator
     * @brief Interface for elliptic operators parameterised by per-pixel Lamé
     *        fields, i.e. `force = K(λ, μ) @ displacement`.
     *
     * This is the material-operator sibling of LinearOperator: where
     * LinearOperator carries the `apply(in, out)` signature, MaterialOperator
     * carries the `apply(displacement, λ, μ, force)` signature of a stiffness
     * operator whose coefficients vary in space. Declaring it once means the
     * stencil/ghost metadata and the λ/μ apply interface are shared by every
     * concrete material operator instead of being re-declared per dimension.
     */
    class MaterialOperator {
       public:
        MaterialOperator() = default;
        virtual ~MaterialOperator() = default;
        MaterialOperator(const MaterialOperator &) = delete;
        MaterialOperator(MaterialOperator &&) = default;
        MaterialOperator & operator=(const MaterialOperator &) = delete;
        MaterialOperator & operator=(MaterialOperator &&) = default;

        //! force = K(λ, μ) @ displacement
        virtual void apply(const TypedFieldBase<Real> & displacement,
                           const TypedFieldBase<Real> & lambda,
                           const TypedFieldBase<Real> & mu,
                           TypedFieldBase<Real> & force) const {
            precision_not_implemented();
        }
        //! Single-precision (Real32) overload of apply().
        virtual void apply(const TypedFieldBase<Real32> & displacement,
                           const TypedFieldBase<Real32> & lambda,
                           const TypedFieldBase<Real32> & mu,
                           TypedFieldBase<Real32> & force) const {
            precision_not_implemented();
        }

        //! force += alpha * K(λ, μ) @ displacement
        virtual void
        apply_increment(const TypedFieldBase<Real> & displacement,
                        const TypedFieldBase<Real> & lambda,
                        const TypedFieldBase<Real> & mu, Real alpha,
                        TypedFieldBase<Real> & force) const {
            precision_not_implemented();
        }
        //! Single-precision (Real32) overload of apply_increment().
        virtual void
        apply_increment(const TypedFieldBase<Real32> & displacement,
                        const TypedFieldBase<Real32> & lambda,
                        const TypedFieldBase<Real32> & mu, Real32 alpha,
                        TypedFieldBase<Real32> & force) const {
            precision_not_implemented();
        }

        //! Spatial dimension of the operator.
        virtual Dim_t get_spatial_dim() const = 0;
        //! Stencil offset in pixels.
        virtual Shape_t get_offset() const = 0;
        //! Stencil shape in pixels.
        virtual Shape_t get_stencil_shape() const = 0;
        //! Ghost layers required by apply().
        virtual GhostRequirement get_apply_ghost_requirement() const = 0;

        //! Ghost layers sufficient for all operations (apply is the only one).
        GhostRequirement get_ghost_requirement() const {
            return this->get_apply_ghost_requirement();
        }

       protected:
        //! Default body for the precision overloads an operator does not
        //! implement (operators are monomorphic in their scalar type; see
        //! LinearOperator::precision_not_implemented).
        [[noreturn]] static void precision_not_implemented() {
            throw RuntimeError(
                "This material operator was not instantiated for the scalar "
                "precision of the supplied fields. Construct the operator for "
                "the matching type (e.g. the Real32 variant for "
                "single-precision fields).");
        }
    };

    /**
     * @enum FEMElementKind
     * @brief Finite element used by the fused stiffness operator. The element
     *        only affects the one-time precomputation of the G/V/D̄ matrices
     *        from its reference shape-function gradients (fem_element.hh); the
     *        per-call kernels are element-agnostic, so it is selected at
     *        construction rather than as a template parameter.
     *
     *        Q1Reduced (the 3D hexahedron with one quadrature point) names an
     *        element of the gradient operator only. Alone it gives a rank-
     *        deficient stiffness, so the fused stiffness operator and the
     *        nodal moments reject it.
     */
    enum class FEMElementKind { P1, Q1, Q1Reduced };

    /**
     * @struct IsotropicStiffnessTraits
     * @brief Dimension-varying element counts of the stiffness operator.
     *
     * `nb_quad` is the quadrature-point count of the P1 element (one point
     * per simplex). The element actually used is chosen at run time
     * (FEMElementKind) and its count is stored separately (Q1: 4 in 2D, 8 in
     * 3D; see fem_element.hh).
     */
    template <Dim_t Dim>
    struct IsotropicStiffnessTraits;
    template <>
    struct IsotropicStiffnessTraits<2> {
        static constexpr Index_t nb_nodes = 4;          //!< 4 corner nodes
        static constexpr Index_t nb_dofs_per_node = 2;  //!< ux, uy
        static constexpr Index_t nb_quad = 2;           //!< P1: 2 triangles
    };
    template <>
    struct IsotropicStiffnessTraits<3> {
        static constexpr Index_t nb_nodes = 8;          //!< 8 corner nodes
        static constexpr Index_t nb_dofs_per_node = 3;  //!< ux, uy, uz
        static constexpr Index_t nb_quad = 5;           //!< P1: 5 tetrahedra
    };


    namespace internal {

        /**
         * Strides, in buffer values, of a node field with `nb_dofs` degrees
         * of freedom per node on a grid of `nx` x `ny` (x ...) nodes with
         * ghosts: between the degrees of freedom of a node (`d`) and between
         * neighbouring nodes along each axis (`z` is not used in 2-D, where
         * `ny` is not needed either).
         *
         * Each degree of freedom forms a block of its own, a whole buffer
         * of nodes apart (structure of arrays), and the nodes are ordered
         * with the kernels' x fastest, which is the last grid axis (see
         * kernel_frame; `nx`, `ny` are in that frame).
         */
        struct NodalStrides {
            Index_t d, x, y, z;
        };

        /**
         * A per-axis grid quantity in the frame of the kernels. Pixels are
         * stored with the last axis fastest, and the kernels sweep their x
         * contiguously: their (x, y, z) are the grid axes in reverse order,
         * so the kernels' x is the last grid axis and their last axis, the
         * one apply_planes cuts, is the first grid axis. Components,
         * derivative directions and strain or stress entries keep the order
         * of the grid axes; only the positions are addressed in this frame.
         */
        template <class Coord>
        inline Coord kernel_frame(const Coord & coord) {
            Coord reversed{coord};
            std::reverse(reversed.begin(), reversed.end());
            return reversed;
        }

        inline NodalStrides nodal_strides(const Field & field, Index_t nx,
                                          Index_t ny) {
            return {field.get_nb_buffer_pixels(), 1, nx, nx * ny};
        }

        /**
         * @brief Result of validate_stiffness_fields.
         *
         * Holds the two collections (already verified to be global) and the
         * per-axis computable region (grid-with-ghosts minus the one-cell
         * stencil on each side).
         */
        template <Dim_t Dim>
        struct StiffnessFieldInfo {
            const GlobalFieldCollection * disp_fc;
            const GlobalFieldCollection * mat_fc;
            //! In the frame of the kernels (see kernel_frame)
            std::array<Index_t, Dim> nb_computable;
        };

        /**
         * @brief Shared validation for the isotropic stiffness operators.
         *
         * Used by the host and device, 2D and 3D apply implementations, which
         * differ only in the stride bookkeeping that follows. Checks that both
         * the displacement/force field and the material (λ, μ) field live on a
         * GlobalFieldCollection with at least one ghost layer on every side,
         * and that their computable regions agree. The checks loop over the
         * @p Dim axes, so one rule covers 2D and 3D.
         *
         * @param disp_coll collection of the displacement/force (nodal) field
         * @param mat_coll  collection of the per-pixel fields (λ, μ, or the
         *                  sensitivity outputs g_shear/g_vol)
         * @return the two collections and the computable region
         *         N_α^with-ghosts − 2 per axis
         * @throws RuntimeError if any check fails
         */
        template <Dim_t Dim>
        StiffnessFieldInfo<Dim>
        validate_stiffness_fields(const FieldCollection & disp_coll,
                                  const FieldCollection & mat_coll) {
            // The kernel gathers neighbouring elements at offset -1 and their
            // nodes at offset +1, i.e. one ghost cell on each side per axis.
            constexpr Index_t STENCIL = 1;
            const auto op{[]() {
                return "IsotropicStiffnessOperator" + std::to_string(Dim) + "D";
            }};

            auto * disp_fc =
                dynamic_cast<const GlobalFieldCollection *>(&disp_coll);
            if (!disp_fc) {
                throw RuntimeError(op() + " requires GlobalFieldCollection");
            }
            auto * mat_fc =
                dynamic_cast<const GlobalFieldCollection *>(&mat_coll);
            if (!mat_fc) {
                throw RuntimeError(
                    op() + " material fields require GlobalFieldCollection");
            }

            // Both fields need at least one ghost on each side of every axis.
            auto check_ghosts = [&op](const GlobalFieldCollection & fc,
                                      const char * what) {
                auto left = fc.get_nb_ghosts_left();
                auto right = fc.get_nb_ghosts_right();
                for (Dim_t i = 0; i < Dim; ++i) {
                    if (left[i] < 1) {
                        throw RuntimeError(op() +
                                           " requires at least 1 ghost cell on "
                                           "the left side of " +
                                           what);
                    }
                    if (right[i] < 1) {
                        throw RuntimeError(op() +
                                           " requires at least 1 ghost cell on "
                                           "the right side of " +
                                           what);
                    }
                }
            };
            check_ghosts(*disp_fc, "displacement/force fields");

            // Computable region = grid-with-ghosts minus the stencil per side.
            auto disp_with_ghosts =
                disp_fc->get_nb_subdomain_grid_pts_with_ghosts();
            auto mat_with_ghosts =
                mat_fc->get_nb_subdomain_grid_pts_with_ghosts();
            StiffnessFieldInfo<Dim> info{disp_fc, mat_fc, {}};
            std::array<Index_t, Dim> nb_mat{};
            for (Dim_t i = 0; i < Dim; ++i) {
                info.nb_computable[i] = disp_with_ghosts[i] - 2 * STENCIL;
                nb_mat[i] = mat_with_ghosts[i] - 2 * STENCIL;
            }

            // Material and node computable regions must coincide.
            if (nb_mat != info.nb_computable) {
                std::stringstream err{};
                err << op() << ": material field computable region (";
                for (Dim_t i = 0; i < Dim; ++i) {
                    err << (i ? ", " : "") << nb_mat[i];
                }
                err << ") must match node field computable region (";
                for (Dim_t i = 0; i < Dim; ++i) {
                    err << (i ? ", " : "") << info.nb_computable[i];
                }
                err << ")";
                throw RuntimeError(err.str());
            }

            check_ghosts(*mat_fc, "material fields (lambda, mu)");

            // Handed out in the frame of the kernels
            info.nb_computable = kernel_frame(info.nb_computable);
            return info;
        }

        /**
         * Throws unless every nodal field (displacement, force, diagonal)
         * carries Dim values per pixel and every per-pixel field (λ, μ, or
         * the sensitivity outputs) carries one. The kernels address the
         * fields with these counts; a field with fewer is read and written
         * past its end.
         */
        template <Dim_t Dim>
        void check_stiffness_field_shapes(
            std::initializer_list<const Field *> nodal_fields,
            std::initializer_list<const Field *> pixel_fields) {
            const auto op{[]() {
                return "IsotropicStiffnessOperator" + std::to_string(Dim) + "D";
            }};
            auto check = [&op](const Field & field, const Index_t expected,
                               const char * role) {
                const Index_t nb_dof{field.get_nb_components() *
                                     field.get_nb_sub_pts()};
                if (nb_dof != expected) {
                    std::stringstream err{};
                    err << op() << ": the " << role << " field '"
                        << field.get_name() << "' must carry " << expected
                        << " value(s) per pixel, but has "
                        << field.get_nb_components() << " component(s) on "
                        << field.get_nb_sub_pts() << " sub-point(s)";
                    throw RuntimeError(err.str());
                }
            };
            for (const Field * field : nodal_fields) {
                check(*field, Dim, "nodal");
            }
            for (const Field * field : pixel_fields) {
                check(*field, 1, "per-pixel");
            }
        }

        /**
         * The planes [begin, end) of the `nb` computable ones along the first
         * axis, as (first, count); `end < 0` stands for `nb`. Throws unless
         * 0 <= begin <= end <= nb. See IsotropicStiffnessOperator::
         * apply_planes.
         */
        inline std::pair<Index_t, Index_t> plane_range(Index_t nb,
                                                       Index_t begin,
                                                       Index_t end) {
            if (end < 0) {
                end = nb;
            }
            if (begin < 0 || begin > end || end > nb) {
                throw RuntimeError(
                    "IsotropicStiffnessOperator: plane range [" +
                    std::to_string(begin) + ", " + std::to_string(end) +
                    ") is not within the " + std::to_string(nb) +
                    " computable planes of the first axis");
            }
            return {begin, end - begin};
        }

    }  // namespace internal

    /**
     * @class IsotropicStiffnessOperator
     * @brief Fused stiffness operator for isotropic linear elastic materials
     *        on P1 (2 triangles / 5 tetrahedra per pixel) or Q1 (bilinear
     *        quadrilateral / trilinear hexahedron) elements.
     *
     * Computes force = K displacement, assembled from the element matrices
     * K_e = 2μ_e G + λ_e V of the pixels incident to each node. G and V are
     * precomputed once at construction from the grid spacing and the element.
     *
     * Assembly is a gather: each node sums the contributions of its 2^d
     * incident elements (offsets −1/0 per axis), so every output value is
     * written by exactly one thread/iteration and no atomics or scatter
     * conflicts arise. This requires one ghost layer on each side of every
     * axis for both the nodal fields and the per-pixel Lamé fields; the
     * ghosts must be filled beforehand (periodicity, MPI). Each node
     * evaluates only its d rows of each of its 2^d incident K_e, i.e.
     * 2^d · d · (2^d·d) = (2^d·d)² multiply-adds per matrix (G and V), so
     * one application costs
     * O(N (2^d·d)²) for N nodes.
     */
    template <Dim_t Dim>
    class IsotropicStiffnessOperator : public MaterialOperator {
        static_assert(Dim == 2 || Dim == 3,
                      "IsotropicStiffnessOperator is only implemented for 2D "
                      "and 3D");

       public:
        //! Number of nodes per pixel/voxel (4 in 2D, 8 in 3D)
        static constexpr Index_t NB_NODES =
            IsotropicStiffnessTraits<Dim>::nb_nodes;
        //! Number of DOFs per node (= spatial dimension)
        static constexpr Index_t NB_DOFS_PER_NODE =
            IsotropicStiffnessTraits<Dim>::nb_dofs_per_node;
        //! Total DOFs per element
        static constexpr Index_t NB_ELEMENT_DOFS = NB_NODES * NB_DOFS_PER_NODE;
        //! Number of quadrature points (2 triangles in 2D, 5 tetrahedra in 3D)
        static constexpr Index_t NB_QUAD =
            IsotropicStiffnessTraits<Dim>::nb_quad;

        //! Flat element-matrix storage type.
        using ElementMatrix =
            std::array<Real, NB_ELEMENT_DOFS * NB_ELEMENT_DOFS>;

        /**
         * @brief Construct with grid spacing (length Dim); precomputes G, V
         *        and the element-averaged gradient D̄.
         *
         * @param grid_spacing pixel size h_α per axis (length Dim)
         * @param element      finite element (default Q1)
         * @throws RuntimeError if grid_spacing.size() != Dim
         */
        explicit IsotropicStiffnessOperator(
            const std::vector<Real> & grid_spacing,
            FEMElementKind element = FEMElementKind::Q1)
            : grid_spacing{grid_spacing} {
            if (static_cast<Index_t>(this->grid_spacing.size()) != Dim) {
                throw RuntimeError(std::to_string(Dim) +
                                   "D operator requires " + std::to_string(Dim) +
                                   "D grid spacing");
            }
            this->load_element(element);
            this->precompute_matrices();
        }

        //! Default constructor is deleted
        IsotropicStiffnessOperator() = delete;
        //! Destructor
        ~IsotropicStiffnessOperator() override = default;

        // ---- Host interface (overrides MaterialOperator) ----
        // apply: force = K(λ, μ) u; apply_increment: force += α K(λ, μ) u.
        // Nodes in the computable region (with-ghosts minus one layer per
        // side) are written; the outermost ghost layer of force is untouched.
        void apply(const TypedFieldBase<Real> & displacement,
                   const TypedFieldBase<Real> & lambda,
                   const TypedFieldBase<Real> & mu,
                   TypedFieldBase<Real> & force) const override {
            this->apply_impl<Real>(displacement, lambda, mu, 1.0, force, false);
        }
        void apply_increment(const TypedFieldBase<Real> & displacement,
                             const TypedFieldBase<Real> & lambda,
                             const TypedFieldBase<Real> & mu, Real alpha,
                             TypedFieldBase<Real> & force) const override {
            this->apply_impl<Real>(displacement, lambda, mu, alpha, force, true);
        }
        //! Single-precision (Real32) overloads.
        void apply(const TypedFieldBase<Real32> & displacement,
                   const TypedFieldBase<Real32> & lambda,
                   const TypedFieldBase<Real32> & mu,
                   TypedFieldBase<Real32> & force) const override {
            this->apply_impl<Real32>(displacement, lambda, mu, 1.0f, force,
                                     false);
        }
        void apply_increment(const TypedFieldBase<Real32> & displacement,
                             const TypedFieldBase<Real32> & lambda,
                             const TypedFieldBase<Real32> & mu, Real32 alpha,
                             TypedFieldBase<Real32> & force) const override {
            this->apply_impl<Real32>(displacement, lambda, mu, alpha, force,
                                     true);
        }

        /**
         * apply() for the nodes in planes [plane_begin, plane_end) of the
         * first axis only, counted within the computable region (-1: to its
         * end); every other node of `force` is left untouched. Its stencil
         * reads displacement planes plane_begin - 1 .. plane_end, so a range
         * that keeps off the first and the last computable plane reads none
         * of the first axis's ghosts -- which is what lets the stencil
         * overlap their exchange (see
         * CartesianDecomposition::begin_communicate_ghosts).
         */
        void apply_planes(const TypedFieldBase<Real> & displacement,
                          const TypedFieldBase<Real> & lambda,
                          const TypedFieldBase<Real> & mu,
                          TypedFieldBase<Real> & force, Index_t plane_begin,
                          Index_t plane_end) const {
            this->apply_impl<Real>(displacement, lambda, mu, 1.0, force, false,
                                   plane_begin, plane_end);
        }
        void apply_planes(const TypedFieldBase<Real32> & displacement,
                          const TypedFieldBase<Real32> & lambda,
                          const TypedFieldBase<Real32> & mu,
                          TypedFieldBase<Real32> & force, Index_t plane_begin,
                          Index_t plane_end) const {
            this->apply_impl<Real32>(displacement, lambda, mu, 1.0f, force,
                                     false, plane_begin, plane_end);
        }

        // ---- Uniform-coefficient host interface ----
        //! force = K(λ, μ) @ displacement for spatially uniform Lamé scalars.
        //! Needs no material fields — the reference stiffness Kʳᵉᶠ of the
        //! Green's-function preconditioner is exactly this operator.
        void apply_uniform(const TypedFieldBase<Real> & displacement,
                           Real lambda, Real mu,
                           TypedFieldBase<Real> & force) const {
            this->apply_uniform_impl<Real>(displacement, lambda, mu, 1.0, force,
                                           false);
        }
        //! force += alpha * K(λ, μ) @ displacement, uniform λ, μ.
        void apply_uniform_increment(const TypedFieldBase<Real> & displacement,
                                     Real lambda, Real mu, Real alpha,
                                     TypedFieldBase<Real> & force) const {
            this->apply_uniform_impl<Real>(displacement, lambda, mu, alpha,
                                           force, true);
        }
        //! Single-precision (Real32) uniform-coefficient overloads.
        void apply_uniform(const TypedFieldBase<Real32> & displacement,
                           Real32 lambda, Real32 mu,
                           TypedFieldBase<Real32> & force) const {
            this->apply_uniform_impl<Real32>(displacement, lambda, mu, 1.0f,
                                             force, false);
        }
        void apply_uniform_increment(
            const TypedFieldBase<Real32> & displacement, Real32 lambda,
            Real32 mu, Real32 alpha, TypedFieldBase<Real32> & force) const {
            this->apply_uniform_impl<Real32>(displacement, lambda, mu, alpha,
                                             force, true);
        }

        // ---- Streaming homogenization helpers (host) ----
        //! Assemble force = Bᵀ C(λ, μ) E_macro (the divergence of the stress of
        //! a uniform macroscopic strain E_macro), with no global strain/stress
        //! field. The homogenization right-hand side is the negative of this.
        //! E_macro is the (symmetric) Dim×Dim macro strain, row-major.
        //!
        //! Since B u* = E_macro for the affine displacement u*(x) = E_macro x,
        //! the result equals K u* = Σ_e (2μ_e G u*_e + λ_e V u*_e). u*_e is the
        //! same for every element (relative to its origin), so Gu = G u*_e and
        //! Vu = V u*_e are formed once and the kernel only gathers
        //! 2μ_e Gu + λ_e Vu from the 2^d incident elements of each node:
        //! O(N 2^d d) work, no displacement read. The force field is
        //! overwritten (not incremented) on the computable region.
        void apply_macro_rhs(const TypedFieldBase<Real> & lambda,
                             const TypedFieldBase<Real> & mu,
                             const std::array<Real, Dim * Dim> & E_macro,
                             TypedFieldBase<Real> & force) const {
            this->apply_macro_rhs_impl<Real>(lambda, mu, E_macro, force);
        }
        //! Single-precision (Real32) overload of apply_macro_rhs (E_macro stays
        //! double).
        void apply_macro_rhs(const TypedFieldBase<Real32> & lambda,
                             const TypedFieldBase<Real32> & mu,
                             const std::array<Real, Dim * Dim> & E_macro,
                             TypedFieldBase<Real32> & force) const {
            this->apply_macro_rhs_impl<Real32>(lambda, mu, E_macro, force);
        }

        //! Stress volume integral ∫ σ dV over the local subdomain, where
        //! σ = C(λ, μ):(E_macro + sym(∇u)). Returns the Dim×Dim tensor
        //! (row-major) as a local, un-reduced volume integral: the caller sums
        //! across MPI ranks and divides by the total volume. Computes the
        //! element strain locally, so no global strain/stress field is needed.
        //!
        //! Per owned pixel e: ḡ_e = D̄ u_e is the element-averaged displacement
        //! gradient, and the contribution is
        //! |Ω_e| (2μ_e E_e + λ_e tr(E_e) δ) with E_e = E_macro + sym(ḡ_e),
        //! |Ω_e| = ∏ h_α. This is exact for P1 and Q1 because σ is linear in
        //! ∇u and C is constant on each element, so ∫_e σ = C : ∫_e ε.
        //! Only owned pixels (not ghosts/padding) are summed, so the sum over
        //! ranks counts every pixel once. The sum is accumulated in double
        //! regardless of the field precision. O(N 2^d d²) work.
        std::array<Real, Dim * Dim>
        average_stress(const TypedFieldBase<Real> & displacement,
                       const TypedFieldBase<Real> & lambda,
                       const TypedFieldBase<Real> & mu,
                       const std::array<Real, Dim * Dim> & E_macro) const {
            return this->average_stress_impl<Real>(displacement, lambda, mu,
                                                   E_macro);
        }
        //! Single-precision (Real32) overload of average_stress. The volume
        //! integral is still returned in double for the cross-rank reduction.
        std::array<Real, Dim * Dim>
        average_stress(const TypedFieldBase<Real32> & displacement,
                       const TypedFieldBase<Real32> & lambda,
                       const TypedFieldBase<Real32> & mu,
                       const std::array<Real, Dim * Dim> & E_macro) const {
            return this->average_stress_impl<Real32>(displacement, lambda, mu,
                                                     E_macro);
        }

        //! Assemble the diagonal of the system matrix, diag(K), into the nodal
        //! field @p diagonal (same shape as displacement/force; overwritten on
        //! the computable region). This is the
        //! Jacobi preconditioner ingredient of the Green-Jacobi (J-FFT) scheme:
        //! since K = 2μ G + λ V per element, the nodal diagonal is
        //! Σ_e (2μ_e G[r,r] + λ_e V[r,r]) with r the node's local DOF in each
        //! incident element — exactly the macro-RHS assembly with the constant
        //! per-element vectors replaced by the diagonals of G and V, so it
        //! reuses the same fused (host/GPU, MPI-gather) kernel.
        void assemble_diagonal(const TypedFieldBase<Real> & lambda,
                               const TypedFieldBase<Real> & mu,
                               TypedFieldBase<Real> & diagonal) const {
            this->assemble_diagonal_impl<Real>(lambda, mu, diagonal);
        }
        //! Single-precision (Real32) overload of assemble_diagonal.
        void assemble_diagonal(const TypedFieldBase<Real32> & lambda,
                               const TypedFieldBase<Real32> & mu,
                               TypedFieldBase<Real32> & diagonal) const {
            this->assemble_diagonal_impl<Real32>(lambda, mu, diagonal);
        }

        //! Assemble the per-pixel geometry contractions of the topology-
        //! optimization material-derivative sensitivity. With the total forward
        //! strain ε(a) = forward_macro + sym∇(forward_disp) and the total
        //! costate strain ε(b) = costate_macro + sym∇(costate_disp), this writes
        //!   g_shear = aₑᵀ G bₑ  ( = Σ_q w_q ε(a)_q : ε(b)_q ),
        //!   g_vol   = aₑᵀ V bₑ  ( = Σ_q w_q tr ε(a)_q · tr ε(b)_q )
        //! into the per-pixel scalar fields @p g_shear, @p g_vol. The material-
        //! derivative sensitivity of a SIMP-interpolated material is then, per
        //! pixel, `d(2μ)/dρ · g_shear + dλ/dρ · g_vol` summed over load cases —
        //! so this kernel is material-model-agnostic (the caller applies the
        //! chain rule). Passing the costate macro strain equal to ∂f/∂⟨σ⟩ folds
        //! the explicit objective term and the adjoint term into one call.
        //!
        //! Here aₑ = u*(forward_macro)ₑ + forward_dispₑ and
        //! bₑ = u*(costate_macro)ₑ + costate_dispₑ are the total element DOF
        //! vectors (u* the affine displacement of the macro strain). The
        //! bilinear forms are evaluated with the same G, V as K, so the result
        //! is the exact derivative of the discrete aᵀ K(λ, μ) b with respect to
        //! 2μ_e and λ_e. g_shear/g_vol live on the per-pixel (material)
        //! collection; only owned pixels are written. O(N (2^d d)²) work.
        void
        compute_sensitivity(const TypedFieldBase<Real> & forward_disp,
                            const std::array<Real, Dim * Dim> & forward_macro,
                            const TypedFieldBase<Real> & costate_disp,
                            const std::array<Real, Dim * Dim> & costate_macro,
                            TypedFieldBase<Real> & g_shear,
                            TypedFieldBase<Real> & g_vol) const {
            this->compute_sensitivity_impl<Real>(forward_disp, forward_macro,
                                                 costate_disp, costate_macro,
                                                 g_shear, g_vol);
        }
        //! Single-precision (Real32) overload of compute_sensitivity.
        void
        compute_sensitivity(const TypedFieldBase<Real32> & forward_disp,
                            const std::array<Real, Dim * Dim> & forward_macro,
                            const TypedFieldBase<Real32> & costate_disp,
                            const std::array<Real, Dim * Dim> & costate_macro,
                            TypedFieldBase<Real32> & g_shear,
                            TypedFieldBase<Real32> & g_vol) const {
            this->compute_sensitivity_impl<Real32>(forward_disp, forward_macro,
                                                   costate_disp, costate_macro,
                                                   g_shear, g_vol);
        }

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
        // ---- Device interface (host- and single-precision) ----
        // DSpace shorthand for the device-field overloads below.
        template <typename U>
        using DField = TypedFieldBase<U, DefaultDeviceSpace>;

        void apply(const DField<Real> & displacement,
                   const DField<Real> & lambda, const DField<Real> & mu,
                   DField<Real> & force) const {
            this->apply_impl<Real>(displacement, lambda, mu, 1.0, force, false);
        }
        void apply(const DField<Real32> & displacement,
                   const DField<Real32> & lambda, const DField<Real32> & mu,
                   DField<Real32> & force) const {
            this->apply_impl<Real32>(displacement, lambda, mu, 1.0f, force,
                                     false);
        }
        void apply_increment(const DField<Real> & displacement,
                             const DField<Real> & lambda,
                             const DField<Real> & mu, Real alpha,
                             DField<Real> & force) const {
            this->apply_impl<Real>(displacement, lambda, mu, alpha, force, true);
        }
        void apply_increment(const DField<Real32> & displacement,
                             const DField<Real32> & lambda,
                             const DField<Real32> & mu, Real32 alpha,
                             DField<Real32> & force) const {
            this->apply_impl<Real32>(displacement, lambda, mu, alpha, force,
                                     true);
        }
        //! Device overloads of apply_planes (see the host ones)
        void apply_planes(const DField<Real> & displacement,
                          const DField<Real> & lambda, const DField<Real> & mu,
                          DField<Real> & force, Index_t plane_begin,
                          Index_t plane_end) const {
            this->apply_impl<Real>(displacement, lambda, mu, 1.0, force, false,
                                   plane_begin, plane_end);
        }
        void apply_planes(const DField<Real32> & displacement,
                          const DField<Real32> & lambda,
                          const DField<Real32> & mu, DField<Real32> & force,
                          Index_t plane_begin, Index_t plane_end) const {
            this->apply_impl<Real32>(displacement, lambda, mu, 1.0f, force,
                                     false, plane_begin, plane_end);
        }

        // ---- Uniform-coefficient device interface ----
        void apply_uniform(const DField<Real> & displacement, Real lambda,
                           Real mu, DField<Real> & force) const {
            this->apply_uniform_impl<Real>(displacement, lambda, mu, 1.0, force,
                                           false);
        }
        void apply_uniform(const DField<Real32> & displacement, Real32 lambda,
                           Real32 mu, DField<Real32> & force) const {
            this->apply_uniform_impl<Real32>(displacement, lambda, mu, 1.0f,
                                             force, false);
        }
        void apply_uniform_increment(const DField<Real> & displacement,
                                     Real lambda, Real mu, Real alpha,
                                     DField<Real> & force) const {
            this->apply_uniform_impl<Real>(displacement, lambda, mu, alpha,
                                           force, true);
        }
        void apply_uniform_increment(const DField<Real32> & displacement,
                                     Real32 lambda, Real32 mu, Real32 alpha,
                                     DField<Real32> & force) const {
            this->apply_uniform_impl<Real32>(displacement, lambda, mu, alpha,
                                             force, true);
        }

        // ---- Streaming homogenization helpers (device) ----
        //! Device counterpart of apply_macro_rhs (see the host overload).
        void apply_macro_rhs(const DField<Real> & lambda,
                             const DField<Real> & mu,
                             const std::array<Real, Dim * Dim> & E_macro,
                             DField<Real> & force) const {
            this->apply_macro_rhs_impl<Real>(lambda, mu, E_macro, force);
        }
        void apply_macro_rhs(const DField<Real32> & lambda,
                             const DField<Real32> & mu,
                             const std::array<Real, Dim * Dim> & E_macro,
                             DField<Real32> & force) const {
            this->apply_macro_rhs_impl<Real32>(lambda, mu, E_macro, force);
        }

        //! Device counterpart of average_stress (see the host overload).
        std::array<Real, Dim * Dim>
        average_stress(const DField<Real> & displacement,
                       const DField<Real> & lambda, const DField<Real> & mu,
                       const std::array<Real, Dim * Dim> & E_macro) const {
            return this->average_stress_impl<Real>(displacement, lambda, mu,
                                                   E_macro);
        }
        std::array<Real, Dim * Dim>
        average_stress(const DField<Real32> & displacement,
                       const DField<Real32> & lambda,
                       const DField<Real32> & mu,
                       const std::array<Real, Dim * Dim> & E_macro) const {
            return this->average_stress_impl<Real32>(displacement, lambda, mu,
                                                     E_macro);
        }

        //! Device counterpart of assemble_diagonal (see the host overload).
        void assemble_diagonal(const DField<Real> & lambda,
                               const DField<Real> & mu,
                               DField<Real> & diagonal) const {
            this->assemble_diagonal_impl<Real>(lambda, mu, diagonal);
        }
        void assemble_diagonal(const DField<Real32> & lambda,
                               const DField<Real32> & mu,
                               DField<Real32> & diagonal) const {
            this->assemble_diagonal_impl<Real32>(lambda, mu, diagonal);
        }

        //! Device counterpart of compute_sensitivity (see the host overload).
        void
        compute_sensitivity(const DField<Real> & forward_disp,
                            const std::array<Real, Dim * Dim> & forward_macro,
                            const DField<Real> & costate_disp,
                            const std::array<Real, Dim * Dim> & costate_macro,
                            DField<Real> & g_shear, DField<Real> & g_vol) const {
            this->compute_sensitivity_impl<Real>(forward_disp, forward_macro,
                                                 costate_disp, costate_macro,
                                                 g_shear, g_vol);
        }
        void
        compute_sensitivity(const DField<Real32> & forward_disp,
                            const std::array<Real, Dim * Dim> & forward_macro,
                            const DField<Real32> & costate_disp,
                            const std::array<Real, Dim * Dim> & costate_macro,
                            DField<Real32> & g_shear,
                            DField<Real32> & g_vol) const {
            this->compute_sensitivity_impl<Real32>(forward_disp, forward_macro,
                                                   costate_disp, costate_macro,
                                                   g_shear, g_vol);
        }
#endif

        //! Precomputed G = Σ_q w_q B_qᵀ I_sym B_q (shear stiffness geometry,
        //! coefficient 2μ), row-major (NB_ELEMENT_DOFS)², DOF index n·Dim + i.
        const ElementMatrix & get_G() const { return G_matrix; }
        //! Precomputed V = Σ_q w_q (B_qᵀ m)(mᵀ B_q) (volumetric geometry,
        //! coefficient λ), same layout as G.
        const ElementMatrix & get_V() const { return V_matrix; }

        //! Spatial dimension.
        Dim_t get_spatial_dim() const override { return Dim; }

        //! Stencil offset in pixels (gathers neighbours in [-1, +1]).
        Shape_t get_offset() const override {
            if constexpr (Dim == 2) {
                return Shape_t{-1, -1};
            } else {
                return Shape_t{-1, -1, -1};
            }
        }

        //! Stencil shape in pixels (3 in every direction).
        Shape_t get_stencil_shape() const override {
            if constexpr (Dim == 2) {
                return Shape_t{3, 3};
            } else {
                return Shape_t{3, 3, 3};
            }
        }

        //! Ghost layers required by apply() (one on each side, every axis).
        GhostRequirement get_apply_ghost_requirement() const override {
            if constexpr (Dim == 2) {
                return GhostRequirement{Shape_t{1, 1}, Shape_t{1, 1}};
            } else {
                return GhostRequirement{Shape_t{1, 1, 1}, Shape_t{1, 1, 1}};
            }
        }

       public:
        //! Element-averaged gradient operator
        //! D̄[j*NB_NODES+n] = (1/h_j) Σ_q Wfrac_q B[q][j][n] (fractional weights,
        //! Σ_q Wfrac_q = 1), so ḡ_ij = Σ_n D̄[j][n] u[n,i] is the mean of ∂_j u_i
        //! over the element. Used by average_stress.
        using GradientAverage = std::array<Real, Dim * NB_NODES>;
        const GradientAverage & get_Dbar() const { return Dbar_matrix; }

       private:
        std::vector<Real> grid_spacing;
        ElementMatrix G_matrix;  //!< 2μ coefficient geometry
        ElementMatrix V_matrix;  //!< λ coefficient geometry
        GradientAverage Dbar_matrix;  //!< element-averaged gradient operator

        //! Selected element's reference data, copied from the traits at
        //! construction (fem_element.hh). B is the reference (unit-cell)
        //! shape-function gradient flattened [q][d][n]; Wfrac are the
        //! quadrature weights as fractions of the element volume. Only
        //! precompute_matrices() consumes these; the kernels use G, V, D̄.
        std::vector<Real> elem_B;
        std::vector<Real> elem_Wfrac;
        Index_t elem_nb_quad{0};

        //! Copy the chosen element's B / Wfrac / NbQuad out of its traits.
        void load_element(FEMElementKind element) {
            if (element == FEMElementKind::Q1Reduced) {
                throw RuntimeError{
                    "IsotropicStiffnessOperator: the one-point element "
                    "q1_reduced is not supported, because its stiffness is "
                    "rank deficient without hourglass control."};
            }
            auto load = [this](auto trait) {
                using T = decltype(trait);
                static_assert(T::SpatialDim == Dim,
                              "element/operator dimension mismatch");
                this->elem_nb_quad = T::NbQuad;
                this->elem_Wfrac.assign(T::Wfrac, T::Wfrac + T::NbQuad);
                this->elem_B.resize(T::NbQuad * Dim * NB_NODES);
                for (Index_t q = 0; q < T::NbQuad; ++q) {
                    for (Index_t d = 0; d < Dim; ++d) {
                        for (Index_t n = 0; n < NB_NODES; ++n) {
                            // The element numbers its corners with its
                            // first axis as the lowest bit, the operator
                            // with the last (see node_offset_table)
                            Index_t corner{0};
                            for (Index_t axis = 0; axis < Dim; ++axis) {
                                corner |= ((n >> axis) & 1)
                                          << (Dim - 1 - axis);
                            }
                            this->elem_B[(q * Dim + d) * NB_NODES + corner] =
                                T::B[q][d][n];
                        }
                    }
                }
            };
            if constexpr (Dim == 2) {
                if (element == FEMElementKind::Q1) {
                    load(Q1Quad2D{});
                } else {
                    load(P1Tri2D{});
                }
            } else {
                if (element == FEMElementKind::Q1) {
                    load(Q1Hex3D{});
                } else {
                    load(P1Tet3D{});
                }
            }
        }

        //! Compute the geometry matrices G, V and Dbar from the selected
        //! element's reference data (dimension-specific Voigt assembly; explicit
        //! specialization in isotropic_stiffness_{2,3}d.cc).
        void precompute_matrices();

        //! Build the constant per-element vectors Gu = G u* and Vu = V u* of
        //! the affine displacement u* with ∇u* = E_macro (used by macro RHS).
        //! Only the first NB_ELEMENT_DOFS entries of Gu, Vu are written.
        void macro_rhs_vectors(const std::array<Real, Dim * Dim> & E_macro,
                               ElementMatrix & Gu, ElementMatrix & Vu) const {
            std::array<Real, NB_ELEMENT_DOFS> u_star{};
            constexpr auto NODE_OFFSET = node_offset_table();
            for (Index_t n = 0; n < NB_NODES; ++n) {
                for (Index_t i = 0; i < Dim; ++i) {
                    Real ui = 0.0;
                    for (Index_t j = 0; j < Dim; ++j) {
                        ui += E_macro[i * Dim + j] *
                              static_cast<Real>(NODE_OFFSET[n][j]) *
                              this->grid_spacing[j];
                    }
                    u_star[n * Dim + i] = ui;
                }
            }
            for (Index_t r = 0; r < NB_ELEMENT_DOFS; ++r) {
                Real gsum = 0.0, vsum = 0.0;
                for (Index_t c = 0; c < NB_ELEMENT_DOFS; ++c) {
                    gsum += G_matrix[r * NB_ELEMENT_DOFS + c] * u_star[c];
                    vsum += V_matrix[r * NB_ELEMENT_DOFS + c] * u_star[c];
                }
                Gu[r] = gsum;
                Vu[r] = vsum;
            }
        }

        //! Affine element DOF vector u*ₑ of a macroscopic strain E_macro:
        //! u*[n·Dim+i] = Σ_j E[i,j] · offsetₙⱼ · hⱼ (relative to the element
        //! origin; G/V annihilate the rigid translation, so the origin choice is
        //! immaterial). Shared by the macro-RHS assembly and compute_sensitivity.
        void affine_element_dofs(
            const std::array<Real, Dim * Dim> & E_macro,
            std::array<Real, NB_ELEMENT_DOFS> & u_star) const {
            constexpr auto NODE_OFFSET = node_offset_table();
            for (Index_t n = 0; n < NB_NODES; ++n) {
                for (Index_t i = 0; i < Dim; ++i) {
                    Real ui = 0.0;
                    for (Index_t j = 0; j < Dim; ++j) {
                        ui += E_macro[i * Dim + j] *
                              static_cast<Real>(NODE_OFFSET[n][j]) *
                              this->grid_spacing[j];
                    }
                    u_star[n * Dim + i] = ui;
                }
            }
        }

        //! Node offsets within an element [node][dim]. Binary indexing with
        //! the last grid axis as the lowest bit, so that it is the kernels'
        //! x: bit Dim - 1 - d of the node index is its offset along axis d.
        //! Shared by the affine-displacement constructions above; G, V and
        //! Dbar number the nodes the same way.
        static constexpr std::array<std::array<Index_t, Dim>, NB_NODES>
        node_offset_table() {
            std::array<std::array<Index_t, Dim>, NB_NODES> tbl{};
            for (Index_t n = 0; n < NB_NODES; ++n) {
                for (Index_t d = 0; d < Dim; ++d) {
                    tbl[n][d] = (n >> (Dim - 1 - d)) & 1;
                }
            }
            return tbl;
        }

        //! Where the kernels of kokkos/kokkos_operators.hh find the data of
        //! a collection: its strides in their frame (see kernel_frame)
        struct KokkosFrame {
            std::array<Index_t, Dim> nb;      //!< pixels, with ghosts
            std::array<Index_t, Dim> stride;
            Index_t span;                     //!< pixels of the buffer
            explicit KokkosFrame(const GlobalFieldCollection & collection)
                : nb{}, stride{}, span{1} {
                const auto with_ghosts{internal::kernel_frame(
                    collection.get_nb_subdomain_grid_pts_with_ghosts())};
                for (Dim_t a{0}; a < Dim; ++a) {
                    this->nb[a] = with_ghosts[a];
                    this->stride[a] = this->span;
                    this->span *= with_ghosts[a];
                }
            }
            //! Offset of the pixel one after the first along all axes
            Index_t stencil_offset() const {
                Index_t offset{0};
                for (const auto & step : this->stride) {
                    offset += step;
                }
                return offset;
            }
            //! Offset of the first owned pixel
            Index_t
            owned_offset(const GlobalFieldCollection & collection) const {
                const auto left{internal::kernel_frame(
                    collection.get_nb_ghosts_left())};
                Index_t offset{0};
                for (Dim_t a{0}; a < Dim; ++a) {
                    offset += left[a] * this->stride[a];
                }
                return offset;
            }
        };

        //! Owned pixels of a collection, in the frame of the kernels
        static std::array<Index_t, Dim>
        nb_owned(const GlobalFieldCollection & collection) {
            const auto with_ghosts{
                collection.get_nb_subdomain_grid_pts_with_ghosts()};
            const auto left{collection.get_nb_ghosts_left()};
            const auto right{collection.get_nb_ghosts_right()};
            std::array<Index_t, Dim> nb{};
            for (Dim_t a{0}; a < Dim; ++a) {
                nb[a] = with_ghosts[a] - left[a] - right[a];
            }
            return internal::kernel_frame(nb);
        }

        //! The buffer of a field on the host or a device
        template <class Field_t>
        static auto * kokkos_pointer(Field_t & field) {
            if constexpr (requires { field.data(); }) {
                return field.data();
            } else {
                return field.view().data();
            }
        }

        //! Device of a field, -1 for the host
        template <typename T, typename MemorySpace>
        static int
        kokkos_device(const TypedFieldBase<T, MemorySpace> & field) {
            if constexpr (is_host_space_v<MemorySpace>) {
                return -1;
            } else {
                return field.get_device_id();
            }
        }

        /**
         * out = sum_e 2 mu_e Gu + lambda_e Vu through Kokkos: the
         * macroscopic right-hand side, and the diagonal with the diagonals
         * of G and V
         */
        template <typename T, typename MemorySpace>
        void gather_kokkos(const TypedFieldBase<T, MemorySpace> & lambda,
                           const TypedFieldBase<T, MemorySpace> & mu,
                           const ElementMatrix & Gu, const ElementMatrix & Vu,
                           TypedFieldBase<T, MemorySpace> & out) const {
            internal::check_stiffness_field_shapes<Dim>({&out},
                                                        {&lambda, &mu});
            const auto info{internal::validate_stiffness_fields<Dim>(
                out.get_collection(), lambda.get_collection())};
            const KokkosFrame nodes{*info.disp_fc}, pixels{*info.mat_fc};
            kokkos::raw::stiffness_vectors(
                kokkos_device(lambda), Dim,
                kokkos_pointer(lambda) + pixels.stencil_offset(),
                kokkos_pointer(mu) + pixels.stencil_offset(),
                kokkos_pointer(out) + nodes.stencil_offset(),
                info.nb_computable.data(), pixels.stride.data(),
                nodes.stride.data(), nodes.span, Gu.data(), Vu.data());
        }

        //! apply_macro_rhs through Kokkos
        template <typename T, typename MemorySpace>
        void
        macro_rhs_kokkos(const TypedFieldBase<T, MemorySpace> & lambda,
                         const TypedFieldBase<T, MemorySpace> & mu,
                         const std::array<Real, Dim * Dim> & E_macro,
                         TypedFieldBase<T, MemorySpace> & force) const {
            ElementMatrix Gu{}, Vu{};
            this->macro_rhs_vectors(E_macro, Gu, Vu);
            this->gather_kokkos(lambda, mu, Gu, Vu, force);
        }

        //! assemble_diagonal through Kokkos
        template <typename T, typename MemorySpace>
        void
        diagonal_kokkos(const TypedFieldBase<T, MemorySpace> & lambda,
                        const TypedFieldBase<T, MemorySpace> & mu,
                        TypedFieldBase<T, MemorySpace> & diagonal) const {
            ElementMatrix Gd{}, Vd{};
            for (Index_t r{0}; r < NB_ELEMENT_DOFS; ++r) {
                Gd[r] = G_matrix[r * NB_ELEMENT_DOFS + r];
                Vd[r] = V_matrix[r * NB_ELEMENT_DOFS + r];
            }
            this->gather_kokkos(lambda, mu, Gd, Vd, diagonal);
        }

        //! compute_sensitivity through Kokkos
        template <typename T, typename MemorySpace>
        void sensitivity_kokkos(
            const TypedFieldBase<T, MemorySpace> & forward_disp,
            const std::array<Real, Dim * Dim> & forward_macro,
            const TypedFieldBase<T, MemorySpace> & costate_disp,
            const std::array<Real, Dim * Dim> & costate_macro,
            TypedFieldBase<T, MemorySpace> & g_shear,
            TypedFieldBase<T, MemorySpace> & g_vol) const {
            internal::check_stiffness_field_shapes<Dim>(
                {&forward_disp, &costate_disp}, {&g_shear, &g_vol});
            const auto info{internal::validate_stiffness_fields<Dim>(
                forward_disp.get_collection(), g_shear.get_collection())};
            const KokkosFrame nodes{*info.disp_fc}, pixels{*info.mat_fc};
            const auto nb_elements{nb_owned(*info.disp_fc)};
            const Index_t from{nodes.owned_offset(*info.disp_fc)};
            const Index_t to{pixels.owned_offset(*info.mat_fc)};
            std::array<Real, NB_ELEMENT_DOFS> ustar_f{}, ustar_c{};
            this->affine_element_dofs(forward_macro, ustar_f);
            this->affine_element_dofs(costate_macro, ustar_c);
            kokkos::raw::stiffness_sensitivity(
                kokkos_device(forward_disp), Dim,
                kokkos_pointer(forward_disp) + from,
                kokkos_pointer(costate_disp) + from,
                kokkos_pointer(g_shear) + to, kokkos_pointer(g_vol) + to,
                nb_elements.data(), nodes.stride.data(), nodes.span,
                pixels.stride.data(), G_matrix.data(), V_matrix.data(),
                ustar_f.data(), ustar_c.data());
        }

        //! average_stress through Kokkos
        template <typename T, typename MemorySpace>
        std::array<Real, Dim * Dim> average_stress_kokkos(
            const TypedFieldBase<T, MemorySpace> & displacement,
            const TypedFieldBase<T, MemorySpace> & lambda,
            const TypedFieldBase<T, MemorySpace> & mu,
            const std::array<Real, Dim * Dim> & E_macro) const {
            internal::check_stiffness_field_shapes<Dim>({&displacement},
                                                        {&lambda, &mu});
            const auto info{internal::validate_stiffness_fields<Dim>(
                displacement.get_collection(), lambda.get_collection())};
            const KokkosFrame nodes{*info.disp_fc}, pixels{*info.mat_fc};
            // The owned pixels only: ghosts would be counted twice
            const auto nb_elements{nb_owned(*info.disp_fc)};
            const Index_t material{pixels.owned_offset(*info.mat_fc)};
            std::array<Real, Dim * Dim> integral{};
            kokkos::raw::stress_sum(
                kokkos_device(displacement), Dim,
                kokkos_pointer(displacement) +
                    nodes.owned_offset(*info.disp_fc),
                kokkos_pointer(lambda) + material,
                kokkos_pointer(mu) + material, nb_elements.data(),
                nodes.stride.data(), nodes.span, pixels.stride.data(),
                Dbar_matrix.data(), E_macro.data(), integral.data());
            Real volume{1};
            for (const auto & h : grid_spacing) {
                volume *= h;
            }
            for (auto & entry : integral) {
                entry *= volume;
            }
            return integral;
        }

        /**
         * apply and apply_uniform through the kernel of
         * kokkos/kokkos_operators.hh, on the host or a device: the fields
         * `lambda` and `mu`, or the constants when those are null.
         */
        template <typename T, typename MemorySpace>
        void apply_kokkos(const TypedFieldBase<T, MemorySpace> & displacement,
                          const TypedFieldBase<T, MemorySpace> * lambda,
                          const TypedFieldBase<T, MemorySpace> * mu,
                          T lambda_uniform, T mu_uniform, T alpha,
                          TypedFieldBase<T, MemorySpace> & force,
                          bool increment, Index_t plane_begin = 0,
                          Index_t plane_end = -1) const {
            const bool uniform{lambda == nullptr};
            const auto * disp_fc{dynamic_cast<const GlobalFieldCollection *>(
                &displacement.get_collection())};
            if (disp_fc == nullptr) {
                throw RuntimeError("IsotropicStiffnessOperator requires "
                                   "GlobalFieldCollection");
            }
            const GlobalFieldCollection * mat_fc{nullptr};
            if (uniform) {
                internal::check_stiffness_field_shapes<Dim>(
                    {&displacement, &force}, {});
                const auto left{disp_fc->get_nb_ghosts_left()};
                const auto right{disp_fc->get_nb_ghosts_right()};
                for (Dim_t d{0}; d < Dim; ++d) {
                    if (left[d] < 1 || right[d] < 1) {
                        throw RuntimeError(
                            "IsotropicStiffnessOperator requires at least 1 "
                            "ghost cell on both sides of displacement/force "
                            "fields");
                    }
                }
            } else {
                internal::check_stiffness_field_shapes<Dim>(
                    {&displacement, &force}, {lambda, mu});
                const auto info{internal::validate_stiffness_fields<Dim>(
                    displacement.get_collection(),
                    lambda->get_collection())};
                mat_fc = info.mat_fc;
            }
            // One ghost on either side; in the frame of the kernel, whose
            // x is the last, contiguous grid axis
            const auto nb{internal::kernel_frame(
                disp_fc->get_nb_subdomain_grid_pts_with_ghosts())};
            const auto mat_nb{
                uniform ? nb
                        : internal::kernel_frame(
                              mat_fc
                                  ->get_nb_subdomain_grid_pts_with_ghosts())};
            std::array<Index_t, Dim> nb_nodes{}, stride{}, mat_stride{};
            Index_t span{1}, mat_span{1}, offset{0}, mat_offset{0};
            for (Dim_t a{0}; a < Dim; ++a) {
                nb_nodes[a] = nb[a] - 2;
                stride[a] = span;
                mat_stride[a] = mat_span;
                offset += span;
                mat_offset += mat_span;
                span *= nb[a];
                mat_span *= mat_nb[a];
            }
            const auto planes{internal::plane_range(nb_nodes[Dim - 1],
                                                    plane_begin, plane_end)};
            if (planes.second == 0) {
                return;
            }
            nb_nodes[Dim - 1] = planes.second;
            offset += planes.first * stride[Dim - 1];
            mat_offset += planes.first * mat_stride[Dim - 1];
            const auto pointer{[](auto & field) {
                if constexpr (is_host_space_v<MemorySpace>) {
                    return field.data();
                } else {
                    return field.view().data();
                }
            }};
            const int device{is_host_space_v<MemorySpace>
                                 ? -1
                                 : displacement.get_device_id()};
            kokkos::raw::isotropic_stiffness(
                device, Dim, pointer(displacement) + offset,
                uniform ? nullptr : pointer(*lambda) + mat_offset,
                uniform ? nullptr : pointer(*mu) + mat_offset,
                pointer(force) + offset, nb_nodes.data(), stride.data(), span,
                mat_stride.data(), stride.data(), span, G_matrix.data(),
                V_matrix.data(), alpha, increment, uniform, lambda_uniform,
                mu_uniform);
        }

        //! Host apply with optional increment (dimension-specific; explicit
        //! member-template specialization in isotropic_stiffness_{2,3}d.cc,
        //! instantiated for T ∈ {Real, Real32}).
        template <typename T>
        void apply_impl(const TypedFieldBase<T> & displacement,
                        const TypedFieldBase<T> & lambda,
                        const TypedFieldBase<T> & mu, T alpha,
                        TypedFieldBase<T> & force, bool increment,
                        Index_t plane_begin = 0,
                        Index_t plane_end = -1) const;

        //! Host apply for uniform Lamé scalars (dimension-specific; explicit
        //! specialization in isotropic_stiffness_{2,3}d.cc).
        template <typename T>
        void apply_uniform_impl(const TypedFieldBase<T> & displacement,
                                T lambda, T mu, T alpha,
                                TypedFieldBase<T> & force,
                                bool increment) const;

        //! Host macro-RHS / stress-average (dimension-specific; explicit
        //! specialization in isotropic_stiffness_{2,3}d.cc). E_macro stays in
        //! double; the kernel-side per-element vectors are converted to T.
        //! The stress integral is returned in double.
        template <typename T>
        void apply_macro_rhs_impl(const TypedFieldBase<T> & lambda,
                                  const TypedFieldBase<T> & mu,
                                  const std::array<Real, Dim * Dim> & E_macro,
                                  TypedFieldBase<T> & force) const;
        template <typename T>
        std::array<Real, Dim * Dim>
        average_stress_impl(const TypedFieldBase<T> & displacement,
                            const TypedFieldBase<T> & lambda,
                            const TypedFieldBase<T> & mu,
                            const std::array<Real, Dim * Dim> & E_macro) const;

        //! Host diagonal assembly (dimension-specific; explicit specialization
        //! in isotropic_stiffness_{2,3}d.cc).
        template <typename T>
        void assemble_diagonal_impl(const TypedFieldBase<T> & lambda,
                                    const TypedFieldBase<T> & mu,
                                    TypedFieldBase<T> & diagonal) const;

        //! Host sensitivity contraction (dimension-specific; explicit
        //! specialization in isotropic_stiffness_{2,3}d.cc).
        template <typename T>
        void compute_sensitivity_impl(
            const TypedFieldBase<T> & forward_disp,
            const std::array<Real, Dim * Dim> & forward_macro,
            const TypedFieldBase<T> & costate_disp,
            const std::array<Real, Dim * Dim> & costate_macro,
            TypedFieldBase<T> & g_shear, TypedFieldBase<T> & g_vol) const;

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
        // The geometry matrices (G/V/Dbar/Gu/Vu/E_macro) live in double
        // __constant__ memory and stay double; the kernels cast them to T at
        // the point of load so the per-element arithmetic runs in T. Hence the
        // device impls are member templates on T like their host counterparts.

        //! Device apply with optional increment (dimension-specific; explicit
        //! specialization in isotropic_stiffness_gpu.cc).
        template <typename T>
        void apply_impl(
            const TypedFieldBase<T, DefaultDeviceSpace> & displacement,
            const TypedFieldBase<T, DefaultDeviceSpace> & lambda,
            const TypedFieldBase<T, DefaultDeviceSpace> & mu, T alpha,
            TypedFieldBase<T, DefaultDeviceSpace> & force,
            bool increment, Index_t plane_begin = 0,
            Index_t plane_end = -1) const;

        //! Device apply for uniform Lamé scalars (explicit specialization in
        //! isotropic_stiffness_gpu.cc).
        template <typename T>
        void apply_uniform_impl(
            const TypedFieldBase<T, DefaultDeviceSpace> & displacement,
            T lambda, T mu, T alpha,
            TypedFieldBase<T, DefaultDeviceSpace> & force,
            bool increment) const;

        //! Device macro-RHS / stress-average (explicit specialization in
        //! isotropic_stiffness_gpu.cc).
        template <typename T>
        void apply_macro_rhs_impl(
            const TypedFieldBase<T, DefaultDeviceSpace> & lambda,
            const TypedFieldBase<T, DefaultDeviceSpace> & mu,
            const std::array<Real, Dim * Dim> & E_macro,
            TypedFieldBase<T, DefaultDeviceSpace> & force) const;
        template <typename T>
        std::array<Real, Dim * Dim> average_stress_impl(
            const TypedFieldBase<T, DefaultDeviceSpace> & displacement,
            const TypedFieldBase<T, DefaultDeviceSpace> & lambda,
            const TypedFieldBase<T, DefaultDeviceSpace> & mu,
            const std::array<Real, Dim * Dim> & E_macro) const;

        //! Device diagonal assembly (explicit specialization in
        //! isotropic_stiffness_gpu.cc).
        template <typename T>
        void assemble_diagonal_impl(
            const TypedFieldBase<T, DefaultDeviceSpace> & lambda,
            const TypedFieldBase<T, DefaultDeviceSpace> & mu,
            TypedFieldBase<T, DefaultDeviceSpace> & diagonal) const;

        //! Device sensitivity contraction (explicit specialization in
        //! isotropic_stiffness_gpu.cc).
        template <typename T>
        void compute_sensitivity_impl(
            const TypedFieldBase<T, DefaultDeviceSpace> & forward_disp,
            const std::array<Real, Dim * Dim> & forward_macro,
            const TypedFieldBase<T, DefaultDeviceSpace> & costate_disp,
            const std::array<Real, Dim * Dim> & costate_macro,
            TypedFieldBase<T, DefaultDeviceSpace> & g_shear,
            TypedFieldBase<T, DefaultDeviceSpace> & g_vol) const;
#endif
    };

    // Specialization declarations: the bodies live in the .cc files, so every
    // translation unit that instantiates the operator must see that these
    // members are specialized elsewhere (and not implicitly instantiated from
    // the — intentionally undefined — primary template). precompute_matrices is
    // a plain member specialization; the *_impl kernels (apply, uniform apply,
    // macro RHS, stress average, diagonal, sensitivity) are member templates
    // on the scalar type T (instantiated for Real and Real32 in the .cc
    // files). One declaration per (Dim, space) covers both precisions.
    // The field-base type is passed as a single object-like macro (TFB): the
    // host one is `TypedFieldBase<T>`, the device one carries its own comma as
    // `TypedFieldBase<T, DefaultDeviceSpace>`. Passing it as one already-formed
    // token avoids a conditional comma (we deliberately do not use __VA_OPT__,
    // which MSVC's default preprocessor does not support).
#define MUGRID_TFB_HOST TypedFieldBase<T>
#define MUGRID_TFB_DEVICE TypedFieldBase<T, DefaultDeviceSpace>
#define MUGRID_DECLARE_STIFFNESS_IMPLS(D, TFB)                                 \
    template <>                                                                \
    template <typename T>                                                      \
    void IsotropicStiffnessOperator<D>::apply_impl(                            \
        const TFB &, const TFB &, const TFB &, T, TFB &, bool, Index_t,        \
        Index_t) const;                                                        \
    template <>                                                                \
    template <typename T>                                                      \
    void IsotropicStiffnessOperator<D>::apply_uniform_impl(                    \
        const TFB &, T, T, T, TFB &, bool) const;                             \
    template <>                                                                \
    template <typename T>                                                      \
    void IsotropicStiffnessOperator<D>::apply_macro_rhs_impl(                  \
        const TFB &, const TFB &, const std::array<Real, D * D> &, TFB &)      \
        const;                                                                 \
    template <>                                                                \
    template <typename T>                                                      \
    std::array<Real, D * D>                                                    \
    IsotropicStiffnessOperator<D>::average_stress_impl(                        \
        const TFB &, const TFB &, const TFB &,                                 \
        const std::array<Real, D * D> &) const;                                \
    template <>                                                                \
    template <typename T>                                                      \
    void IsotropicStiffnessOperator<D>::assemble_diagonal_impl(                \
        const TFB &, const TFB &, TFB &) const;                                \
    template <>                                                                \
    template <typename T>                                                      \
    void IsotropicStiffnessOperator<D>::compute_sensitivity_impl(              \
        const TFB &, const std::array<Real, D * D> &, const TFB &,             \
        const std::array<Real, D * D> &, TFB &, TFB &) const;

    template <>
    void IsotropicStiffnessOperator<2>::precompute_matrices();
    template <>
    void IsotropicStiffnessOperator<3>::precompute_matrices();

    MUGRID_DECLARE_STIFFNESS_IMPLS(2, MUGRID_TFB_HOST)
    MUGRID_DECLARE_STIFFNESS_IMPLS(3, MUGRID_TFB_HOST)

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
    // Device impls are member templates on T too (the double __constant__
    // geometry is cast to T inside the kernels). One declaration per dim covers
    // both precisions.
    MUGRID_DECLARE_STIFFNESS_IMPLS(2, MUGRID_TFB_DEVICE)
    MUGRID_DECLARE_STIFFNESS_IMPLS(3, MUGRID_TFB_DEVICE)
#endif
#undef MUGRID_DECLARE_STIFFNESS_IMPLS
#undef MUGRID_TFB_HOST
#undef MUGRID_TFB_DEVICE

    //! 2D fused isotropic stiffness operator (name used by the bindings).
    using IsotropicStiffnessOperator2D = IsotropicStiffnessOperator<2>;
    //! 3D fused isotropic stiffness operator (name used by the bindings).
    using IsotropicStiffnessOperator3D = IsotropicStiffnessOperator<3>;

}  // namespace muGrid

#endif  // SRC_LIBMUGRID_OPERATORS_SOLIDS_ISOTROPIC_STIFFNESS_HH_
