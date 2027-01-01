/**
 * @file   fem_element.hh
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   30 Jun 2026
 *
 * @brief  Finite-element traits: the single source of truth for the reference
 *         shape-function gradients, quadrature weights and node layout of each
 *         supported element, on the regular grid used throughout µGrid.
 *
 * The FE operators (gradient/divergence and the fused isotropic stiffness) on a
 * regular grid all reduce to the same computation: a per-pixel contraction of
 * the nodal values with a reference shape-function-gradient table B, scaled by
 * the (diagonal, constant) inverse grid spacing 1/h_d, summed over quadrature
 * points with weights w_q. The element type only changes the numbers in that
 * table — not the kernel structure — so all element-specific data lives here
 * and the kernels are templated on the element. This covers linear simplices
 * (2 triangles per pixel, 5 tetrahedra per voxel) and Q1 (bilinear quad /
 * trilinear hex) elements; a further element needs only a traits struct, no
 * kernel code.
 *
 * Conventions
 * -----------
 * - Nodes are the 2^Dim corners of a pixel/voxel, indexed by binary offsets:
 *   node n sits at offset ((n>>0)&1, (n>>1)&1, ...), i.e. x varies fastest.
 * - `B[q][d][n]` is the reference shape-function gradient of node n in
 *   direction d at quadrature point q; the *physical* gradient is
 *   `B[q][d][n] / h_d`. (Canonical layout [quad][dim][node], shared with the
 *   stiffness operator.)
 * - `Wfrac[q]` is the quadrature weight as a *fraction* of the cell volume
 *   (Σ_q Wfrac = 1); the physical weight is `Wfrac[q] * (h_x h_y [h_z])`.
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

#ifndef SRC_LIBMUGRID_OPERATORS_FEM_ELEMENT_HH_
#define SRC_LIBMUGRID_OPERATORS_FEM_ELEMENT_HH_

#include "core/types.hh"

namespace muGrid {

    //! Binary corner offset (0 or 1) of node `n` along axis `d`: x fastest.
    constexpr Index_t fem_node_offset(Index_t n, Index_t d) {
        return (n >> d) & Index_t{1};
    }

    /**
     * @struct P1Tri2D
     * @brief 2D pixel split into 2 linear triangles (the element of
     *        FEMGradientOperator2D).
     *
     * Quadrature point q is the (constant-gradient) interior of triangle q;
     * each weight is half the pixel area.
     */
    struct P1Tri2D {
        static constexpr Dim_t SpatialDim = 2;
        static constexpr Index_t NbNodes = 4;
        static constexpr Index_t NbQuad = 2;
        //! B[q][d][n] — entries are ±1 (constant-gradient simplices).
        static constexpr Real B[NbQuad][SpatialDim][NbNodes] = {
            // Triangle 0 (lower-left): nodes 0,1,2
            {{-1.0, 1.0, 0.0, 0.0},   // d/dx
             {-1.0, 0.0, 1.0, 0.0}},  // d/dy
            // Triangle 1 (upper-right): nodes 1,2,3
            {{0.0, 0.0, -1.0, 1.0},   // d/dx
             {0.0, -1.0, 0.0, 1.0}},  // d/dy
        };
        static constexpr Real Wfrac[NbQuad] = {0.5, 0.5};
    };

    /**
     * @struct P1Tet3D
     * @brief 3D voxel split into 5 linear tetrahedra.
     *
     * The split of R. Leute, PhD thesis (Univ. Freiburg, 2026), Sec. 3.5.3,
     * Eqs. (3.63)-(3.65): one central tetrahedron on the odd-parity corners
     * (1,0,0), (0,1,0), (0,0,1), (1,1,1), and four corner tetrahedra with
     * their apex at (0,0,0), (1,1,0), (1,0,1) and (0,1,1), each spanned by
     * the apex and its three axis neighbours. It is *not* the Kuhn
     * (Freudenthal) triangulation, which has six tetrahedra sharing the
     * (0,0,0)-(1,1,1) diagonal (thesis Sec. 3.5.1); the five-tetrahedra split
     * has no preferred diagonal and was chosen there for its isotropy
     * (thesis App. A.1), which avoids grid-anisotropy artefacts in mechanical
     * calculations with plasticity. Note that the thesis' printed z-component of the
     * fourth corner element, "f011 - f011", is a typo for f011 - f010, which
     * is what B holds.
     *
     * The gradients are forward differences from the apex on the corner
     * tetrahedra and half the four-corner differences on the central one
     * (constant per tetrahedron, so one quadrature point each). Quadrature
     * point 0 is the central tetrahedron (volume fraction 1/3); the four
     * corner tetrahedra each have volume fraction 1/6. Each tetrahedron is the
     * affine image of its unit-cube counterpart, so B / h_d is the physical
     * gradient on anisotropic voxels as well.
     *
     * The same split is used in every voxel, as in the thesis, where the
     * element gradient operators live in Fourier space and therefore have to
     * be translation invariant. The face diagonals of neighbouring voxels
     * then cross, so the P1 interpolant is discontinuous across voxel faces
     * away from the nodes (the conforming alternative mirrors the split on
     * every other voxel and has two sublattices). The assembled stiffness is
     * nevertheless a single symmetric 19-point stencil equal to the
     * sublattice average of the conforming one, with the same plane-wave
     * spectrum; tests/python_fem_element_tests.py pins both the tables and
     * that stencil.
     */
    struct P1Tet3D {
        static constexpr Dim_t SpatialDim = 3;
        static constexpr Index_t NbNodes = 8;
        static constexpr Index_t NbQuad = 5;
        //! B[q][d][n]; node order is the binary corner indexing (x fastest).
        static constexpr Real B[NbQuad][SpatialDim][NbNodes] = {
            // q0: central tetrahedron (nodes 1,2,4,7)
            {{0.0, 0.5, -0.5, 0.0, -0.5, 0.0, 0.0, 0.5},
             {0.0, -0.5, 0.5, 0.0, -0.5, 0.0, 0.0, 0.5},
             {0.0, -0.5, -0.5, 0.0, 0.5, 0.0, 0.0, 0.5}},
            // q1: corner at (0,0,0) — nodes 0,1,2,4
            {{-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
             {-1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0},
             {-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0}},
            // q2: corner at (1,1,0) — nodes 1,2,3,7
            {{0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0},
             {0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0},
             {0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0}},
            // q3: corner at (1,0,1) — nodes 1,4,5,7
            {{0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0},
             {0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0},
             {0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0}},
            // q4: corner at (0,1,1) — nodes 2,4,6,7
            {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0},
             {0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0},
             {0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0}},
        };
        static constexpr Real Wfrac[NbQuad] = {1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0,
                                               1.0 / 6.0, 1.0 / 6.0};
    };

    /**
     * @struct Q1Quad2D
     * @brief 2D bilinear quadrilateral (one Q1 element per pixel) with 2×2
     *        Gauss quadrature (4 points). Unlike the simplex, the shape-function
     *        gradients vary within the element, so B has no structural zeros.
     */
    struct Q1Quad2D {
        static constexpr Dim_t SpatialDim = 2;
        static constexpr Index_t NbNodes = 4;
        static constexpr Index_t NbQuad = 4;
        // B[q][d][n] = bilinear ∂N_n/∂ξ_d at the 2×2 Gauss points of the unit
        // square (physical gradient = B/h_d). Node order is the binary corner
        // index; Gauss point q = (q&1, q>>1) over {0.5∓1/(2√3)}.
        static constexpr Real B[NbQuad][SpatialDim][NbNodes] = {
            {{-0.78867513459481287, 0.78867513459481287, -0.21132486540518708,
              0.21132486540518708},
             {-0.78867513459481287, -0.21132486540518708, 0.78867513459481287,
              0.21132486540518708}},
            {{-0.78867513459481287, 0.78867513459481287, -0.21132486540518708,
              0.21132486540518708},
             {-0.21132486540518713, -0.78867513459481287, 0.21132486540518713,
              0.78867513459481287}},
            {{-0.21132486540518713, 0.21132486540518713, -0.78867513459481287,
              0.78867513459481287},
             {-0.78867513459481287, -0.21132486540518708, 0.78867513459481287,
              0.21132486540518708}},
            {{-0.21132486540518713, 0.21132486540518713, -0.78867513459481287,
              0.78867513459481287},
             {-0.21132486540518713, -0.78867513459481287, 0.21132486540518713,
              0.78867513459481287}},
        };
        static constexpr Real Wfrac[NbQuad] = {0.25, 0.25, 0.25, 0.25};
    };

    /**
     * @struct Q1Hex3D
     * @brief 3D trilinear hexahedron (one Q1 element per voxel) with 2×2×2
     *        Gauss quadrature (8 points).
     *
     * B[q][d][n] = trilinear ∂N_n/∂ξ_d at the Gauss points of the unit cube
     * (physical gradient = B/h_d); Gauss point q = (q&1, (q>>1)&1, q>>2)
     * over {0.5∓1/(2√3)}, node order the binary corner index. A product of
     * two trilinear gradients has degree <= 2 per axis, which the 2-point
     * rule (exact to degree 3) integrates exactly.
     */
    struct Q1Hex3D {
        static constexpr Dim_t SpatialDim = 3;
        static constexpr Index_t NbNodes = 8;
        static constexpr Index_t NbQuad = 8;
        static constexpr Real B[NbQuad][SpatialDim][NbNodes] = {
            {{-0.62200846792814624, 0.62200846792814624, -0.16666666666666663,
              0.16666666666666663, -0.16666666666666663, 0.16666666666666663,
              -0.044658198738520435, 0.044658198738520435},
             {-0.62200846792814624, -0.16666666666666663, 0.62200846792814624,
              0.16666666666666663, -0.16666666666666663, -0.044658198738520435,
              0.16666666666666663, 0.044658198738520435},
             {-0.62200846792814624, -0.16666666666666663, -0.16666666666666663,
              -0.044658198738520435, 0.62200846792814624, 0.16666666666666663,
              0.16666666666666663, 0.044658198738520435}},
            {{-0.62200846792814624, 0.62200846792814624, -0.16666666666666663,
              0.16666666666666663, -0.16666666666666663, 0.16666666666666663,
              -0.044658198738520435, 0.044658198738520435},
             {-0.16666666666666669, -0.62200846792814624, 0.16666666666666669,
              0.62200846792814624, -0.044658198738520449, -0.16666666666666663,
              0.044658198738520449, 0.16666666666666663},
             {-0.16666666666666669, -0.62200846792814624, -0.044658198738520449,
              -0.16666666666666663, 0.16666666666666669, 0.62200846792814624,
              0.044658198738520449, 0.16666666666666663}},
            {{-0.16666666666666669, 0.16666666666666669, -0.62200846792814624,
              0.62200846792814624, -0.044658198738520449, 0.044658198738520449,
              -0.16666666666666663, 0.16666666666666663},
             {-0.62200846792814624, -0.16666666666666663, 0.62200846792814624,
              0.16666666666666663, -0.16666666666666663, -0.044658198738520435,
              0.16666666666666663, 0.044658198738520435},
             {-0.16666666666666669, -0.044658198738520449, -0.62200846792814624,
              -0.16666666666666663, 0.16666666666666669, 0.044658198738520449,
              0.62200846792814624, 0.16666666666666663}},
            {{-0.16666666666666669, 0.16666666666666669, -0.62200846792814624,
              0.62200846792814624, -0.044658198738520449, 0.044658198738520449,
              -0.16666666666666663, 0.16666666666666663},
             {-0.16666666666666669, -0.62200846792814624, 0.16666666666666669,
              0.62200846792814624, -0.044658198738520449, -0.16666666666666663,
              0.044658198738520449, 0.16666666666666663},
             {-0.044658198738520456, -0.16666666666666669, -0.16666666666666669,
              -0.62200846792814624, 0.044658198738520456, 0.16666666666666669,
              0.16666666666666669, 0.62200846792814624}},
            {{-0.16666666666666669, 0.16666666666666669, -0.044658198738520449,
              0.044658198738520449, -0.62200846792814624, 0.62200846792814624,
              -0.16666666666666663, 0.16666666666666663},
             {-0.16666666666666669, -0.044658198738520449, 0.16666666666666669,
              0.044658198738520449, -0.62200846792814624, -0.16666666666666663,
              0.62200846792814624, 0.16666666666666663},
             {-0.62200846792814624, -0.16666666666666663, -0.16666666666666663,
              -0.044658198738520435, 0.62200846792814624, 0.16666666666666663,
              0.16666666666666663, 0.044658198738520435}},
            {{-0.16666666666666669, 0.16666666666666669, -0.044658198738520449,
              0.044658198738520449, -0.62200846792814624, 0.62200846792814624,
              -0.16666666666666663, 0.16666666666666663},
             {-0.044658198738520456, -0.16666666666666669, 0.044658198738520456,
              0.16666666666666669, -0.16666666666666669, -0.62200846792814624,
              0.16666666666666669, 0.62200846792814624},
             {-0.16666666666666669, -0.62200846792814624, -0.044658198738520449,
              -0.16666666666666663, 0.16666666666666669, 0.62200846792814624,
              0.044658198738520449, 0.16666666666666663}},
            {{-0.044658198738520456, 0.044658198738520456, -0.16666666666666669,
              0.16666666666666669, -0.16666666666666669, 0.16666666666666669,
              -0.62200846792814624, 0.62200846792814624},
             {-0.16666666666666669, -0.044658198738520449, 0.16666666666666669,
              0.044658198738520449, -0.62200846792814624, -0.16666666666666663,
              0.62200846792814624, 0.16666666666666663},
             {-0.16666666666666669, -0.044658198738520449, -0.62200846792814624,
              -0.16666666666666663, 0.16666666666666669, 0.044658198738520449,
              0.62200846792814624, 0.16666666666666663}},
            {{-0.044658198738520456, 0.044658198738520456, -0.16666666666666669,
              0.16666666666666669, -0.16666666666666669, 0.16666666666666669,
              -0.62200846792814624, 0.62200846792814624},
             {-0.044658198738520456, -0.16666666666666669, 0.044658198738520456,
              0.16666666666666669, -0.16666666666666669, -0.62200846792814624,
              0.16666666666666669, 0.62200846792814624},
             {-0.044658198738520456, -0.16666666666666669, -0.16666666666666669,
              -0.62200846792814624, 0.044658198738520456, 0.16666666666666669,
              0.16666666666666669, 0.62200846792814624}},
        };
        static constexpr Real Wfrac[NbQuad] = {0.125, 0.125, 0.125, 0.125,
                                               0.125, 0.125, 0.125, 0.125};
    };

    /**
     * @struct Q1Hex3DReduced
     * @brief 3D trilinear hexahedron with reduced integration: one quadrature
     *        point at the voxel centre, carrying the whole voxel volume.
     *
     * B[0][d][n] = trilinear ∂N_n/∂ξ_d at the centre of the unit cube
     * (physical gradient = B/h_d), node order the binary corner index. At the
     * centre every shape function has the value 1/8 and the gradient ±1/4:
     * plus if the node lies on the upper side in direction d, minus on the
     * lower side. The centre gradient is the mean of the eight Gauss-point
     * gradients of Q1Hex3D.
     *
     * All quadrature-point fields are 8 times smaller than with Q1Hex3D. The
     * price: one point integrates a product of two trilinear gradients
     * exactly only when both are constant. The four "hourglass" patterns of
     * the corner values per component, whose gradient vanishes at the centre,
     * cost no energy, so the stiffness built from this element alone is rank
     * deficient: a stiffness needs an hourglass control of its own. A scalar
     * gradient penalty evaluated at the voxel centres needs none.
     */
    struct Q1Hex3DReduced {
        static constexpr Dim_t SpatialDim = 3;
        static constexpr Index_t NbNodes = 8;
        static constexpr Index_t NbQuad = 1;
        static constexpr Real B[NbQuad][SpatialDim][NbNodes] = {
            {{-0.25, 0.25, -0.25, 0.25, -0.25, 0.25, -0.25, 0.25},
             {-0.25, -0.25, 0.25, 0.25, -0.25, -0.25, 0.25, 0.25},
             {-0.25, -0.25, -0.25, -0.25, 0.25, 0.25, 0.25, 0.25}},
        };
        static constexpr Real Wfrac[NbQuad] = {1.0};
    };

    //! Offset (0 or 1) of the kernels' corner @p n along axis @p d: the last
    //! axis is the lowest bit, see KernelElement.
    template <Dim_t Dim>
    constexpr Index_t kernel_node_offset(Index_t n, Index_t d) {
        return (n >> (Dim - 1 - d)) & Index_t{1};
    }

    /**
     * @struct KernelElement
     * @brief @p Element with its corners numbered in memory order, for the
     *        transpose kernels of the FEM gradient.
     *
     * The public corner order has the first axis as the lowest bit, but the
     * last axis is the contiguous one in memory. Here corners 2k and 2k + 1
     * are neighbours in memory, and the kernels visit them one after the
     * other; in the public order the transpose is up to 1.4 times slower. Axes
     * and quadrature points keep their numbers.
     */
    template <class Element>
    struct KernelElement {
        static constexpr Dim_t SpatialDim = Element::SpatialDim;
        static constexpr Index_t NbNodes = Element::NbNodes;
        static constexpr Index_t NbQuad = Element::NbQuad;

        struct Table {
            Real values[NbQuad][SpatialDim][NbNodes];
            constexpr const auto & operator[](Index_t q) const {
                return this->values[q];
            }
        };

        static constexpr Table make_table() {
            Table table{};
            for (Index_t n{0}; n < NbNodes; ++n) {
                Index_t node{0};  // the same corner in the public order
                for (Index_t d{0}; d < SpatialDim; ++d) {
                    node |= kernel_node_offset<SpatialDim>(n, d) << d;
                }
                for (Index_t q{0}; q < NbQuad; ++q) {
                    for (Index_t d{0}; d < SpatialDim; ++d) {
                        table.values[q][d][n] = Element::B[q][d][node];
                    }
                }
            }
            return table;
        }

        //! B[q][d][n] in the kernels' corner order
        static constexpr Table B{make_table()};
    };

    /* ----------------------------------------------------------------------
     * Moment quadrature
     *
     * The gradient/stiffness kernels integrate products of shape-function
     * *gradients*, for which the tables above (2^Dim-point Gauss on Q1,
     * one point per simplex on P1) are exact. Integrating a nonlinear
     * pointwise function of the interpolant itself -- e.g. the phase-field
     * double well W(rho) = rho^2 (1-rho)^2, quartic -- needs two things those
     * tables do not carry: the shape-function *values* N[q][n], and a rule of
     * high enough order. A trilinear interpolant raised to the fourth power is
     * degree 4 per axis, so the 2-point rule (exact to degree 3) is not enough
     * and a 3-point rule per axis (exact to degree 5) is.
     *
     * These live in their own tables rather than replacing Wfrac/B: the
     * gradient/stiffness integrands are already exact with the cheaper rules
     * above, and a 3-point-per-axis rule would multiply their quadrature
     * points (and cost) by (3/2)^Dim without changing the result beyond
     * rounding.
     * ------------------------------------------------------------------- */

    //! 3-point Gauss-Legendre rule on the unit interval [0, 1], exact to
    //! polynomial degree 5. Positions 1/2 ∓ sqrt(3/5)/2, weights 5/18, 8/18.
    struct Gauss3Unit {
        static constexpr Index_t NbPts = 3;
        //! sqrt(3/5) / 2 = 0.3872983346207416885179265...
        static constexpr Real Xi[NbPts] = {
            0.5 - 0.38729833462074168851, 0.5,
            0.5 + 0.38729833462074168851};
        static constexpr Real W[NbPts] = {5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0};
    };

    /**
     * @struct MomentQuadrature
     * @brief Shape-function *values* and weights of a rule exact for the
     *        fourth power of the element's interpolant.
     *
     * Specialised per element type. `N[q][n]` is the value of node n's shape
     * function at point q and `Wfrac[q]` its weight as a fraction of the cell
     * volume (Σ_q Wfrac = 1), matching the convention of the gradient tables.
     * The interpolant at q is then `rho_q = Σ_n N[q][n] rho_n` and the integral
     * of any f(rho) over the cell is `h_x h_y [h_z] Σ_q Wfrac[q] f(rho_q)`.
     *
     * For the Q1 elements this is a 3^Dim tensor-product Gauss rule. The
     * simplex (P1) interpolant is piecewise linear across the sub-simplices,
     * so a cell-level smooth rule is *not* exact for it; the P1
     * specialisations (P1MomentQuadrature below) instead place a reference
     * simplex rule on each sub-simplex. (Alternatively, the integral of a
     * linear function's k-th power over a simplex has a closed form, a
     * complete homogeneous symmetric polynomial in the corner values.)
     */
    template <class Element>
    struct MomentQuadrature;

    //! Q1 bilinear quad: 3x3 tensor Gauss (9 points).
    template <>
    struct MomentQuadrature<Q1Quad2D> {
        static constexpr Dim_t SpatialDim = 2;
        static constexpr Index_t NbNodes = 4;
        static constexpr Index_t NbQuad = 9;

        //! Tensor-product index: q = qx + 3 qy, matching the binary node order
        //! (x fastest) used everywhere else.
        static constexpr Real shape(Index_t q, Index_t n) {
            Real v{1.0};
            Index_t r{q};
            for (Dim_t d = 0; d < SpatialDim; ++d) {
                const Real xi{Gauss3Unit::Xi[r % Gauss3Unit::NbPts]};
                v *= fem_node_offset(n, d) ? xi : (1.0 - xi);
                r /= Gauss3Unit::NbPts;
            }
            return v;
        }
        static constexpr Real weight(Index_t q) {
            Real w{1.0};
            Index_t r{q};
            for (Dim_t d = 0; d < SpatialDim; ++d) {
                w *= Gauss3Unit::W[r % Gauss3Unit::NbPts];
                r /= Gauss3Unit::NbPts;
            }
            return w;
        }
    };

    //! Q1 trilinear hexahedron: 3x3x3 tensor Gauss (27 points).
    template <>
    struct MomentQuadrature<Q1Hex3D> {
        static constexpr Dim_t SpatialDim = 3;
        static constexpr Index_t NbNodes = 8;
        static constexpr Index_t NbQuad = 27;

        static constexpr Real shape(Index_t q, Index_t n) {
            Real v{1.0};
            Index_t r{q};
            for (Dim_t d = 0; d < SpatialDim; ++d) {
                const Real xi{Gauss3Unit::Xi[r % Gauss3Unit::NbPts]};
                v *= fem_node_offset(n, d) ? xi : (1.0 - xi);
                r /= Gauss3Unit::NbPts;
            }
            return v;
        }
        static constexpr Real weight(Index_t q) {
            Real w{1.0};
            Index_t r{q};
            for (Dim_t d = 0; d < SpatialDim; ++d) {
                w *= Gauss3Unit::W[r % Gauss3Unit::NbPts];
                r /= Gauss3Unit::NbPts;
            }
            return w;
        }
    };

    //! Reference-simplex moment rule shared by all 2 sub-simplices of P1Tri2D:
    //! 9 Gauss-Jacobi points, barycentric coordinates.
    struct P1Tri2DMomentRef {
        static constexpr Index_t NbPts = 9;
        static constexpr Index_t NbCorners = 3;
        static constexpr Index_t NbSimplices = 2;
        //! Barycentric coordinates of each point.
        static constexpr Real Lambda[NbPts][NbCorners] = {
            {0.80869438567766982, 0.088587959512703873, 0.10271765480962626},
            {0.45570602024364804, 0.088587959512703873, 0.45570602024364804},
            {0.10271765480962625, 0.088587959512703873, 0.80869438567766982},
            {0.52397906772010083, 0.40946686444073471, 0.066554067839164496},
            {0.29526656777963267, 0.40946686444073471, 0.29526656777963267},
            {0.06655406783916451, 0.40946686444073471, 0.52397906772010083},
            {0.18840940595207223, 0.78765946176084722, 0.023931132287080596},
            {0.10617026911957639, 0.78765946176084722, 0.10617026911957639},
            {0.023931132287080548, 0.78765946176084722, 0.18840940595207217},
        };
        //! Weight of each point, as a fraction of the simplex.
        static constexpr Real W[NbPts] = {
            0.1116288409660886, 0.17860614554574167, 0.1116288409660886,
            0.12735617019977019, 0.2037698723196322, 0.12735617019977019,
            0.038792766611919008, 0.062068426579070385, 0.038792766611919008,
        };
        //! Cell-node index of each sub-simplex's corners.
        static constexpr Index_t Nodes[NbSimplices][NbCorners] = {
            {0, 1, 2},
            {1, 2, 3},
        };
        //! Volume of each sub-simplex as a fraction of the cell.
        static constexpr Real Frac[NbSimplices] = {
            0.5, 0.5};
    };

    //! Reference-simplex moment rule shared by all 5 sub-simplices of P1Tet3D:
    //! 27 Gauss-Jacobi points, barycentric coordinates.
    struct P1Tet3DMomentRef {
        static constexpr Index_t NbPts = 27;
        static constexpr Index_t NbCorners = 4;
        static constexpr Index_t NbSimplices = 5;
        //! Barycentric coordinates of each point.
        static constexpr Real Lambda[NbPts][NbCorners] = {
            {0.74966452822169316, 0.072994024073149588, 0.082121567863442366, 0.095219879841714927},
            {0.42244220403170396, 0.072994024073149588, 0.082121567863442366, 0.42244220403170402},
            {0.095219879841714983, 0.072994024073149588, 0.082121567863442366, 0.74966452822169305},
            {0.48573172703711331, 0.072994024073149588, 0.37957823028059062, 0.061696018609146495},
            {0.27371387282312987, 0.072994024073149588, 0.37957823028059062, 0.27371387282312992},
            {0.061696018609146419, 0.072994024073149588, 0.37957823028059062, 0.48573172703711331},
            {0.17465664523839874, 0.072994024073149588, 0.73016502804763195, 0.022184302640819709},
            {0.098420473939609177, 0.072994024073149588, 0.73016502804763195, 0.09842047393960926},
            {0.02218430264081972, 0.072994024073149588, 0.73016502804763195, 0.1746566452383988},
            {0.5280743882734471, 0.34700376603835187, 0.057847603936142598, 0.067074241752058519},
            {0.29757431501275278, 0.34700376603835187, 0.057847603936142598, 0.29757431501275278},
            {0.067074241752058561, 0.34700376603835187, 0.057847603936142598, 0.52807438827344699},
            {0.34215635789596122, 0.34700376603835187, 0.26738032041188448, 0.043459555653802467},
            {0.19280795677488183, 0.34700376603835187, 0.26738032041188448, 0.19280795677488186},
            {0.04345955565380244, 0.34700376603835187, 0.26738032041188448, 0.34215635789596127},
            {0.1230306325296544, 0.34700376603835187, 0.51433866217409208, 0.015626939257901633},
            {0.069328785893777889, 0.34700376603835187, 0.51433866217409208, 0.069328785893778055},
            {0.015626939257901484, 0.34700376603835187, 0.51433866217409208, 0.12303063252965447},
            {0.23856305665049093, 0.70500220988849849, 0.026133252286734812, 0.030301481174275793},
            {0.13443226891238336, 0.70500220988849849, 0.026133252286734812, 0.13443226891238333},
            {0.030301481174275779, 0.70500220988849849, 0.026133252286734812, 0.23856305665049091},
            {0.15457266704211459, 0.70500220988849849, 0.12079182013390249, 0.019633302935484483},
            {0.087102984988799537, 0.70500220988849849, 0.12079182013390249, 0.087102984988799509},
            {0.019633302935484487, 0.70500220988849849, 0.12079182013390249, 0.15457266704211456},
            {0.055580358392082085, 0.70500220988849849, 0.23235780057986466, 0.0070596311395547794},
            {0.031319994765818482, 0.70500220988849849, 0.23235780057986466, 0.031319994765818426},
            {0.0070596311395547673, 0.70500220988849849, 0.23235780057986466, 0.055580358392082072},
        };
        //! Weight of each point, as a fraction of the simplex.
        static constexpr Real W[NbPts] = {
            0.052622849577906312, 0.084196559324650061, 0.052622849577906312,
            0.060036855433056716, 0.096058968692890698, 0.060036855433056716,
            0.01828726254310915, 0.029259620068974621, 0.01828726254310915,
            0.048975904599280064, 0.078361447358848063, 0.048975904599280064,
            0.055876094276822739, 0.089401750842916336, 0.055876094276822739,
            0.017019892173785543, 0.027231827478056855, 0.017019892173785543,
            0.010030086788902218, 0.016048138862243544, 0.010030086788902218,
            0.011443220489890717, 0.018309152783825139, 0.011443220489890717,
            0.0034856118950243142, 0.0055769790320389003, 0.0034856118950243142,
        };
        //! Cell-node index of each sub-simplex's corners.
        static constexpr Index_t Nodes[NbSimplices][NbCorners] = {
            {1, 2, 4, 7},
            {0, 1, 2, 4},
            {1, 2, 3, 7},
            {1, 4, 5, 7},
            {2, 4, 6, 7},
        };
        //! Volume of each sub-simplex as a fraction of the cell.
        static constexpr Real Frac[NbSimplices] = {
            0.33333333333333331, 0.16666666666666666, 0.16666666666666666, 0.16666666666666666, 0.16666666666666666};
    };

    /**
     * @brief Moment quadrature on a P1 cell: the reference rule above, placed
     *        on each sub-simplex.
     *
     * The simplex interpolant is only *piecewise* linear over the cell, so a
     * cell-level smooth rule is not exact for it -- the rule has to live on
     * the sub-simplices. Placing it there leaves the interface identical to
     * the Q1 case: shape(q, n) is still the value of cell-node n's shape
     * function at point q, zero for the nodes of the other sub-simplices, and
     * the kernels need no knowledge of which element they are running on.
     *
     * The points are Gauss-Jacobi rather than Gauss-Legendre. The collapsed
     * (Duffy) map from the cube carries a Jacobian -- (1-u) in 2D,
     * (1-u)^2 (1-v) in 3D -- and folding it into the *weight function* keeps
     * 3 points per axis exact to degree 5 for the quartic integrand. Leaving
     * it in the integrand instead inflates the degree by up to 2, and a
     * 3-point Gauss-Legendre rule is then exact for M2 and M3 but silently
     * wrong for M4. Every weight is positive, as a Gauss rule for a positive
     * weight function must be, so a cell's double-well energy can never come
     * out negative.
     */
    template <class Element, class Ref>
    struct P1MomentQuadrature {
        static constexpr Dim_t SpatialDim = Element::SpatialDim;
        static constexpr Index_t NbNodes = Element::NbNodes;
        static constexpr Index_t NbQuad = Ref::NbPts * Ref::NbSimplices;

        //! Point q is point (q % NbPts) of sub-simplex (q / NbPts).
        static constexpr Real shape(Index_t q, Index_t n) {
            const Index_t s{q / Ref::NbPts};
            const Index_t r{q % Ref::NbPts};
            for (Index_t i = 0; i < Ref::NbCorners; ++i) {
                if (Ref::Nodes[s][i] == n) { return Ref::Lambda[r][i]; }
            }
            return 0.0;  // n is not a corner of this sub-simplex
        }
        static constexpr Real weight(Index_t q) {
            return Ref::W[q % Ref::NbPts] * Ref::Frac[q / Ref::NbPts];
        }
    };

    //! P1 triangles: the reference rule on each of the 2 sub-triangles.
    template <>
    struct MomentQuadrature<P1Tri2D>
        : P1MomentQuadrature<P1Tri2D, P1Tri2DMomentRef> {};

    //! P1 tetrahedra: the reference rule on each of the 5 sub-tetrahedra.
    template <>
    struct MomentQuadrature<P1Tet3D>
        : P1MomentQuadrature<P1Tet3D, P1Tet3DMomentRef> {};


    /* ----------------------------------------------------------------------
     * Cross-check: the moment tables and the gradient tables encode the same
     * sub-simplex decomposition, from two independent sets of numbers. Tie
     * them together at compile time so an edit to one that contradicts the
     * other cannot build.
     * ------------------------------------------------------------------- */

    //! Sub-simplex volume fractions must equal the gradient rule's weights
    //! (one quadrature point per sub-simplex, same order).
    template <class Element, class Ref>
    constexpr bool moment_fracs_match_weights() {
        for (Index_t s = 0; s < Ref::NbSimplices; ++s) {
            const Real d{Ref::Frac[s] - Element::Wfrac[s]};
            if (d > 1e-15 || d < -1e-15) { return false; }
        }
        return true;
    }

    //! A node that is not a corner of sub-simplex s has no shape function
    //! there, so its gradient at quadrature point s must vanish -- which is
    //! what the Nodes table asserts from the other side.
    template <class Element, class Ref>
    constexpr bool moment_nodes_match_gradients() {
        for (Index_t s = 0; s < Ref::NbSimplices; ++s) {
            for (Index_t n = 0; n < Element::NbNodes; ++n) {
                bool corner{false};
                for (Index_t i = 0; i < Ref::NbCorners; ++i) {
                    if (Ref::Nodes[s][i] == n) { corner = true; }
                }
                if (corner) { continue; }
                for (Dim_t d = 0; d < Element::SpatialDim; ++d) {
                    const Real g{Element::B[s][d][n]};
                    if (g > 1e-15 || g < -1e-15) { return false; }
                }
            }
        }
        return true;
    }

    static_assert(moment_fracs_match_weights<P1Tri2D, P1Tri2DMomentRef>(),
                  "P1Tri2D moment volume fractions disagree with Wfrac");
    static_assert(moment_nodes_match_gradients<P1Tri2D, P1Tri2DMomentRef>(),
                  "P1Tri2D moment sub-simplex nodes disagree with B");
    static_assert(moment_fracs_match_weights<P1Tet3D, P1Tet3DMomentRef>(),
                  "P1Tet3D moment volume fractions disagree with Wfrac");
    static_assert(moment_nodes_match_gradients<P1Tet3D, P1Tet3DMomentRef>(),
                  "P1Tet3D moment sub-simplex nodes disagree with B");

    //! Both moment rules must be partitions of the cell: weights summing to 1.
    template <class Q>
    constexpr bool moment_weights_sum_to_one() {
        Real sum{0.0};
        for (Index_t q = 0; q < Q::NbQuad; ++q) { sum += Q::weight(q); }
        const Real d{sum - 1.0};
        return d < 1e-14 && d > -1e-14;
    }
    static_assert(moment_weights_sum_to_one<MomentQuadrature<Q1Quad2D>>());
    static_assert(moment_weights_sum_to_one<MomentQuadrature<Q1Hex3D>>());
    static_assert(moment_weights_sum_to_one<MomentQuadrature<P1Tri2D>>());
    static_assert(moment_weights_sum_to_one<MomentQuadrature<P1Tet3D>>());

}  // namespace muGrid

#endif  // SRC_LIBMUGRID_OPERATORS_FEM_ELEMENT_HH_
