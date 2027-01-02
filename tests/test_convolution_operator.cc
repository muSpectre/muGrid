/**
 * @file   test_convolution_operator.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   09 Dec 2025
 *
 * @brief  Tests for the GenericLinearOperator with GPU support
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

#include "tests.hh"
#include "test_goodies.hh"
#include "field_access.hh"

#include "operators/generic.hh"
#include "operators/laplace.hh"
#include "operators/fem_gradient.hh"
#include "collection/field_collection_global.hh"
#include "field/field_typed.hh"

#include "memory/array.hh"

#include <array>
#include <cmath>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace muGrid {

  /* ---------------------------------------------------------------------- */
  /* Test fixtures for 2D and 3D grids                                      */
  /* ---------------------------------------------------------------------- */

  template <Index_t Dim_>
  struct ConvolutionFixtureBase {
    static constexpr Index_t Dim = Dim_;
    static constexpr Real del_x = 1.0;
    static constexpr Real del_y = 1.0;
    static constexpr Real del_z = 1.0;

    // Simple bilinear (2D) or trilinear (3D) operator
    // 1 input component per pixel, 1 quad point per pixel, Dim output components
    static constexpr Index_t NbInputComponents = 1;
    static constexpr Index_t NbQuadPts = 1;
    static constexpr Index_t NbOutputComponents = Dim;  // gradient has Dim components

    static Shape_t get_offset() {
      Shape_t offset(Dim, 0);
      return offset;
    }

    static Shape_t get_stencil_shape() {
      Shape_t shape(Dim, 2);  // 2^Dim stencil points
      return shape;
    }

    static std::vector<Real> get_coefficients() {
      // Simple finite difference gradient operator
      // Layout: column-major (Fortran order) to match original Eigen matrix
      // rows = NbOutputComponents * NbQuadPts = Dim
      // cols = NbInputComponents * 2^Dim
      const Index_t nb_stencil_pts = static_cast<Index_t>(std::pow(2, Dim));
      const Index_t nb_rows = Dim;
      std::vector<Real> op(nb_rows * nb_stencil_pts, 0.0);

      if (Dim == 2) {
        // 2D gradient using bilinear interpolation
        // Stencil: (0,0), (1,0), (0,1), (1,1)
        // d/dx: [-1, 1, -1, 1] / 2
        // d/dy: [-1, -1, 1, 1] / 2
        // Column-major: op[row + col * nb_rows]
        op[0 + 0*nb_rows] = -0.5; op[0 + 1*nb_rows] = 0.5; op[0 + 2*nb_rows] = -0.5; op[0 + 3*nb_rows] = 0.5;
        op[1 + 0*nb_rows] = -0.5; op[1 + 1*nb_rows] = -0.5; op[1 + 2*nb_rows] = 0.5; op[1 + 3*nb_rows] = 0.5;
      } else if (Dim == 3) {
        // 3D gradient using trilinear interpolation
        // Stencil: (0,0,0), (1,0,0), (0,1,0), (1,1,0), (0,0,1), (1,0,1), (0,1,1), (1,1,1)
        // d/dx: [-1, 1, -1, 1, -1, 1, -1, 1] / 4
        // d/dy: [-1, -1, 1, 1, -1, -1, 1, 1] / 4
        // d/dz: [-1, -1, -1, -1, 1, 1, 1, 1] / 4
        for (Index_t i = 0; i < 8; ++i) {
          op[0 + i*nb_rows] = ((i & 1) ? 0.25 : -0.25);       // x-derivative
          op[1 + i*nb_rows] = ((i & 2) ? 0.25 : -0.25);       // y-derivative
          op[2 + i*nb_rows] = ((i & 4) ? 0.25 : -0.25);       // z-derivative
        }
      }
      return op;
    }
  };

  template <Index_t Dim_>
  constexpr Index_t ConvolutionFixtureBase<Dim_>::Dim;

  /* ---------------------------------------------------------------------- */
  struct Fixture2D : public ConvolutionFixtureBase<twoD> {
    static constexpr Index_t grid_size = 8;
    DynGridIndex nb_grid_pts{grid_size, grid_size};
    DynGridIndex nb_subdomain_grid_pts{grid_size + 2, grid_size + 2};  // +2 for symmetric ghosts
    DynGridIndex subdomain_locations{0, 0};
    DynGridIndex nb_ghosts_left{1, 1};   // needed for transpose (reads at negative offsets)
    DynGridIndex nb_ghosts_right{1, 1};  // needed for apply (reads at positive offsets)

    GenericLinearOperator op{
        get_offset(),
        get_coefficients(),
        get_stencil_shape(),
        NbInputComponents,
        NbQuadPts,
        NbOutputComponents};

    GlobalFieldCollection collection;

    Fixture2D()
        : collection(nb_grid_pts, nb_subdomain_grid_pts, subdomain_locations,
                     {{PixelTag, NbInputComponents}, {"quad", NbQuadPts}},
                     nb_ghosts_left, nb_ghosts_right) {
    }
  };

  /* ---------------------------------------------------------------------- */
  struct Fixture3D : public ConvolutionFixtureBase<threeD> {
    static constexpr Index_t grid_size = 8;
    DynGridIndex nb_grid_pts{grid_size, grid_size, grid_size};
    DynGridIndex nb_subdomain_grid_pts{grid_size + 2, grid_size + 2, grid_size + 2};  // +2 for symmetric ghosts
    DynGridIndex subdomain_locations{0, 0, 0};
    DynGridIndex nb_ghosts_left{1, 1, 1};   // needed for transpose (reads at negative offsets)
    DynGridIndex nb_ghosts_right{1, 1, 1};  // needed for apply (reads at positive offsets)

    GenericLinearOperator op{
        get_offset(),
        get_coefficients(),
        get_stencil_shape(),
        NbInputComponents,
        NbQuadPts,
        NbOutputComponents};

    GlobalFieldCollection collection;

    Fixture3D()
        : collection(nb_grid_pts, nb_subdomain_grid_pts, subdomain_locations,
                     {{PixelTag, NbInputComponents}, {"quad", NbQuadPts}},
                     nb_ghosts_left, nb_ghosts_right) {
    }
  };

  /* ---------------------------------------------------------------------- */
  /* Larger grids for performance testing                                   */
  /* ---------------------------------------------------------------------- */
  struct FixtureLarge2D : public ConvolutionFixtureBase<twoD> {
    static constexpr Index_t grid_size = 128;
    DynGridIndex nb_grid_pts{grid_size, grid_size};
    DynGridIndex nb_subdomain_grid_pts{grid_size + 2, grid_size + 2};  // +2 for symmetric ghosts
    DynGridIndex subdomain_locations{0, 0};
    DynGridIndex nb_ghosts_left{1, 1};   // needed for transpose (reads at negative offsets)
    DynGridIndex nb_ghosts_right{1, 1};  // needed for apply (reads at positive offsets)

    GenericLinearOperator op{
        get_offset(),
        get_coefficients(),
        get_stencil_shape(),
        NbInputComponents,
        NbQuadPts,
        NbOutputComponents};

    GlobalFieldCollection collection;

    FixtureLarge2D()
        : collection(nb_grid_pts, nb_subdomain_grid_pts, subdomain_locations,
                     {{PixelTag, NbInputComponents}, {"quad", NbQuadPts}},
                     nb_ghosts_left, nb_ghosts_right) {
    }
  };

  struct FixtureLarge3D : public ConvolutionFixtureBase<threeD> {
    static constexpr Index_t grid_size = 32;
    DynGridIndex nb_grid_pts{grid_size, grid_size, grid_size};
    DynGridIndex nb_subdomain_grid_pts{grid_size + 2, grid_size + 2, grid_size + 2};  // +2 for symmetric ghosts
    DynGridIndex subdomain_locations{0, 0, 0};
    DynGridIndex nb_ghosts_left{1, 1, 1};   // needed for transpose (reads at negative offsets)
    DynGridIndex nb_ghosts_right{1, 1, 1};  // needed for apply (reads at positive offsets)

    GenericLinearOperator op{
        get_offset(),
        get_coefficients(),
        get_stencil_shape(),
        NbInputComponents,
        NbQuadPts,
        NbOutputComponents};

    GlobalFieldCollection collection;

    FixtureLarge3D()
        : collection(nb_grid_pts, nb_subdomain_grid_pts, subdomain_locations,
                     {{PixelTag, NbInputComponents}, {"quad", NbQuadPts}},
                     nb_ghosts_left, nb_ghosts_right) {
    }
  };

  using ConvolutionFixtures = std::tuple<Fixture2D, Fixture3D>;
  using LargeConvolutionFixtures = std::tuple<FixtureLarge2D, FixtureLarge3D>;

  /* ---------------------------------------------------------------------- */
  /* Fixture with 2 quad points per pixel for testing weights                */
  /* ---------------------------------------------------------------------- */

  // A local (single-pixel stencil) operator with 2 quad points and 1 output
  // component, so the weights vector is non-trivial.
  // Coefficients layout: [nb_output=1, nb_quad=2, nb_input=1, nb_stencil=1]
  //   both quad points just copy from the local nodal value (coeff = 1).
  struct WeightsFixture2D {
    static constexpr Index_t Dim = twoD;
    static constexpr Index_t grid_size = 6;
    static constexpr Index_t NbQuadPts = 2;
    static constexpr Index_t NbInputComponents = 1;
    static constexpr Index_t NbOutputComponents = 1;

    DynGridIndex nb_grid_pts{grid_size, grid_size};
    DynGridIndex nb_subdomain_grid_pts{grid_size + 2, grid_size + 2};
    DynGridIndex subdomain_locations{0, 0};
    DynGridIndex nb_ghosts_left{1, 1};
    DynGridIndex nb_ghosts_right{1, 1};

    GenericLinearOperator op{
        {0, 0},                              // offset: local stencil
        std::array<Real, 2>{1.0, 1.0},       // coefficients: both quad pts read the central node
        {1, 1},                              // stencil_shape: 1x1
        NbInputComponents,
        NbQuadPts,
        NbOutputComponents};

    GlobalFieldCollection collection;

    WeightsFixture2D()
        : collection(nb_grid_pts, nb_subdomain_grid_pts, subdomain_locations,
                     {{PixelTag, NbInputComponents}, {"quad", NbQuadPts}},
                     nb_ghosts_left, nb_ghosts_right) {}
  };

  /* ---------------------------------------------------------------------- */
  TEST_SUITE_BEGIN("convolution_operator");
  namespace convolution_operator {

  /* ---------------------------------------------------------------------- */
  /* Basic construction and accessor tests                                   */
  /* ---------------------------------------------------------------------- */

  TEST_CASE_FIXTURE_TEMPLATE(Fix, ConvolutionFixtures, "constructor_test") {
    CHECK_EQ(Fix::op.get_spatial_dim(), Fix::Dim);
    CHECK_EQ(Fix::op.get_nb_quad_pts(), Fix::NbQuadPts);
    CHECK_EQ(Fix::op.get_nb_input_components(), Fix::NbInputComponents);
    CHECK_EQ(Fix::op.get_nb_output_components(), Fix::NbOutputComponents);

    auto & coefficients = Fix::op.get_coefficients();
    const Index_t expected_size = Fix::NbOutputComponents * Fix::NbQuadPts *
                                  Fix::NbInputComponents *
                                  static_cast<Index_t>(std::pow(2, Fix::Dim));
    CHECK_EQ(coefficients.size(), expected_size);
  }

  /* ---------------------------------------------------------------------- */
  /* Operators report their ghost requirements                               */
  /* ---------------------------------------------------------------------- */

  TEST_CASE_FIXTURE_TEMPLATE(Fix, ConvolutionFixtures, "ghost_requirement_test") {
    // Fixture stencil: offset 0, shape 2 in every direction
    const auto apply_req{Fix::op.get_apply_ghost_requirement()};
    const auto transpose_req{Fix::op.get_transpose_ghost_requirement()};
    const auto union_req{Fix::op.get_ghost_requirement()};
    for (Index_t direction{0}; direction < Fix::Dim; ++direction) {
      CHECK_EQ(apply_req.left[direction], 0);
      CHECK_EQ(apply_req.right[direction], 1);
      // gather-style transpose mirrors the apply requirement
      CHECK_EQ(transpose_req.left[direction], 1);
      CHECK_EQ(transpose_req.right[direction], 0);
      CHECK_EQ(union_req.left[direction], 1);
      CHECK_EQ(union_req.right[direction], 1);
    }
  }

  TEST_CASE("hardcoded_ghost_requirement_test") {
    const LaplaceOperator2D laplace{1.0};
    const auto laplace_req{laplace.get_ghost_requirement()};
    CHECK_EQ(laplace_req.left[0], 1);
    CHECK_EQ(laplace_req.left[1], 1);
    CHECK_EQ(laplace_req.right[0], 1);
    CHECK_EQ(laplace_req.right[1], 1);

    // The FEM gradient's apply reads one right ghost layer, its gathering
    // transpose one left ghost layer, so the union is two-sided
    const FEMGradientOperator2D fem{{1.0, 1.0}};
    const auto fem_transpose_req{fem.get_transpose_ghost_requirement()};
    CHECK_EQ(fem_transpose_req.left[0], 1);
    CHECK_EQ(fem_transpose_req.right[0], 0);
    const auto fem_req{fem.get_ghost_requirement()};
    CHECK_EQ(fem_req.left[0], 1);
    CHECK_EQ(fem_req.left[1], 1);
    CHECK_EQ(fem_req.right[0], 1);
    CHECK_EQ(fem_req.right[1], 1);

    // Elementwise maximum combines requirements of several operators
    const auto combined{
        GhostRequirement::max(laplace_req, fem_req)};
    CHECK_EQ(combined.left[0], 1);
    CHECK_EQ(combined.right[0], 1);

    // Combining requirements of different dimensions is an error
    const GhostRequirement req_3d{Shape_t{1, 1, 1}, Shape_t{1, 1, 1}};
    CHECK_THROWS_AS(GhostRequirement::max(laplace_req, req_3d),
                    RuntimeError);
  }

  /* ---------------------------------------------------------------------- */
  /* Test apply operation correctness                                        */
  /* ---------------------------------------------------------------------- */

  TEST_CASE_FIXTURE_TEMPLATE(Fix, ConvolutionFixtures, "apply_constant_field") {
    // For a constant field, the gradient should be zero
    auto & nodal = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("nodal", 1, PixelTag));
    auto & quad = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("quad", Fix::Dim, "quad"));

    // Set constant value everywhere (including ghosts)
    nodal.eigen_vec().setConstant(42.0);

    // Apply gradient
    Fix::op.apply(nodal, quad);

    // Check gradient is zero (within tolerance)
    Real max_error = quad.eigen_vec().cwiseAbs().maxCoeff();
    CHECK_LE(max_error, tol);
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE_FIXTURE_TEMPLATE(Fix, ConvolutionFixtures, "apply_linear_field") {
    // For a linear field, the gradient should be constant
    auto & nodal = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("nodal_linear", 1, PixelTag));
    auto & quad = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("quad_linear", Fix::Dim, "quad"));

    // Fill with linear function: f(x,y) = ax + by (+ cz for 3D)
    const Real a = 1.5, b = 2.3, c = 3.1;

    // Use raw data access to set values, matching how the sparse operator indexes
    Real* nodal_data = nodal.data();
    const auto& pixels = Fix::collection.get_pixels_with_ghosts();
    for (auto && [id, ccoord] : pixels.enumerate()) {
      Real val = a * ccoord[0] + b * ccoord[1];
      if (Fix::Dim == 3) {
        val += c * ccoord[2];
      }
      nodal_data[id] = val;
    }

    // Apply gradient
    Fix::op.apply(nodal, quad);

    // Debug: check if any non-zero values were written
    Real max_grad = quad.eigen_vec().cwiseAbs().maxCoeff();
    INFO("Max gradient magnitude: ", max_grad);
    CHECK_GT(max_grad, 0.0);  // Should have non-zero gradient

    // Check gradient is [a, b] (or [a, b, c] for 3D) at interior points
    const Index_t start_idx = Fix::collection.get_pixels_index_diff();

    // Pixel strides (row width including ghosts)
    const auto& subdomain_pts = Fix::collection.get_nb_subdomain_grid_pts_with_ghosts();
    const Index_t stride_y = subdomain_pts[0];
    const Index_t stride_z =
        (Fix::Dim == 3) ? subdomain_pts[0] * subdomain_pts[1] : 1;

    // Direct loop matching the kernel's iteration pattern
    const Index_t nx = Fix::nb_grid_pts[0];
    const Index_t ny = Fix::nb_grid_pts[1];
    const Index_t nz = (Fix::Dim == 3) ? Fix::nb_grid_pts[2] : 1;

    for (Index_t z = 0; z < nz; ++z) {
      for (Index_t y = 0; y < ny; ++y) {
        for (Index_t x = 0; x < nx; ++x) {
          const Index_t pixel = start_idx + z * stride_z + y * stride_y + x;
          Real grad[3]{0, 0, 0};
          for (Index_t d = 0; d < Fix::Dim; ++d) {
            grad[d] = testGoodies::entry(quad, d, 0, pixel);
          }

          Real err_x = std::abs(grad[0] - a);
          Real err_y = std::abs(grad[1] - b);
          CHECK_LE(err_x, tol);
          CHECK_LE(err_y, tol);
          if (Fix::Dim == 3) {
            Real err_z = std::abs(grad[2] - c);
            CHECK_LE(err_z, tol);
          }
        }
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  /* Test transpose operator (adjoint property)                              */
  /* ---------------------------------------------------------------------- */

  TEST_CASE_FIXTURE_TEMPLATE(Fix, ConvolutionFixtures, "transpose_adjoint_property") {
    // Test that <Bu, v> = <u, B^T v> for random u, v
    // NOTE: Ghost pixels must be zero for the adjoint property to hold exactly,
    // because Apply reads from right ghosts while Transpose reads from left ghosts.
    auto & u = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("u", 1, PixelTag));
    auto & v = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("v", Fix::Dim, "quad"));
    auto & Bu = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("Bu", Fix::Dim, "quad"));
    auto & BTv = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("BTv", 1, PixelTag));

    // Initialize all to zero first (including ghosts)
    u.set_zero();
    v.set_zero();

    // Then set random values only for interior pixels
    std::mt19937 gen(42);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);

    // Set u (nodal field) interior values
    Real* u_data = u.data();
    const Index_t u_start = Fix::collection.get_pixels_index_diff();
    const Index_t u_elems_per_pixel = 1;  // 1 component, 1 nodal pt
    const auto& subdomain = Fix::collection.get_nb_subdomain_grid_pts_with_ghosts();
    const Index_t u_stride_x = u_elems_per_pixel;
    const Index_t u_stride_y = subdomain[0] * u_elems_per_pixel;
    const Index_t u_stride_z = (Fix::Dim == 3) ? subdomain[0] * subdomain[1] * u_elems_per_pixel : 1;

    const Index_t nx = Fix::nb_grid_pts[0];
    const Index_t ny = Fix::nb_grid_pts[1];
    const Index_t nz = (Fix::Dim == 3) ? Fix::nb_grid_pts[2] : 1;

    for (Index_t z = 0; z < nz; ++z) {
      for (Index_t y = 0; y < ny; ++y) {
        for (Index_t x = 0; x < nx; ++x) {
          Index_t idx = u_start * u_elems_per_pixel + z * u_stride_z + y * u_stride_y + x * u_stride_x;
          u_data[idx] = dist(gen);
        }
      }
    }

    // Set v (quad field) interior values
    Real* v_data = v.data();
    const Index_t v_elems_per_pixel = Fix::Dim;  // Dim components, 1 quad pt
    const Index_t v_stride_x = v_elems_per_pixel;
    const Index_t v_stride_y = subdomain[0] * v_elems_per_pixel;
    const Index_t v_stride_z = (Fix::Dim == 3) ? subdomain[0] * subdomain[1] * v_elems_per_pixel : 1;

    for (Index_t z = 0; z < nz; ++z) {
      for (Index_t y = 0; y < ny; ++y) {
        for (Index_t x = 0; x < nx; ++x) {
          Index_t idx = u_start * v_elems_per_pixel + z * v_stride_z + y * v_stride_y + x * v_stride_x;
          for (Index_t c = 0; c < Fix::Dim; ++c) {
            v_data[idx + c] = dist(gen);
          }
        }
      }
    }

    // Compute Bu and B^T v
    Fix::op.apply(u, Bu);
    Fix::op.transpose(v, BTv);

    // Check <Bu, v> = <u, B^T v>
    Real Bu_dot_v = Bu.eigen_vec().dot(v.eigen_vec());
    Real u_dot_BTv = u.eigen_vec().dot(BTv.eigen_vec());

    Real error = testGoodies::rel_error(Bu_dot_v, u_dot_BTv);
    CHECK_LE(error, tol);
  }

  /* ---------------------------------------------------------------------- */
  /* Test apply_increment and transpose_increment                            */
  /* ---------------------------------------------------------------------- */

  TEST_CASE_FIXTURE_TEMPLATE(Fix, ConvolutionFixtures, "apply_increment_test") {
    auto & nodal = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("nodal_inc", 1, PixelTag));
    auto & quad = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("quad_inc", Fix::Dim, "quad"));
    auto & quad_ref = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("quad_ref", Fix::Dim, "quad"));

    // Set random values
    std::mt19937 gen(123);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);
    for (Index_t i = 0; i < nodal.eigen_vec().size(); ++i) {
      nodal.eigen_vec()(i) = dist(gen);
    }

    // Compute reference: quad_ref = 2.5 * B * nodal
    quad_ref.set_zero();
    Fix::op.apply(nodal, quad_ref);
    quad_ref.eigen_vec() *= 2.5;

    // Compute using apply_increment: quad = 0 + 2.5 * B * nodal
    quad.set_zero();
    Fix::op.apply_increment(nodal, 2.5, quad);

    // Check they match
    Real error = testGoodies::rel_error(quad.eigen_vec(), quad_ref.eigen_vec());
    CHECK_LE(error, tol);

    // Test accumulation: quad += 1.0 * B * nodal
    Fix::op.apply_increment(nodal, 1.0, quad);

    // Should now be 3.5 * B * nodal
    quad_ref.eigen_vec() *= (3.5 / 2.5);

    error = testGoodies::rel_error(quad.eigen_vec(), quad_ref.eigen_vec());
    CHECK_LE(error, tol);
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE_FIXTURE_TEMPLATE(Fix, ConvolutionFixtures, "transpose_increment_test") {
    auto & nodal = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("nodal_tinc", 1, PixelTag));
    auto & nodal_ref = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("nodal_ref", 1, PixelTag));
    auto & quad = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("quad_tinc", Fix::Dim, "quad"));

    // Set random values
    std::mt19937 gen(456);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);
    for (Index_t i = 0; i < quad.eigen_vec().size(); ++i) {
      quad.eigen_vec()(i) = dist(gen);
    }

    // Compute reference: nodal_ref = 1.7 * B^T * quad
    nodal_ref.set_zero();
    Fix::op.transpose(quad, nodal_ref);
    nodal_ref.eigen_vec() *= 1.7;

    // Compute using transpose_increment
    nodal.set_zero();
    Fix::op.transpose_increment(quad, 1.7, nodal);

    // Check they match
    Real error = testGoodies::rel_error(nodal.eigen_vec(), nodal_ref.eigen_vec());
    CHECK_LE(error, tol);
  }

  /* ---------------------------------------------------------------------- */
  /* Test sparse operator caching                                            */
  /* ---------------------------------------------------------------------- */

  TEST_CASE_FIXTURE_TEMPLATE(Fix, ConvolutionFixtures, "cache_consistency") {
    auto & nodal = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("nodal_cache", 1, PixelTag));
    auto & quad1 = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("quad_cache1", Fix::Dim, "quad"));
    auto & quad2 = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("quad_cache2", Fix::Dim, "quad"));

    // Set random values
    std::mt19937 gen(789);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);
    for (Index_t i = 0; i < nodal.eigen_vec().size(); ++i) {
      nodal.eigen_vec()(i) = dist(gen);
    }

    // Apply twice (second should use cached operator)
    Fix::op.apply(nodal, quad1);
    Fix::op.apply(nodal, quad2);

    // Results should be identical
    Real error = testGoodies::rel_error(quad1.eigen_vec(), quad2.eigen_vec());
    CHECK_EQ(error, 0.0);

    // Clear cache and apply again
    Fix::op.clear_cache();
    Fix::op.apply(nodal, quad2);

    // Results should still match
    error = testGoodies::rel_error(quad1.eigen_vec(), quad2.eigen_vec());
    CHECK_EQ(error, 0.0);
  }

  /* ---------------------------------------------------------------------- */
  /* Test multi-component fields                                             */
  /* ---------------------------------------------------------------------- */

  TEST_CASE_FIXTURE_TEMPLATE(Fix, ConvolutionFixtures, "multi_component_field") {
    // Test adjoint property with multi-component fields
    // NOTE: Ghost pixels must be zero for the adjoint property to hold exactly.
    const Index_t nb_components = 3;
    auto & nodal = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("nodal_multi", nb_components, PixelTag));
    auto & quad = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("quad_multi",
                                            nb_components * Fix::Dim, "quad"));

    // Initialize all to zero first (including ghosts)
    nodal.set_zero();

    // Set random values only for interior pixels
    std::mt19937 gen(999);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);

    const Index_t start_idx = Fix::collection.get_pixels_index_diff();
    const auto& subdomain = Fix::collection.get_nb_subdomain_grid_pts_with_ghosts();
    // Pixel strides (row width including ghosts)
    const Index_t stride_y = subdomain[0];
    const Index_t stride_z = (Fix::Dim == 3) ? subdomain[0] * subdomain[1] : 1;

    const Index_t nx = Fix::nb_grid_pts[0];
    const Index_t ny = Fix::nb_grid_pts[1];
    const Index_t nz = (Fix::Dim == 3) ? Fix::nb_grid_pts[2] : 1;

    for (Index_t z = 0; z < nz; ++z) {
      for (Index_t y = 0; y < ny; ++y) {
        for (Index_t x = 0; x < nx; ++x) {
          const Index_t pixel = start_idx + z * stride_z + y * stride_y + x;
          for (Index_t c = 0; c < nb_components; ++c) {
            testGoodies::entry(nodal, c, 0, pixel) = dist(gen);
          }
        }
      }
    }

    // Apply gradient
    Fix::op.apply(nodal, quad);

    // Check adjoint property
    auto & nodal2 = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("nodal_multi2", nb_components, PixelTag));
    auto & quad2 = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("quad_multi2",
                                            nb_components * Fix::Dim, "quad"));

    // Initialize quad2 with zeros, then set interior values
    quad2.set_zero();
    const Index_t quad_elems = nb_components * Fix::Dim;  // components per pixel

    for (Index_t z = 0; z < nz; ++z) {
      for (Index_t y = 0; y < ny; ++y) {
        for (Index_t x = 0; x < nx; ++x) {
          const Index_t pixel = start_idx + z * stride_z + y * stride_y + x;
          for (Index_t c = 0; c < quad_elems; ++c) {
            testGoodies::entry(quad2, c, 0, pixel) = dist(gen);
          }
        }
      }
    }

    Fix::op.transpose(quad2, nodal2);

    Real Bu_dot_v = quad.eigen_vec().dot(quad2.eigen_vec());
    Real u_dot_BTv = nodal.eigen_vec().dot(nodal2.eigen_vec());

    Real error = testGoodies::rel_error(Bu_dot_v, u_dot_BTv);
    CHECK_LE(error, tol);
  }

  /* ---------------------------------------------------------------------- */
  /* Tests for transpose with weights using WeightsFixture2D                 */
  /* ---------------------------------------------------------------------- */
  // WeightsFixture2D has NbQuadPts=2, NbOutputComponents=1, local stencil.
  // Both quad points read the same nodal node with coefficient 1.0, so:
  //   apply:      quad[p][0] = nodal[p],  quad[p][1] = nodal[p]
  //   transpose:  nodal[p] = w0*quad[p][0] + w1*quad[p][1]

  TEST_CASE_FIXTURE(WeightsFixture2D, "transpose_weights_zero") {
    // Zero weights → result must be all zeros
    auto & nodal = dynamic_cast<RealField &>(
        collection.register_real_field("nodal", NbInputComponents, PixelTag));
    auto & quad = dynamic_cast<RealField &>(
        collection.register_real_field("quad", NbOutputComponents, "quad"));

    quad.eigen_vec().setRandom();
    op.transpose(quad, nodal, {0.0, 0.0});

    Real max_abs = nodal.eigen_vec().cwiseAbs().maxCoeff();
    CHECK_LE(max_abs, tol);
  }

  TEST_CASE_FIXTURE(WeightsFixture2D, "transpose_weights_unit") {
    // Unit weights {1, 1} must produce the same result as the unweighted call
    auto & nodal_no_w = dynamic_cast<RealField &>(
        collection.register_real_field("nodal_no_w", NbInputComponents, PixelTag));
    auto & nodal_unit = dynamic_cast<RealField &>(
        collection.register_real_field("nodal_unit", NbInputComponents, PixelTag));
    auto & quad = dynamic_cast<RealField &>(
        collection.register_real_field("quad", NbOutputComponents, "quad"));

    quad.eigen_vec().setRandom();
    op.transpose(quad, nodal_no_w);
    op.transpose(quad, nodal_unit, {1.0, 1.0});

    Real error = testGoodies::rel_error(nodal_no_w.eigen_vec(), nodal_unit.eigen_vec());
    CHECK_LE(error, tol);
  }

  TEST_CASE_FIXTURE(WeightsFixture2D, "transpose_weights_uniform_scale") {
    // Uniform weights {w, w} must scale the unweighted result by w
    const Real w = 3.7;
    auto & nodal_no_w = dynamic_cast<RealField &>(
        collection.register_real_field("nodal_no_w", NbInputComponents, PixelTag));
    auto & nodal_w = dynamic_cast<RealField &>(
        collection.register_real_field("nodal_w", NbInputComponents, PixelTag));
    auto & quad = dynamic_cast<RealField &>(
        collection.register_real_field("quad", NbOutputComponents, "quad"));

    quad.eigen_vec().setRandom();
    op.transpose(quad, nodal_no_w);
    op.transpose(quad, nodal_w, {w, w});

    Eigen::VectorXd expected = w * nodal_no_w.eigen_vec();
    Real error = testGoodies::rel_error(nodal_w.eigen_vec(), expected);
    CHECK_LE(error, tol);
  }

  TEST_CASE_FIXTURE(WeightsFixture2D, "transpose_weights_linearity") {
    // By linearity: B^T_{w0,w1} q  ==  w0 * B^T_{1,0} q  +  w1 * B^T_{0,1} q
    // This verifies that w0 and w1 are applied to the correct quad sub-points.
    const Real w0 = 2.0, w1 = 5.0;
    auto & nodal_w = dynamic_cast<RealField &>(
        collection.register_real_field("nodal_w", NbInputComponents, PixelTag));
    auto & nodal_q0 = dynamic_cast<RealField &>(
        collection.register_real_field("nodal_q0", NbInputComponents, PixelTag));
    auto & nodal_q1 = dynamic_cast<RealField &>(
        collection.register_real_field("nodal_q1", NbInputComponents, PixelTag));
    auto & quad = dynamic_cast<RealField &>(
        collection.register_real_field("quad", NbOutputComponents, "quad"));

    quad.eigen_vec().setRandom();

    op.transpose(quad, nodal_w,  {w0, w1});   // combined weights
    op.transpose(quad, nodal_q0, {1.0, 0.0}); // only quad pt 0
    op.transpose(quad, nodal_q1, {0.0, 1.0}); // only quad pt 1

    // Expected: w0 * nodal_q0 + w1 * nodal_q1
    Eigen::VectorXd expected = w0 * nodal_q0.eigen_vec() + w1 * nodal_q1.eigen_vec();
    Real error = testGoodies::rel_error(nodal_w.eigen_vec(), expected);
    CHECK_LE(error, tol);
  }

  /* ---------------------------------------------------------------------- */
  /* Tests for SparseOperatorSoA structure                                   */
  /* ---------------------------------------------------------------------- */

  TEST_CASE("sparse_operator_soa_construction") {
    const Index_t size = 100;
    SparseOperatorSoA<HostSpace> sparse_op(size);

    CHECK_EQ(sparse_op.size, size);
    CHECK_EQ(sparse_op.quad_indices.size(), static_cast<size_t>(size));
    CHECK_EQ(sparse_op.nodal_indices.size(), static_cast<size_t>(size));
    CHECK_EQ(sparse_op.values.size(), static_cast<size_t>(size));
    CHECK(!sparse_op.empty());
  }

  TEST_CASE("sparse_operator_soa_empty") {
    SparseOperatorSoA<HostSpace> sparse_op;

    CHECK_EQ(sparse_op.size, 0);
    CHECK(sparse_op.empty());
  }

  /* ---------------------------------------------------------------------- */
  /* Tests for GridTraversalParams                                           */
  /* ---------------------------------------------------------------------- */

  TEST_CASE_FIXTURE_TEMPLATE(Fix, ConvolutionFixtures, "grid_traversal_params") {
    auto & nodal = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("nodal_params", 1, PixelTag));
    auto & quad = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("quad_params", Fix::Dim, "quad"));

    // Just verify apply works (internally tests compute_traversal_params)
    nodal.eigen_vec().setRandom();
    Fix::op.apply(nodal, quad);

    // No crash = success for this basic test
    CHECK(true);
  }

  /* ---------------------------------------------------------------------- */
  /* Tests for deep_copy_sparse_operator                                     */
  /* ---------------------------------------------------------------------- */

  TEST_CASE("sparse_operator_deep_copy") {
    const Index_t size = 50;
    SparseOperatorSoA<HostSpace> src(size);

    // Fill with test data
    for (Index_t i = 0; i < size; ++i) {
      src.quad_indices[i] = i;
      src.nodal_indices[i] = size - i;
      src.values[i] = static_cast<Real>(i) * 0.1;
    }

    // Deep copy (same space - should still work)
    auto dst = deep_copy_sparse_operator<HostSpace, HostSpace>(src);

    CHECK_EQ(dst.size, size);

    // Verify data was copied correctly
    for (Index_t i = 0; i < size; ++i) {
      CHECK_EQ(dst.quad_indices[i], src.quad_indices[i]);
      CHECK_EQ(dst.nodal_indices[i], src.nodal_indices[i]);
      CHECK_EQ(dst.values[i], src.values[i]);
    }
  }

  /* ---------------------------------------------------------------------- */
  /* Tests for pad_shape_to_3d helper                                        */
  /* ---------------------------------------------------------------------- */

  TEST_CASE("pad_shape_to_3d_test") {
    // 1D shape
    Shape_t shape1d{5};
    auto padded1d = pad_shape_to_3d(shape1d);
    CHECK_EQ(padded1d.size(), 3u);
    CHECK_EQ(padded1d[0], 5);
    CHECK_EQ(padded1d[1], 1);
    CHECK_EQ(padded1d[2], 1);

    // 2D shape
    Shape_t shape2d{5, 7};
    auto padded2d = pad_shape_to_3d(shape2d);
    CHECK_EQ(padded2d.size(), 3u);
    CHECK_EQ(padded2d[0], 5);
    CHECK_EQ(padded2d[1], 7);
    CHECK_EQ(padded2d[2], 1);

    // 3D shape (no padding needed)
    Shape_t shape3d{5, 7, 9};
    auto padded3d = pad_shape_to_3d(shape3d);
    CHECK_EQ(padded3d.size(), 3u);
    CHECK_EQ(padded3d[0], 5);
    CHECK_EQ(padded3d[1], 7);
    CHECK_EQ(padded3d[2], 9);

    // Custom fill value
    auto padded_custom = pad_shape_to_3d(shape1d, 42);
    CHECK_EQ(padded_custom[1], 42);
    CHECK_EQ(padded_custom[2], 42);
  }

  /* ---------------------------------------------------------------------- */
  /* Performance/stress tests with larger grids                              */
  /* ---------------------------------------------------------------------- */

  TEST_CASE_FIXTURE_TEMPLATE(Fix, LargeConvolutionFixtures, "large_grid_apply") {
    auto & nodal = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("nodal_large", 1, PixelTag));
    auto & quad = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("quad_large", Fix::Dim, "quad"));

    // Set random values
    std::mt19937 gen(12345);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);
    for (Index_t i = 0; i < nodal.eigen_vec().size(); ++i) {
      nodal.eigen_vec()(i) = dist(gen);
    }

    // Multiple iterations to stress test
    for (int iter = 0; iter < 5; ++iter) {
      Fix::op.apply(nodal, quad);
    }

    // Basic sanity check - gradient shouldn't be all zeros for random input
    Real norm = quad.eigen_vec().norm();
    CHECK_GT(norm, 0.0);
  }

  TEST_CASE_FIXTURE_TEMPLATE(Fix, LargeConvolutionFixtures, "large_grid_transpose") {
    auto & nodal = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("nodal_large_t", 1, PixelTag));
    auto & quad = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("quad_large_t", Fix::Dim, "quad"));

    // Set random values in quad field
    std::mt19937 gen(54321);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);
    for (Index_t i = 0; i < quad.eigen_vec().size(); ++i) {
      quad.eigen_vec()(i) = dist(gen);
    }

    // Multiple iterations
    for (int iter = 0; iter < 5; ++iter) {
      Fix::op.transpose(quad, nodal);
    }

    // Basic sanity check
    Real norm = nodal.eigen_vec().norm();
    CHECK_GT(norm, 0.0);
  }

  /* ---------------------------------------------------------------------- */
  /* GPU-specific tests (only run when GPU backend is available)             */
  /* ---------------------------------------------------------------------- */

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)

  TEST_CASE("device_sparse_operator_copy") {
    // Create host sparse operator
    const Index_t size = 100;
    SparseOperatorSoA<HostSpace> host_op(size);

    // Fill with test data (including quad_pt_indices added for weights support)
    for (Index_t i = 0; i < size; ++i) {
      host_op.quad_indices[i] = i * 2;
      host_op.nodal_indices[i] = i * 3;
      host_op.values[i] = static_cast<Real>(i) * 0.5;
      host_op.quad_pt_indices[i] = i % 4;  // quad point index (0..3 cycling)
    }

    // Copy to device
    auto device_op = deep_copy_sparse_operator<DefaultDeviceSpace, HostSpace>(host_op);

    CHECK_EQ(device_op.size, size);

    // Copy back to host for verification
    auto host_copy = deep_copy_sparse_operator<HostSpace, DefaultDeviceSpace>(device_op);

    // Verify all arrays round-tripped correctly (including quad_pt_indices)
    for (Index_t i = 0; i < size; ++i) {
      CHECK_EQ(host_copy.quad_indices[i], host_op.quad_indices[i]);
      CHECK_EQ(host_copy.nodal_indices[i], host_op.nodal_indices[i]);
      CHECK_EQ(host_copy.values[i], host_op.values[i]);
      CHECK_EQ(host_copy.quad_pt_indices[i], host_op.quad_pt_indices[i]);
    }
  }

  TEST_CASE_FIXTURE(WeightsFixture2D, "device_transpose_weights_linearity") {
    // Mirror of transpose_weights_linearity for GPU-enabled builds.
    // These tests use HostSpace fields; they verify correctness when compiled
    // with GPU support (the CPU kernel path is exercised).  Full device-field
    // tests require GPU hardware and a separate test harness.
    const Real w0 = 2.0, w1 = 5.0;
    auto & nodal_w = dynamic_cast<RealField &>(
        collection.register_real_field("nodal_w", NbInputComponents, PixelTag));
    auto & nodal_q0 = dynamic_cast<RealField &>(
        collection.register_real_field("nodal_q0", NbInputComponents, PixelTag));
    auto & nodal_q1 = dynamic_cast<RealField &>(
        collection.register_real_field("nodal_q1", NbInputComponents, PixelTag));
    auto & quad = dynamic_cast<RealField &>(
        collection.register_real_field("quad", NbOutputComponents, "quad"));

    quad.eigen_vec().setRandom();

    op.transpose(quad, nodal_w,  {w0, w1});
    op.transpose(quad, nodal_q0, {1.0, 0.0});
    op.transpose(quad, nodal_q1, {0.0, 1.0});

    Eigen::VectorXd expected = w0 * nodal_q0.eigen_vec() + w1 * nodal_q1.eigen_vec();
    Real error = testGoodies::rel_error(nodal_w.eigen_vec(), expected);
    CHECK_LE(error, tol);
  }

  TEST_CASE_FIXTURE_TEMPLATE(Fix, ConvolutionFixtures, "device_apply_consistency") {
    // This test verifies that CPU apply produces consistent results
    // (GPU kernel tests would require access to private methods)
    auto & nodal = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("nodal_gpu", 1, PixelTag));
    auto & quad1 = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("quad_gpu1", Fix::Dim, "quad"));
    auto & quad2 = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("quad_gpu2", Fix::Dim, "quad"));

    // Set random values
    std::mt19937 gen(11111);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);
    for (Index_t i = 0; i < nodal.eigen_vec().size(); ++i) {
      nodal.eigen_vec()(i) = dist(gen);
    }

    // Compute twice - should give identical results
    Fix::op.apply(nodal, quad1);
    Fix::op.apply(nodal, quad2);

    // Results should be identical
    Real error = testGoodies::rel_error(quad1.eigen_vec(), quad2.eigen_vec());
    CHECK_EQ(error, 0.0);
  }

  TEST_CASE_FIXTURE_TEMPLATE(Fix, ConvolutionFixtures, "device_transpose_consistency") {
    // Verify transpose produces consistent results
    auto & nodal1 = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("nodal_gpu_t1", 1, PixelTag));
    auto & nodal2 = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("nodal_gpu_t2", 1, PixelTag));
    auto & quad = dynamic_cast<RealField &>(
        Fix::collection.register_real_field("quad_gpu_t", Fix::Dim, "quad"));

    // Set random values in quad field
    std::mt19937 gen(22222);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);
    for (Index_t i = 0; i < quad.eigen_vec().size(); ++i) {
      quad.eigen_vec()(i) = dist(gen);
    }

    // Compute twice
    Fix::op.transpose(quad, nodal1);
    Fix::op.transpose(quad, nodal2);

    // Results should be identical
    Real error = testGoodies::rel_error(nodal1.eigen_vec(), nodal2.eigen_vec());
    CHECK_EQ(error, 0.0);
  }

#endif  // MUGRID_ENABLE_CUDA || MUGRID_ENABLE_HIP

  /* ---------------------------------------------------------------------- */
  /* Test that verifies memory spaces are configured correctly               */
  /* ---------------------------------------------------------------------- */

  TEST_CASE("memory_space_configuration_test") {
    // Print memory space configuration for debugging
    std::cout << "muGrid memory space configuration:" << std::endl;
    std::cout << "  HostSpace: " << typeid(HostSpace).name() << std::endl;
    std::cout << "  DefaultDeviceSpace: "
              << typeid(DefaultDeviceSpace).name() << std::endl;

#if defined(MUGRID_ENABLE_CUDA)
    std::cout << "  CUDA backend enabled" << std::endl;
    CHECK(true);
#elif defined(MUGRID_ENABLE_HIP)
    std::cout << "  HIP backend enabled" << std::endl;
    CHECK(true);
#else
    std::cout << "  CPU-only (no GPU backend)" << std::endl;
    CHECK(true);
#endif

    // Verify HostSpace is correctly identified
    CHECK(is_host_space_v<HostSpace>);
    CHECK(!is_device_space_v<HostSpace>);
  }

  /* ---------------------------------------------------------------------- */
  /* Test fourier method                                                     */
  /* ---------------------------------------------------------------------- */

  TEST_CASE_FIXTURE_TEMPLATE(Fix, ConvolutionFixtures, "fourier_zero_phase") {
    // These fixtures are gradients, with one output per direction: their
    // symbol is a vector, not a number. fourier() used to sum its components
    // (here zero only because every component vanishes at zero phase); it now
    // refuses operators that are not scalar (audit O7). The scalar case is
    // covered by the 1D tests below.
    Eigen::VectorXd phase = Eigen::VectorXd::Zero(Fix::Dim);
    CHECK_THROWS_AS(Fix::op.fourier(phase), RuntimeError);
  }

  TEST_CASE_FIXTURE_TEMPLATE(Fix, ConvolutionFixtures, "fourier_dimension_validation") {
    // Test that fourier() validates phase dimension
    Eigen::VectorXd wrong_phase = Eigen::VectorXd::Zero(Fix::Dim + 1);

    CHECK_THROWS_AS(Fix::op.fourier(wrong_phase), RuntimeError);
  }

  TEST_CASE("fourier_1d_central_difference") {
    // Create a 1D central difference operator: [-1/2, 0, 1/2]
    // Stencil at positions -1, 0, 1 (centered)
    // This should give Fourier representation: i*sin(2π*q)

    Shape_t offset{-1};  // offset [-1] for centered stencil
    Shape_t stencil_shape{3};  // 3 points in stencil
    std::vector<Real> coefficients{-0.5, 0.0, 0.5};  // central difference

    GenericLinearOperator op{offset, coefficients, stencil_shape,
                               1, 1, 1};  // 1 input comp, 1 quad pt, 1 output comp

    // Test at several phase values
    const Real pi_val = 3.1415926535897932384626433;
    std::vector<Real> test_phases{0.0, 0.1, 0.25, 0.5};

    for (Real q : test_phases) {
      Eigen::VectorXd phase(1);
      phase(0) = q;
      Complex result = op.fourier(phase);

      // Expected: i*sin(2π*q)
      Complex expected(0.0, std::sin(2.0 * pi_val * q));

      CHECK_LT(std::abs(result - expected), tol);
    }
  }

  TEST_CASE("fourier_1d_upwind_difference") {
    // Create a 1D backward (upwind) difference operator: [-1, 1, 0]
    // Stencil at positions -1, 0, 1
    // This should give Fourier representation: 1 - exp(-2πiq)

    Shape_t offset{-1};  // offset [-1] for centered stencil
    Shape_t stencil_shape{3};
    std::vector<Real> coefficients{-1.0, 1.0, 0.0};  // backward difference

    GenericLinearOperator op{offset, coefficients, stencil_shape,
                               1, 1, 1};

    const Real pi_val = 3.1415926535897932384626433;
    std::vector<Real> test_phases{0.0, 0.1, 0.25, 0.5};

    for (Real q : test_phases) {
      Eigen::VectorXd phase(1);
      phase(0) = q;
      Complex result = op.fourier(phase);

      // Expected: 1 - exp(-2πiq)
      Complex expected = Complex(1.0, 0.0) -
                        std::exp(Complex(0.0, -2.0 * pi_val * q));

      CHECK_LT(std::abs(result - expected), tol);
    }
  }

  TEST_CASE("fourier_1d_second_derivative") {
    // Create a 1D second derivative operator: [1, -2, 1]
    // Stencil at positions -1, 0, 1 (centered)
    // This should give Fourier representation: -4*sin²(π*q)

    Shape_t offset{-1};  // offset [-1] for centered stencil
    Shape_t stencil_shape{3};
    std::vector<Real> coefficients{1.0, -2.0, 1.0};  // second derivative

    GenericLinearOperator op{offset, coefficients, stencil_shape,
                               1, 1, 1};

    const Real pi_val = 3.1415926535897932384626433;
    std::vector<Real> test_phases{0.0, 0.1, 0.25, 0.5};

    for (Real q : test_phases) {
      Eigen::VectorXd phase(1);
      phase(0) = q;
      Complex result = op.fourier(phase);

      // Expected: -4*sin²(π*q) = 2*(cos(2π*q) - 1)
      Real sin_term = std::sin(pi_val * q);
      Complex expected(-4.0 * sin_term * sin_term, 0.0);

      CHECK_LT(std::abs(result - expected), tol);
    }
  }

  TEST_CASE("fourier_2d_x_derivative") {
    // Create a 2D x-derivative operator using central differences
    // Stencil at x positions -1, 0, 1; y position 0
    // This should give Fourier representation: i*sin(2π*qx)

    Shape_t offset{-1, 0};  // offset [-1, 0] for x-centered stencil
    Shape_t stencil_shape{3, 1};  // 3 points in x, 1 in y
    // Operator coefficients for x-derivative: [-1/2, 0, 1/2] at y=0
    std::vector<Real> coefficients{-0.5, 0.0, 0.5};

    GenericLinearOperator op{offset, coefficients, stencil_shape,
                               1, 1, 1};

    const Real pi_val = 3.1415926535897932384626433;
    std::vector<std::pair<Real, Real>> test_phases{
      {0.0, 0.0}, {0.1, 0.0}, {0.25, 0.15}, {0.5, 0.3}};

    for (auto [qx, qy] : test_phases) {
      Eigen::VectorXd phase(2);
      phase(0) = qx;
      phase(1) = qy;
      Complex result = op.fourier(phase);

      // Expected: i*sin(2π*qx) (independent of qy since no y variation)
      Complex expected(0.0, std::sin(2.0 * pi_val * qx));

      CHECK_LT(std::abs(result - expected), tol);
    }
  }

  TEST_CASE("fourier_2d_y_derivative") {
    // Create a 2D y-derivative operator using central differences
    // Stencil at x position 0; y positions -1, 0, 1

    Shape_t offset{0, -1};  // offset [0, -1] for y-centered stencil
    Shape_t stencil_shape{1, 3};  // 1 point in x, 3 in y
    std::vector<Real> coefficients{-0.5, 0.0, 0.5};

    GenericLinearOperator op{offset, coefficients, stencil_shape,
                               1, 1, 1};

    const Real pi_val = 3.1415926535897932384626433;
    std::vector<std::pair<Real, Real>> test_phases{
      {0.0, 0.0}, {0.0, 0.1}, {0.15, 0.25}, {0.3, 0.5}};

    for (auto [qx, qy] : test_phases) {
      Eigen::VectorXd phase(2);
      phase(0) = qx;
      phase(1) = qy;
      Complex result = op.fourier(phase);

      // Expected: i*sin(2π*qy) (independent of qx since no x variation)
      Complex expected(0.0, std::sin(2.0 * pi_val * qy));

      CHECK_LT(std::abs(result - expected), tol);
    }
  }

  TEST_CASE("fourier_2d_laplacian") {
    // Create a 2D 5-point Laplacian stencil
    // Pattern:     0  1  0
    //              1 -4  1
    //              0  1  0
    // This should give Fourier representation:
    // -4*(sin²(π*qx) + sin²(π*qy))

    Shape_t offset{-1, -1};  // center at (0,0), so offset is (-1,-1)
    Shape_t stencil_shape{3, 3};  // 3x3 stencil
    // Layout is column-major through stencil points
    std::vector<Real> coefficients{
      0.0, 1.0, 0.0,    // x=-1: (y=-1,y=0,y=1)
      1.0, -4.0, 1.0,   // x=0:  (y=-1,y=0,y=1)
      0.0, 1.0, 0.0     // x=1:  (y=-1,y=0,y=1)
    };

    GenericLinearOperator op{offset, coefficients, stencil_shape,
                               1, 1, 1};

    const Real pi_val = 3.1415926535897932384626433;
    std::vector<std::pair<Real, Real>> test_phases{
      {0.0, 0.0}, {0.1, 0.1}, {0.25, 0.15}, {0.5, 0.3}};

    for (auto [qx, qy] : test_phases) {
      Eigen::VectorXd phase(2);
      phase(0) = qx;
      phase(1) = qy;
      Complex result = op.fourier(phase);

      // Expected: -4*(sin²(π*qx) + sin²(π*qy))
      Real sin_x = std::sin(pi_val * qx);
      Real sin_y = std::sin(pi_val * qy);
      Complex expected(-4.0 * (sin_x * sin_x + sin_y * sin_y), 0.0);

      CHECK_LT(std::abs(result - expected), 1e-10);
    }
  }

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
  /* ---------------------------------------------------------------------- */
  /* The weights of a transpose are in a device buffer that is kept. Each    */
  /* thread needs its own, or it computes with the weights of another one.   */
  /* ---------------------------------------------------------------------- */
  TEST_CASE("device_transpose_with_weights_on_several_threads") {
    constexpr int nb_threads{4};
    constexpr int nb_repetitions{200};
    std::array<Index_t, nb_threads> nb_wrong{};
    std::array<std::string, nb_threads> errors{};
    std::vector<std::thread> threads{};
    for (int id{0}; id < nb_threads; ++id) {
      threads.emplace_back([id, &nb_wrong, &errors]() {
        try {
          GlobalFieldCollection collection{
              DynGridIndex{6, 6},       DynGridIndex{8, 8},
              DynGridIndex{-1, -1},     {{"quad", 2}},
              DynGridIndex{1, 1},       DynGridIndex{1, 1},
              Device::gpu()};
          auto & quad{dynamic_cast<TypedField<Real, DefaultDeviceSpace> &>(
              collection.real_field("quad", 1, "quad"))};
          auto & nodal{dynamic_cast<TypedField<Real, DefaultDeviceSpace> &>(
              collection.real_field("nodal", 1))};
          const std::vector<Real> ones(quad.get_buffer_size(), 1.);
          deep_copy<Real, DefaultDeviceSpace, HostSpace>(
              quad.view().data(), ones.data(), ones.size());
          // every quadrature point takes the value of its own node
          const std::vector<Real> coefficients{1., 1.};
          const GenericLinearOperator op{Shape_t{0, 0}, coefficients,
                                         Shape_t{1, 1}, 1, 2, 1};
          std::vector<Real> result(nodal.get_buffer_size());
          for (int repetition{0}; repetition < nb_repetitions; ++repetition) {
            const Real weight{static_cast<Real>(1 + id + 10 * repetition)};
            op.transpose(quad, nodal, {weight, weight});
            deep_copy<Real, HostSpace, DefaultDeviceSpace>(
                result.data(), nodal.view().data(), result.size());
            // the first pixel that is not a ghost
            nb_wrong[id] += result[9] != 2. * weight;
          }
        } catch (const std::exception & error) {
          errors[id] = error.what();
        }
      });
    }
    for (auto & thread : threads) {
      thread.join();
    }
    for (int id{0}; id < nb_threads; ++id) {
      CHECK_EQ(errors[id], "");
      CHECK_EQ(nb_wrong[id], 0);
    }
  }
#endif

  }  // namespace convolution_operator
  TEST_SUITE_END();

}  // namespace muGrid
