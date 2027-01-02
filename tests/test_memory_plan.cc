/**
 * @file   test_memory_plan.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   02 Jan 2027
 *
 * @brief  Tests of the memory plan and of the shape type without allocation
 *
 * Copyright © 2027 Lars Pastewka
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

#include "collection/field_collection_global.hh"
#include "core/coordinates.hh"
#include "field/field_typed.hh"
#include "linalg/linalg.hh"
#include "memory/memory_plan.hh"
#include "mpi/cartesian_decomposition.hh"
#include "operators/fem_gradient.hh"
#include "operators/laplace.hh"
#include "operators/solids/isotropic_stiffness.hh"

#include <iterator>
#include <sstream>

namespace muGrid {
  TEST_SUITE_BEGIN("memory_plan");

  namespace {
    //! The plan is one per process: leave it as it was found
    struct FreshPlan {
      FreshPlan() {
        memory::reset();
        memory::set_strict(true);
      }
      ~FreshPlan() {
        memory::reset();
        memory::set_strict(true);
      }
    };
  }  // namespace

  TEST_CASE("shape_is_a_vector_without_the_heap") {
    Shape_t shape{3, 4};
    CHECK_EQ(shape.size(), 2);
    shape.push_back(5);
    shape.insert(shape.begin(), 2);
    CHECK_EQ(shape, Shape_t{2, 3, 4, 5});
    const std::vector<Index_t> tail{7, 8};
    shape.insert(shape.end(), tail.begin(), tail.end());
    shape.insert(shape.begin() + 1, 2, Index_t{1});
    CHECK_EQ(shape, Shape_t{2, 1, 1, 3, 4, 5, 7, 8});
    shape.erase(shape.begin() + 1, shape.begin() + 3);
    CHECK_EQ(shape, Shape_t{2, 3, 4, 5, 7, 8});
    shape.erase(shape.begin());
    CHECK_EQ(shape.front(), 3);
    CHECK_EQ(shape.back(), 8);
    CHECK_NE(shape, Shape_t{3, 4, 5, 7});

    // from and to the vector it replaces, and from grid indices
    const std::vector<Index_t> as_vector{shape};
    CHECK_EQ(as_vector, std::vector<Index_t>{3, 4, 5, 7, 8});
    CHECK_EQ(Shape_t{as_vector}, shape);
    CHECK_EQ(Shape_t(DynGridIndex{6, 7, 8}), Shape_t{6, 7, 8});
    CHECK_EQ(Shape_t(3, Index_t{2}), Shape_t{2, 2, 2});
    CHECK_EQ(Shape_t(as_vector.rbegin(), as_vector.rend()),
             Shape_t{8, 7, 5, 4, 3});
    CHECK(Shape_t{}.empty());

    std::stringstream text{};
    text << Shape_t{3, 3, 2} << Shape_t{};
    CHECK_EQ(text.str(), "(3, 3, 2)()");

    // it has room for the axes of any field, and says when it has not
    Shape_t full(Shape_t::max_size, Index_t{1});
    CHECK_THROWS_AS(full.push_back(1), std::length_error);
    CHECK_THROWS_AS(Shape_t(Shape_t::max_size + 1), std::length_error);
    CHECK_THROWS_AS(full.at(Shape_t::max_size), std::out_of_range);
    CHECK_THROWS_AS(
        shape.insert(shape.begin(), static_cast<std::size_t>(-1), Index_t{1}),
        std::length_error);
    CHECK_THROWS_AS(shape.insert(shape.begin(), full.begin(), full.end()),
                    std::length_error);
    CHECK_EQ(shape, Shape_t{3, 4, 5, 7, 8});

    // a range that can be read once only, and a part of the shape itself
    std::istringstream numbers{"7 8 9"};
    Shape_t pair{1, 2};
    pair.insert(pair.begin() + 1, std::istream_iterator<Index_t>{numbers},
                std::istream_iterator<Index_t>{});
    CHECK_EQ(pair, Shape_t{1, 7, 8, 9, 2});
    pair.insert(pair.begin(), pair.begin() + 3, pair.end());
    CHECK_EQ(pair, Shape_t{9, 2, 1, 7, 8, 9, 2});
  }

  TEST_CASE("buffers_are_planned_then_refused") {
    const FreshPlan fresh{};
    const std::size_t before{memory::get_nb_bytes("cpu")};
    GlobalFieldCollection collection{DynGridIndex{8, 4}};
    collection.register_real_field("planned", Shape_t{3});
    const std::size_t bytes{sizeof(Real) * 3 * 8 * 4};
    CHECK_EQ(memory::get_nb_bytes("cpu"), before + bytes);
    bool found{false};
    for (auto & request : memory::get_plan()) {
      found |= request.label == "planned" and request.bytes == bytes and
               request.space == "cpu";
    }
    CHECK(found);

    memory::commit();
    CHECK(memory::is_committed());
    CHECK_THROWS_WITH_AS(collection.register_real_field("late", 1),
                         doctest::Contains("'late'"), MemoryError);
    CHECK(memory::get_late_allocations().empty());
    {
      const memory::Recommit recommit{"a field more"};
      collection.register_real_field("added", 1);
    }
    REQUIRE_EQ(memory::get_late_allocations().size(), 1);
    CHECK(memory::get_late_allocations()[0].recommit);
    CHECK_EQ(memory::get_late_allocations()[0].label,
             "added (a field more)");
    CHECK_THROWS_AS(collection.register_real_field("later", 1), MemoryError);

    // not strict: granted, and on record
    memory::set_strict(false);
    collection.register_real_field("tolerated", 1);
    REQUIRE_EQ(memory::get_late_allocations().size(), 2);
    CHECK_FALSE(memory::get_late_allocations()[1].recommit);

    memory::reset();
    CHECK_FALSE(memory::is_committed());
    CHECK(memory::get_late_allocations().empty());
  }

  TEST_CASE("a_refused_field_leaves_the_collection_usable") {
    const FreshPlan fresh{};
    GlobalFieldCollection collection{DynGridIndex{4, 4}};
    memory::commit();
    CHECK_THROWS_AS(collection.register_real_field("late", 1), MemoryError);
    memory::reset();
    // the name is free again or taken, but nothing is half made
    if (not collection.field_exists("late")) {
      collection.register_real_field("late", 1);
    }
    CHECK(collection.field_exists("late"));
  }

  /*
   * What the kernels take from the heap is measured here and not from
   * Python, where each call through a binding costs allocations of its own
   * that depend on the version of pybind11.
   */
  TEST_CASE("kernels_take_nothing_from_the_heap") {
    if (memory::get_nb_heap_allocations() < 0) {
      MESSAGE("muGrid was built without MUGRID_COUNT_HEAP_ALLOCATIONS");
      return;
    }
    const FreshPlan fresh{};
    const Communicator comm{};
    CartesianDecomposition decomposition{comm,
                                         DynGridIndex{6, 5, 300},
                                         DynGridIndex{1, 1, 1},
                                         DynGridIndex{1, 1, 1},
                                         DynGridIndex{1, 1, 1},
                                         {{"quad", 8}}};
    auto & collection{decomposition.get_collection()};
    auto real{[&collection](const std::string & name, const Shape_t & shape,
                            const std::string & tag = PixelTag)
                  -> TypedField<Real> & {
      auto & field{dynamic_cast<TypedField<Real> &>(
          collection.register_real_field(name, shape, tag))};
      for (Index_t i{0}; i < field.get_nb_buffer_entries(); ++i) {
        field.data()[i] = 1. + 0.001 * static_cast<Real>(i % 977);
      }
      return field;
    }};
    auto & x{real("x", {})};
    auto & y{real("y", {})};
    auto & z{real("z", {})};
    auto & u{real("u", {3})};
    auto & f{real("f", {3})};
    auto & gradient_field{real("gradient", {3}, "quad")};
    auto & lambda{real("lambda", {})};
    auto & mu{real("mu", {})};
    const LaplaceOperator<3> laplace{-1.0};
    const FEMGradientOperatorQ1_3D gradient{{1., 1., 1.}};
    const IsotropicStiffnessOperator3D stiffness{{1., 1., 1.}};

    memory::commit();
    // twice: neither the first call nor a later one may allocate
    for (int call{0}; call < 2; ++call) {
      auto allocations{[](auto && operation) {
        const auto before{memory::get_nb_heap_allocations()};
        operation();
        return memory::get_nb_heap_allocations() - before;
      }};
      CHECK_EQ(allocations([&]() { linalg::axpy(0.5, x, y); }), 0);
      CHECK_EQ(allocations([&]() { linalg::scal(0.999, x); }), 0);
      CHECK_EQ(allocations([&]() { linalg::axpby(0.5, x, 0.5, y); }), 0);
      CHECK_EQ(allocations([&]() { linalg::copy(x, z); }), 0);
      CHECK_EQ(allocations([&]() { linalg::vecdot(u, f); }), 0);
      CHECK_EQ(allocations([&]() { linalg::norm_sq(u); }), 0);
      CHECK_EQ(allocations([&]() { linalg::axpy_norm_sq(0.1, x, y); }), 0);
      CHECK_EQ(allocations([&]() { linalg::pipelined_cg_dots(x, y, z); }), 0);
      CHECK_EQ(allocations([&]() { decomposition.communicate_ghosts(u); }),
               0);
      CHECK_EQ(allocations([&]() { laplace.apply(x, y); }), 0);
      CHECK_EQ(allocations([&]() { gradient.apply(x, gradient_field); }), 0);
      CHECK_EQ(allocations([&]() { gradient.transpose(gradient_field, x); }),
               0);
      // rows of 300 nodes: more than the kernel accumulates at once
      CHECK_EQ(allocations([&]() { stiffness.apply(u, lambda, mu, f); }), 0);
    }
    CHECK(memory::get_late_allocations().empty());
  }

  TEST_SUITE_END();
}  // namespace muGrid
