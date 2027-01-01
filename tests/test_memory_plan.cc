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
#include "memory/memory_plan.hh"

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

  TEST_SUITE_END();
}  // namespace muGrid
