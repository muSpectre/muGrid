/**
 * @file   io_test_dataset.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   01 Jan 2027
 *
 * @brief  Tests of the dataset model: names of dimensions, clashes, types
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
#include "core/units.hh"
#include "io/dataset.hh"

namespace muGrid {
  TEST_SUITE_BEGIN("dataset");

  using dataset::DataType;
  using Names = std::vector<std::string>;

  TEST_CASE("component_axes_are_named_by_size_and_position") {
    // as long as the grid has dimensions: tensor indices by position
    CHECK_EQ(dataset::component_dimension_names({3}, 3), Names{"i"});
    CHECK_EQ(dataset::component_dimension_names({3, 3}, 3), Names{"i", "j"});
    CHECK_EQ(dataset::component_dimension_names({2, 2, 2, 2}, 2),
             Names{"i", "j", "k", "l"});
    // any other length: by size, with the position if that is ambiguous
    CHECK_EQ(dataset::component_dimension_names({6}, 3), Names{"c6"});
    CHECK_EQ(dataset::component_dimension_names({6, 6}, 3),
             Names{"c6_0", "c6_1"});
    CHECK_EQ(dataset::component_dimension_names({3, 6}, 3), Names{"i", "c6"});
    CHECK_EQ(dataset::component_dimension_names({3}, 2), Names{"c3"});
    CHECK(dataset::component_dimension_names({}, 3).empty());
    // names that are given win, and there must be one per axis
    CHECK_EQ(dataset::component_dimension_names({6}, 3, {"voigt"}),
             Names{"voigt"});
    CHECK_THROWS_AS(dataset::component_dimension_names({6}, 3, {"a", "b"}),
                    FileIOError);
  }

  TEST_CASE("field_becomes_a_variable_over_shared_dimensions") {
    GlobalFieldCollection collection{DynGridIndex{4, 5}, {}, {}, {{"quad", 2}}};
    dataset::Schema schema{};
    schema.add_dimension(dataset::frame_dimension, 0, true);
    schema.add_dimension("x", 4);
    schema.add_dimension("y", 5);
    auto add{[&](Field & field, const Names & names = {}) {
      return dataset::add_field(schema, field, {"x", "y"}, 2, names)
          .dimensions;
    }};
    CHECK_EQ(add(collection.register_real_field("density", Shape_t{})),
             Names{"frame", "x", "y"});
    CHECK_EQ(add(collection.register_real_field("strain", Shape_t{2, 2},
                                                "quad")),
             Names{"frame", "i", "j", "quad", "x", "y"});
    CHECK_EQ(add(collection.register_int_field("phase", Shape_t{3}, "quad")),
             Names{"frame", "c3", "quad", "x", "y"});
    CHECK_EQ(add(collection.register_real_field("stress", Shape_t{3}),
                 {"voigt"}),
             Names{"frame", "voigt", "x", "y"});
    // a unit becomes the attribute that other tools look for
    const auto & length{dataset::add_field(
        schema,
        collection.register_real_field("gap", Shape_t{}, PixelTag,
                                       Unit::length()),
        {"x", "y"}, 2)};
    REQUIRE(dataset::find_attribute(length.attributes, "units") != nullptr);
    CHECK_EQ(std::get<std::string>(
                 *dataset::find_attribute(length.attributes, "units")),
             "l");
    CHECK(schema.find_variable("density")->attributes.empty());
    // "i" and "quad" are shared, not repeated
    CHECK_EQ(schema.dimensions.size(), 8);
    CHECK_EQ(schema.find_dimension("quad")->size, 2);
    CHECK_EQ(schema.find_variable("phase")->type, DataType::Int32);
    CHECK_EQ(schema.shape_of(*schema.find_variable("strain")),
             std::vector<Index_t>{0, 2, 2, 2, 4, 5});

    // a name that is taken with another length
    CHECK_THROWS_AS(add(collection.register_real_field("other", Shape_t{4}),
                        {"voigt"}),
                    FileIOError);
    // a field named like a dimension would pass for its coordinate
    CHECK_THROWS_AS(add(collection.register_real_field("x", Shape_t{})),
                    FileIOError);
    // complex numbers have no type in the file
    CHECK_THROWS_AS(add(collection.register_complex_field("psi", Shape_t{})),
                    FileIOError);
    // the same variable twice
    CHECK_THROWS_AS(add(collection.get_field("density")), FileIOError);
  }

  TEST_CASE("a_coordinate_is_a_variable_over_its_own_dimension") {
    dataset::Schema schema{};
    schema.add_dimension("x", 4);
    schema.add_variable({"x", DataType::Float64, {"x"}});
    schema.add_variable({"energy", DataType::Float64, {}});
    CHECK_THROWS_AS(schema.add_dimension("energy", 3), FileIOError);
    CHECK_THROWS_AS(schema.add_variable({"y", DataType::Float64, {"y"}}),
                    FileIOError);
  }

  TEST_CASE("conversion_is_exact_only_into_a_wider_type_of_the_same_kind") {
    CHECK(dataset::converts_exactly(DataType::Float32, DataType::Float64));
    CHECK(dataset::converts_exactly(DataType::Int32, DataType::Int64));
    CHECK(dataset::converts_exactly(DataType::Uint32, DataType::Int64));
    CHECK(dataset::converts_exactly(DataType::Int32, DataType::Int32));
    CHECK_FALSE(dataset::converts_exactly(DataType::Float64, DataType::Float32));
    CHECK_FALSE(dataset::converts_exactly(DataType::Int32, DataType::Float64));
    CHECK_FALSE(dataset::converts_exactly(DataType::Int32, DataType::Uint64));
    CHECK_FALSE(dataset::converts_exactly(DataType::Uint32, DataType::Int32));
    CHECK_EQ(dataset::size_of(DataType::Uint16), 2);
    CHECK_EQ(std::string{dataset::name_of(DataType::Float32)}, "float32");
  }

  TEST_SUITE_END();
}  // namespace muGrid
