/**
 * @file   test_field.cc
 *
 * @author Till Junge <till.junge@altermail.ch>
 *
 * @date   11 Aug 2019
 *
 * @brief  Testing fields
 *
 * Copyright © 2019 Till Junge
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
#include "field/field_typed.hh"
#include "collection/field_collection_local.hh"
#include "collection/field_collection_global.hh"

namespace muGrid {

  TEST_SUITE_BEGIN("field_test");
  namespace field_test {

  struct LocalFieldBasicFixture {
    LocalFieldCollection fc{Unknown};
    static std::string SubDivision() { return "quad"; }
  };

  /* ---------------------------------------------------------------------- */
  TEST_CASE("simple_creation") {
    constexpr Index_t SDim{twoD};
    constexpr Index_t MDim{twoD};
    using FC_t = GlobalFieldCollection;
    FC_t fc{SDim};
    fc.set_nb_sub_pts("quad", OneQuadPt);

    auto & field{fc.register_real_field("TensorField 1", MDim * MDim, "quad")};

    // check that fields are initialised with empty vector
    Index_t len{2};
    fc.initialise(CcoordOps::get_cube<SDim>(len),
                  CcoordOps::get_cube<SDim>(len), {});
    // check that returned size is correct
    CHECK_EQ(field.get_nb_entries(), ipow(len, SDim));
    // check the shape returned by the field
    auto shape{field.get_shape(IterUnit::Pixel)};
    CHECK_EQ(shape.size(), 3);
    CHECK_EQ(shape[0], MDim * MDim);
    CHECK_EQ(shape[1], len);
    CHECK_EQ(shape[2], len);
    // check the strides returned by the field
    auto strides{field.get_strides(IterUnit::Pixel)};
    CHECK_EQ(strides.size(), 3);
    // one block of all pixels per component, last axis fastest
    CHECK_EQ(strides[0], len * len);
    CHECK_EQ(strides[1], len);
    CHECK_EQ(strides[2], 1);
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE("clone") {
    constexpr Index_t SDim{twoD};
    constexpr Index_t MDim{twoD};
    using FC_t = GlobalFieldCollection;
    FC_t fc{SDim};
    fc.set_nb_sub_pts("quad", OneQuadPt);

    auto & field{dynamic_cast<RealField &>(
        fc.register_real_field("TensorField 1", MDim * MDim, "quad"))};

    constexpr Index_t len{2};
    fc.initialise(CcoordOps::get_cube<SDim>(len),
                  CcoordOps::get_cube<SDim>(len), {});
    field.eigen_vec().setRandom();

    auto & clone{field.clone("clone")};
    auto && error{
        testGoodies::rel_error(field.eigen_vec(), clone.eigen_vec())};
    CHECK_EQ(error, 0);

    // check that overwriting throws an error
    CHECK_THROWS_AS(field.clone("clone"), FieldError);
    CHECK_NOTHROW(field.clone("clone_other_name"));

    CHECK_NOTHROW(field.clone("clone", true));
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE("pop") {
    constexpr Index_t SDim{twoD};
    constexpr Index_t MDim{twoD};
    constexpr Index_t Len{3};
    using FC_t = GlobalFieldCollection;
    FC_t fc{SDim};
    const std::string quad_tag{"quad"};
    const std::string field_name{"TensorField 1"};
    const std::string copy_name{"TensorField 1 copy"};
    const std::string detached_name{"TensorField 1 detached"};
    fc.set_nb_sub_pts(quad_tag, OneQuadPt);
    fc.initialise(CcoordOps::get_cube<SDim>(Len),
                  CcoordOps::get_cube<SDim>(Len), {});
    Shape_t component_shape{MDim, MDim};

    auto & field{dynamic_cast<RealField &>(
        fc.register_real_field(field_name, component_shape, quad_tag))};
    auto & copy{dynamic_cast<RealField &>(
        fc.register_real_field(copy_name, component_shape, quad_tag))};
    auto detached{fc.template detached_field<Real>(detached_name,
                                                   component_shape, quad_tag)};

    field.eigen_vec().setRandom();
    copy = field;
    dynamic_cast<RealField &>(*detached) = field;

    INFO("after copies");
    CHECK(fc.field_exists(field_name));
    std::unique_ptr<Field, FieldDestructor<Field>> field_ptr(
        fc.pop_field(field_name));
    CHECK(not fc.field_exists(field_name));
    INFO("after existence checks");
    auto & free_field{dynamic_cast<RealField &>(*field_ptr)};
    auto && error{
        testGoodies::rel_error(free_field.eigen_vec(), copy.eigen_vec())};
    CHECK_EQ(error, 0.);
    error = testGoodies::rel_error(
        dynamic_cast<RealField &>(*detached).eigen_vec(), copy.eigen_vec());
    CHECK_EQ(error, 0.);
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE("sub_divisions_with_known") {
    static const std::string quad{"quad"};
    static const std::string nodal{"nodal"};
    constexpr Index_t SDim{twoD};
    constexpr Index_t MDim{twoD};
    constexpr Index_t NbQuad{TwoQuadPts};
    constexpr Index_t NbNode{4};
    constexpr Index_t NbComponent{MDim};
    using FC_t = GlobalFieldCollection;
    FC_t fc{SDim};
    fc.set_nb_sub_pts(quad, NbQuad);
    fc.set_nb_sub_pts(nodal, NbNode);

    auto & pixel_field{fc.register_real_field("Pixel", NbComponent, PixelTag)};
    auto & nodal_field{fc.register_real_field("Nodal", NbComponent, nodal)};
    auto & quad_field{fc.register_real_field("Quad", NbComponent, quad)};

    Index_t len{2};
    Index_t nb_pix{ipow(len, SDim)};
    fc.initialise(CcoordOps::get_cube<SDim>(len),
                  CcoordOps::get_cube<SDim>(len), {});

    CHECK_EQ(pixel_field.get_nb_entries(), nb_pix);
    CHECK_EQ(nodal_field.get_nb_entries(), nb_pix * NbNode);
    CHECK_EQ(quad_field.get_nb_entries(), nb_pix * NbQuad);

    // check the shape returned by the field, Pixel iterator
    auto shape{pixel_field.get_shape(IterUnit::Pixel)};
    CHECK_EQ(shape.size(), 3);
    CHECK_EQ(shape[0], NbComponent);
    CHECK_EQ(shape[1], len);
    CHECK_EQ(shape[2], len);
    shape = nodal_field.get_shape(IterUnit::Pixel);
    CHECK_EQ(shape.size(), 3);
    CHECK_EQ(shape[0], NbComponent * NbNode);
    CHECK_EQ(shape[1], len);
    CHECK_EQ(shape[2], len);
    shape = quad_field.get_shape(IterUnit::Pixel);
    CHECK_EQ(shape.size(), 3);
    CHECK_EQ(shape[0], NbComponent * NbQuad);
    CHECK_EQ(shape[1], len);
    CHECK_EQ(shape[2], len);

    // check the strides returned by the field, Pixel iterator: one block
    // of all pixels per entry, the pixels with their last axis fastest
    for (auto * field : {&pixel_field, &nodal_field, &quad_field}) {
      const auto strides{field->get_strides(IterUnit::Pixel)};
      CHECK_EQ(strides.size(), 3);
      CHECK_EQ(strides[0], nb_pix);
      CHECK_EQ(strides[1], len);
      CHECK_EQ(strides[2], 1);
    }

    // check the shape returned by the field, SubPt iterator
    shape = pixel_field.get_shape(IterUnit::SubPt);
    CHECK_EQ(shape.size(), 4);
    CHECK_EQ(shape[0], NbComponent);
    CHECK_EQ(shape[1], 1);
    CHECK_EQ(shape[2], len);
    CHECK_EQ(shape[3], len);
    shape = nodal_field.get_shape(IterUnit::SubPt);
    CHECK_EQ(shape.size(), 4);
    CHECK_EQ(shape[0], NbComponent);
    CHECK_EQ(shape[1], NbNode);
    CHECK_EQ(shape[2], len);
    CHECK_EQ(shape[3], len);
    shape = quad_field.get_shape(IterUnit::SubPt);
    CHECK_EQ(shape.size(), 4);
    CHECK_EQ(shape[0], NbComponent);
    CHECK_EQ(shape[1], NbQuad);
    CHECK_EQ(shape[2], len);
    CHECK_EQ(shape[3], len);

    // check the strides returned by the field, SubPt iterator: the
    // sub-points are faster than the components
    const std::vector<std::pair<Field *, Index_t>> fields_and_sub_pts{
        {&pixel_field, 1}, {&nodal_field, NbNode}, {&quad_field, NbQuad}};
    for (auto && [field, nb_sub] : fields_and_sub_pts) {
      const auto strides{field->get_strides(IterUnit::SubPt)};
      CHECK_EQ(strides.size(), 4);
      CHECK_EQ(strides[0], nb_sub * nb_pix);
      CHECK_EQ(strides[1], nb_pix);
      CHECK_EQ(strides[2], len);
      CHECK_EQ(strides[3], 1);
    }

    // check element size option
    constexpr size_t elsize{5};
    const auto strides{quad_field.get_strides(IterUnit::SubPt, elsize)};
    CHECK_EQ(strides.size(), 4);
    CHECK_EQ(strides[0], NbQuad * nb_pix * elsize);
    CHECK_EQ(strides[1], nb_pix * elsize);
    CHECK_EQ(strides[2], len * elsize);
    CHECK_EQ(strides[3], elsize);
  }

  TEST_CASE("TypedField_local_sizes") {
    static const std::string quad{"quad"};
    LocalFieldCollection fc{Unknown};
    constexpr Dim_t NbComponents{3}, NbQuadPts{4};
    auto & scalar_field{dynamic_cast<TypedField<Real> &>(
        fc.register_field<Real>("scalar_field", 1, quad))};
    auto & vector_field{dynamic_cast<TypedField<Real> &>(
        fc.register_field<Real>("vector_field", NbComponents, quad))};
    const bool is_same_type{scalar_field.get_type_descriptor() ==
                             type_to_descriptor<Real>()};
    CHECK(is_same_type);

    fc.set_nb_sub_pts(quad, NbQuadPts);
    fc.add_pixel(0);
    fc.add_pixel(1);
    CHECK_NOTHROW(fc.initialise());
    CHECK_EQ(scalar_field.get_nb_entries(), 2 * NbQuadPts);
    CHECK_EQ(vector_field.get_nb_entries(), scalar_field.get_nb_entries());
    CHECK_EQ(scalar_field.eigen_vec().size(), 2 * NbQuadPts);
    CHECK_EQ(vector_field.eigen_vec().size(), 2 * NbQuadPts * NbComponents);
  }

  TEST_CASE_FIXTURE(LocalFieldBasicFixture, "set_zero") {
    constexpr Dim_t NbSubPts{3}, NbComponents{4};
    fc.set_nb_sub_pts(SubDivision(), NbSubPts);
    auto & scalar_field{dynamic_cast<TypedField<Real> &>(
        fc.register_field<Real>("scalar_field", 1, SubDivision()))};
    auto & vector_field{dynamic_cast<TypedField<Real> &>(
        fc.register_field<Real>("vector_field", NbComponents, SubDivision()))};
    fc.add_pixel(24);
    fc.initialise();
    scalar_field.eigen_vec().setOnes();
    vector_field.eigen_vec().setOnes();

    const Eigen::MatrixXd scalar_copy_before{scalar_field.eigen_vec()};
    const Eigen::MatrixXd vector_copy_before{vector_field.eigen_vec()};
    scalar_field.set_zero();
    vector_field.set_zero();
    const Eigen::MatrixXd scalar_copy_after{scalar_field.eigen_vec()};
    const Eigen::MatrixXd vector_copy_after{vector_field.eigen_vec()};

    auto std{[](const auto & mat) -> Real {
      return std::sqrt((mat.array() - mat.mean()).square().sum() /
                       (mat.size()));
    }};

    Real error{scalar_copy_before.mean() - 1.};
    CHECK_EQ(error, 0.);
    error = std(scalar_copy_before);
    CHECK_EQ(error, 0.);

    error = vector_copy_before.mean() - 1.;
    CHECK_EQ(error, 0.);
    error = std(vector_copy_before);
    CHECK_EQ(error, 0.);

    error = scalar_copy_after.norm();
    CHECK_EQ(error, 0.);
    error = vector_copy_after.norm();
    CHECK_EQ(error, 0.);
  }

  //! Fields are structures of arrays: one block of all pixels per
  //! component and sub-point, the sub-points fastest
  TEST_CASE_FIXTURE(LocalFieldBasicFixture, "entries_are_blocks") {
    constexpr Dim_t NbSubPts{2}, NbComponents{3}, NbPixels{3};
    fc.set_nb_sub_pts(SubDivision(), NbSubPts);
    auto & vector_field{dynamic_cast<TypedField<Real> &>(
        fc.register_field<Real>("vector_field", NbComponents, SubDivision()))};
    const auto & cvector_field{vector_field};
    fc.add_pixel(0);
    fc.add_pixel(1);
    fc.add_pixel(2);

    fc.initialise();

    using VecMap_t = TypedFieldBase<Real>::EigenVec_map;
    using VecCMap_t = TypedFieldBase<Real>::EigenVec_cmap;
    VecMap_t vector{vector_field.eigen_vec()};
    VecCMap_t cvector{cvector_field.eigen_vec()};
    CHECK_EQ(vector.size(),
             vector_field.get_nb_entries() * NbComponents);
    for (int i{0}; i < vector.size(); ++i) {
      vector(i) = i;
      CHECK_EQ(vector(i), cvector(i));
    }

    for (Index_t component{0}; component < NbComponents; ++component) {
      for (Index_t sub_pt{0}; sub_pt < NbSubPts; ++sub_pt) {
        for (Index_t pixel{0}; pixel < NbPixels; ++pixel) {
          const Index_t expected{
              (component * NbSubPts + sub_pt) * NbPixels + pixel};
          CHECK_EQ(testGoodies::buffer_index(vector_field, component,
                                             sub_pt, pixel),
                   expected);
          CHECK_EQ(testGoodies::entry(cvector_field, component, sub_pt,
                                      pixel),
                   expected);
        }
      }
    }
    // The strides say the same
    const auto strides{vector_field.get_strides(IterUnit::SubPt)};
    REQUIRE_EQ(strides.size(), 3);
    CHECK_EQ(strides[0], NbSubPts * NbPixels);
    CHECK_EQ(strides[1], NbPixels);
    CHECK_EQ(strides[2], 1);
  }

  /* ---------------------------------------------------------------------- */
  //! Global fields: the pixels of a block are ordered with the last axis
  //! fastest, and a field with several component axes is flattened with
  //! the last of them fastest: the buffer is one C-ordered array
  TEST_CASE("global_fields_are_structures_of_arrays") {
    const DynGridIndex nb_grid_pts{3, 2};
    GlobalFieldCollection fc{nb_grid_pts, nb_grid_pts, DynGridIndex{0, 0},
                             FieldCollection::SubPtMap_t{{"quad", 2}}};
    auto & field{dynamic_cast<TypedField<Real> &>(
        fc.register_real_field("t", Shape_t{2, 3}, "quad"))};
    const auto strides{field.get_strides(IterUnit::SubPt)};
    REQUIRE_EQ(strides.size(), 5);
    const Index_t nb_pixels{6};
    CHECK_EQ(strides[0], 3 * 2 * nb_pixels);
    CHECK_EQ(strides[1], 2 * nb_pixels);
    CHECK_EQ(strides[2], nb_pixels);
    CHECK_EQ(strides[3], 2);
    CHECK_EQ(strides[4], 1);
    CHECK_EQ(field.get_buffer_size(), 2 * 3 * 2 * nb_pixels);
  }

  }  // namespace field_test
  TEST_SUITE_END();

}  // namespace muGrid
