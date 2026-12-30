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
    CHECK_EQ(strides[0], 1);
    CHECK_EQ(strides[1], MDim * MDim);
    CHECK_EQ(strides[2], MDim * MDim * len);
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
        testGoodies::rel_error(field.eigen_pixel(), clone.eigen_pixel())};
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

    // check the strides returned by the field, Pixel iterator
    auto strides{pixel_field.get_strides(IterUnit::Pixel)};
    CHECK_EQ(strides.size(), 3);
    CHECK_EQ(strides[0], 1);
    CHECK_EQ(strides[1], NbComponent);
    CHECK_EQ(strides[2], NbComponent * len);
    strides = nodal_field.get_strides(IterUnit::Pixel);
    CHECK_EQ(strides.size(), 3);
    CHECK_EQ(strides[0], 1);
    CHECK_EQ(strides[1], NbComponent * NbNode);
    CHECK_EQ(strides[2], NbComponent * NbNode * len);
    strides = quad_field.get_strides(IterUnit::Pixel);
    CHECK_EQ(strides.size(), 3);
    CHECK_EQ(strides[0], 1);
    CHECK_EQ(strides[1], NbComponent * NbQuad);
    CHECK_EQ(strides[2], NbComponent * NbQuad * len);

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

    // check the strides returned by the field, SubPt iterator
    strides = pixel_field.get_strides(IterUnit::SubPt);
    CHECK_EQ(strides.size(), 4);
    CHECK_EQ(strides[0], 1);
    CHECK_EQ(strides[1], NbComponent);
    CHECK_EQ(strides[2], NbComponent);
    CHECK_EQ(strides[3], NbComponent * len);
    strides = nodal_field.get_strides(IterUnit::SubPt);
    CHECK_EQ(strides.size(), 4);
    CHECK_EQ(strides[0], 1);
    CHECK_EQ(strides[1], NbComponent);
    CHECK_EQ(strides[2], NbComponent * NbNode);
    CHECK_EQ(strides[3], NbComponent * NbNode * len);
    strides = quad_field.get_strides(IterUnit::SubPt);
    CHECK_EQ(strides.size(), 4);
    CHECK_EQ(strides[0], 1);
    CHECK_EQ(strides[1], NbComponent);
    CHECK_EQ(strides[2], NbComponent * NbQuad);
    CHECK_EQ(strides[3], NbComponent * NbQuad * len);

    // check element size option
    constexpr size_t elsize{5};
    strides = quad_field.get_strides(IterUnit::SubPt, elsize);
    CHECK_EQ(strides.size(), 4);
    CHECK_EQ(strides[0], elsize);
    CHECK_EQ(strides[1], NbComponent * elsize);
    CHECK_EQ(strides[2], NbComponent * NbQuad * elsize);
    CHECK_EQ(strides[3], NbComponent * NbQuad * len * elsize);
  }

  TEST_CASE("TypedField_local_filling") {
    static const std::string pixel{"pixel"};
    static const std::string quad{"quad"};
    static const std::string nodal{"nodal"};
    LocalFieldCollection fc{Unknown};
    constexpr Dim_t NbComponents{3}, NbQuadPts{4};
    auto & scalar_field{dynamic_cast<TypedField<Real> &>(
        fc.register_field<Real>("scalar_field", 1, quad))};
    auto & vector_field{dynamic_cast<TypedField<Real> &>(
        fc.register_field<Real>("vector_field", NbComponents, quad))};
    const bool is_same_type{scalar_field.get_type_descriptor() ==
                             type_to_descriptor<Real>()};
    CHECK(is_same_type);

    CHECK_THROWS_AS(scalar_field.push_back(Real{3}), FieldError);
    Eigen::Matrix<Real, 1, 1> scalar_mat{};
    scalar_mat.setZero();
    CHECK_THROWS_AS(scalar_field.push_back(scalar_mat.array()), FieldError);

    fc.set_nb_sub_pts(quad, NbQuadPts);
    scalar_field.push_back(Real{3});
    scalar_field.push_back(scalar_mat.array());

    CHECK_THROWS_AS(vector_field.push_back(Real{3}), FieldError);

    Eigen::Matrix<Real, NbComponents, 1> vector_mat{};
    vector_mat.setZero();
    vector_field.push_back(vector_mat.array());
    vector_field.push_back(vector_mat.Ones().array());

    CHECK_THROWS_AS(fc.initialise(), FieldCollectionError);
    CHECK_EQ(vector_field.get_nb_entries(),
             scalar_field.get_nb_entries());
    CHECK_THROWS_AS(fc.initialise(), FieldCollectionError);
    fc.add_pixel(0);
    CHECK_THROWS_AS(fc.initialise(), FieldCollectionError);
    fc.add_pixel(1);
    CHECK_NOTHROW(fc.initialise());
  }

  TEST_CASE("TypedField_globel_not_filling") {
    GlobalFieldCollection fc{twoD};
    const std::string quad{"quad"};
    constexpr Dim_t NbComponents{3};
    auto & scalar_field{dynamic_cast<TypedField<Real> &>(
        fc.register_field<Real>("scalar_field", 1, quad))};
    auto & vector_field{dynamic_cast<TypedField<Real> &>(
        fc.register_field<Real>("vector_field", NbComponents, quad))};

    CHECK_THROWS_AS(scalar_field.push_back(3.7), FieldError);
    Eigen::Matrix<Real, NbComponents, 1> vector_mat{};
    vector_mat.setZero();
    CHECK_THROWS_AS(vector_field.push_back(vector_mat.array()), FieldError);
  }

  TEST_CASE_FIXTURE(LocalFieldBasicFixture, "set_zero") {
    constexpr Dim_t NbSubPts{3}, NbComponents{4};
    fc.set_nb_sub_pts(SubDivision(), NbSubPts);
    auto & scalar_field{dynamic_cast<TypedField<Real> &>(
        fc.register_field<Real>("scalar_field", 1, SubDivision()))};
    auto & vector_field{dynamic_cast<TypedField<Real> &>(
        fc.register_field<Real>("vector_field", NbComponents, SubDivision()))};
    scalar_field.push_back(1);
    vector_field.push_back(Eigen::Array<Real, NbComponents, 1>::Ones());
    fc.add_pixel(24);
    fc.initialise();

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

  TEST_CASE_FIXTURE(LocalFieldBasicFixture, "eigen_maps") {
    constexpr Dim_t NbSubPts{2}, NbComponents{3};
    fc.set_nb_sub_pts(SubDivision(), NbSubPts);
    auto & vector_field{dynamic_cast<TypedField<Real> &>(
        fc.register_field<Real>("vector_field", NbComponents, SubDivision()))};
    const auto & cvector_field{vector_field};
    fc.add_pixel(0);
    fc.add_pixel(1);
    fc.add_pixel(2);

    fc.initialise();

    using Map_t = TypedFieldBase<Real>::Eigen_map;
    using CMap_t = TypedFieldBase<Real>::Eigen_cmap;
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

    Map_t quad_map{vector_field.eigen_sub_pt()};
    CMap_t quad_cmap{cvector_field.eigen_sub_pt()};
    CHECK_EQ(quad_cmap.cols(), vector_field.get_nb_entries());
    CHECK_EQ(quad_cmap.rows(), NbComponents);
    for (int i{0}; i < quad_cmap.rows(); ++i) {
      for (int j{0}; j < quad_cmap.cols(); ++j) {
        CHECK_EQ(quad_map(i, j), quad_cmap(i, j));
        CHECK_EQ(quad_map(i, j), i + NbComponents * j);
      }
    }

    Map_t pixel_map{vector_field.eigen_pixel()};
    CMap_t pixel_cmap{cvector_field.eigen_pixel()};
    CHECK_EQ(pixel_cmap.cols(),
             cvector_field.get_nb_entries() / NbSubPts);
    CHECK_EQ(pixel_cmap.rows(), NbComponents * NbSubPts);
    for (int i{0}; i < pixel_cmap.rows(); ++i) {
      for (int j{0}; j < pixel_cmap.cols(); ++j) {
        CHECK_EQ(pixel_map(i, j), pixel_cmap(i, j));
        CHECK_EQ(pixel_map(i, j), i + NbComponents * NbSubPts * j);
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  //! Per-pixel Eigen maps are column-major matrices with one pixel per
  //! column: the array-of-structures layout. On structure-of-arrays storage
  //! they used to read entries of different pixels silently (audit L7).
  TEST_CASE("eigen_pixel_map_refuses_soa_storage") {
    const DynGridIndex nb_grid_pts{3, 2};
    GlobalFieldCollection soa{nb_grid_pts, nb_grid_pts, DynGridIndex{0, 0},
                              FieldCollection::SubPtMap_t{{"quad", 2}},
                              StorageOrder::StructureOfArrays};
    auto & field{dynamic_cast<TypedField<Real> &>(
        soa.register_real_field("v", 3, "quad"))};
    CHECK_THROWS_AS(field.eigen_pixel(), FieldError);
    CHECK_THROWS_AS(field.eigen_sub_pt(), FieldError);
    CHECK_NOTHROW(field.eigen_vec());  // flat, layout-independent

    GlobalFieldCollection aos{nb_grid_pts, nb_grid_pts, DynGridIndex{0, 0},
                              FieldCollection::SubPtMap_t{{"quad", 2}},
                              StorageOrder::ArrayOfStructures};
    auto & aos_field{dynamic_cast<TypedField<Real> &>(
        aos.register_real_field("v", 3, "quad"))};
    CHECK_NOTHROW(aos_field.eigen_pixel());
  }

  }  // namespace field_test
  TEST_SUITE_END();

}  // namespace muGrid
