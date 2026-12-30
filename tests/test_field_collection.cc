/**
 * @file   test_field_collection.cc
 *
 * @author Till Junge <till.junge@altermail.ch>
 *
 * @date   11 Aug 2019
 *
 * @brief  Tests for FieldCollection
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

#include "collection/field_collection_global.hh"
#include "collection/field_collection_local.hh"
#include "field/field_map_static.hh"
#include "field/field_typed.hh"
#include "grid/iterators.hh"
#include "grid/index_ops.hh"

#include "test_goodies.hh"

namespace muGrid {

  TEST_SUITE_BEGIN("field_collection_test");
  namespace field_collection_test {

  template <Dim_t DimS>
  struct GlobalFCFixture {
    constexpr static Dim_t spatial_dimension() { return DimS; }
    GlobalFieldCollection fc{DimS};
    static std::string sub_division_tag() { return "tag"; }
  };

  using GlobalFCFixtures =
      std::tuple<GlobalFCFixture<twoD>, GlobalFCFixture<threeD>>;

  struct LocalFCFixture {
    static std::string sub_division_tag() { return "tag"; }
    LocalFieldCollection fc{Unknown};
  };

  /* ---------------------------------------------------------------------- */
  template <Dim_t DimS, FieldCollection::ValidityDomain Domain, Dim_t NbSubPts_>
  struct FC_multi_fixture {
    using FC_t =
        std::conditional_t<(Domain == FieldCollection::ValidityDomain::Global),
                           GlobalFieldCollection, LocalFieldCollection>;
    static constexpr Dim_t SpatialDimension{DimS};
    constexpr static Dim_t NbSubPts{NbSubPts_};
    static const std::string sub_division_tag() { return "tag"; }

    FC_t fc{DimS};

    FC_multi_fixture() {
      this->fc.set_nb_sub_pts(sub_division_tag(), NbSubPts);
    }

    RealField & t4_field{dynamic_cast<RealField &>(fc.register_real_field(
        "Tensorfield real o4", ipow(SpatialDimension, 4), sub_division_tag()))};
    IntField & t2_field{dynamic_cast<IntField &>(fc.register_int_field(
        "Tensorfield integer o2", ipow(SpatialDimension, 2),
        sub_division_tag()))};
    UintField & scalar_field{dynamic_cast<UintField &>(fc.register_uint_field(
        "Scalar unsigned integer", 1, sub_division_tag()))};
    ComplexField & matrix_field{dynamic_cast<ComplexField &>(
        fc.register_complex_field("Matrixfield Complex sdim × nb_quad_pts",
                                  SpatialDimension * NbSubPts,
                                  sub_division_tag()))};
  };

  /* ---------------------------------------------------------------------- */
  template <Dim_t DimS, FieldCollection::ValidityDomain Domain, Dim_t NbSubPts_>
  constexpr Dim_t FC_multi_fixture<DimS, Domain, NbSubPts_>::SpatialDimension;

  /* ---------------------------------------------------------------------- */
  template <Dim_t DimS, FieldCollection::ValidityDomain Domain, Dim_t NbSubPts_>
  constexpr Dim_t FC_multi_fixture<DimS, Domain, NbSubPts_>::NbSubPts;

  /* ---------------------------------------------------------------------- */
  using mult_collections = std::tuple<
      FC_multi_fixture<twoD, FieldCollection::ValidityDomain::Global,
                       OneQuadPt>,
      FC_multi_fixture<threeD, FieldCollection::ValidityDomain::Global,
                       OneQuadPt>,
      FC_multi_fixture<twoD, FieldCollection::ValidityDomain::Local,
                       OneQuadPt>>;
  using mult_collections_global = std::tuple<
      FC_multi_fixture<twoD, FieldCollection::ValidityDomain::Global,
                       OneQuadPt>,
      FC_multi_fixture<threeD, FieldCollection::ValidityDomain::Global,
                       OneQuadPt>>;

  using mult_collections_local = std::tuple<FC_multi_fixture<
      twoD, FieldCollection::ValidityDomain::Local, OneQuadPt>>;

  TEST_CASE("FieldCollection_construction") {
    CHECK_NOTHROW(LocalFieldCollection{Unknown});
    using GlobalFieldCollection2d = GlobalFieldCollection;
    CHECK_NOTHROW(GlobalFieldCollection2d{twoD});
  }

  // the following test only tests members of the FieldCollection base class,
  // so it is not necessary to test it on both LocalFieldCollection
  // GlobalFieldCollection
  TEST_CASE_FIXTURE_TEMPLATE(Fix, GlobalFCFixtures, "registration_test") {
    CHECK(Fix::fc.get_domain() ==
          FieldCollection::ValidityDomain::Global);
    const std::string right_name{"right name"}, wrong_name{"wrong name"};
    auto & field{Fix::fc.register_real_field(right_name, OneQuadPt,
                                             this->sub_division_tag())};
    const bool should_be_true{Fix::fc.field_exists(right_name)};
    const bool should_be_false{Fix::fc.field_exists(wrong_name)};
    CHECK_EQ(true, should_be_true);
    CHECK_EQ(false, should_be_false);
    CHECK_EQ(Unknown, field.get_nb_entries());
    CHECK_THROWS_AS(
      Fix::fc.register_real_field(right_name, 24, this->sub_division_tag()),
      FieldCollectionError);
    Fix::fc.real_field(right_name, 1, this->sub_division_tag());
    CHECK_THROWS_AS(
      Fix::fc.real_field(right_name, 25, this->sub_division_tag()),
      FieldCollectionError);
  }

  // the following test only tests members of the FieldCollection base class,
  // so it is not necessary to test it on both LocalFieldCollection
  // GlobalFieldCollection
  TEST_CASE("local_registration_test") {
    LocalFieldCollection fc{Unknown};
    const std::string field_tag{"field_tag"};
    CHECK(fc.get_domain() == FieldCollection::ValidityDomain::Local);
    const std::string right_name{"right name"}, wrong_name{"wrong name"};
    auto & field{
        fc.template register_field<Real>(right_name, OneQuadPt, field_tag)};
    const bool should_be_true{fc.field_exists(right_name)};
    const bool should_be_false{fc.field_exists(wrong_name)};
    CHECK_EQ(true, should_be_true);
    CHECK_EQ(false, should_be_false);
    CHECK_EQ(Unknown, field.get_nb_entries());
  }

  TEST_CASE_FIXTURE_TEMPLATE(Fix, GlobalFCFixtures, "initialisation_test_global") {
    GridIndex<Fix::spatial_dimension()> nb_domain_grid_pts{};
    GridIndex<Fix::spatial_dimension()> nb_subdomain_grid_pts{};
    for (int i{0}; i < Fix::spatial_dimension(); ++i) {
      const auto nb_grid{2 * i + 1};
      nb_domain_grid_pts[i] = nb_grid;
      nb_subdomain_grid_pts[i] = nb_grid;
    }
    CcoordOps::Pixels pixels{nb_subdomain_grid_pts};
    CHECK(not Fix::fc.is_initialised());
    CHECK_NOTHROW(
 Fix::fc.initialise(nb_domain_grid_pts, nb_subdomain_grid_pts));
    CHECK(Fix::fc.is_initialised());

    //! double initialisation is forbidden
    CHECK_THROWS_AS(
      Fix::fc.initialise(nb_domain_grid_pts, nb_subdomain_grid_pts),
      FieldCollectionError);

    // Compare stored pixel coordinates with reference
    auto & fc_pixels = Fix::fc.get_pixels_with_ghosts();
    for (auto && [idx, ref_coord] : pixels.enumerate()) {
      auto stored_coord = fc_pixels.get_coord(idx);
      for (int i{0}; i < Fix::spatial_dimension(); ++i) {
        CHECK_EQ(stored_coord[i], ref_coord[i]);
      }
    }
  }

  TEST_CASE_FIXTURE(LocalFCFixture, "initialisation_test_local") {
    constexpr Dim_t NbPixels{6};
    constexpr Dim_t NbQuad{3};
    std::array<Dim_t, NbPixels> indices{0, 12, 46, 548, 6877, 54862};
    CHECK_EQ(fc.has_nb_sub_pts(sub_division_tag()), false);
    for (const auto & index : indices) {
      fc.add_pixel(index);
    }
    fc.set_nb_sub_pts(sub_division_tag(), NbQuad);
    auto & field = fc.register_int_field("intfield", 1, sub_division_tag());
    CHECK_EQ(fc.has_nb_sub_pts(sub_division_tag()), true);
    CHECK_NOTHROW(fc.initialise());
    CHECK_THROWS_AS(fc.initialise(), FieldCollectionError);
    CHECK_EQ(NbPixels * NbQuad, field.get_nb_entries());
    for (auto && tup : akantu::zip(fc.get_pixel_indices(), indices)) {
      auto && stored_id{std::get<0>(tup)};
      auto && ref_id{std::get<1>(tup)};
      CHECK_EQ(stored_id, ref_id);
    }
  }

  TEST_CASE_FIXTURE_TEMPLATE(Fix, GlobalFCFixtures, "iteration_test_global") {
    GridIndex<Fix::spatial_dimension()> nb_domain_grid_pts{};
    GridIndex<Fix::spatial_dimension()> nb_subdomain_grid_pts{};
    constexpr Dim_t NbQuad{3};
    for (int i{0}; i < Fix::spatial_dimension(); ++i) {
      const auto nb_grid{2 * i + 1};
      nb_domain_grid_pts[i] = nb_grid;
      nb_subdomain_grid_pts[i] = nb_grid;
    }
    Fix::fc.set_nb_sub_pts(this->sub_division_tag(), NbQuad);
    Fix::fc.initialise(nb_domain_grid_pts, nb_subdomain_grid_pts);

    for (auto && tup : akantu::enumerate(Fix::fc.get_pixel_indices())) {
      auto && counter{std::get<0>(tup)};
      auto && pixel_index{std::get<1>(tup)};
      CHECK_EQ(counter, pixel_index);
    }
    for (auto && tup : akantu::enumerate(
             Fix::fc.get_sub_pt_indices(this->sub_division_tag()))) {
      auto && counter{std::get<0>(tup)};
      auto && quad_pt_index{std::get<1>(tup)};
      CHECK_EQ(counter, quad_pt_index);
    }
  }

  TEST_CASE_FIXTURE(LocalFCFixture, "iteration_test_local") {
    constexpr Dim_t NbPixels{2};
    constexpr Dim_t NbQuad{3};
    std::array<Dim_t, NbPixels> pixel_indices{0, 12};
    std::array<Dim_t, NbPixels * NbQuad> quad_pt_indices{};
    size_t counter{};
    for (const auto & pixel_index : pixel_indices) {
      for (Dim_t i{0}; i < NbQuad; ++i, ++counter) {
        quad_pt_indices[counter] = pixel_index * NbQuad + i;
      }
    }
    for (const auto & index : pixel_indices) {
      fc.add_pixel(index);
    }
    fc.set_nb_sub_pts(sub_division_tag(), NbQuad);

    for (auto && tup : akantu::zip(fc.get_pixel_indices(), pixel_indices)) {
      auto && stored_id{std::get<0>(tup)};
      auto && ref_id{std::get<1>(tup)};
      CHECK_EQ(stored_id, ref_id);
    }

    for (auto && tup : akantu::zip(fc.get_sub_pt_indices(sub_division_tag()),
                                   quad_pt_indices)) {
      auto && stored_id{std::get<0>(tup)};
      auto && ref_id{std::get<1>(tup)};
      CHECK_EQ(stored_id, ref_id);
    }
  }

  TEST_CASE_FIXTURE_TEMPLATE(Fix, GlobalFCFixtures, "global_clone") {
    GridIndex<Fix::spatial_dimension()> nb_domain_grid_pts{};
    GridIndex<Fix::spatial_dimension()> nb_subdomain_grid_pts{};
    constexpr Dim_t NbQuad{3};
    for (int i{0}; i < Fix::spatial_dimension(); ++i) {
      const auto nb_grid{2 * i + 1};
      nb_domain_grid_pts[i] = nb_grid;
      nb_subdomain_grid_pts[i] = nb_grid;
    }
    Fix::fc.set_nb_sub_pts(this->sub_division_tag(), NbQuad);
    Fix::fc.initialise(nb_domain_grid_pts, nb_subdomain_grid_pts);

    auto fc2{Fix::fc.get_empty_clone()};
    CHECK_EQ(fc2.get_nb_sub_pts(this->sub_division_tag()),
             Fix::fc.get_nb_sub_pts(this->sub_division_tag()));
    CHECK_EQ(fc2.get_spatial_dim(), Fix::fc.get_spatial_dim());
    CHECK_EQ(fc2.get_nb_pixels(), Fix::fc.get_nb_pixels());
  }

  TEST_CASE_FIXTURE(LocalFCFixture, "local_clone") {
    constexpr Dim_t NbPixels{2};
    constexpr Dim_t NbQuad{3};
    std::array<Dim_t, NbPixels> pixel_indices{0, 12};

    for (const auto & index : pixel_indices) {
      fc.add_pixel(index);
    }
    fc.set_nb_sub_pts(sub_division_tag(), NbQuad);

    auto fc2{fc.get_empty_clone()};
    CHECK_EQ(fc2.get_nb_sub_pts(sub_division_tag()),
             fc.get_nb_sub_pts(sub_division_tag()));
    CHECK_EQ(fc2.get_nb_pixels(), fc.get_nb_pixels());
    CHECK_EQ(fc2.get_spatial_dim(), fc.get_spatial_dim());
  }

  TEST_CASE_FIXTURE_TEMPLATE(F, mult_collections, "multi_field_test") {
    // possible maptypes for Real T4 fields

    using T_TFM1_t =
        T4FieldMap<Real, Mapping::Const, F::SpatialDimension, IterUnit::SubPt>;
    using T_TFM2_t = T2FieldMap<Real, Mapping::Const,
                                ipow(F::SpatialDimension, 2), IterUnit::SubPt>;
    using T4_Map_t =
        MatrixFieldMap<Real, Mapping::Mut, ipow(F::SpatialDimension, 4),
                       F::NbSubPts, IterUnit::Pixel>;

    // impossible maptypes for Real tensor fields
    using T_SFM_t = ScalarFieldMap<Real, Mapping::Mut, IterUnit::SubPt>;
    using T_MFM_t =
        MatrixFieldMap<Real, Mapping::Mut, ipow(F::SpatialDimension, 4),
                       F::NbSubPts + 1, IterUnit::Pixel>;
    using T_MFMw1_t =
        MatrixFieldMap<Int, Mapping::Mut, ipow(F::SpatialDimension, 4),
                       F::NbSubPts, IterUnit::Pixel>;
    const std::string T_name{"Tensorfield real o4"};
    const std::string T_name_w{"TensorField Real o4 wrongname"};

    CHECK_THROWS_AS(T_SFM_t(F::fc.get_field(T_name)), FieldMapError);
    CHECK_NOTHROW(T_TFM1_t(F::fc.get_field(T_name)));
    CHECK_NOTHROW(T_TFM2_t(F::fc.get_field(T_name)));
    CHECK_NOTHROW(T4_Map_t(F::fc.get_field(T_name)));
    CHECK_THROWS_AS(T4_Map_t(F::fc.get_field(T_name_w)),
                    FieldCollectionError);
    CHECK_THROWS_AS(T_MFM_t(F::fc.get_field(T_name)), FieldMapError);
    CHECK_THROWS_AS(T_MFMw1_t(F::fc.get_field(T_name)), FieldError);
    CHECK_THROWS_AS(T_SFM_t(F::fc.get_field(T_name_w)), FieldCollectionError);
  }

  TEST_CASE_FIXTURE_TEMPLATE(F, mult_collections_local, "init_test_loca_with_push_back") {
    constexpr int nb_pix{7};
    using stype = Eigen::Array<Real, ipow(F::SpatialDimension, 4), 1>;
    auto & field{RealField::safe_cast(F::fc.get_field("Tensorfield real o4"),
                                      ipow(F::SpatialDimension, 4),
                                      this->sub_division_tag())};
    field.push_back(stype());
    // global indices must be distinct: add_pixel rejects duplicates
    for (int i = 0; i < nb_pix; ++i) {
      F::fc.add_pixel(static_cast<size_t>(i));
    }

    // adding the same global index a second time must be rejected
    CHECK_THROWS_AS(F::fc.add_pixel(size_t{0}), FieldCollectionError);

    CHECK_THROWS_AS(F::fc.initialise(), FieldCollectionError);
    for (int i = 0; i < nb_pix - 1; ++i) {
      field.push_back(stype());
    }
    CHECK_NOTHROW(F::fc.initialise());
  }

  }  // namespace field_collection_test
  TEST_SUITE_END();

}  // namespace muGrid
