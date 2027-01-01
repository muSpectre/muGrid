/**
 * @file   field_test_fixtures.hh
 *
 * @author Till Junge <till.junge@altermail.ch>
 *
 * @date   17 May 2020
 *
 * @brief  Useful fixtures to perform tests on pre-created fields,
 *         and field_collections
 *
 * Copyright © 2020 Till Junge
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

#ifndef TESTS_LIBMUGRID_FIELD_TEST_FIXTURES_HH_
#define TESTS_LIBMUGRID_FIELD_TEST_FIXTURES_HH_

#include "tests.hh"
#include "field/field_typed.hh"
#include "collection/field_collection_global.hh"
#include "collection/field_collection_local.hh"

namespace muGrid {
  struct BaseFixture {
    constexpr static Dim_t NbQuadPts{2};
    constexpr static Dim_t Dim{threeD};
    static std::string sub_division_tag() { return "sub_div_tag"; }
  };

  struct GlobalFieldCollectionFixture : public BaseFixture {
    GlobalFieldCollectionFixture() : fc{BaseFixture::Dim} {
      GridIndex<BaseFixture::Dim> nb_domain_grid_pts{2, 2, 3};
      GridIndex<BaseFixture::Dim> nb_subdomain_grid_pts{2, 2, 3};
      this->fc.initialise(nb_domain_grid_pts, nb_subdomain_grid_pts);
      this->fc.set_nb_sub_pts(sub_division_tag(), NbQuadPts);
    }
    GlobalFieldCollection fc;
    constexpr static Dim_t size{12};
  };

  struct LocalFieldCollectionFixture : public BaseFixture {
    LocalFieldCollectionFixture() : fc{BaseFixture::Dim} {
      this->fc.add_pixel(0);
      this->fc.add_pixel(11);
      this->fc.add_pixel(102);
      this->fc.set_nb_sub_pts(sub_division_tag(), NbQuadPts);
      this->fc.initialise();
    }
    LocalFieldCollection fc;
    constexpr static size_t size{3};
  };
}  // namespace muGrid

#endif  // TESTS_LIBMUGRID_FIELD_TEST_FIXTURES_HH_
