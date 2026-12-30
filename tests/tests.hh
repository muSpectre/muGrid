/**
 * @file   tests.hh
 *
 * @author Till Junge <till.junge@epfl.ch>
 *
 * @date   10 May 2017
 *
 * @brief  common defs for tests
 *
 * Copyright © 2017 Till Junge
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
 * * Boston, MA 02111-1307, USA.
 *
 * Additional permission under GNU GPL version 3 section 7
 *
 * If you modify this Program, or any covered work, by linking or combining it
 * with proprietary FFT implementations or numerical libraries, containing parts
 * covered by the terms of those libraries' licenses, the licensors of this
 * Program grant you additional permission to convey the resulting work.
 *
 */
#ifndef TESTS_LIBMUGRID_TESTS_HH_
#define TESTS_LIBMUGRID_TESTS_HH_

#include <doctest/doctest.h>

#include "core/types.hh"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <tuple>

/**
 * A test case that runs once for every fixture type in `types`, a
 * `std::tuple` of fixtures: `TEST_CASE_FIXTURE_TEMPLATE(Fix, Fixtures, "name")
 * { ... }`. The body is a member function of a class derived from the fixture,
 * which it knows as `Fix`: members are reached as `Fix::member` or
 * `this->member`. doctest has fixtures and typed test cases, but not both in
 * one macro.
 */
#define TEST_CASE_FIXTURE_TEMPLATE(Fix, types, name)                           \
  MUGRID_TEST_CASE_FIXTURE_TEMPLATE_IMPL(                                      \
      Fix, types, name, DOCTEST_ANONYMOUS(MuGridFixtureTemplate_))

#define MUGRID_TEST_CASE_FIXTURE_TEMPLATE_IMPL(Fix, types, name, anon)         \
  namespace {                                                                  \
    template <typename Fix>                                                    \
    struct anon : public Fix {                                                 \
      void test_body();                                                        \
    };                                                                         \
  }                                                                            \
  TEST_CASE_TEMPLATE_DEFINE(name, Fix, DOCTEST_CAT(anon, _id)) {               \
    anon<Fix> test_case;                                                       \
    test_case.test_body();                                                     \
  }                                                                            \
  TEST_CASE_TEMPLATE_APPLY(DOCTEST_CAT(anon, _id), types);                     \
  template <typename Fix>                                                      \
  void anon<Fix>::test_body()

/**
 * Unlike a suite of Boost.Test, `TEST_SUITE_BEGIN` opens no namespace. Follow
 * it by a namespace of the suite's name: two files that define a fixture of
 * the same name in the same namespace violate the one-definition rule, and
 * the linker silently picks one of the two for both.
 */

namespace muGrid {

  constexpr Real tol = 1e-12;
  constexpr Real finite_diff_tol = 1e-7;

  /**
   * Comparison up to a relative tolerance, given as a fraction (not in
   * percent): `CHECK_EQ(a, RelApprox(b, 1e-12))` holds if |a - b| is at most
   * the tolerance times the smaller of |a| and |b|. There is no absolute part,
   * so zero equals only zero. Infinities and NaN equal nothing.
   * `doctest::Approx` is not a substitute: it adds 1 to the magnitudes, which
   * makes it an absolute tolerance for values much smaller than one.
   */
  class RelApprox {
   public:
    RelApprox(Real value, Real rel_tol) : value{value}, rel_tol{rel_tol} {}

    friend bool operator==(Real lhs, const RelApprox & rhs) {
      return std::isfinite(lhs) and std::isfinite(rhs.value) and
             std::abs(lhs - rhs.value) <=
                 rhs.rel_tol * std::min(std::abs(lhs), std::abs(rhs.value));
    }

    friend std::ostream & operator<<(std::ostream & os,
                                     const RelApprox & approx) {
      const auto precision{os.precision(17)};
      os << approx.value;
      os.precision(precision);
      return os << " (relative tolerance " << approx.rel_tol << ")";
    }

   private:
    Real value;
    Real rel_tol;
  };

}  // namespace muGrid

#endif  // TESTS_LIBMUGRID_TESTS_HH_
