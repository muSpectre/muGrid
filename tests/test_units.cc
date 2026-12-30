/**
 * @file   test_units.cc
 *
 * @author Till Junge <till.junge@altermail.ch>
 *
 * @date   24 Apr 2020
 *
 * @brief  test for the runtime (physical) units checking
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

#include "tests.hh"
#include "test_goodies.hh"

#include "core/units.hh"
#include "grid/iterators.hh"

#include <map>

namespace muGrid {

  TEST_SUITE_BEGIN("unit_checks");
  namespace unit_checks {

  /* ---------------------------------------------------------------------- */
  TEST_CASE("prime_generation") {
    const auto primes{testGoodies::generate_primes(7, 28)};
    const std::vector<Uint> primes_ref{7, 11, 13, 17, 19, 23};

    CHECK_EQ(primes_ref.size(), primes.size());

    for (auto && val_ref : akantu::zip(primes, primes_ref)) {
      const auto & val{std::get<0>(val_ref)};
      const auto & ref{std::get<1>(val_ref)};
      CHECK_EQ(ref, val);
    }
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE("gcd_test") {
    const auto primes{testGoodies::generate_primes(10, 100)};

    // check that gcd of two primes is one
    CHECK_EQ(1, compute_gcd(primes[0], primes[1]));

    // check that the gcd of two primes times a third prime is that third prime
    CHECK_EQ(
primes[2], compute_gcd(primes[0] * primes[2], primes[1] * primes[2]));
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE("fraction_reduction") {
    testGoodies::RandRange<Int> rand_int{};

    const auto primes{testGoodies::generate_primes(10, 100)};

    // trivial cases, no reduction possible
    // 1) not a fraction
    auto num{primes[0]};
    UnitExponent sub_unit(num);
    CHECK_EQ(sub_unit.get_numerator(), num);
    // 2) two primes
    auto den{primes[1]};
    sub_unit = UnitExponent(num, den);
    CHECK_EQ(sub_unit.get_numerator(), num);
    CHECK_EQ(sub_unit.get_denominator(), den);
    // 3) no common factor
    auto factor1{primes[2]};
    auto factor2{primes[3]};
    sub_unit = UnitExponent(num * factor1, den * factor2);
    CHECK_EQ(sub_unit.get_numerator(), num * factor1);
    CHECK_EQ(sub_unit.get_denominator(), den * factor2);
    // 4) denominator is zero
    CHECK_THROWS_AS(UnitExponent(num, 0), RuntimeError);
    CHECK_THROWS_AS(UnitExponent(num, 0), UnitError);

    // simple cases, just sign things
    sub_unit = UnitExponent(num, -1);
    CHECK_EQ(sub_unit.get_numerator(), -num);
    CHECK_EQ(sub_unit.get_denominator(), 1);

    // reducing cases:
    // 1) standard
    sub_unit = UnitExponent(num * factor1, den * factor1);
    CHECK_EQ(sub_unit.get_numerator(), num);
    CHECK_EQ(sub_unit.get_denominator(), den);
    // 2) with sign flip
    sub_unit = UnitExponent(num * factor1, -den * factor1);
    CHECK_EQ(sub_unit.get_numerator(), -num);
    CHECK_EQ(sub_unit.get_denominator(), den);
  }

  TEST_CASE("comparison_operators") {
    UnitExponent a{-2};
    UnitExponent b{1, 2};
    UnitExponent c{2, 3};
    UnitExponent d{1};

    CHECK_LT(a, b);
    CHECK_LT(a, c);
    CHECK_LT(a, d);

    CHECK_LT(b, c);
    CHECK_LT(b, d);

    CHECK_LT(c, d);

    CHECK(not(a < a));
    CHECK(not(b < a));
    CHECK(not(c < a));
    CHECK(not(d < a));

    CHECK(not(b < b));
    CHECK(not(c < b));
    CHECK(not(d < b));

    CHECK(not(c < c));
    CHECK(not(d < c));

    CHECK(not(d < d));
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE("unit_operations") {
    const Int num1{1};
    const Int num2{2};
    const UnitExponent a{num1};
    const UnitExponent b{num2};

    CHECK_EQ(a, a + a);
    CHECK_EQ(a, a - a);
    CHECK_EQ(b, a * a);
    CHECK_EQ(a, b / a);

    CHECK_THROWS_AS(a + b, UnitError);
    CHECK_THROWS_AS(a + b, UnitError);
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE("full_operation") {
    const Unit length{Unit::length()};
    const Unit force{Unit::mass() * Unit::length() /
                        (Unit::time() * Unit::time())};
    const Unit stress{force / length / length};

    const Unit volume{length * length * length};

    const Unit energy{force * length};

    CHECK_EQ(energy, stress * volume);

    CHECK_EQ(energy.get_temperature(), UnitExponent(0));
    CHECK_EQ(energy.get_length(), UnitExponent(2));
    CHECK_EQ(energy.get_mass(), UnitExponent(1));
    CHECK_EQ(energy.get_time(), UnitExponent(-2));
    std::string energy_ref{"l²·m·t⁻²"};
    std::stringstream energy_ostream{};
    energy_ostream << energy;
    CHECK_EQ(energy_ostream.str(), energy_ref);
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE("tag_discrimination") {
    constexpr Int SomeTag{24};
    const Unit l1{Unit::length()};
    const Unit l2{Unit::length(SomeTag)};
    const Unit t1{Unit::time()};
    const Unit t2{Unit::time(SomeTag)};

    CHECK_THROWS_AS(l1 + l2, UnitError);
    CHECK_THROWS_AS(l1 * l2, UnitError);
    CHECK_THROWS_AS(t1 * l2, UnitError);
    CHECK_THROWS_AS(t2 + l2, UnitError);

    CHECK_NOTHROW(l2 * l2);
    CHECK_NOTHROW(t2 * l2);
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE("hashability_test") {
    std::map<Unit, int> map{};
    map[Unit::length()] = 24;
  }
  }  // namespace unit_checks
  TEST_SUITE_END();

}  // namespace muGrid
