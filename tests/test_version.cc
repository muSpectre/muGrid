/**
 * @file   test_version.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   31 Dec 2026
 *
 * @brief  Tests for what the library reports about its build
 *
 * Copyright © 2026 Lars Pastewka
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
#include "core/version.hh"

#include <cctype>
#include <string>

namespace muGrid {

  TEST_SUITE_BEGIN("version_tests");
  namespace version_tests {

  //! Benchmark results are stored with these values; a key that goes
  //! missing would silently leave a column of the database blank.
  TEST_CASE("build_info_keys") {
    const auto info{version::build_info()};
    CHECK_EQ(info.size(), 5);
    for (const char * key :
         {"compiler", "build_type", "gpu_runtime", "eigen", "options"}) {
      CAPTURE(key);
      CHECK_EQ(info.count(key), 1);
    }
  }

  //! CMake always knows the compiler: "<identification> <version>"
  TEST_CASE("build_info_names_the_compiler") {
    const std::string compiler{version::build_info().at("compiler")};
    const auto space{compiler.rfind(' ')};
    REQUIRE_NE(space, std::string::npos);
    CHECK_GT(space, 0);
    REQUIRE_LT(space + 1, compiler.size());
    CHECK(std::isdigit(static_cast<unsigned char>(compiler[space + 1])));
  }

  //! The options tell an instrumented build from a plain one
  TEST_CASE("build_info_options_name_flags_and_coverage") {
    const std::string options{version::build_info().at("options")};
    CHECK_EQ(options.rfind("CXXFLAGS=", 0), 0);
    CHECK_NE(options.find("; arch="), std::string::npos);
    CHECK_NE(options.find("; coverage="), std::string::npos);
  }

  //! A GPU toolkit is named exactly by the builds that use one
  TEST_CASE("build_info_gpu_runtime_matches_the_build") {
    const std::string gpu_runtime{version::build_info().at("gpu_runtime")};
#if defined(MUGRID_ENABLE_CUDA)
    CHECK_EQ(gpu_runtime.rfind("CUDA ", 0), 0);
#elif defined(MUGRID_ENABLE_HIP)
    CHECK_EQ(gpu_runtime.rfind("ROCm/HIP ", 0), 0);
#else
    CHECK(gpu_runtime.empty());
#endif
  }

  }  // namespace version_tests
  TEST_SUITE_END();

}  // namespace muGrid
