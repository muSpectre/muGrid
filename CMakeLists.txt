cmake_minimum_required(VERSION 3.22)

# Version discovery from git
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${CMAKE_SOURCE_DIR}/.git")
    execute_process(
        COMMAND ${GIT_EXECUTABLE} describe --tags --dirty --always
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE MUGRID_VERSION_STRING
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    execute_process(
        COMMAND ${GIT_EXECUTABLE} rev-parse HEAD
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE MUGRID_GIT_HASH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    execute_process(
        COMMAND ${GIT_EXECUTABLE} diff --quiet
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        RESULT_VARIABLE MUGRID_GIT_DIRTY_RESULT
    )
    if(MUGRID_GIT_DIRTY_RESULT EQUAL 0)
        set(MUGRID_GIT_DIRTY "false")
    else()
        set(MUGRID_GIT_DIRTY "true")
    endif()
else()
    # No git checkout: a build from a source archive, e.g. an offline
    # `pip install mugrid-X.Y.Z.tar.gz`. scikit-build-core passes the package
    # version, which setuptools-scm wrote into the archive's metadata when the
    # archive was made; a development version names its commit there as
    # "+g<hash>". A plain CMake build of an archive has neither.
    if(DEFINED SKBUILD_PROJECT_VERSION_FULL
            AND NOT "${SKBUILD_PROJECT_VERSION_FULL}" STREQUAL "")
        set(MUGRID_VERSION_STRING "${SKBUILD_PROJECT_VERSION_FULL}")
    else()
        set(MUGRID_VERSION_STRING "unknown")
    endif()
    string(REGEX MATCH "\\+g([0-9a-f]+)" _hash_match "${MUGRID_VERSION_STRING}")
    if(_hash_match)
        set(MUGRID_GIT_HASH "${CMAKE_MATCH_1}")
    else()
        set(MUGRID_GIT_HASH "unknown")
    endif()
    set(MUGRID_GIT_DIRTY "false")
endif()

# Extract version number for CMake project
string(REGEX MATCH "^v?([0-9]+\\.[0-9]+\\.[0-9]+)" _version_match "${MUGRID_VERSION_STRING}")
if(_version_match)
    set(MUGRID_VERSION "${CMAKE_MATCH_1}")
else()
    set(MUGRID_VERSION "0.0.0")
endif()

project(muGrid
    VERSION ${MUGRID_VERSION}
    LANGUAGES C CXX
    DESCRIPTION "MPI-parallel regular grids"
)

# Windows-specific settings
if(WIN32)
    # Prevent windows.h from defining min/max macros that conflict with std::min/max
    add_compile_definitions(NOMINMAX)
    # Reduce windows.h include size
    add_compile_definitions(WIN32_LEAN_AND_MEAN)
endif()

# GPU backend options
option(MUGRID_ENABLE_CUDA "Enable CUDA GPU support" OFF)
option(MUGRID_ENABLE_HIP "Enable HIP GPU support (AMD ROCm)" OFF)

# Enable CUDA language if requested
# This must be after project() but before the first CUDA target
if(MUGRID_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    # Default: autodetect the GPUs installed in this machine ("native", CMake 3.24+).
    # Override with -DCMAKE_CUDA_ARCHITECTURES="80;90" for a portable/multi-arch build,
    # or "all-major" for a distribution binary.
    # 70 = Volta (V100), 75 = Turing, 80 = Ampere (A100), 90 = Hopper (H100),
    # 120 = Blackwell (RTX 50xx / B100/B200).
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
            set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA architectures to compile for")
        else()
            set(CMAKE_CUDA_ARCHITECTURES "70;80;90" CACHE STRING "CUDA architectures to compile for")
        endif()
    endif()
    message(STATUS "muGrid CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
endif()

# Enable HIP language if requested
# This must be after project() but before the first HIP target
if(MUGRID_ENABLE_HIP)
    # Add ROCm path to CMAKE_PREFIX_PATH so CMake can find hip and rocfft packages
    if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" IN_LIST CMAKE_PREFIX_PATH)
        list(APPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}")
    elseif(EXISTS "/opt/rocm" AND NOT "/opt/rocm" IN_LIST CMAKE_PREFIX_PATH)
        list(APPEND CMAKE_PREFIX_PATH "/opt/rocm")
    endif()

    # If the host C++ compiler is GCC, hint Clang to use the matching GCC installation.
    # This prevents Clang from picking a newer GCC version that lacks C++ development headers
    # (e.g. gfortran-16 installed without libstdc++-16-dev alongside GCC 15).
    # Clang identifies a GCC installation by the directory that holds crtbegin.o
    # (typically <prefix>/lib/gcc/<triple>/<version>). Ask GCC for that file rather
    # than for libstdc++.so, which may live in <prefix>/lib64 and is therefore not a
    # GCC installation directory as far as Clang is concerned. The path GCC reports
    # is relative to its own driver location and contains ".." components, so
    # normalise it before handing it to Clang.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        execute_process(
            COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=crtbegin.o
            OUTPUT_VARIABLE _mugrid_gcc_crtbegin
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        if(EXISTS "${_mugrid_gcc_crtbegin}")
            get_filename_component(_mugrid_gcc_dir "${_mugrid_gcc_crtbegin}" DIRECTORY)
            get_filename_component(_mugrid_gcc_dir "${_mugrid_gcc_dir}" REALPATH)
            if(IS_DIRECTORY "${_mugrid_gcc_dir}" AND NOT CMAKE_HIP_FLAGS MATCHES "--gcc-install-dir")
                set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} --gcc-install-dir=${_mugrid_gcc_dir}" CACHE STRING "Flags used by the HIP compiler" FORCE)
            endif()
        endif()
    endif()

    enable_language(HIP)
    find_package(hip REQUIRED)
    find_package(rocfft REQUIRED)
    # Default: autodetect the GPUs installed in this machine ("native", CMake 3.24+).
    # Override with -DCMAKE_HIP_ARCHITECTURES="gfx90a;gfx942" for a portable/multi-arch build.
    # gfx906 = MI50/MI60, gfx908 = MI100, gfx90a = MI200 series, gfx942 = MI300 series
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
            set(CMAKE_HIP_ARCHITECTURES "native" CACHE STRING "HIP architectures to compile for")
        else()
            set(CMAKE_HIP_ARCHITECTURES "gfx906;gfx908;gfx90a" CACHE STRING "HIP architectures to compile for")
        endif()
    endif()
    message(STATUS "muGrid HIP architectures: ${CMAKE_HIP_ARCHITECTURES}")
endif()

# Require C++20
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Fail early, with an actionable message, if the toolchain does not provide
# the C++20 standard library features muGrid uses (<ranges>, <span>).
# Without this check, outdated compilers fail much later with a cryptic
# "fatal error: 'ranges' file not found" deep inside the build (a frequent
# support request from macOS versions whose newest Xcode predates C++20).
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
#include <ranges>
#include <span>
int main() {
    int data[]{1, 2, 3, 4};
    std::span<int> s{data};
    auto odd = s | std::views::filter([](int i) { return i % 2; });
    return static_cast<int>(std::ranges::distance(odd)) - 2;
}
" MUGRID_HAS_CXX20_STDLIB)
if(NOT MUGRID_HAS_CXX20_STDLIB)
    message(FATAL_ERROR
        "Your C++ compiler or its standard library is too old to build "
        "muGrid: C++20 library support (<ranges>, <span>) is required "
        "(since muGrid 0.97.0), but a test program using it failed to "
        "compile with '${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}' "
        "(${CMAKE_CXX_COMPILER}).\n"
        "Known-good minimum compilers: GCC 12, Clang/libc++ 15, "
        "Apple Clang 15 (Xcode 15), MSVC 19.34 (Visual Studio 2022 17.4).\n"
        "Possible remedies:\n"
        "  - Update your compiler / Xcode, or select a newer one via the "
        "CC/CXX environment variables.\n"
        "  - In a conda environment: 'conda install -c conda-forge "
        "cxx-compiler', then re-activate the environment and rebuild.\n"
        "  - On macOS versions that cannot run Xcode 15 (older than "
        "Ventura), the stock toolchain cannot build muGrid; use the conda "
        "compiler above, prebuilt wheels on a supported platform, or "
        "'pip install \"muGrid==0.96.0\"' (the last C++17 release).\n"
        "See CMakeError.log for the failing test program output.")
endif()

# Build options
option(MUGRID_ENABLE_MPI "Enable MPI support" ON)
option(MUGRID_ENABLE_KOKKOS
       "Build Kokkos into muGrid (fetched at configure time unless FETCHCONTENT_SOURCE_DIR_KOKKOS points at a copy)"
       ON)
option(MUGRID_KOKKOS_OPENMP
       "With MUGRID_ENABLE_KOKKOS: enable Kokkos' OpenMP backend next to Serial"
       OFF)
option(MUGRID_ENABLE_NETCDF "Enable NetCDF I/O" ON)
option(MUGRID_ENABLE_PYTHON "Enable Python bindings" ON)
option(MUGRID_ENABLE_TESTS "Enable tests" ON)
option(MUGRID_COUNT_HEAP_ALLOCATIONS
    "Count heap allocations of muGrid (replaces operator new; for tests)" OFF)
if(MUGRID_COUNT_HEAP_ALLOCATIONS AND WIN32)
    message(FATAL_ERROR
        "MUGRID_COUNT_HEAP_ALLOCATIONS is not available on Windows")
endif()
option(MUGRID_ENABLE_EXAMPLES "Enable examples" ON)

# Set default build type
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

# Optimize for the build machine's CPU. OFF by default: wheels and other
# redistributable binaries must stay baseline-ISA portable. Turning it ON lets
# the autovectorized kernels (stiffness apply, sensitivity, linalg) use the
# full SIMD width of the local CPU (e.g. AVX2/AVX-512 on x86-64, where the
# baseline is SSE2); on arm64, NEON is already baseline.
option(MUGRID_NATIVE_ARCH
       "Tune generated code for this machine's CPU (-march=native / -mcpu=native); resulting binaries are not portable"
       OFF)
if(MUGRID_NATIVE_ARCH)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-march=native" MUGRID_HAS_MARCH_NATIVE)
    if(MUGRID_HAS_MARCH_NATIVE)
        add_compile_options(-march=native)
    else()
        check_cxx_compiler_flag("-mcpu=native" MUGRID_HAS_MCPU_NATIVE)
        if(MUGRID_HAS_MCPU_NATIVE)
            add_compile_options(-mcpu=native)
        else()
            message(WARNING
                "MUGRID_NATIVE_ARCH requested but the compiler supports "
                "neither -march=native nor -mcpu=native; ignoring")
        endif()
    endif()
endif()

# Code coverage instrumentation (defines the MUGRID_ENABLE_COVERAGE option and
# the mugrid::coverage interface target used by the library and test targets)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(Coverage)

# Include FetchContent for downloading dependencies
include(FetchContent)

# Kokkos, built into muGrid: one copy per process, static, with hidden
# symbols, so that it cannot mix with a Kokkos another package brings along.
# It is therefore always built from source as part of this build and never
# taken from an installation. Offline (no network at configure time): unpack
# the Kokkos sources of the version below and pass
# -DFETCHCONTENT_SOURCE_DIR_KOKKOS=<that directory>.
set(MUGRID_KOKKOS_FETCH_VERSION 5.3.1)
if(MUGRID_ENABLE_KOKKOS)
    # EXCLUDE_FROM_ALL: Kokkos is part of muGrid's binaries and is not
    # installed next to them (its headers, its archives, its CMake package)
    if(CMAKE_VERSION VERSION_LESS 3.28)
        FetchContent_Declare(
            kokkos
            GIT_REPOSITORY https://github.com/kokkos/kokkos.git
            GIT_TAG ${MUGRID_KOKKOS_FETCH_VERSION}
            GIT_SHALLOW TRUE
        )
    else()
        FetchContent_Declare(
            kokkos
            GIT_REPOSITORY https://github.com/kokkos/kokkos.git
            GIT_TAG ${MUGRID_KOKKOS_FETCH_VERSION}
            GIT_SHALLOW TRUE
            EXCLUDE_FROM_ALL
        )
    endif()
    set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_OPENMP ${MUGRID_KOKKOS_OPENMP} CACHE BOOL "" FORCE)
    # A device backend next to muGrid's own: Kokkos is then compiled as the
    # CUDA or HIP language of CMake, like muGrid's device sources (and not
    # through a compiler wrapper), for exactly one GPU architecture. Kokkos
    # takes it from CMAKE_CUDA_ARCHITECTURES or CMAKE_HIP_ARCHITECTURES if that
    # names one (below), or from -DKokkos_ARCH_...=ON, and otherwise detects
    # that of the GPU it is configured on.
    set(MUGRID_KOKKOS_DEVICE_LANGUAGE "")
    if(MUGRID_ENABLE_CUDA)
        set(MUGRID_KOKKOS_DEVICE_LANGUAGE CUDA)
    elseif(MUGRID_ENABLE_HIP)
        set(MUGRID_KOKKOS_DEVICE_LANGUAGE HIP)
    endif()
    # Forced both ways: a build directory that is reconfigured without
    # CUDA or HIP, or from one to the other, must not keep a backend
    set(Kokkos_ENABLE_CUDA OFF CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_HIP OFF CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE OFF CACHE BOOL "" FORCE)
    if(MUGRID_KOKKOS_DEVICE_LANGUAGE)
        if(CMAKE_VERSION VERSION_LESS 3.25.2)
            message(FATAL_ERROR
                    "Kokkos with CUDA or HIP needs CMake 3.25.2 or newer; "
                    "-DMUGRID_ENABLE_KOKKOS=OFF builds without Kokkos")
        endif()
        set(Kokkos_ENABLE_${MUGRID_KOKKOS_DEVICE_LANGUAGE} ON
            CACHE BOOL "" FORCE)
        set(Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE ON CACHE BOOL "" FORCE)
        if(MUGRID_ENABLE_HIP)
            # rocThrust only serves Kokkos' sort and scan algorithms, which
            # muGrid does not use; not needing it keeps the ROCm packages
            # a build depends on to those of muGrid's own HIP code
            set(Kokkos_ENABLE_ROCTHRUST OFF CACHE BOOL
                "Kokkos algorithms use rocThrust")
        endif()
    endif()
    include(KokkosArchitecture)
    set(Kokkos_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_BENCHMARKS OFF CACHE BOOL "" FORCE)
    # Static, position independent (it ends up in the Python module) and
    # with hidden symbols; only for Kokkos' own targets
    set(_mugrid_kokkos_settings
        BUILD_SHARED_LIBS CMAKE_POSITION_INDEPENDENT_CODE
        CMAKE_CXX_VISIBILITY_PRESET CMAKE_CUDA_VISIBILITY_PRESET
        CMAKE_HIP_VISIBILITY_PRESET CMAKE_VISIBILITY_INLINES_HIDDEN)
    foreach(_setting IN LISTS _mugrid_kokkos_settings)
        if(DEFINED ${_setting})
            set(_mugrid_saved_${_setting} "${${_setting}}")
        endif()
    endforeach()
    set(BUILD_SHARED_LIBS OFF)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    set(CMAKE_CXX_VISIBILITY_PRESET hidden)
    set(CMAKE_CUDA_VISIBILITY_PRESET hidden)
    set(CMAKE_HIP_VISIBILITY_PRESET hidden)
    set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
    if(CMAKE_VERSION VERSION_LESS 3.28)
        FetchContent_GetProperties(kokkos)
        if(NOT kokkos_POPULATED)
            FetchContent_Populate(kokkos)
            add_subdirectory(${kokkos_SOURCE_DIR} ${kokkos_BINARY_DIR}
                             EXCLUDE_FROM_ALL)
        endif()
    else()
        FetchContent_MakeAvailable(kokkos)
    endif()
    foreach(_setting IN LISTS _mugrid_kokkos_settings)
        if(DEFINED _mugrid_saved_${_setting})
            set(${_setting} "${_mugrid_saved_${_setting}}")
            unset(_mugrid_saved_${_setting})
        else()
            unset(${_setting})
        endif()
    endforeach()
    # The one GPU architecture Kokkos was configured for: muGrid's sources
    # that include Kokkos must be compiled for the same one
    set(MUGRID_KOKKOS_DEVICE_ARCHITECTURES "")
    if(MUGRID_KOKKOS_DEVICE_LANGUAGE)
        get_directory_property(
            MUGRID_KOKKOS_DEVICE_ARCHITECTURES
            DIRECTORY ${kokkos_SOURCE_DIR}
            DEFINITION KOKKOS_${MUGRID_KOKKOS_DEVICE_LANGUAGE}_ARCHITECTURES)
        if(NOT MUGRID_KOKKOS_DEVICE_ARCHITECTURES)
            message(FATAL_ERROR
                    "Kokkos did not settle on a GPU architecture; name one, "
                    "e.g. -DCMAKE_CUDA_ARCHITECTURES=80 or "
                    "-DKokkos_ARCH_AMPERE80=ON")
        endif()
        string(TOUPPER "${MUGRID_KOKKOS_DEVICE_ARCHITECTURES}" _settled)
        if(MUGRID_KOKKOS_ASKED_ARCHITECTURES MATCHES "[0-9]" AND
           NOT MUGRID_KOKKOS_ASKED_ARCHITECTURES STREQUAL _settled)
            message(WARNING
                    "GPU architecture ${MUGRID_KOKKOS_ASKED_ARCHITECTURES} is "
                    "asked for, but Kokkos is configured for "
                    "${MUGRID_KOKKOS_DEVICE_ARCHITECTURES}, by an option "
                    "Kokkos_ARCH_... or an earlier run of CMake in this build "
                    "directory. Start from an empty one to change it")
        endif()
        message(STATUS
                "Kokkos ${MUGRID_KOKKOS_DEVICE_LANGUAGE} backend for "
                "architecture ${MUGRID_KOKKOS_DEVICE_ARCHITECTURES}; muGrid's "
                "device sources are compiled for it alone")
    endif()
    message(STATUS "Kokkos ${MUGRID_KOKKOS_FETCH_VERSION} is built into muGrid "
                   "(OpenMP backend: ${MUGRID_KOKKOS_OPENMP})")
endif()

# Find or fetch Eigen3
# Version of Eigen that is required, and fetched if it is not installed
set(MUGRID_EIGEN_FETCH_VERSION 5.0.1)
find_package(Eigen3 ${MUGRID_EIGEN_FETCH_VERSION} QUIET)
if(NOT Eigen3_FOUND)
    message(STATUS "Eigen3 not found, fetching from GitLab...")
    FetchContent_Declare(
        eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG ${MUGRID_EIGEN_FETCH_VERSION}
        GIT_SHALLOW TRUE
    )
    # Disable Eigen's tests and examples to avoid polluting our test suite
    set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(eigen)
    # Treat the fetched Eigen headers as SYSTEM includes so their (harmless)
    # SIMD warnings do not flood our build log (e.g. the AVX sign-change
    # remarks emitted by nvc++/GCC). find_package already marks them SYSTEM.
    if(TARGET eigen)
        get_target_property(_eigen_inc eigen INTERFACE_INCLUDE_DIRECTORIES)
        if(_eigen_inc)
            set_target_properties(eigen PROPERTIES
                INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_eigen_inc}")
        endif()
    endif()
    # Restore BUILD_TESTING for muGrid's own tests
    set(BUILD_TESTING ON CACHE BOOL "" FORCE)
    set(MUGRID_EIGEN_FROM_FETCHCONTENT TRUE)
else()
    set(MUGRID_EIGEN_FROM_FETCHCONTENT FALSE)
endif()

# MPI support
if(MUGRID_ENABLE_MPI)
    find_package(MPI)
    if(MPI_FOUND)
        message(STATUS "MPI found: ${MPI_CXX_COMPILER}")
    else()
        set(MUGRID_ENABLE_MPI OFF)
        message(STATUS "MPI not found, building without MPI support")
    endif()
endif()

# NetCDF support
if(MUGRID_ENABLE_NETCDF)
    if(MUGRID_ENABLE_MPI)
        # Look for parallel NetCDF (PnetCDF)
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(PNETCDF pnetcdf QUIET)
        endif()
        if(PNETCDF_FOUND)
            set(MUGRID_NETCDF_LIBRARIES ${PNETCDF_LINK_LIBRARIES})
            set(MUGRID_NETCDF_INCLUDE_DIRS ${PNETCDF_INCLUDE_DIRS})
            message(STATUS "PnetCDF found")
        else()
            set(MUGRID_ENABLE_NETCDF OFF)
            message(STATUS "PnetCDF not found, building without NetCDF support")
        endif()
    else()
        # Look for serial NetCDF - try pkg-config first, then CMake find_package
        set(NETCDF_FOUND FALSE)
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(NETCDF netcdf QUIET)
        endif()
        if(NETCDF_FOUND)
            set(MUGRID_NETCDF_LIBRARIES ${NETCDF_LINK_LIBRARIES})
            set(MUGRID_NETCDF_INCLUDE_DIRS ${NETCDF_INCLUDE_DIRS})
            message(STATUS "NetCDF found via pkg-config")
        else()
            # Fallback to CMake find_package (works on Windows with CMake config files)
            find_package(netCDF QUIET CONFIG)
            if(netCDF_FOUND)
                set(MUGRID_NETCDF_LIBRARIES netCDF::netcdf)
                # Extract include directories from the imported target for use by other targets
                get_target_property(_netcdf_include_dirs netCDF::netcdf INTERFACE_INCLUDE_DIRECTORIES)
                if(_netcdf_include_dirs)
                    set(MUGRID_NETCDF_INCLUDE_DIRS "${_netcdf_include_dirs}")
                else()
                    set(MUGRID_NETCDF_INCLUDE_DIRS "")
                endif()
                set(NETCDF_FOUND TRUE)
                message(STATUS "NetCDF found via CMake config")
            else()
                set(MUGRID_ENABLE_NETCDF OFF)
                message(STATUS "NetCDF not found, building without NetCDF support")
            endif()
        endif()
    endif()
endif()

# Python bindings dependencies
if(MUGRID_ENABLE_PYTHON)
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

    # Find or fetch pybind11
    find_package(pybind11 2.11 QUIET)
    if(NOT pybind11_FOUND)
        message(STATUS "pybind11 not found, fetching from GitHub...")
        FetchContent_Declare(
            pybind11
            GIT_REPOSITORY https://github.com/pybind/pybind11.git
            GIT_TAG v2.13.6
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(pybind11)
        set(MUGRID_PYBIND11_FROM_FETCHCONTENT TRUE)
    else()
        set(MUGRID_PYBIND11_FROM_FETCHCONTENT FALSE)
    endif()

    # Fetch DLPack header for zero-copy array exchange
    message(STATUS "Fetching DLPack header...")
    set(CMAKE_POLICY_VERSION_MINIMUM 3.5 CACHE INTERNAL "Set minimum policy version for DLPack header")
    # Disable DLPack's mock target (uses posix_memalign which doesn't exist on Windows)
    set(BUILD_MOCK OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        dlpack
        GIT_REPOSITORY https://github.com/dmlc/dlpack.git
        GIT_TAG v1.0
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(dlpack)
endif()

# Print configuration summary
message(STATUS "--------------------")
message(STATUS "muGrid configuration")
message(STATUS "  Version        : ${MUGRID_VERSION_STRING}")

# Eigen version
if(MUGRID_EIGEN_FROM_FETCHCONTENT)
    message(STATUS "  Eigen          : ${MUGRID_EIGEN_FETCH_VERSION} (fetched)")
elseif(TARGET Eigen3::Eigen)
    get_target_property(_eigen_version Eigen3::Eigen INTERFACE_EIGEN_VERSION)
    if(_eigen_version)
        message(STATUS "  Eigen          : ${_eigen_version}")
    else()
        message(STATUS "  Eigen          : ${Eigen3_VERSION}")
    endif()
else()
    message(STATUS "  Eigen          : ${Eigen3_VERSION}")
endif()

# CUDA version
if(MUGRID_ENABLE_CUDA)
    message(STATUS "  CUDA           : ON - ${CUDAToolkit_VERSION}")
else()
    message(STATUS "  CUDA           : OFF")
endif()

# HIP version
if(MUGRID_ENABLE_HIP)
    if(hip_VERSION)
        message(STATUS "  ROCm/HIP       : ON - ${hip_VERSION}")
    elseif(HIP_VERSION)
        message(STATUS "  ROCm/HIP       : ON - ${HIP_VERSION}")
    elseif(CMAKE_HIP_COMPILER_VERSION)
        message(STATUS "  ROCm/HIP       : ON - ${CMAKE_HIP_COMPILER_VERSION}")
    else()
        message(STATUS "  ROCm/HIP       : ON")
    endif()
else()
    message(STATUS "  ROCm/HIP       : OFF")
endif()

# MPI version
if(MUGRID_ENABLE_MPI)
    if(MPI_CXX_VERSION)
        message(STATUS "  MPI            : ON - MPI ${MPI_CXX_VERSION}")
    else()
        message(STATUS "  MPI            : ON")
    endif()
else()
    message(STATUS "  MPI            : OFF")
endif()

# NetCDF version
if(MUGRID_ENABLE_NETCDF)
    if(MUGRID_ENABLE_MPI)
        if(PNETCDF_VERSION)
            message(STATUS "  Parallel NetCDF: ON - PnetCDF ${PNETCDF_VERSION}")
        else()
            message(STATUS "  Parallel NetCDF: ON")
        endif()
    else()
        if(NETCDF_VERSION)
            message(STATUS "  Unidata NetCDF : ON - NetCDF ${NETCDF_VERSION}")
        else()
            message(STATUS "  Unidata NetCDF : ON")
        endif()
    endif()
else()
    if(MUGRID_ENABLE_MPI)
        message(STATUS "  Parallel NetCDF: OFF")
    else()
        message(STATUS "  Unidata NetCDF : OFF")
    endif()
endif()

# Python bindings version
if(MUGRID_ENABLE_PYTHON)
    message(STATUS "  Python bindings: ON - Python ${Python_VERSION}")
    if(MUGRID_PYBIND11_FROM_FETCHCONTENT)
        message(STATUS "  pybind11       : 2.13.6 (fetched)")
    elseif(pybind11_VERSION)
        message(STATUS "  pybind11       : ${pybind11_VERSION}")
    endif()
else()
    message(STATUS "  Python bindings: OFF")
endif()

message(STATUS "  Tests          : ${MUGRID_ENABLE_TESTS}")
message(STATUS "  Examples       : ${MUGRID_ENABLE_EXAMPLES}")
message(STATUS "  Coverage       : ${MUGRID_ENABLE_COVERAGE}")
message(STATUS "--------------------")

# Add subdirectories
# How the library is built, for version::build_info(): substituted into
# src/libmugrid/version.cc.skeleton
set(MUGRID_BUILD_COMPILER
    "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
set(MUGRID_BUILD_GPU_RUNTIME "")
if(MUGRID_ENABLE_CUDA)
    set(MUGRID_BUILD_GPU_RUNTIME "CUDA ${CUDAToolkit_VERSION}")
elseif(MUGRID_ENABLE_HIP)
    if(hip_VERSION)
        set(MUGRID_BUILD_GPU_RUNTIME "ROCm/HIP ${hip_VERSION}")
    elseif(HIP_VERSION)
        set(MUGRID_BUILD_GPU_RUNTIME "ROCm/HIP ${HIP_VERSION}")
    else()
        set(MUGRID_BUILD_GPU_RUNTIME
            "ROCm/HIP ${CMAKE_HIP_COMPILER_VERSION}")
    endif()
endif()
set(MUGRID_BUILD_EIGEN "${Eigen3_VERSION}")
if(MUGRID_EIGEN_FROM_FETCHCONTENT)
    set(MUGRID_BUILD_EIGEN "${MUGRID_EIGEN_FETCH_VERSION}")
endif()

# What changes the generated code besides compiler and build type. Benchmark
# results are replayed from a cache only for a build that agrees here, so an
# instrumented build never passes for a plain one.
set(MUGRID_BUILD_OPTIONS "CXXFLAGS=${CMAKE_CXX_FLAGS}")
# The flags of the build type; with a multi-config generator those of every
# configuration, of which `build_type` names the one that was built
if(CMAKE_CONFIGURATION_TYPES)
    set(_mugrid_configs ${CMAKE_CONFIGURATION_TYPES})
else()
    set(_mugrid_configs ${CMAKE_BUILD_TYPE})
endif()
foreach(_config IN LISTS _mugrid_configs)
    string(TOUPPER "${_config}" _config)
    string(APPEND MUGRID_BUILD_OPTIONS
           "; CXXFLAGS_${_config}=${CMAKE_CXX_FLAGS_${_config}}")
endforeach()
# What MUGRID_NATIVE_ARCH added, which is not part of the flags above
if(MUGRID_NATIVE_ARCH AND MUGRID_HAS_MARCH_NATIVE)
    string(APPEND MUGRID_BUILD_OPTIONS "; arch=-march=native")
elseif(MUGRID_NATIVE_ARCH AND MUGRID_HAS_MCPU_NATIVE)
    string(APPEND MUGRID_BUILD_OPTIONS "; arch=-mcpu=native")
else()
    string(APPEND MUGRID_BUILD_OPTIONS "; arch=default")
endif()
# Kokkos, if it is built in, and its backends
if(MUGRID_ENABLE_KOKKOS)
    set(_mugrid_kokkos_backends "Serial")
    if(MUGRID_KOKKOS_OPENMP)
        string(APPEND _mugrid_kokkos_backends ", OpenMP")
    endif()
    if(MUGRID_KOKKOS_DEVICE_LANGUAGE)
        string(APPEND _mugrid_kokkos_backends
               ", ${MUGRID_KOKKOS_DEVICE_LANGUAGE}")
    endif()
    string(APPEND MUGRID_BUILD_OPTIONS
           "; kokkos=${MUGRID_KOKKOS_FETCH_VERSION} (${_mugrid_kokkos_backends})")
else()
    string(APPEND MUGRID_BUILD_OPTIONS "; kokkos=OFF")
endif()
# The GPU kernels are compiled by another compiler with flags of its own
foreach(_gpu IN ITEMS CUDA HIP)
    if(MUGRID_ENABLE_${_gpu})
        string(APPEND MUGRID_BUILD_OPTIONS
               "; ${_gpu}_COMPILER=${CMAKE_${_gpu}_COMPILER_ID} ${CMAKE_${_gpu}_COMPILER_VERSION}"
               "; ${_gpu}FLAGS=${CMAKE_${_gpu}_FLAGS}")
        foreach(_config IN LISTS _mugrid_configs)
            string(TOUPPER "${_config}" _config)
            string(APPEND MUGRID_BUILD_OPTIONS
                   "; ${_gpu}FLAGS_${_config}=${CMAKE_${_gpu}_FLAGS_${_config}}")
        endforeach()
        # With Kokkos the library is compiled for Kokkos' architecture alone
        set(_gpu_architectures "${CMAKE_${_gpu}_ARCHITECTURES}")
        if(MUGRID_KOKKOS_DEVICE_ARCHITECTURES)
            set(_gpu_architectures "${MUGRID_KOKKOS_DEVICE_ARCHITECTURES}")
        endif()
        string(APPEND MUGRID_BUILD_OPTIONS
               "; ${_gpu}_ARCHITECTURES=${_gpu_architectures}")
    endif()
endforeach()
string(APPEND MUGRID_BUILD_OPTIONS "; coverage=${MUGRID_ENABLE_COVERAGE}")
# The value becomes a C++ string literal
string(REPLACE "\\" "\\\\" MUGRID_BUILD_OPTIONS "${MUGRID_BUILD_OPTIONS}")
string(REPLACE "\"" "\\\"" MUGRID_BUILD_OPTIONS "${MUGRID_BUILD_OPTIONS}")

add_subdirectory(src)

if(MUGRID_ENABLE_PYTHON)
    add_subdirectory(language_bindings)
endif()

if(MUGRID_ENABLE_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(MUGRID_ENABLE_EXAMPLES)
    add_subdirectory(examples)
endif()

# Install CMake config files for downstream projects
include(CMakePackageConfigHelpers)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/muGridConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/muGridConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/muGridConfig.cmake"
    INSTALL_DESTINATION lib/cmake/muGrid
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/muGridConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/muGridConfigVersion.cmake"
    DESTINATION lib/cmake/muGrid
)

install(EXPORT muGridTargets
    FILE muGridTargets.cmake
    NAMESPACE muGrid::
    DESTINATION lib/cmake/muGrid
)
