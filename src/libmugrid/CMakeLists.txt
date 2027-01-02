# Configure version.cc from skeleton
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/version.cc.skeleton"
    "${CMAKE_CURRENT_BINARY_DIR}/version.cc"
    @ONLY
)

# Define version variables for the skeleton
set(GIT_IS_DIRTY "${MUGRID_GIT_DIRTY}")
set(GIT_COMMIT_DESCRIBE "${MUGRID_VERSION_STRING}")
set(GIT_HEAD_SHA1 "${MUGRID_GIT_HASH}")

# Re-configure with proper variable substitution
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/version.cc.skeleton"
    "${CMAKE_CURRENT_BINARY_DIR}/version.cc"
    @ONLY
)

# Source files for libmuGrid
set(MUGRID_SOURCES
    # core/
    core/exception.cc
    core/enums.cc
    core/environment.cc
    core/runtime.cc
    # kokkos/ (compiled in every build; without Kokkos they only refuse)
    kokkos/kokkos_runtime.cc
    kokkos/kokkos_kernels.cc
    kokkos/kokkos_linalg.cc
    kokkos/kokkos_fourier.cc
    kokkos/kokkos_operators.cc
    core/units.cc
    core/type_descriptor.cc
    # grid/
    grid/pixels.cc
    grid/strides.cc
    # field/
    field/field.cc
    field/field_typed.cc
    field/state_field.cc
    # collection/
    collection/field_collection.cc
    collection/field_collection_global.cc
    collection/field_collection_local.cc
    # mpi/
    mpi/communicator.cc
    mpi/mpi_environment.cc
    mpi/cartesian_communicator.cc
    mpi/cartesian_decomposition.cc
    # operators/
        operators/generic.cc
        operators/laplace.cc
        operators/nodal_moments.cc
        operators/transfer.cc
        operators/variable_stencil.cc
        operators/solids/isotropic_stiffness_2d.cc
        operators/solids/isotropic_stiffness_3d.cc
    # io/
    io/dataset.cc
    # memory/
    memory/device.cc
    memory/device_alloc.cc
    memory/memory_plan.cc
    memory/memory_info.cc
    memory/allocation_profiler.cc
    mpi/gpu_aware_mpi.cc
    # util/
    # linalg/
    linalg/linalg_host.cc
    linalg/block_thomas.cc
    linalg/green_symbol.cc
    # fft/
    fft/pocketfft_backend.cc
    fft/transpose.cc
    fft/fft_utils.cc
    fft/fft_engine_base.cc
    fft/fft_engine.cc
    "${CMAKE_CURRENT_BINARY_DIR}/version.cc"
)

# Add NetCDF source if available
if(MUGRID_ENABLE_NETCDF)
    list(APPEND MUGRID_SOURCES io/file_io_netcdf.cc)
    list(APPEND MUGRID_SOURCES io/dataset_netcdf.cc)
endif()

# Add MPI-specific sources
if(MUGRID_ENABLE_MPI)
    list(APPEND MUGRID_SOURCES mpi/type_descriptor_mpi.cc)
endif()

# Add GPU backend sources if CUDA or HIP is available
if(MUGRID_ENABLE_CUDA)
    list(APPEND MUGRID_SOURCES fft/cufft_backend.cc)
    list(APPEND MUGRID_SOURCES operators/generic_gpu.cc)
    list(APPEND MUGRID_SOURCES operators/laplace_gpu.cc)
    list(APPEND MUGRID_SOURCES operators/transfer_gpu.cc)
    list(APPEND MUGRID_SOURCES operators/variable_stencil_gpu.cc)
    list(APPEND MUGRID_SOURCES operators/nodal_moments_gpu.cc)
    list(APPEND MUGRID_SOURCES operators/fem_gradient_gpu.cc)
    list(APPEND MUGRID_SOURCES operators/solids/isotropic_stiffness_gpu.cc)
    list(APPEND MUGRID_SOURCES linalg/linalg_gpu.cc)
    list(APPEND MUGRID_SOURCES linalg/block_thomas_gpu.cc)
    list(APPEND MUGRID_SOURCES linalg/block_matvec_gpu.cc)
    list(APPEND MUGRID_SOURCES linalg/pcr_gpu.cc)
    list(APPEND MUGRID_SOURCES linalg/green_symbol_gpu.cc)
    list(APPEND MUGRID_SOURCES mpi/ghost_accumulate_gpu.cc)
    # Mark .cc files to be compiled as CUDA
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/fft/cufft_backend.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/operators/generic_gpu.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/operators/laplace_gpu.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/operators/transfer_gpu.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/operators/variable_stencil_gpu.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/operators/nodal_moments_gpu.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/operators/fem_gradient_gpu.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/operators/solids/isotropic_stiffness_gpu.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/linalg/linalg_gpu.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/linalg/block_thomas_gpu.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/linalg/block_matvec_gpu.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/linalg/pcr_gpu.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/linalg/green_symbol_gpu.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/mpi/ghost_accumulate_gpu.cc
        PROPERTIES LANGUAGE CUDA
    )
elseif(MUGRID_ENABLE_HIP)
    list(APPEND MUGRID_SOURCES fft/rocfft_backend.cc)
    list(APPEND MUGRID_SOURCES operators/generic_gpu.cc)
    list(APPEND MUGRID_SOURCES operators/laplace_gpu.cc)
    list(APPEND MUGRID_SOURCES operators/transfer_gpu.cc)
    list(APPEND MUGRID_SOURCES operators/variable_stencil_gpu.cc)
    list(APPEND MUGRID_SOURCES operators/nodal_moments_gpu.cc)
    list(APPEND MUGRID_SOURCES operators/fem_gradient_gpu.cc)
    list(APPEND MUGRID_SOURCES operators/solids/isotropic_stiffness_gpu.cc)
    list(APPEND MUGRID_SOURCES linalg/linalg_gpu.cc)
    list(APPEND MUGRID_SOURCES linalg/block_thomas_gpu.cc)
    list(APPEND MUGRID_SOURCES linalg/block_matvec_gpu.cc)
    list(APPEND MUGRID_SOURCES linalg/pcr_gpu.cc)
    list(APPEND MUGRID_SOURCES linalg/green_symbol_gpu.cc)
    list(APPEND MUGRID_SOURCES mpi/ghost_accumulate_gpu.cc)
    # Mark .cc files to be compiled as HIP
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/fft/rocfft_backend.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/operators/generic_gpu.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/operators/laplace_gpu.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/operators/transfer_gpu.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/operators/variable_stencil_gpu.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/operators/nodal_moments_gpu.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/operators/fem_gradient_gpu.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/operators/solids/isotropic_stiffness_gpu.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/linalg/linalg_gpu.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/linalg/block_thomas_gpu.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/linalg/block_matvec_gpu.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/linalg/pcr_gpu.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/linalg/green_symbol_gpu.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/mpi/ghost_accumulate_gpu.cc
        PROPERTIES LANGUAGE HIP
    )
endif()

# Create static library; it is compiled position-independent (below) so it
# can be linked into the shared Python extension module
add_library(muGrid STATIC ${MUGRID_SOURCES})

# The build type, for version::build_info(). A definition and not a
# configure-time substitution: with a multi-config generator (Visual Studio,
# Xcode, Ninja Multi-Config) one build tree holds several configurations and
# CMAKE_BUILD_TYPE is empty.
target_compile_definitions(muGrid PRIVATE "MUGRID_BUILD_CONFIG=\"$<CONFIG>\"")

# Set library properties
set_target_properties(muGrid PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    POSITION_INDEPENDENT_CODE ON
)

# Include directories
target_include_directories(muGrid
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/core>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/grid>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/field>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/collection>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/mpi>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/operators>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/operators/solids>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/io>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/util>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/memory>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/fft>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/linalg>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/benchmark>
        $<INSTALL_INTERFACE:include>
)

# Count every allocation from the heap that muGrid makes (operator new is
# replaced in whatever muGrid is linked into): for the tests that no kernel
# allocates behind the back of the memory plan.
if(MUGRID_COUNT_HEAP_ALLOCATIONS)
    set_source_files_properties(memory/memory_plan.cc PROPERTIES
        COMPILE_DEFINITIONS MUGRID_COUNT_HEAP_ALLOCATIONS)
endif()

# Kokkos, built in. Only the sources in kokkos/ include it, and they are
# compiled with hidden visibility like Kokkos itself: what they instantiate
# from Kokkos' headers must not be exported from the Python module, where a
# second Kokkos in the process could bind to it.
if(MUGRID_ENABLE_KOKKOS)
    target_compile_definitions(muGrid PUBLIC MUGRID_WITH_KOKKOS)
    target_link_libraries(muGrid PUBLIC Kokkos::kokkos)
    set_source_files_properties(
        kokkos/kokkos_runtime.cc kokkos/kokkos_kernels.cc
            kokkos/kokkos_linalg.cc kokkos/kokkos_fourier.cc
            kokkos/kokkos_operators.cc
        PROPERTIES COMPILE_OPTIONS
        "-fvisibility=hidden;-fvisibility-inlines-hidden")
    if(MUGRID_KOKKOS_DEVICE_LANGUAGE)
        # With a device backend Kokkos is a library of the CUDA or HIP
        # language: what includes it is compiled as that language, for the
        # architecture Kokkos was configured for. The property holds for
        # the target, hence for muGrid's own device sources too.
        set_source_files_properties(
            kokkos/kokkos_runtime.cc kokkos/kokkos_kernels.cc
            kokkos/kokkos_linalg.cc kokkos/kokkos_fourier.cc
            kokkos/kokkos_operators.cc
            PROPERTIES LANGUAGE ${MUGRID_KOKKOS_DEVICE_LANGUAGE})
        set_property(
            TARGET muGrid
            PROPERTY ${MUGRID_KOKKOS_DEVICE_LANGUAGE}_ARCHITECTURES
                     ${MUGRID_KOKKOS_DEVICE_ARCHITECTURES})
        set_property(
            TARGET muGrid
            PROPERTY ${MUGRID_KOKKOS_DEVICE_LANGUAGE}_STANDARD 20)
    endif()
    if(UNIX AND NOT APPLE)
        target_link_libraries(muGrid PUBLIC ${CMAKE_DL_LIBS})
    endif()
endif()

# Link Eigen3
target_link_libraries(muGrid PUBLIC Eigen3::Eigen)

# Propagate code-coverage instrumentation (no-op unless MUGRID_ENABLE_COVERAGE).
# PUBLIC so the flags also reach targets that link muGrid (tests, bindings).
target_link_libraries(muGrid PUBLIC mugrid::coverage)

# Compile definitions
if(MUGRID_ENABLE_MPI)
    target_compile_definitions(muGrid PUBLIC WITH_MPI)
    target_link_libraries(muGrid PUBLIC MPI::MPI_CXX)

    # Which GPU-support queries the MPI library provides (mpi/gpu_aware_mpi.cc).
    # Probed by compiling and linking against the MPI in use, so that no MPI
    # implementation is named: whichever queries exist are asked at run time.
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_LIBRARIES MPI::MPI_CXX)
    set(CMAKE_REQUIRED_QUIET ON)
    check_cxx_source_compiles("
        #include <mpi.h>
        #include <mpi-ext.h>
        int main() { return 0; }" MUGRID_HAVE_MPI_EXT_H)
    if(MUGRID_HAVE_MPI_EXT_H)
        set(_mugrid_mpi_headers "#include <mpi.h>\n#include <mpi-ext.h>\n")
    else()
        set(_mugrid_mpi_headers "#include <mpi.h>\n")
    endif()
    set(_mugrid_mpi_queries)
    foreach(_gpu cuda rocm hip)
        string(TOUPPER ${_gpu} _GPU)
        check_cxx_source_compiles("${_mugrid_mpi_headers}
            int main() { return MPIX_Query_${_gpu}_support(); }"
            MUGRID_HAVE_MPIX_QUERY_${_GPU}_SUPPORT)
        if(MUGRID_HAVE_MPIX_QUERY_${_GPU}_SUPPORT)
            list(APPEND _mugrid_mpi_queries MPIX_Query_${_gpu}_support)
        endif()
    endforeach()
    check_cxx_source_compiles("${_mugrid_mpi_headers}
        int main() {
            int a{0}, b{0};
            MPIX_GPU_query_support(MPIX_GPU_SUPPORT_CUDA, &a);
            MPIX_GPU_query_support(MPIX_GPU_SUPPORT_HIP, &b);
            return a + b;
        }" MUGRID_HAVE_MPIX_GPU_QUERY_SUPPORT)
    if(MUGRID_HAVE_MPIX_GPU_QUERY_SUPPORT)
        list(APPEND _mugrid_mpi_queries MPIX_GPU_query_support)
    endif()
    unset(CMAKE_REQUIRED_LIBRARIES)
    unset(CMAKE_REQUIRED_QUIET)
    foreach(_flag MUGRID_HAVE_MPI_EXT_H
                  MUGRID_HAVE_MPIX_QUERY_CUDA_SUPPORT
                  MUGRID_HAVE_MPIX_QUERY_ROCM_SUPPORT
                  MUGRID_HAVE_MPIX_QUERY_HIP_SUPPORT
                  MUGRID_HAVE_MPIX_GPU_QUERY_SUPPORT)
        if(${_flag})
            target_compile_definitions(muGrid PRIVATE ${_flag})
        endif()
    endforeach()
    if(_mugrid_mpi_queries)
        message(STATUS "MPI GPU-support queries: ${_mugrid_mpi_queries}")
    else()
        message(STATUS "MPI GPU-support queries: none (set "
                       "MUGRID_GPU_AWARE_MPI=1 at run time for a GPU-aware MPI)")
    endif()
endif()

if(MUGRID_ENABLE_NETCDF)
    target_compile_definitions(muGrid PUBLIC WITH_NETCDF_IO)
    target_include_directories(muGrid PRIVATE ${MUGRID_NETCDF_INCLUDE_DIRS})
    target_link_libraries(muGrid PRIVATE ${MUGRID_NETCDF_LIBRARIES})
endif()

# CUDA support
if(MUGRID_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(muGrid PUBLIC MUGRID_ENABLE_CUDA)
    # Link CUDA libraries privately (only needed at link time)
    target_link_libraries(muGrid PRIVATE CUDA::cudart CUDA::cufft)
    # But expose CUDA include directories publicly since headers like array.hh
    # include cuda_runtime.h when MUGRID_ENABLE_CUDA is defined
    target_include_directories(muGrid PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_options(muGrid PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    )
endif()

# HIP/ROCm support
if(MUGRID_ENABLE_HIP)
    target_compile_definitions(muGrid PUBLIC MUGRID_ENABLE_HIP)
    # HIP headers require the platform to be defined when not using hipcc
    target_compile_definitions(muGrid PUBLIC __HIP_PLATFORM_AMD__)
    # Link native rocFFT (not hipFFT) for better stride support in 3D MPI FFTs
    target_link_libraries(muGrid PRIVATE hip::host roc::rocfft)
    # Some ROCm installations don't properly set include dirs on the hip::host target
    # Derive ROCm root from hip_DIR and add include path explicitly
    get_filename_component(ROCM_PATH "${hip_DIR}/../../.." ABSOLUTE)
    target_include_directories(muGrid PUBLIC ${ROCM_PATH}/include)
endif()

# Optional libraries for some systems
find_library(DL_LIBRARY dl)
if(DL_LIBRARY)
    target_link_libraries(muGrid PRIVATE ${DL_LIBRARY})
endif()

find_library(EXECINFO_LIBRARY execinfo)
if(EXECINFO_LIBRARY)
    target_link_libraries(muGrid PRIVATE ${EXECINFO_LIBRARY})
endif()

# Windows-specific libraries for stack trace support
if(WIN32)
    target_link_libraries(muGrid PRIVATE dbghelp)
endif()

# Installation
# Build list of targets to export (muGrid + any FetchContent dependencies).
# mugrid_coverage is a no-op INTERFACE target that muGrid links PUBLIC, so it
# must be part of the same export set.
set(_MUGRID_INSTALL_TARGETS muGrid mugrid_coverage)
if(MUGRID_EIGEN_FROM_FETCHCONTENT)
    list(APPEND _MUGRID_INSTALL_TARGETS eigen)
endif()

install(TARGETS ${_MUGRID_INSTALL_TARGETS}
    EXPORT muGridTargets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
)

# Install header files for each subdirectory
foreach(subdir core grid field collection mpi operators io util memory fft linalg benchmark kokkos)
    file(GLOB MUGRID_${subdir}_HEADERS "${subdir}/*.hh")
    install(FILES ${MUGRID_${subdir}_HEADERS}
        DESTINATION include/libmugrid/${subdir}
    )
endforeach()

# Install pocketfft header
install(FILES fft/pocketfft/pocketfft_hdronly.h
    DESTINATION include/libmugrid/fft/pocketfft
)

# Install operators/solids headers
file(GLOB MUGRID_SOLIDS_HEADERS "operators/solids/*.hh")
install(FILES ${MUGRID_SOLIDS_HEADERS}
    DESTINATION include/libmugrid/operators/solids
)
