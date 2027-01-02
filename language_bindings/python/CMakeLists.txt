# Python bindings source files
set(MUGRID_PYTHON_SOURCES
    bind_py_module.cc
    bind_py_common_mugrid.cc
    array_exchange.cc
    bind_py_communicator.cc
    bind_py_device.cc
    bind_py_decomposition.cc
    bind_py_operators.cc
    bind_py_field.cc
    bind_py_state_field.cc
    bind_py_field_collection.cc
    bind_py_file_io.cc
    bind_py_fft.cc
    bind_py_linalg.cc
    bind_py_kokkos.cc
)

# Create Python module
# pybind11's "extras" turn on link-time optimization, which with GCC means
# `-flto -fno-fat-lto-objects`, i.e. object files that carry no real symbols.
# With a device backend enabled, libmuGrid contains HIP/CUDA sources, so CMake
# drives the final link with the device compiler (clang++), which cannot read
# GCC's LTO bytecode. The link then succeeds but silently drops every binding,
# producing a module without PyInit__muGrid. Skip the extras in that case.
if(MUGRID_ENABLE_HIP OR MUGRID_ENABLE_CUDA)
    pybind11_add_module(_muGrid MODULE NO_EXTRAS ${MUGRID_PYTHON_SOURCES})
else()
    pybind11_add_module(_muGrid MODULE ${MUGRID_PYTHON_SOURCES})
endif()

# Link against muGrid library
target_link_libraries(_muGrid PRIVATE muGrid)

# Include directories for bindings
target_include_directories(_muGrid PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src/libmugrid
    ${CMAKE_SOURCE_DIR}/src
    ${dlpack_SOURCE_DIR}/include
)

# NetCDF support
if(MUGRID_ENABLE_NETCDF)
    target_compile_definitions(_muGrid PRIVATE WITH_NETCDF_IO)
    target_include_directories(_muGrid PRIVATE ${MUGRID_NETCDF_INCLUDE_DIRS})
endif()

# Pass device architecture information to Python bindings (muGrid.device_arch).
# CMAKE_{CUDA,HIP}_ARCHITECTURES may hold a special value ("native", "all",
# "all-major"); CMake keeps that literal in the cache but exposes the concrete
# arch list it detected in the companion *_NATIVE / *_ALL / *_ALL_MAJOR
# variables. Resolve those so the attribute shows e.g. "120" rather than
# "native", and strip the internal -real / -virtual suffixes.
function(mugrid_resolve_device_arch out_var archs native all all_major)
    if(archs STREQUAL "native" AND native)
        set(archs "${native}")
    elseif(archs STREQUAL "all" AND all)
        set(archs "${all}")
    elseif(archs STREQUAL "all-major" AND all_major)
        set(archs "${all_major}")
    endif()
    string(REGEX REPLACE "-(real|virtual)" "" archs "${archs}")
    string(REPLACE ";" "," archs "${archs}")
    set(${out_var} "${archs}" PARENT_SCOPE)
endfunction()

if(MUGRID_KOKKOS_DEVICE_ARCHITECTURES)
    # With Kokkos the library is compiled for Kokkos' architecture alone
    mugrid_resolve_device_arch(MUGRID_DEVICE_ARCH_STR
        "${MUGRID_KOKKOS_DEVICE_ARCHITECTURES}" "" "" "")
    target_compile_definitions(_muGrid PRIVATE MUGRID_DEVICE_ARCH=${MUGRID_DEVICE_ARCH_STR})
elseif(MUGRID_ENABLE_CUDA AND CMAKE_CUDA_ARCHITECTURES)
    mugrid_resolve_device_arch(MUGRID_DEVICE_ARCH_STR "${CMAKE_CUDA_ARCHITECTURES}"
        "${CMAKE_CUDA_ARCHITECTURES_NATIVE}" "${CMAKE_CUDA_ARCHITECTURES_ALL}"
        "${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR}")
    target_compile_definitions(_muGrid PRIVATE MUGRID_DEVICE_ARCH=${MUGRID_DEVICE_ARCH_STR})
elseif(MUGRID_ENABLE_HIP AND CMAKE_HIP_ARCHITECTURES)
    mugrid_resolve_device_arch(MUGRID_DEVICE_ARCH_STR "${CMAKE_HIP_ARCHITECTURES}"
        "${CMAKE_HIP_ARCHITECTURES_NATIVE}" "${CMAKE_HIP_ARCHITECTURES_ALL}"
        "${CMAKE_HIP_ARCHITECTURES_ALL_MAJOR}")
    target_compile_definitions(_muGrid PRIVATE MUGRID_DEVICE_ARCH=${MUGRID_DEVICE_ARCH_STR})
endif()

# Determine Python package installation directory
# When building wheels (SKBUILD is set), use relative path for scikit-build-core
# Otherwise, install to the Python site-packages directory
if(SKBUILD)
    # Wheel building mode: use relative path
    set(MUGRID_PYTHON_INSTALL_DIR "muGrid")
    message(STATUS "Python install: wheel mode (relative path)")
else()
    # Direct install mode: use Python site-packages
    # Python_SITEARCH is the platform-specific site-packages for compiled extensions
    if(Python_SITEARCH)
        set(MUGRID_PYTHON_INSTALL_DIR "${Python_SITEARCH}/muGrid")
    else()
        # Fallback: query Python directly
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -c
                "import sysconfig; print(sysconfig.get_path('platlib'))"
            OUTPUT_VARIABLE _python_platlib
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_python_platlib)
            set(MUGRID_PYTHON_INSTALL_DIR "${_python_platlib}/muGrid")
        else()
            # Ultimate fallback: relative path
            set(MUGRID_PYTHON_INSTALL_DIR "muGrid")
        endif()
    endif()
    message(STATUS "Python install: ${MUGRID_PYTHON_INSTALL_DIR}")
endif()

# Install the Python module
install(TARGETS _muGrid
    LIBRARY DESTINATION "${MUGRID_PYTHON_INSTALL_DIR}"
    COMPONENT python
)

# Install pure Python files
install(FILES
    muGrid/__init__.py
    muGrid/DeviceMemory.py
    muGrid/Field.py
    muGrid/linalg.py
    muGrid/memory.py
    muGrid/MemoryProfiler.py
    muGrid/Multigrid.py
    muGrid/MultigridCoarsening.py
    muGrid/Optimize.py
    muGrid/Parallel.py
    muGrid/Preconditioners.py
    muGrid/Solvers.py
    muGrid/Wrappers.py
    DESTINATION "${MUGRID_PYTHON_INSTALL_DIR}"
    COMPONENT python
)
