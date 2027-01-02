# Find PAPI for performance tests (optional)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(PAPI papi QUIET)
endif()
if(PAPI_FOUND)
    message(STATUS "PAPI found - performance tests will be enabled")
else()
    message(STATUS "PAPI not found - performance tests will be skipped")
endif()

# Find or fetch doctest, the framework of the C++ tests (header-only)
find_package(doctest 2.4.11 QUIET)
if(NOT doctest_FOUND)
    message(STATUS "doctest not found, fetching from GitHub...")
    # Only the header is needed: no static library with a main function, and
    # nothing of doctest in muGrid's installation
    set(DOCTEST_WITH_MAIN_IN_STATIC_LIB OFF CACHE BOOL "" FORCE)
    set(DOCTEST_NO_INSTALL ON CACHE BOOL "" FORCE)
    FetchContent_Declare(
        doctest
        GIT_REPOSITORY https://github.com/doctest/doctest.git
        GIT_TAG v2.5.3
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(doctest)
endif()

# Serial test sources
set(MUGRID_TEST_SOURCES
    main_test_suite.cc
    header_test_ccoord_operations.cc
    header_test_ref_array.cc
    header_test_t4_map.cc
    header_test_tensor_algebra.cc
    test_allocation_profiler.cc
    test_ccoord_operations.cc
    test_convolution_operator.cc
    test_device_alloc.cc
    test_exception.cc
    test_environment.cc
    test_version.cc
    test_field.cc
    test_field_gpu.cc
    test_field_collection.cc
    test_goodies.cc
    test_linalg.cc
    test_state_fields.cc
    test_units.cc
    test_fft_engine.cc
    test_memory_plan.cc
    io_test_dataset.cc
)

# Add NetCDF tests if available. The same tests run on several processes in
# the MPI test suite.
if(MUGRID_ENABLE_NETCDF)
    list(APPEND MUGRID_TEST_SOURCES io_test_file_io_netcdf.cc)
    set_source_files_properties(io_test_file_io_netcdf.cc PROPERTIES
        COMPILE_DEFINITIONS
        "MUGRID_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\"")
endif()

# Main test suite executable
add_executable(mugrid_main_test_suite ${MUGRID_TEST_SOURCES})
target_link_libraries(mugrid_main_test_suite PRIVATE
    muGrid
    doctest::doctest
)
if(MUGRID_ENABLE_NETCDF)
    target_link_libraries(mugrid_main_test_suite PRIVATE ${MUGRID_NETCDF_LIBRARIES})
endif()
target_include_directories(mugrid_main_test_suite PRIVATE
    ${CMAKE_SOURCE_DIR}/src/libmugrid
    ${CMAKE_SOURCE_DIR}/src
)

# Register test
# When MPI and NetCDF are enabled, some tests (io_test_file_io_netcdf.cc) use
# MPIContext which requires proper MPI initialization. With HPC-X/OpenMPI,
# running without mpiexec causes collective operations to hang.
set(MUGRID_MAIN_TEST_LAUNCHER)
if(MUGRID_ENABLE_MPI AND MUGRID_ENABLE_NETCDF)
    find_program(MPIEXEC_EXECUTABLE mpiexec)
    if(MPIEXEC_EXECUTABLE)
        set(MUGRID_MAIN_TEST_LAUNCHER ${MPIEXEC_EXECUTABLE} -n 1 --oversubscribe)
    endif()
endif()
add_test(NAME mugrid_main_test_suite
    COMMAND ${MUGRID_MAIN_TEST_LAUNCHER} $<TARGET_FILE:mugrid_main_test_suite>)
set_tests_properties(mugrid_main_test_suite PROPERTIES TIMEOUT 300)

# FFT engine tests again with the host backend's N-D transforms hidden
# (MUGRID_FFT_NO_ND=1 selects PocketFFTAxisBackend), which is the only way
# to reach the engine's axis-by-axis transform paths.
add_test(NAME mugrid_fft_no_nd_test_suite
    COMMAND ${MUGRID_MAIN_TEST_LAUNCHER} $<TARGET_FILE:mugrid_main_test_suite>
        --test-suite=fft_engine_tests)
set_tests_properties(mugrid_fft_no_nd_test_suite PROPERTIES
    TIMEOUT 300
    ENVIRONMENT "MUGRID_FFT_NO_ND=1"
)

# Start-up and teardown of the runtime in a C++ program (core/runtime.hh).
# The runtime is one per process and its teardown is final, so each way a
# process can start and end is a test of its own. Each prints what it saw;
# the tests match that, since what happens after main cannot change the exit
# code.
add_executable(mugrid_lifecycle_cxx lifecycle_cxx.cc)
find_package(Threads REQUIRED)
target_link_libraries(mugrid_lifecycle_cxx PRIVATE muGrid Threads::Threads)
target_include_directories(mugrid_lifecycle_cxx PRIVATE
    ${CMAKE_SOURCE_DIR}/src/libmugrid
    ${CMAKE_SOURCE_DIR}/src
)

# name, number of ranks, what the output must contain
function(mugrid_add_lifecycle_test MODE NP EXPECT)
    set(_launcher "")
    if(MUGRID_ENABLE_MPI)
        find_program(MPIEXEC_EXECUTABLE mpiexec)
        if(NOT MPIEXEC_EXECUTABLE)
            return()
        endif()
        set(_launcher ${MPIEXEC_EXECUTABLE} -n ${NP} --oversubscribe)
    endif()
    add_test(NAME mugrid_lifecycle_cxx-${MODE}-np_${NP}
        COMMAND ${_launcher} $<TARGET_FILE:mugrid_lifecycle_cxx> ${MODE}
                ${ARGN})
    set_tests_properties(mugrid_lifecycle_cxx-${MODE}-np_${NP} PROPERTIES
        PASS_REGULAR_EXPRESSION "${EXPECT}"
        FAIL_REGULAR_EXPRESSION "lifecycle: FAILED;after MPI_FINALIZE;MPI_ABORT;Segmentation;NOT FINALIZED;Kokkos::finalize;Kokkos ERROR"
        TIMEOUT 120)
endfunction()

mugrid_add_lifecycle_test(callbacks 1 "lifecycle: callbacks checked, failed=0")
mugrid_add_lifecycle_test(cancel_in_teardown 1
    "lifecycle: cancel_in_teardown checked, failed=0")
mugrid_add_lifecycle_test(cancel_destroys_owner 1
    "lifecycle: cancel_destroys_owner checked, failed=0")
mugrid_add_lifecycle_test(concurrent_teardown 1
    "lifecycle: concurrent_teardown checked, failed=0")
# The end of main releases; MPI was never started
mugrid_add_lifecycle_test(serial 1
    "serial checked, failed=0.*released resource mpi_usable=0.*at exit state=torn down trigger=atexit released=resource mpi_initialized=0")
if(MUGRID_ENABLE_MPI)
    foreach(NP 1 2)
        # MPI_Finalize by the application releases, while MPI still works
        mugrid_add_lifecycle_test(application_owns_mpi ${NP}
            "released resource mpi_usable=1.*application_owns_mpi checked, failed=0.*at exit state=torn down trigger=MPI_Finalize released=resource mpi_initialized=1 mpi_finalized=1")
        mugrid_add_lifecycle_test(register_without_communicator ${NP}
            "released resource mpi_usable=1.*register_without_communicator checked, failed=0.*at exit state=torn down trigger=MPI_Finalize released=resource")
        # The end of main releases, then finalises the MPI muGrid started
        mugrid_add_lifecycle_test(mugrid_owns_mpi ${NP}
            "mugrid_owns_mpi checked, failed=0.*released resource mpi_usable=1.*at exit state=torn down trigger=atexit released=resource mpi_initialized=1 mpi_finalized=1")
        mugrid_add_lifecycle_test(explicit_finalize ${NP}
            "released resource mpi_usable=1.*explicit_finalize checked, failed=0")
        # The end of main comes first and releases, while MPI still works;
        # the static destructor that finalises MPI finds it done
        mugrid_add_lifecycle_test(finalize_in_static_destructor ${NP}
            "finalize_in_static_destructor checked, failed=0.*released resource mpi_usable=1.*static destructor state=torn down trigger=atexit released=resource")
    endforeach()
    mugrid_add_lifecycle_test(finalize_leaves_foreign_mpi 1
        "finalize_leaves_foreign_mpi checked, failed=0")
    mugrid_add_lifecycle_test(thread_level_too_low 1
        "thread_level_too_low checked, failed=0")
    mugrid_add_lifecycle_test(thread_level_raised_too_late 1
        "thread_level_raised_too_late checked, failed=0")
    mugrid_add_lifecycle_test(funneled_other_thread 1
        "funneled_other_thread checked, failed=0")
endif()

# Kokkos inside muGrid (kokkos/kokkos_runtime.hh): started at its first use,
# after MPI, and finalised by the runtime's teardown, before MPI. The
# message Kokkos prints at exit if it was never finalised fails a test.
if(MUGRID_ENABLE_KOKKOS)
    # A library that exports a Kokkos symbol, as a second copy would
    add_library(mugrid_fake_second_kokkos SHARED fake_second_kokkos.cc)
    foreach(NP 1 2)
        if(MUGRID_ENABLE_MPI)
            mugrid_add_lifecycle_test(kokkos_started_by_first_use ${NP}
                "kokkos_started_by_first_use checked, failed=0.*at exit kokkos=finalized state=torn down trigger=atexit errors=0")
            mugrid_add_lifecycle_test(kokkos_application_owns_mpi ${NP}
                "kokkos_application_owns_mpi checked, failed=0.*at exit kokkos=finalized state=torn down trigger=MPI_Finalize errors=0")
        elseif(NP EQUAL 1)
            mugrid_add_lifecycle_test(kokkos_started_by_first_use ${NP}
                "kokkos_started_by_first_use checked, failed=0.*at exit kokkos=finalized state=torn down trigger=atexit errors=0")
        endif()
    endforeach()
    mugrid_add_lifecycle_test(kokkos_not_restarted 1
        "kokkos_not_restarted checked, failed=0.*at exit kokkos=finalized")
    mugrid_add_lifecycle_test(kokkos_teardown_waits_for_use 1
        "kokkos_teardown_waits_for_use checked, failed=0.*at exit kokkos=finalized")
    mugrid_add_lifecycle_test(kokkos_teardown_during_startup 1
        "kokkos_teardown_during_startup checked, failed=0")
    mugrid_add_lifecycle_test(kokkos_not_started_after_teardown 1
        "kokkos_not_started_after_teardown checked, failed=0")
    mugrid_add_lifecycle_test(kokkos_refuses_second_copy 1
        "kokkos_refuses_second_copy checked, failed=0"
        $<TARGET_FILE:mugrid_fake_second_kokkos>)
    mugrid_add_lifecycle_test(kokkos_teardown_during_refused_startup 1
        "kokkos_teardown_during_refused_startup checked, failed=0"
        $<TARGET_FILE:mugrid_fake_second_kokkos>)
    if(MUGRID_ENABLE_MPI)
        mugrid_add_lifecycle_test(kokkos_thread_level 1
            "kokkos_thread_level checked, failed=0")
    endif()
endif()

# gpu_runtime.hh must refuse a per-thread default stream (#error): the
# communicator's device exchanges rely on stream 0 being the legacy one.
# The target is not part of the build; the test builds it and expects
# the #error.
if(MUGRID_ENABLE_CUDA OR MUGRID_ENABLE_HIP)
    add_executable(gpu_runtime_needs_legacy_stream EXCLUDE_FROM_ALL
        gpu_runtime_needs_legacy_stream.cc)
    target_link_libraries(gpu_runtime_needs_legacy_stream PRIVATE muGrid)
    target_compile_definitions(gpu_runtime_needs_legacy_stream PRIVATE
        $<IF:$<BOOL:${MUGRID_ENABLE_CUDA}>,CUDA_API_PER_THREAD_DEFAULT_STREAM,HIP_API_PER_THREAD_DEFAULT_STREAM>)
    add_test(NAME gpu_runtime_needs_legacy_stream
        COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR}
            --target gpu_runtime_needs_legacy_stream)
    set_tests_properties(gpu_runtime_needs_legacy_stream PROPERTIES
        PASS_REGULAR_EXPRESSION "requires the legacy default stream"
        TIMEOUT 300)
endif()

# MPI test sources
set(MUGRID_MPI_TEST_SOURCES
    main_test_suite.cc
    mpi_test_communicator.cc
    mpi_test_decomposition.cc
)

# Add MPI NetCDF test if both MPI and NetCDF are available
if(MUGRID_ENABLE_MPI AND MUGRID_ENABLE_NETCDF)
    list(APPEND MUGRID_MPI_TEST_SOURCES io_test_file_io_netcdf.cc)
endif()

# MPI test suite executable
add_executable(mpi_mugrid_main_test_suite ${MUGRID_MPI_TEST_SOURCES})
target_link_libraries(mpi_mugrid_main_test_suite PRIVATE
    muGrid
    doctest::doctest
)
if(MUGRID_ENABLE_NETCDF)
    target_link_libraries(mpi_mugrid_main_test_suite PRIVATE ${MUGRID_NETCDF_LIBRARIES})
endif()
target_include_directories(mpi_mugrid_main_test_suite PRIVATE
    ${CMAKE_SOURCE_DIR}/src/libmugrid
    ${CMAKE_SOURCE_DIR}/src
)

# Register MPI tests
if(MUGRID_ENABLE_MPI)
    find_program(MPIEXEC_EXECUTABLE mpiexec)
    if(MPIEXEC_EXECUTABLE)
        foreach(NP 1 2 4 8)
            add_test(
                NAME mpi_mugrid_main_test_suite-np_${NP}
                COMMAND ${MPIEXEC_EXECUTABLE} -n ${NP} --oversubscribe $<TARGET_FILE:mpi_mugrid_main_test_suite>
            )
            set_tests_properties(mpi_mugrid_main_test_suite-np_${NP} PROPERTIES
                TIMEOUT 300
                PROCESSORS ${NP}
            )
        endforeach()
    else()
        message(WARNING "mpiexec not found, skipping MPI tests")
    endif()
else()
    # Without MPI, run as serial test
    add_test(NAME mpi_mugrid_main_test_suite-with_stub COMMAND mpi_mugrid_main_test_suite)
    set_tests_properties(mpi_mugrid_main_test_suite-with_stub PROPERTIES TIMEOUT 300)
endif()

# Python tests
if(MUGRID_ENABLE_PYTHON)
    # Use the Python interpreter that was found during configuration
    # Users should ensure CMake is configured with the correct Python
    # (e.g., by activating venv before running cmake, or by setting -DPython_EXECUTABLE)
    set(MUGRID_PYTHON_EXECUTABLE "${Python_EXECUTABLE}" CACHE FILEPATH
        "Python interpreter for running tests (should have numpy and pytest installed)")

    # Check if pytest is available with this Python
    execute_process(
        COMMAND ${MUGRID_PYTHON_EXECUTABLE} -c "import pytest"
        RESULT_VARIABLE PYTEST_CHECK_RESULT
        OUTPUT_QUIET ERROR_QUIET
    )

    if(PYTEST_CHECK_RESULT EQUAL 0)
        # Set up Python path for tests
        set(PYTHON_TEST_ENV
            "PYTHONPATH=${CMAKE_BINARY_DIR}/language_bindings/python:${CMAKE_SOURCE_DIR}/language_bindings/python"
            "TESTS_BUILDDIR=${CMAKE_CURRENT_BINARY_DIR}"
        )

        # Serial Python tests
        add_test(
            NAME mugrid_python_binding_tests
            COMMAND ${MUGRID_PYTHON_EXECUTABLE} -m pytest -v -s ${CMAKE_CURRENT_SOURCE_DIR}
        )
        # 297 s on the GPU coverage runner before the multigrid setup tests
        # were added: same limit as the MPI variants below.
        set_tests_properties(mugrid_python_binding_tests PROPERTIES
            TIMEOUT 900
            ENVIRONMENT "${PYTHON_TEST_ENV}"
        )

        # FFT tests again on the axis-by-axis transform paths (see the C++
        # mugrid_fft_no_nd_test_suite above). The MPI variants also reach the
        # general pencil path, which needs more than one rank.
        add_test(
            NAME mugrid_python_fft_no_nd_tests
            COMMAND ${MUGRID_PYTHON_EXECUTABLE} -m pytest -v -s
                ${CMAKE_CURRENT_SOURCE_DIR}/python_fft_tests.py
        )
        set_tests_properties(mugrid_python_fft_no_nd_tests PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "${PYTHON_TEST_ENV};MUGRID_FFT_NO_ND=1"
        )

        # MPI Python tests
        if(MUGRID_ENABLE_MPI AND MPIEXEC_EXECUTABLE)
            foreach(NP 1 2 4 8)
                add_test(
                    NAME mpi_mugrid_python_binding_tests-np_${NP}
                    COMMAND ${MPIEXEC_EXECUTABLE} -n ${NP} --oversubscribe
                        ${MUGRID_PYTHON_EXECUTABLE} -m pytest -v -s ${CMAKE_CURRENT_SOURCE_DIR}
                )
                # The full pytest suite per rank count includes the
                # convolution performance tests, which exceed 300 s at high
                # rank counts on oversubscribed machines.
                set_tests_properties(mpi_mugrid_python_binding_tests-np_${NP} PROPERTIES
                    TIMEOUT 900
                    PROCESSORS ${NP}
                    ENVIRONMENT "${PYTHON_TEST_ENV}"
                )

                add_test(
                    NAME mpi_mugrid_python_fft_no_nd_tests-np_${NP}
                    COMMAND ${MPIEXEC_EXECUTABLE} -n ${NP} --oversubscribe
                        ${MUGRID_PYTHON_EXECUTABLE} -m pytest -v -s
                        ${CMAKE_CURRENT_SOURCE_DIR}/python_mpi_fft_tests.py
                )
                set_tests_properties(mpi_mugrid_python_fft_no_nd_tests-np_${NP} PROPERTIES
                    TIMEOUT 300
                    PROCESSORS ${NP}
                    ENVIRONMENT "${PYTHON_TEST_ENV};MUGRID_FFT_NO_ND=1"
                )
            endforeach()
        endif()
    else()
        message(STATUS "pytest not available in ${MUGRID_PYTHON_EXECUTABLE}, skipping Python tests")
    endif()
endif()

# Each test runs in a directory of its own. The file I/O tests write files with
# fixed names into the working directory, and the same suite is registered for
# several rank counts: in a shared directory, `ctest -j` lets these runs
# overwrite each other's files. Keep this after the last add_test.
get_property(MUGRID_REGISTERED_TESTS DIRECTORY PROPERTY TESTS)
foreach(TEST_NAME IN LISTS MUGRID_REGISTERED_TESTS)
    set(TEST_WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/run/${TEST_NAME})
    file(MAKE_DIRECTORY ${TEST_WORKING_DIRECTORY})
    set_tests_properties(${TEST_NAME} PROPERTIES
        WORKING_DIRECTORY ${TEST_WORKING_DIRECTORY})
endforeach()
