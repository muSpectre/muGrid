# The one GPU architecture to compile Kokkos for, from the variable CMake has
# for it: CMAKE_CUDA_ARCHITECTURES or CMAKE_HIP_ARCHITECTURES. Several there are
# an error, whatever else is set. Nothing more is done if an option Kokkos_ARCH_... names one, or if the variable holds no single
# number ("native", empty): Kokkos then looks for a GPU.

set(_mugrid_architectures "")
set(_mugrid_known "")
if(MUGRID_KOKKOS_DEVICE_LANGUAGE STREQUAL "CUDA")
    set(_mugrid_architectures ${CMAKE_CUDA_ARCHITECTURES})
    # as 80-real or 80-virtual
    list(TRANSFORM _mugrid_architectures REPLACE "-(real|virtual)$" "")
    set(_mugrid_known
        MAXWELL50 MAXWELL52 MAXWELL53 PASCAL60 PASCAL61 VOLTA70 VOLTA72
        TURING75 AMPERE80 AMPERE86 AMPERE87 ADA89 HOPPER90 BLACKWELL100
        BLACKWELL103 BLACKWELL120 BLACKWELL121 RUBIN107)
elseif(MUGRID_KOKKOS_DEVICE_LANGUAGE STREQUAL "HIP")
    set(_mugrid_architectures ${CMAKE_HIP_ARCHITECTURES})
    # as gfx90a:xnack+
    list(TRANSFORM _mugrid_architectures REPLACE ":.*$" "")
    list(TRANSFORM _mugrid_architectures TOUPPER)
    set(_mugrid_known
        AMD_GFX906 AMD_GFX908 AMD_GFX90A AMD_GFX940 AMD_GFX942 AMD_GFX950
        AMD_GFX1030 AMD_GFX1100 AMD_GFX1101 AMD_GFX1103 AMD_GFX1151
        AMD_GFX1152 AMD_GFX1201)
endif()

list(REMOVE_DUPLICATES _mugrid_architectures)
# What was asked for, to compare with what Kokkos settles on
set(MUGRID_KOKKOS_ASKED_ARCHITECTURES ${_mugrid_architectures})

list(LENGTH _mugrid_architectures _mugrid_number)
if(_mugrid_number GREATER 1)
    message(FATAL_ERROR
            "Kokkos is compiled for one GPU architecture, and with it muGrid's "
            "device code, but several are asked for: ${_mugrid_architectures}. "
            "Name one of them")
endif()

foreach(_mugrid_name IN LISTS _mugrid_known)
    if(Kokkos_ARCH_${_mugrid_name})
        set(_mugrid_number 0)
    endif()
endforeach()

if(_mugrid_number EQUAL 1)
    foreach(_mugrid_name IN LISTS _mugrid_known)
        if(_mugrid_name MATCHES "^[A-Z_]*${_mugrid_architectures}$")
            set(Kokkos_ARCH_${_mugrid_name} ON)
        endif()
    endforeach()
endif()
