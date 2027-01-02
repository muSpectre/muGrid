/**
 * @file   kokkos_detail.hh
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   02 Jan 2027
 *
 * @brief  What the Kokkos kernels share. Includes Kokkos: for kokkos/*.cc only
 *
 * Copyright © 2027 Lars Pastewka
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

#ifndef SRC_LIBMUGRID_KOKKOS_KOKKOS_DETAIL_HH_
#define SRC_LIBMUGRID_KOKKOS_KOKKOS_DETAIL_HH_

#include "field/field_typed.hh"

#ifdef MUGRID_WITH_KOKKOS
#include <Kokkos_Core.hpp>

#include <type_traits>

/*
 * For a loop over i: what it writes at entry i depends on nothing that
 * another entry writes, so it may be vectorised even when an output is one of
 * the inputs.
 */
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) ||               \
    defined(__NVCOMPILER)
#define MUGRID_INDEPENDENT_ENTRIES
#elif defined(__clang__)
#define MUGRID_INDEPENDENT_ENTRIES                                             \
    _Pragma("clang loop vectorize(enable) interleave(enable)")
#elif defined(__GNUC__)
#define MUGRID_INDEPENDENT_ENTRIES _Pragma("GCC ivdep")
#else
#define MUGRID_INDEPENDENT_ENTRIES
#endif

namespace muGrid {
    namespace kokkos {
        namespace detail {

            //! Where Kokkos finds and runs on the fields of a muGrid
            //! memory space
            template <typename MemorySpace>
            struct Spaces;

            template <>
            struct Spaces<HostSpace> {
                using memory = Kokkos::HostSpace;
                // Not the default execution space, which is the device's
                // in a build with a device backend
                using execution = Kokkos::DefaultHostExecutionSpace;
            };

    #if defined(MUGRID_ENABLE_CUDA)
    #if !defined(KOKKOS_ENABLE_CUDA)
    #error "muGrid with CUDA needs a Kokkos with its Cuda backend"
    #endif
            template <>
            struct Spaces<CUDASpace> {
                using memory = Kokkos::CudaSpace;
                using execution = Kokkos::Cuda;
            };
    #elif defined(MUGRID_ENABLE_HIP)
    #if !defined(KOKKOS_ENABLE_HIP)
    #error "muGrid with HIP needs a Kokkos with its HIP backend"
    #endif
            template <>
            struct Spaces<ROCmSpace> {
                using memory = Kokkos::HIPSpace;
                using execution = Kokkos::HIP;
            };
    #endif

    #if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
            /**
             * The instance of the device's execution space that runs on the
             * current device. The default instance of Kokkos belongs to
             * the device it was started on. Each other one has an instance
             * of its own, with a stream there, from the first kernel on
             * it until the teardown. Call it, and use what it returns,
             * while a `ScopedUse` is held.
             */
            Spaces<DefaultDeviceSpace>::execution
            instance_on_current_device();
    #endif

            //! Where a kernel on fields of Execution's memory runs: on the
            //! host, or on the current device (see DeviceGuard)
            template <typename Execution>
            Execution here() {
    #if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
                if constexpr (std::is_same_v<
                                  Execution,
                                  Spaces<DefaultDeviceSpace>::execution>) {
                    return instance_on_current_device();
                }
    #endif
                return Execution();
            }

            //! A view of memory that belongs to somebody else
            template <typename T, typename MemorySpace>
            using Unmanaged = Kokkos::View<
                T *, typename Spaces<MemorySpace>::memory,
                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

            /**
             * Loops list the pixel indices slowest first, (z, y, x), and the
             * last one is contiguous in memory. `MDRangePolicy` runs its
             * first index fastest by default on a device (its default
             * follows the array layout of the space), which would stride
             * through memory: the order is named.
             */
            template <typename Execution, int Rank>
            using PixelLoop = Kokkos::MDRangePolicy<
                Execution, Kokkos::Rank<Rank, Kokkos::Iterate::Right,
                                        Kokkos::Iterate::Right>>;

            /**
             * `*address`, of an array that nothing writes to while the
             * kernel runs. nvcc loads through the first-level cache what it
             * knows to be constant: the `const ... __restrict` parameters
             * of a kernel, but not the pointers inside of a functor, which
             * is how Kokkos passes them. There the load has to be asked
             * for. It matters on devices that do not cache other loads
             * (Maxwell), where neighbours in memory are read again for
             * each.
             */
            template <typename Value>
            KOKKOS_FORCEINLINE_FUNCTION Value
            load_constant(const Value * address) {
    #if defined(__CUDA_ARCH__)
                if constexpr (sizeof(Value) == sizeof(double2) &&
                              alignof(Value) == alignof(double2)) {
                    const double2 raw{
                        __ldg(reinterpret_cast<const double2 *>(address))};
                    return reinterpret_cast<const Value &>(raw);
                } else if constexpr (sizeof(Value) == sizeof(float2) &&
                                     not std::is_arithmetic_v<Value> &&
                                     alignof(Value) == alignof(float2)) {
                    const float2 raw{
                        __ldg(reinterpret_cast<const float2 *>(address))};
                    return reinterpret_cast<const Value &>(raw);
                } else {
                    return __ldg(address);
                }
    #else
                return *address;
    #endif
            }

            /*
             * Starting a kernel. Kokkos takes the names of kernels and
             * fences as `std::string`, which for most of them means an
             * allocation from the heap with every call. Only profiling
             * tools read them, so they are passed on if one is loaded.
             */
            template <typename Execution>
            void fence(const Execution & execution, const char * name) {
                // short enough not to be allocated
                execution.fence(Kokkos::Tools::profileLibraryLoaded()
                                    ? name
                                    : "muGrid");
            }

            //! Does not wait for the kernel to end, see `fence`
            template <typename Policy, typename Functor>
            void launch_for(const char * name, const Policy & policy,
                            const Functor & functor) {
                if (Kokkos::Tools::profileLibraryLoaded()) {
                    Kokkos::parallel_for(name, policy, functor);
                } else {
                    Kokkos::parallel_for(policy, functor);
                }
            }

            //! `Functor`, a reduction, that leaves its result at an
            //! address; how to start and to join sums stays as it is
            template <typename Functor, typename Result>
            struct StoringReduction : Functor {
                using value_type = Result;
                Result * result;
                KOKKOS_INLINE_FUNCTION void final(Result & sum) const {
                    *this->result = sum;
                }
            };

            //! Returns when `result` is there
            template <typename Policy, typename Functor, typename Result>
            void launch_reduce(const char * name, const Policy & policy,
                               const Functor & functor, Result & result) {
                if (Kokkos::Tools::profileLibraryLoaded()) {
                    Kokkos::parallel_reduce(name, policy, functor, result);
                } else if constexpr (Kokkos::SpaceAccessibility<
                                         typename Policy::execution_space,
                                         Kokkos::HostSpace>::accessible) {
                    // Kokkos ends a reduction that returns something with
                    // a fence of a long name. Host kernels have ended when
                    // they return.
                    Kokkos::parallel_reduce(
                        policy,
                        StoringReduction<Functor, Result>{functor, &result});
                } else {
                    Kokkos::parallel_reduce(policy, functor, result);
                }
            }

            //! The device a field's kernel must run on; -1 for a host field
            template <typename T, typename MemorySpace>
            int device_of(const TypedFieldBase<T, MemorySpace> & field) {
                if constexpr (is_device_space_v<MemorySpace>) {
                    return field.get_device_id();
                } else {
                    (void)field;
                    return -1;
                }
            }

        }  // namespace detail
    }  // namespace kokkos
}  // namespace muGrid

#endif  // MUGRID_WITH_KOKKOS
#endif  // SRC_LIBMUGRID_KOKKOS_KOKKOS_DETAIL_HH_
