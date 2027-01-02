/**
 * @file   kokkos/kokkos_runtime.cc
 *
 * @brief  Start-up and teardown of Kokkos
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

#include "kokkos/kokkos_runtime.hh"

#include "core/exception.hh"
#include "core/runtime.hh"
#include "kokkos/kokkos_detail.hh"
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
#include "memory/gpu_runtime.hh"
#endif
#include "mpi/mpi_environment.hh"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <sstream>

#ifdef MUGRID_WITH_KOKKOS
#include <Kokkos_Core.hpp>
#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>
#elif defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif

#if defined(__linux__)
#include <dlfcn.h>
#include <link.h>
#elif defined(__APPLE__)
#include <dlfcn.h>
#include <mach-o/dyld.h>
#endif
#endif  // MUGRID_WITH_KOKKOS

namespace muGrid {
    namespace kokkos {

#ifdef MUGRID_WITH_KOKKOS

        namespace {
            std::mutex & start_mutex() {
                // Leaked: start-up may be asked for from a destructor that
                // runs after static destruction has begun
                static auto * mutex{new std::mutex{}};
                return *mutex;
            }

            //! Held shared by every kernel in flight (ScopedUse) and
            //! exclusively by the teardown while it finalises Kokkos
            std::shared_mutex & use_mutex() {
                static auto * mutex{new std::shared_mutex{}};  // leaked
                return *mutex;
            }

            //! `Kokkos::is_initialized()`: every copy of Kokkos that can
            //! be seen from outside exports it
            constexpr const char * KOKKOS_SYMBOL{"_ZN6Kokkos14is_initializedEv"};

            //! The same function of the copy built into muGrid
            void * own_symbol() {
                bool (*own)() noexcept {&Kokkos::is_initialized};
                return reinterpret_cast<void *>(own);
            }

#if defined(__linux__) || defined(__APPLE__)
            /**
             * Look for Kokkos in what is loaded under `path` (empty or
             * null: the program itself) and note who holds it. A lookup in
             * a library also searches what that library depends on, and
             * one in the program searches everything loaded for all to
             * see, so the holder is asked for by the address that was
             * found; each copy is noted once.
             */
            void note_foreign_kokkos(const char * path,
                                     std::vector<std::string> & found) {
                const bool program{path == nullptr || path[0] == '\0'};
                void * handle{dlopen(program ? nullptr : path,
                                     RTLD_LAZY | RTLD_NOLOAD)};
                if (handle == nullptr) {
                    return;
                }
                void * symbol{dlsym(handle, KOKKOS_SYMBOL)};
                dlclose(handle);
                if (symbol == nullptr || symbol == own_symbol()) {
                    return;
                }
                Dl_info holder{};
                std::string name{program ? "the program itself" : path};
                if (dladdr(symbol, &holder) != 0 &&
                    holder.dli_fname != nullptr &&
                    holder.dli_fname[0] != '\0') {
                    name = holder.dli_fname;
                }
                if (std::find(found.begin(), found.end(), name) ==
                    found.end()) {
                    found.push_back(name);
                }
            }
#endif

#if defined(__linux__)
            int collect_library(struct dl_phdr_info * info, size_t, void * data) {
                note_foreign_kokkos(
                    info->dlpi_name,
                    *static_cast<std::vector<std::string> *>(data));
                return 0;
            }
#endif
        }  // namespace

        /* ---------------------------------------------------------------- */
        bool is_built() { return true; }

        /* ---------------------------------------------------------------- */
        State get_state() {
            if (Kokkos::is_finalized()) {
                return State::Finalized;
            }
            return Kokkos::is_initialized() ? State::Running
                                            : State::NotStarted;
        }

        /* ---------------------------------------------------------------- */
        std::vector<std::string> find_foreign_kokkos() {
            std::vector<std::string> found{};
#if defined(__linux__)
            dl_iterate_phdr(&collect_library, &found);
#elif defined(__APPLE__)
            const auto nb_images{_dyld_image_count()};
            for (uint32_t image{0}; image < nb_images; ++image) {
                note_foreign_kokkos(_dyld_get_image_name(image), found);
            }
#endif
            return found;
        }

        /* ---------------------------------------------------------------- */
        namespace {
            //! Number of devices the device backend can run on; 0 without
            //! a device backend
            int nb_devices() {
                int count{0};
#if defined(KOKKOS_ENABLE_CUDA)
                if (cudaGetDeviceCount(&count) != cudaSuccess) {
                    count = 0;
                }
#elif defined(KOKKOS_ENABLE_HIP)
                if (hipGetDeviceCount(&count) != hipSuccess) {
                    count = 0;
                }
#endif
                return count;
            }

            //! Throws if this process does not see device `device_id`
            void check_device(int device_id) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                const int count{nb_devices()};
                if (device_id >= count) {
                    std::stringstream error{};
                    error << "Kokkos cannot run on device " << device_id
                          << ": this process sees " << count
                          << " device(s)";
                    throw RuntimeError(error.str());
                }
#else
                (void)device_id;
#endif
            }

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            using DeviceExecution = Kokkos::DefaultExecutionSpace;

            //! Instances on devices other than the one Kokkos was started
            //! on, by device; guarded by `instances_mutex`
            std::map<int, DeviceExecution> & instances() {
                static auto * map{new std::map<int, DeviceExecution>{}};
                return *map;  // leaked; emptied by the teardown
            }

            std::mutex & instances_mutex() {
                static auto * mutex{new std::mutex{}};  // leaked
                return *mutex;
            }
#endif

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            //! `std::atexit` handler of a device build, see `start`
            void teardown_before_device_runtime() {
                Runtime::get().teardown("atexit");
            }
#endif

            /**
             * Starts Kokkos unless it runs. When it throws, `token` is the
             * teardown registration that the caller cancels, once it holds
             * neither of the two mutexes: cancelling waits for a teardown
             * that is running the callback, and the callback waits for
             * both.
             */
            void start(int device_id, Runtime::Token & token) {
                auto & runtime{Runtime::get()};
                std::lock_guard<std::mutex> lock{start_mutex()};
                if (Kokkos::is_initialized()) {
                    return;
                }
                if (Kokkos::is_finalized()) {
                    throw RuntimeError(
                        "Kokkos has been finalised (muGrid's teardown has "
                        "run) and cannot be started again in this process");
                }

                // 1. Teardown with the Runtime, registered before anything
                // is started: at the start of MPI_Finalize, at exit or at
                // the end of main. A teardown on another thread from here
                // on waits for this start-up to end (it takes the start
                // mutex) and then finalises what was started. Callbacks
                // run newest first, so whatever is registered after this
                // is released before Kokkos goes.
                token = runtime.on_teardown("Kokkos", []() {
                    // Waits for the kernels in flight; those that come
                    // later find Kokkos finalised. The two mutexes in this
                    // order: a kernel holds the first while it waits for
                    // the second.
                    std::unique_lock<std::shared_mutex> in_use{use_mutex()};
                    std::lock_guard<std::mutex> starting{start_mutex()};
                    if (Kokkos::is_initialized() && !Kokkos::is_finalized()) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                        // Leaves the caller's device selected
                        const DeviceGuard device_guard{Kokkos::device_id()};
#endif
                        Kokkos::fence("muGrid teardown");
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                        {
                            std::lock_guard<std::mutex> lock{
                                instances_mutex()};
                            instances().clear();
                        }
#endif
                        Kokkos::finalize();
                    }
                });
                if (token == 0) {
                    throw RuntimeError(
                        "muGrid has been torn down; Kokkos is not started "
                        "after that, since nothing would finalise it");
                }

                // 2. MPI first: Kokkos is initialised after MPI and
                // finalised before it. A threaded host backend computes on
                // other threads while the calling one may be in MPI.
#ifdef WITH_MPI
#ifdef KOKKOS_ENABLE_OPENMP
                runtime.require_thread_level(Runtime::ThreadLevel::Funneled);
#endif
                ensure_mpi_initialized();
#endif

                // 3. One copy of Kokkos per process
                const auto foreign{find_foreign_kokkos()};
                if (!foreign.empty()) {
                    std::stringstream error{};
                    error << "Another copy of Kokkos is loaded in this "
                             "process (by";
                    for (const auto & path : foreign) {
                        error << " " << path;
                    }
                    error << "). muGrid has its own Kokkos built in and "
                             "starts and stops it with MPI; two copies in "
                             "one process are not supported. Kernels of "
                             "other packages reach muGrid fields through "
                             "raw pointers or DLPack instead.";
                    throw RuntimeError(error.str());
                }

                // 4. Explicit settings: nothing is read from a command line
                Kokkos::InitializationSettings settings{};
                settings.set_disable_warnings(true);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                // Kokkos aborts the process on a device it cannot use
                if (nb_devices() < 1) {
                    throw RuntimeError(
                        "Kokkos was built with a device backend, but no "
                        "device is available to this process. Kokkos "
                        "cannot start without one, also not for host "
                        "fields. MUGRID_KERNEL_BACKEND=native selects "
                        "kernels that do not need one.");
                }
                check_device(device_id);
                // The current device unless a kernel names another one: a
                // rank that has selected its GPU takes no memory on the
                // first one. Not Kokkos' own choice, which depends on the
                // MPI rank.
                const int kokkos_device{device_id >= 0 ? device_id
                                                       : gpu_get_device()};
                settings.set_device_id(kokkos_device);
                // Kokkos leaves its device selected; the caller's is
                // restored
                const DeviceGuard device_guard{kokkos_device};
#else
                (void)device_id;
#endif
                Kokkos::initialize(settings);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                // 5. A program that just ends: the device runtime unloads
                // itself in an exit handler of its own, registered when it
                // was first used, and Kokkos cannot be finalised after
                // that. Exit handlers run newest first, so one registered
                // now, with the device runtime up, runs before it. (The
                // Runtime's own handler is older and would come too late.)
                static bool exit_handler_registered{false};
                if (!exit_handler_registered) {
                    exit_handler_registered = true;
                    std::atexit(&teardown_before_device_runtime);
                }
#endif
            }
        }  // namespace

        /* ---------------------------------------------------------------- */
        void ensure_initialized(int device_id) {
            Runtime::Token token{0};
            try {
                start(device_id, token);
            } catch (...) {
                // Not started: nothing to finalise
                Runtime::get().cancel(token);
                throw;
            }
            check_device(device_id);
        }

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        /* ---------------------------------------------------------------- */
        DeviceExecution detail::instance_on_current_device() {
            const int device_id{gpu_get_device()};
            if (device_id == Kokkos::device_id()) {
                return DeviceExecution();
            }
            std::lock_guard<std::mutex> lock{instances_mutex()};
            auto found{instances().find(device_id)};
            if (found == instances().end()) {
#if defined(KOKKOS_ENABLE_CUDA)
                cudaStream_t stream{};
                const bool created{cudaStreamCreate(&stream) == cudaSuccess};
#else
                hipStream_t stream{};
                const bool created{hipStreamCreate(&stream) == hipSuccess};
#endif
                if (!created) {
                    std::stringstream error{};
                    error << "Kokkos cannot run on device " << device_id
                          << ": no stream could be created there";
                    throw RuntimeError(error.str());
                }
                // the instance destroys its stream
                found = instances()
                            .emplace(device_id,
                                     DeviceExecution(
                                         stream,
                                         Kokkos::Impl::ManageStream::yes))
                            .first;
            }
            return found->second;
        }
#endif

        /* ---------------------------------------------------------------- */
        ScopedUse::ScopedUse(int device_id) {
            Runtime::Token token{0};
            use_mutex().lock_shared();
            try {
                start(device_id, token);
            } catch (...) {
                // Released first: a teardown running the callback waits
                // for this mutex, and cancelling waits for that teardown
                use_mutex().unlock_shared();
                Runtime::get().cancel(token);
                throw;
            }
        }

        ScopedUse::~ScopedUse() { use_mutex().unlock_shared(); }

        /* ---------------------------------------------------------------- */
        std::string get_backend() {
            return Kokkos::DefaultExecutionSpace::name();
        }

        /* ---------------------------------------------------------------- */
        std::string get_host_backend() {
            return Kokkos::DefaultHostExecutionSpace::name();
        }

        /* ---------------------------------------------------------------- */
        int get_device_id() {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            // Not finalised between the check and the query
            std::lock_guard<std::mutex> lock{start_mutex()};
            if (Kokkos::is_initialized() && !Kokkos::is_finalized()) {
                return Kokkos::device_id();
            }
#endif
            return -1;
        }

        /* ---------------------------------------------------------------- */
        std::string get_version() {
            std::stringstream version{};
            version << KOKKOS_VERSION_MAJOR << "." << KOKKOS_VERSION_MINOR
                    << "." << KOKKOS_VERSION_PATCH;
            return version.str();
        }

        /* ---------------------------------------------------------------- */
        int get_concurrency() {
            // Not finalised between the check and the query
            std::lock_guard<std::mutex> lock{start_mutex()};
            if (!Kokkos::is_initialized()) {
                throw RuntimeError("Kokkos is not running");
            }
            return Kokkos::DefaultExecutionSpace().concurrency();
        }

#else  // MUGRID_WITH_KOKKOS

        bool is_built() { return false; }

        State get_state() { return State::NotBuilt; }

        std::vector<std::string> find_foreign_kokkos() { return {}; }

        void ensure_initialized(int) {
            throw RuntimeError(
                "muGrid was built without Kokkos (configure with "
                "-DMUGRID_ENABLE_KOKKOS=ON)");
        }

        ScopedUse::ScopedUse(int device_id) { ensure_initialized(device_id); }

        ScopedUse::~ScopedUse() = default;

        std::string get_backend() { return ""; }

        std::string get_host_backend() { return ""; }

        int get_device_id() { return -1; }

        std::string get_version() { return ""; }

        int get_concurrency() {
            throw RuntimeError("muGrid was built without Kokkos");
        }

#endif  // MUGRID_WITH_KOKKOS

    }  // namespace kokkos
}  // namespace muGrid
