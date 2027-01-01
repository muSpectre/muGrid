/**
 * @file   kokkos/kokkos_runtime.hh
 *
 * @brief  Start-up and teardown of Kokkos, by muGrid's Runtime and nothing
 *         else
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

#ifndef SRC_LIBMUGRID_KOKKOS_KOKKOS_RUNTIME_HH_
#define SRC_LIBMUGRID_KOKKOS_KOKKOS_RUNTIME_HH_

#include <string>
#include <vector>

namespace muGrid {
    /**
     * Kokkos inside muGrid. This header names no Kokkos type: Kokkos is
     * built into muGrid with its symbols hidden, and only the source files
     * in this directory see it.
     *
     * Kokkos may be initialised once per process, after MPI, and must be
     * finalised before MPI and after nothing of Kokkos is in use any more.
     * Neither import order nor the order in which Python destroys objects
     * at exit can guarantee that, so both ends are tied to the Runtime:
     *
     *  - start-up happens at the first use (`ensure_initialized`), never
     *    at library load or module import: MPI is taken as it is or
     *    started, another copy of Kokkos in the process is refused, and
     *    Kokkos is initialised with explicit settings;
     *  - teardown is a callback of the Runtime, which runs at the start of
     *    `MPI_Finalize` whoever calls it, at exit, or at the end of main.
     *
     * muGrid hands Kokkos only unmanaged views of memory it owns itself, so
     * a field, an operator or a plan that outlives the teardown is
     * destroyed without touching Kokkos.
     */
    namespace kokkos {

        enum class State {
            NotBuilt,    //!< this muGrid was built without Kokkos
            NotStarted,  //!< nothing has used Kokkos yet
            Running,     //!< initialised
            Finalized    //!< torn down; cannot be started again
        };

        //! Whether this muGrid was built with Kokkos
        bool is_built();

        State get_state();

        /**
         * Initialise Kokkos if it is not running (the protocol above).
         * `device_id` selects the device of a device backend; negative
         * means the first one at start-up and whichever Kokkos runs on
         * afterwards. Kokkos runs on one device per process: if it runs
         * already, on another device than the one asked for, a
         * RuntimeError is thrown. So it is if muGrid
         * was built without Kokkos, if Kokkos or the Runtime has already
         * been torn down, if MPI runs with too low a thread level, or if
         * another copy of Kokkos is loaded in the process.
         */
        void ensure_initialized(int device_id = -1);

        /**
         * Kokkos in use: started if need be (`ensure_initialized`) and not
         * torn down while this object lives. Every kernel holds one from
         * before it wraps memory in views until its last result is read:
         * a teardown on another thread waits for it, and a kernel that
         * comes after the teardown is refused instead of dispatched into
         * a finalised Kokkos. Any number of kernels may hold one at a
         * time.
         */
        class ScopedUse {
           public:
            explicit ScopedUse(int device_id = -1);
            ~ScopedUse();
            ScopedUse(const ScopedUse &) = delete;
            ScopedUse & operator=(const ScopedUse &) = delete;
        };

        //! Name of the default execution space ("Serial", "OpenMP", "Cuda",
        //! "HIP"); empty without Kokkos
        std::string get_backend();

        //! Name of the execution space of host fields ("Serial",
        //! "OpenMP"); the same as get_backend() without a device backend,
        //! empty without Kokkos
        std::string get_host_backend();

        //! The device Kokkos runs on, or -1: if it does not run, or has no
        //! device backend
        int get_device_id();

        //! Version of the Kokkos that is built in; empty without Kokkos
        std::string get_version();

        //! Number of threads (or of whatever the default execution space
        //! runs on at once); Kokkos must be running
        int get_concurrency();

        /**
         * Paths of what is loaded in the process, other than muGrid
         * itself, and exports Kokkos: a second copy, whose start-up and
         * teardown muGrid does not control. Each copy is named once, by
         * the library, or the program, that holds it. A copy with hidden
         * symbols cannot be seen, and one loaded later is not.
         */
        std::vector<std::string> find_foreign_kokkos();

    }  // namespace kokkos
}  // namespace muGrid

#endif  // SRC_LIBMUGRID_KOKKOS_KOKKOS_RUNTIME_HH_
