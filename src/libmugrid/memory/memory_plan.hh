/**
 * @file   memory_plan.hh
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   02 Jan 2027
 *
 * @brief  Plan and commit: every buffer is requested during set-up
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

#ifndef SRC_LIBMUGRID_MEMORY_MEMORY_PLAN_HH_
#define SRC_LIBMUGRID_MEMORY_MEMORY_PLAN_HH_

#include "core/exception.hh"

#include <cstddef>
#include <string>
#include <vector>

namespace muGrid {

    //! A buffer was asked for after the plan was committed
    class MemoryError : public RuntimeError {
       public:
        using RuntimeError::RuntimeError;
    };

    /**
     * The memory rule of muGrid: every buffer is requested while the
     * problem is set up, and none afterwards.
     *
     * All buffers of the library, on the host and on a device, come from
     * two places: the Array behind a field or a work area, and
     * device_allocate(). Both report here. Until `commit()` they are the
     * plan: `get_plan()` lists them, so that a job can be sized. After
     * `commit()` a request for a new buffer is an error (MemoryError), or,
     * with `set_strict(false)`, is granted and recorded
     * (`get_late_allocations()`). Changing the problem after the commit, a
     * new field or another grid, is done inside a `Recommit`, which is
     * allowed to allocate and is recorded too.
     *
     * Nothing is enforced before `commit()` is called: interactive use,
     * where fields are made as the user explores, is not affected.
     *
     * What does not come from those two places is not seen here:
     * containers of the standard library and temporaries of Eigen. A
     * build with MUGRID_COUNT_HEAP_ALLOCATIONS counts those
     * (`get_nb_heap_allocations()`).
     */
    namespace memory {

        //! A buffer: what asked for it, where, and how large it is
        struct Request {
            std::string label;  //!< name of the field or of the work area
            std::string space;  //!< "cpu", "cuda:0", ...
            std::size_t bytes;
            bool recommit{false};  //!< asked for inside a Recommit
        };

        //! Whether the plan is committed
        bool is_committed();

        //! End the set-up: from now on a new buffer is refused (or, if
        //! not strict, recorded)
        void commit();

        //! Back to the set-up, with an empty record of late allocations.
        //! For tests and notebooks that build one problem after another.
        void reset();

        //! Whether a buffer asked for after the commit is refused (the
        //! default) or granted and recorded
        bool is_strict();
        void set_strict(bool strict);

        /**
         * While one lives, on any thread, buffers may be asked for after
         * the commit. They are recorded with the reason of the youngest
         * that lives.
         */
        class Recommit {
           public:
            explicit Recommit(const std::string & reason);
            ~Recommit();
            Recommit(const Recommit &) = delete;
            Recommit & operator=(const Recommit &) = delete;
        };

        //! The buffers that are alive, largest first
        std::vector<Request> get_plan();

        //! Bytes alive in a space ("cpu", "cuda:0", ...)
        std::size_t get_nb_bytes(const std::string & space);

        //! The buffers asked for after the commit: inside a Recommit, or
        //! while not strict
        std::vector<Request> get_late_allocations();

        /**
         * Number of allocations from the heap (operator new) by muGrid
         * since the process started, or -1 if muGrid was not built with
         * MUGRID_COUNT_HEAP_ALLOCATIONS. The difference across a call
         * tells whether that call allocated behind the back of the plan.
         */
        long long get_nb_heap_allocations();

        /*
         * For the two places that allocate.
         */

        //! Called before a buffer is allocated: throws MemoryError if the
        //! plan is committed, strict, and no Recommit lives
        void before_allocate(const std::string & label,
                             const std::string & space, std::size_t bytes);

        //! Called with the buffer that was allocated
        void after_allocate(const void * buffer, const std::string & label,
                            const std::string & space, std::size_t bytes);

        //! Called before a buffer is freed; unknown buffers are ignored
        void before_free(const void * buffer);

    }  // namespace memory
}  // namespace muGrid

#endif  // SRC_LIBMUGRID_MEMORY_MEMORY_PLAN_HH_
