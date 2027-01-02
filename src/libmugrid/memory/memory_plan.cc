/**
 * @file   memory_plan.cc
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

#include "memory/memory_plan.hh"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef MUGRID_COUNT_HEAP_ALLOCATIONS
#include <cstdlib>
#include <new>
#endif

namespace muGrid {
    namespace memory {

        namespace {
            struct State {
                std::mutex mutex{};
                std::unordered_map<const void *, Request> alive{};
                std::vector<Request> late{};
                // those that live, the youngest last
                std::vector<std::pair<const Recommit *, std::string>>
                    recommits{};
            };

            State & state() {
                // never destroyed: buffers are freed until the process ends
                static State * instance{new State{}};
                return *instance;
            }

            // read on every allocation, without the lock
            std::atomic<bool> committed{false};
            std::atomic<bool> strict{true};

        }  // namespace

#ifdef MUGRID_COUNT_HEAP_ALLOCATIONS
        //! Counted by the operators at the end of this file
        std::atomic<long long> nb_heap_allocations{0};
#endif

        /* ---------------------------------------------------------------- */
        bool is_committed() { return committed.load(); }

        void commit() { committed.store(true); }

        void reset() {
            std::lock_guard<std::mutex> lock{state().mutex};
            committed.store(false);
            state().late.clear();
        }

        bool is_strict() { return strict.load(); }

        void set_strict(bool value) { strict.store(value); }

        /* ---------------------------------------------------------------- */
        Recommit::Recommit(const std::string & reason) {
            std::lock_guard<std::mutex> lock{state().mutex};
            state().recommits.emplace_back(this, reason);
        }

        Recommit::~Recommit() {
            std::lock_guard<std::mutex> lock{state().mutex};
            // not always the youngest: they may live on different threads
            std::erase_if(state().recommits, [this](const auto & entry) {
                return entry.first == this;
            });
        }

        /* ---------------------------------------------------------------- */
        void before_allocate(const std::string & label,
                             const std::string & space, std::size_t bytes) {
            if (bytes == 0 or not committed.load() or not strict.load()) {
                return;
            }
            std::lock_guard<std::mutex> lock{state().mutex};
            if (state().recommits.empty()) {
                throw MemoryError(
                    "A buffer of " + std::to_string(bytes) + " bytes ('" +
                    (label.empty() ? "<unnamed>" : label) + "', " + space +
                    ") was asked for after the memory plan was committed. "
                    "Create fields and work areas before "
                    "muGrid.memory.commit(), or inside "
                    "muGrid.memory.recommit(); "
                    "muGrid.memory.set_strict(False) records such buffers "
                    "instead of refusing them.");
            }
        }

        /* ---------------------------------------------------------------- */
        void after_allocate(const void * buffer, const std::string & label,
                            const std::string & space, std::size_t bytes) {
            if (buffer == nullptr or bytes == 0) {
                return;
            }
            std::lock_guard<std::mutex> lock{state().mutex};
            // `late` last, so that a failure on the way leaves only what
            // before_free() takes back
            Request request{label.empty() ? "<unnamed>" : label, space, bytes};
            const bool is_late{committed.load()};
            request.recommit = is_late and not state().recommits.empty();
            state().alive.insert_or_assign(buffer, request);
            if (is_late) {
                if (request.recommit) {
                    request.label +=
                        " (" + state().recommits.back().second + ")";
                }
                state().late.push_back(std::move(request));
            }
        }

        /* ---------------------------------------------------------------- */
        void before_free(const void * buffer) {
            if (buffer == nullptr) {
                return;
            }
            std::lock_guard<std::mutex> lock{state().mutex};
            state().alive.erase(buffer);
        }

        /* ---------------------------------------------------------------- */
        std::vector<Request> get_plan() {
            std::vector<Request> plan{};
            {
                std::lock_guard<std::mutex> lock{state().mutex};
                for (auto & [buffer, request] : state().alive) {
                    plan.push_back(request);
                }
            }
            std::sort(plan.begin(), plan.end(),
                      [](const Request & a, const Request & b) {
                          return a.bytes != b.bytes ? a.bytes > b.bytes
                                                    : a.label < b.label;
                      });
            return plan;
        }

        /* ---------------------------------------------------------------- */
        std::size_t get_nb_bytes(const std::string & space) {
            std::lock_guard<std::mutex> lock{state().mutex};
            std::size_t total{0};
            for (auto & [buffer, request] : state().alive) {
                if (request.space == space) {
                    total += request.bytes;
                }
            }
            return total;
        }

        /* ---------------------------------------------------------------- */
        std::vector<Request> get_late_allocations() {
            std::lock_guard<std::mutex> lock{state().mutex};
            return state().late;
        }

        /* ---------------------------------------------------------------- */
        long long get_nb_heap_allocations() {
#ifdef MUGRID_COUNT_HEAP_ALLOCATIONS
            return nb_heap_allocations.load();
#else
            return -1;
#endif
        }

    }  // namespace memory
}  // namespace muGrid

#ifdef MUGRID_COUNT_HEAP_ALLOCATIONS
/*
 * Every allocation from the heap by the code this is linked with is
 * counted. Memory comes from malloc and goes back with free, as with the
 * operators this replaces, so that it may cross to code that does not see
 * the replacement.
 */
namespace {
    void * counted(std::size_t size, std::size_t alignment) {
        muGrid::memory::nb_heap_allocations.fetch_add(
            1, std::memory_order_relaxed);
        void * memory{nullptr};
        if (alignment <= alignof(std::max_align_t)) {
            memory = std::malloc(size ? size : 1);
        } else if (posix_memalign(&memory, alignment, size ? size : 1) != 0) {
            memory = nullptr;
        }
        if (memory == nullptr) {
            throw std::bad_alloc();
        }
        return memory;
    }
}  // namespace

void * operator new(std::size_t size) { return counted(size, 1); }
void * operator new[](std::size_t size) { return counted(size, 1); }
void * operator new(std::size_t size, std::align_val_t alignment) {
    return counted(size, static_cast<std::size_t>(alignment));
}
void * operator new[](std::size_t size, std::align_val_t alignment) {
    return counted(size, static_cast<std::size_t>(alignment));
}
void operator delete(void * memory) noexcept { std::free(memory); }
void operator delete[](void * memory) noexcept { std::free(memory); }
void operator delete(void * memory, std::size_t) noexcept { std::free(memory); }
void operator delete[](void * memory, std::size_t) noexcept {
    std::free(memory);
}
void operator delete(void * memory, std::align_val_t) noexcept {
    std::free(memory);
}
void operator delete[](void * memory, std::align_val_t) noexcept {
    std::free(memory);
}
void operator delete(void * memory, std::size_t, std::align_val_t) noexcept {
    std::free(memory);
}
void operator delete[](void * memory, std::size_t,
                       std::align_val_t) noexcept {
    std::free(memory);
}
#endif  // MUGRID_COUNT_HEAP_ALLOCATIONS
