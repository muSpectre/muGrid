/**
 * @file   core/types.hh
 *
 * @author Till Junge <till.junge@epfl.ch>
 *
 * @date   24 Jan 2019
 *
 * @brief  Scalar type definitions for muGrid
 *
 * Copyright © 2019 Till Junge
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

#ifndef SRC_LIBMUGRID_CORE_TYPES_HH_
#define SRC_LIBMUGRID_CORE_TYPES_HH_

#include <complex>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <utility>
#include <vector>

// Compiler compatibility macros
//
// MUGRID_RESTRICT is a no-aliasing optimization hint; dropping it never
// affects correctness. On MSVC it is defined empty: MSVC's `__restrict` on a
// pointer to a *template-dependent* type (e.g. `const T * __restrict` in the
// precision-generic operator kernels) triggers an internal compiler error
// (C1001). GCC/Clang keep the hint via `__restrict__`.
#if defined(_MSC_VER)
    #define MUGRID_RESTRICT
#else
    #define MUGRID_RESTRICT __restrict__
#endif

// Force a lambda into its caller: `[&](int i) MUGRID_ALWAYS_INLINE { ... }`.
// For the small lambdas a vectorized loop body is written with. Called
// several times in a body, the inliner may leave one of them as a call, and
// a call in the body is the end of vectorizing the loop.
#if defined(__GNUC__) || defined(__clang__)
    #define MUGRID_ALWAYS_INLINE __attribute__((always_inline))
#else
    #define MUGRID_ALWAYS_INLINE
#endif

namespace muGrid {

    /**
     * \defgroup Scalars Scalar types
     * @{
     */

    /**
     * @typedef Dim_t
     * @brief A type alias for signed integers used for static dimensions.
     *
     * This type alias is used to represent signed integers for static
     * dimensions in the µGrid codebase. It is used for consistency throughout
     * the code. It is also capable of representing -1, which can be used to
     * denote unknown or undefined dimensions.
     */
    using Dim_t = int;

    /**
     * @typedef Index_t
     * @brief A type alias for std::ptrdiff_t used for size-related values.
     *
     * This type alias is used to represent size-related values in the µGrid
     * codebase. It ensures compatibility with Eigen's indexing system and
     * supports large arrays that exceed the range of Dim_t. For example,
     * arrays with dimensions 65536 × 65536 would overflow Dim_t, so Index_t
     * is used instead.
     */
    using Index_t = std::ptrdiff_t;

    /**
     * @typedef Size_t
     * @brief A type alias for std::size_t used for size-related values.
     *
     * This type alias is used to represent unsigned size-related values in
     * the µGrid codebase. It is typically used for indexing and size
     * calculations where negative values are not expected.
     */
    using Size_t = std::size_t;

    using Uint = unsigned int;  //!< type to use in math for unsigned integers
    using Int = int;            //!< type to use in math for signed integers
    //! Explicit-width real/complex scalar types. `Real`/`Complex` stay the
    //! default precision (the 64-bit variants), so precision-agnostic code is
    //! unchanged; fields and operators may be instantiated at either width.
    using Real32 = float;
    using Real64 = double;
    using Complex32 = std::complex<float>;
    using Complex64 = std::complex<double>;
    using Real = Real64;        //!< type to use in math for real numbers
    using Complex = Complex64;  //!< type to use in math for complex numbers

    /**@}*/

    //! Dimension constants
    constexpr Dim_t oneD{1};    //!< constant for a one-dimensional problem
    constexpr Dim_t twoD{2};    //!< constant for a two-dimensional problem
    constexpr Dim_t threeD{3};  //!< constant for a three-dimensional problem
    constexpr Dim_t fourD{4};   //!< constant for a four-dimensional problem

    //! Tensor order constants
    constexpr Index_t zerothOrder{0};  //!< constant for scalars
    constexpr Index_t firstOrder{1};   //!< constant for vectors
    constexpr Index_t secondOrder{2};  //!< constant second-order tensors
    constexpr Index_t fourthOrder{4};  //!< constant fourth-order tensors

    //! Quadrature/node constants
    constexpr Index_t OneQuadPt{1};   //!< constant for 1 quadrature point/pixel
    constexpr Index_t TwoQuadPts{2};  //!< constant for 2 quadrature point/pixel
    constexpr Index_t FourQuadPts{
        4};                        //!< constant for 4 quadrature point/pixel
    constexpr Index_t OneNode{1};  //!< constant for 1 node per pixel

    //! constant used to explicitly denote unknown positive integers
    constexpr static Dim_t Unknown{-1};

    /**
     * Type used for shapes and strides: a short list of indices that lives
     * in the object itself. It is what std::vector<Index_t> was here
     * before, without the allocation from the heap that every shape and
     * every set of strides cost when a kernel asked a field for them, and
     * it converts from and to that vector. It holds up to `max_size`
     * entries; more is a std::length_error.
     */
    class Shape_t {
       public:
        using value_type = Index_t;
        using size_type = std::size_t;
        using difference_type = std::ptrdiff_t;
        using reference = Index_t &;
        using const_reference = const Index_t &;
        using pointer = Index_t *;
        using const_pointer = const Index_t *;
        using iterator = Index_t *;
        using const_iterator = const Index_t *;
        using reverse_iterator = std::reverse_iterator<iterator>;
        using const_reverse_iterator = std::reverse_iterator<const_iterator>;

        //! Component axes, sub-points and grid axes of a field come to
        //! eight at most
        static constexpr size_type max_size{16};

        Shape_t() = default;
        explicit Shape_t(size_type count, Index_t value = 0) {
            this->resize(count, value);
        }
        Shape_t(std::initializer_list<Index_t> values) {
            this->assign(values.begin(), values.end());
        }
        template <class Iterator,
                  class = typename std::iterator_traits<
                      Iterator>::iterator_category>
        Shape_t(Iterator first, Iterator last) {
            this->assign(first, last);
        }
        // NOLINTNEXTLINE: shapes come as vectors from many places
        Shape_t(const std::vector<Index_t> & values) {
            this->assign(values.begin(), values.end());
        }
        //! From grid indices and coordinates (DynCoord), entry by entry
        template <class Coord,
                  class = decltype(std::declval<const Coord &>().get_dim())>
        explicit Shape_t(const Coord & coord) {
            for (int i{0}; i < static_cast<int>(coord.get_dim()); ++i) {
                this->push_back(static_cast<Index_t>(coord[i]));
            }
        }
        // NOLINTNEXTLINE: and go to them
        operator std::vector<Index_t>() const {
            return std::vector<Index_t>(this->begin(), this->end());
        }

        size_type size() const { return this->count; }
        bool empty() const { return this->count == 0; }
        void reserve(size_type count) const { check(count); }
        void clear() { this->count = 0; }
        void resize(size_type new_count, Index_t value = 0) {
            check(new_count);
            for (size_type i{this->count}; i < new_count; ++i) {
                this->values[i] = value;
            }
            this->count = new_count;
        }

        reference operator[](size_type i) { return this->values[i]; }
        const_reference operator[](size_type i) const {
            return this->values[i];
        }
        reference at(size_type i) {
            if (i >= this->count) {
                throw std::out_of_range("Shape_t::at");
            }
            return this->values[i];
        }
        const_reference at(size_type i) const {
            if (i >= this->count) {
                throw std::out_of_range("Shape_t::at");
            }
            return this->values[i];
        }
        reference front() { return this->values[0]; }
        const_reference front() const { return this->values[0]; }
        reference back() { return this->values[this->count - 1]; }
        const_reference back() const { return this->values[this->count - 1]; }
        pointer data() { return this->values; }
        const_pointer data() const { return this->values; }

        iterator begin() { return this->values; }
        const_iterator begin() const { return this->values; }
        const_iterator cbegin() const { return this->values; }
        iterator end() { return this->values + this->count; }
        const_iterator end() const { return this->values + this->count; }
        const_iterator cend() const { return this->values + this->count; }
        reverse_iterator rbegin() { return reverse_iterator(this->end()); }
        const_reverse_iterator rbegin() const {
            return const_reverse_iterator(this->end());
        }
        reverse_iterator rend() { return reverse_iterator(this->begin()); }
        const_reverse_iterator rend() const {
            return const_reverse_iterator(this->begin());
        }

        void push_back(Index_t value) {
            check(this->count + 1);
            this->values[this->count++] = value;
        }
        template <class... Args>
        reference emplace_back(Args &&... args) {
            this->push_back(Index_t(std::forward<Args>(args)...));
            return this->back();
        }
        void pop_back() { --this->count; }

        template <class Iterator>
        void assign(Iterator first, Iterator last) {
            this->count = 0;
            for (; first != last; ++first) {
                this->push_back(static_cast<Index_t>(*first));
            }
        }

        //! Insert `value` before `position`
        iterator insert(const_iterator position, Index_t value) {
            return this->insert(position, size_type{1}, value);
        }
        //! Insert `nb` copies of `value` before `position`
        iterator insert(const_iterator position, size_type nb,
                        Index_t value) {
            const size_type at{this->open(position, nb)};
            for (size_type i{0}; i < nb; ++i) {
                this->values[at + i] = value;
            }
            return this->values + at;
        }
        //! Insert a range before `position`
        template <class Iterator,
                  class = typename std::iterator_traits<
                      Iterator>::iterator_category>
        iterator insert(const_iterator position, Iterator first,
                        Iterator last) {
            // a range may allow one pass only, so it is not counted first
            Shape_t entries{};
            entries.assign(first, last);
            const size_type at{this->open(position, entries.size())};
            for (size_type i{0}; i < entries.size(); ++i) {
                this->values[at + i] = entries[i];
            }
            return this->values + at;
        }
        iterator insert(const_iterator position,
                        std::initializer_list<Index_t> list) {
            return this->insert(position, list.begin(), list.end());
        }
        iterator erase(const_iterator position) {
            return this->erase(position, position + 1);
        }
        iterator erase(const_iterator first, const_iterator last) {
            const size_type at{static_cast<size_type>(first - this->values)};
            const size_type nb{static_cast<size_type>(last - first)};
            for (size_type i{at}; i + nb < this->count; ++i) {
                this->values[i] = this->values[i + nb];
            }
            this->count -= nb;
            return this->values + at;
        }

        friend bool operator==(const Shape_t & a, const Shape_t & b) {
            if (a.count != b.count) {
                return false;
            }
            for (size_type i{0}; i < a.count; ++i) {
                if (a.values[i] != b.values[i]) {
                    return false;
                }
            }
            return true;
        }
        friend bool operator!=(const Shape_t & a, const Shape_t & b) {
            return !(a == b);
        }

       protected:
        static void check(size_type count) {
            if (count > max_size) {
                throw std::length_error(
                    "A shape holds at most 16 entries");
            }
        }
        //! Make room for `nb` entries before `position`; returns its index
        size_type open(const_iterator position, size_type nb) {
            const size_type at{static_cast<size_type>(position - this->values)};
            // in this order nothing overflows
            check(nb);
            check(this->count + nb);
            for (size_type i{this->count}; i-- > at;) {
                this->values[i + nb] = this->values[i];
            }
            this->count += nb;
            return at;
        }

        Index_t values[max_size];
        size_type count{0};
    };

    //! Shapes print as "(3, 3, 2)"
    template <class Stream,
              class = decltype(std::declval<Stream &>() << Index_t{})>
    Stream & operator<<(Stream & os, const Shape_t & shape) {
        os << "(";
        for (std::size_t i{0}; i < shape.size(); ++i) {
            os << (i ? ", " : "") << shape[i];
        }
        os << ")";
        return os;
    }

}  // namespace muGrid

#endif  // SRC_LIBMUGRID_CORE_TYPES_HH_
