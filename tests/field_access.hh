/**
 * @file   field_access.hh
 *
 * @brief  Access to single entries of a field for the tests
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

#ifndef TESTS_FIELD_ACCESS_HH_
#define TESTS_FIELD_ACCESS_HH_

#include "collection/field_collection.hh"
#include "core/exception.hh"
#include "field/field_typed.hh"
#include "util/math.hh"

#include "Eigen/Dense"

#include <tuple>

namespace muGrid {
  namespace testGoodies {

    /**
     * Where a value of a field sits in its buffer. Fields are structures of
     * arrays: the value of component `component` (the component indices
     * flattened with the last one fastest) on sub-point `sub_pt` is a block
     * of all buffer pixels, and the blocks follow each other with the
     * sub-points fastest.
     */
    inline Index_t buffer_index(const Field & field, Index_t component,
                                Index_t sub_pt, Index_t pixel) {
      return (component * field.get_nb_sub_pts() + sub_pt) *
                 field.get_collection().get_nb_buffer_pixels() +
             pixel;
    }

    //! the value of `component` on `sub_pt` of buffer pixel `pixel`
    template <typename T>
    T & entry(TypedFieldBase<T> & field, Index_t component, Index_t sub_pt,
              Index_t pixel) {
      return field.data()[buffer_index(field, component, sub_pt, pixel)];
    }

    //! the value of `component` on `sub_pt` of buffer pixel `pixel`
    template <typename T>
    const T & entry(const TypedFieldBase<T> & field, Index_t component,
                    Index_t sub_pt, Index_t pixel) {
      return field.data()[buffer_index(field, component, sub_pt, pixel)];
    }

    /**
     * The sub-point entries of a field, one after the other: those of the
     * first pixel, then those of the second, and so on. Iterating gives
     * (number of the entry, its values); the values of an entry can be read
     * and written by component, assigned from an Eigen object with as many
     * coefficients, and scaled.
     */
    template <typename T>
    class SubPtEntries {
     public:
      //! the values of one sub-point of one pixel
      class Value {
       public:
        Value(TypedFieldBase<T> & field, Index_t number)
            : field{field}, pixel{number / field.get_nb_sub_pts()},
              sub_pt{number % field.get_nb_sub_pts()} {}

        T & operator()(Index_t component) const {
          return entry(this->field, component, this->sub_pt, this->pixel);
        }

        Index_t size() const { return this->field.get_nb_components(); }

        template <class Derived>
        const Value & operator=(const Eigen::DenseBase<Derived> & other) const {
          if (other.size() != this->size()) {
            throw RuntimeError("wrong number of coefficients for an entry");
          }
          for (Index_t component{0}; component < this->size(); ++component) {
            (*this)(component) = other.derived().coeff(component);
          }
          return *this;
        }

        const Value & operator*=(const T & factor) const {
          for (Index_t component{0}; component < this->size(); ++component) {
            (*this)(component) *= factor;
          }
          return *this;
        }

       protected:
        TypedFieldBase<T> & field;
        Index_t pixel;
        Index_t sub_pt;
      };

      class iterator {
       public:
        iterator(TypedFieldBase<T> & field, Index_t number)
            : field{field}, number{number} {}
        std::tuple<Index_t, Value> operator*() const {
          return {this->number, Value{this->field, this->number}};
        }
        iterator & operator++() {
          ++this->number;
          return *this;
        }
        bool operator!=(const iterator & other) const {
          return this->number != other.number;
        }

       protected:
        TypedFieldBase<T> & field;
        Index_t number;
      };

      explicit SubPtEntries(TypedFieldBase<T> & field) : field{field} {}

      //! number of entries; known once the collection is initialised
      Index_t size() const {
        return this->field.get_collection().get_nb_pixels() *
               this->field.get_nb_sub_pts();
      }
      iterator begin() const { return iterator{this->field, 0}; }
      iterator end() const { return iterator{this->field, this->size()}; }

      //! (number, values) of every entry
      const SubPtEntries & enumerate_indices() const { return *this; }

      Value operator[](Index_t number) const {
        return Value{this->field, number};
      }

     protected:
      TypedFieldBase<T> & field;
    };

  }  // namespace testGoodies
}  // namespace muGrid

#endif  // TESTS_FIELD_ACCESS_HH_
