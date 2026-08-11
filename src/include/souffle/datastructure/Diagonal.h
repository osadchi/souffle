/*
 * Souffle - A Datalog Compiler
 * Copyright (c) 2026, The Souffle Developers. All rights reserved
 * Licensed under the Universal Permissive License v 1.0 as shown at:
 * - https://opensource.org/licenses/UPL
 * - <souffle root>/licenses/SOUFFLE-UPL.txt
 */

#pragma once

#include "souffle/RamTypes.h"
#include "souffle/SouffleInterface.h"
#include "souffle/datastructure/BTree.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <ostream>
#include <vector>

namespace souffle {

/**
 * A binary relation whose only valid tuples are (x,x).
 *
 * It retains the normal binary relation interface used by generated code but
 * stores just one RamDomain per tuple.  Unlike an equivalence relation it has
 * no union-find state or global insertion lock, so independent inserts remain
 * parallel.
 */
template <bool UnsignedOrder>
struct t_diagonal_base {
    static constexpr Relation::arity_type Arity = 2;
    using t_tuple = Tuple<RamDomain, 2>;
    using t_key = Tuple<RamDomain, 1>;

    struct key_comparator {
        int operator()(const t_key& a, const t_key& b) const {
            if constexpr (UnsignedOrder) {
                const auto av = ramBitCast<RamUnsigned>(a[0]);
                const auto bv = ramBitCast<RamUnsigned>(b[0]);
                return av < bv ? -1 : av > bv ? 1 : 0;
            } else {
                return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0;
            }
        }
        bool less(const t_key& a, const t_key& b) const {
            return (*this)(a, b) < 0;
        }
        bool equal(const t_key& a, const t_key& b) const {
            return (*this)(a, b) == 0;
        }
    };

    using t_ind = btree_set<t_key, key_comparator>;
    t_ind ind;

    class iterator {
        using nested_iterator = typename t_ind::iterator;
        nested_iterator nested;
        mutable t_tuple value{};

    public:
        using iterator_category = std::forward_iterator_tag;
        using value_type = t_tuple;
        using difference_type = std::ptrdiff_t;
        using pointer = const t_tuple*;
        using reference = const t_tuple&;

        iterator() = default;
        explicit iterator(nested_iterator it) : nested(it) {}

        bool operator==(const iterator& other) const {
            return nested == other.nested;
        }
        bool operator!=(const iterator& other) const {
            return !(*this == other);
        }
        reference operator*() const {
            const RamDomain x = (*nested)[0];
            value[0] = x;
            value[1] = x;
            return value;
        }
        pointer operator->() const {
            (void)operator*();
            return &value;
        }
        iterator& operator++() {
            ++nested;
            return *this;
        }
        iterator operator++(int) {
            iterator old(*this);
            ++(*this);
            return old;
        }
    };

    struct context {
        typename t_ind::operation_hints lower;
        typename t_ind::operation_hints upper;
    };

    context createContext() const {
        return context();
    }

    static t_key key(RamDomain x) {
        t_key result;
        result[0] = x;
        return result;
    }

    static bool lessValue(RamDomain a, RamDomain b) {
        return key_comparator{}(key(a), key(b)) < 0;
    }

    bool insert(const t_tuple& tuple) {
        context ctx;
        return insert(tuple, ctx);
    }
    bool insert(const t_tuple& tuple, context& ctx) {
        assert(tuple[0] == tuple[1] && "non-diagonal tuple inserted into diagonal relation");
        if (tuple[0] != tuple[1]) return false;
        return ind.insert(key(tuple[0]), ctx.lower);
    }
    bool insert(const RamDomain* tuple) {
        return insert(tuple[0], tuple[1]);
    }
    bool insert(RamDomain a, RamDomain b) {
        t_tuple tuple;
        tuple[0] = a;
        tuple[1] = b;
        return insert(tuple);
    }

    bool contains(const t_tuple& tuple, context& ctx) const {
        return tuple[0] == tuple[1] && ind.contains(key(tuple[0]), ctx.lower);
    }
    bool contains(const t_tuple& tuple) const {
        context ctx;
        return contains(tuple, ctx);
    }
    std::size_t size() const {
        return ind.size();
    }
    iterator find(const t_tuple& tuple, context& ctx) const {
        if (tuple[0] != tuple[1]) return end();
        return iterator(ind.find(key(tuple[0]), ctx.lower));
    }
    iterator find(const t_tuple& tuple) const {
        context ctx;
        return find(tuple, ctx);
    }

private:
    range<iterator> bounded(RamDomain lower, RamDomain upper, context& ctx) const {
        if (lessValue(upper, lower)) return make_range(end(), end());
        return make_range(iterator(ind.lower_bound(key(lower), ctx.lower)),
                iterator(ind.upper_bound(key(upper), ctx.upper)));
    }

public:
    range<iterator> lowerUpperRange_00(const t_tuple&, const t_tuple&, context&) const {
        return make_range(begin(), end());
    }
    range<iterator> lowerUpperRange_00(const t_tuple& lower, const t_tuple& upper) const {
        context ctx;
        return lowerUpperRange_00(lower, upper, ctx);
    }
    range<iterator> lowerUpperRange_10(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        return bounded(lower[0], upper[0], ctx);
    }
    range<iterator> lowerUpperRange_10(const t_tuple& lower, const t_tuple& upper) const {
        context ctx;
        return lowerUpperRange_10(lower, upper, ctx);
    }
    range<iterator> lowerUpperRange_20(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        return bounded(lower[0], upper[0], ctx);
    }
    range<iterator> lowerUpperRange_20(const t_tuple& lower, const t_tuple& upper) const {
        context ctx;
        return lowerUpperRange_20(lower, upper, ctx);
    }
    range<iterator> lowerUpperRange_01(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        return bounded(lower[1], upper[1], ctx);
    }
    range<iterator> lowerUpperRange_01(const t_tuple& lower, const t_tuple& upper) const {
        context ctx;
        return lowerUpperRange_01(lower, upper, ctx);
    }
    range<iterator> lowerUpperRange_11(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        const RamDomain lo = lessValue(lower[0], lower[1]) ? lower[1] : lower[0];
        const RamDomain hi = lessValue(upper[0], upper[1]) ? upper[0] : upper[1];
        return bounded(lo, hi, ctx);
    }
    range<iterator> lowerUpperRange_11(const t_tuple& lower, const t_tuple& upper) const {
        context ctx;
        return lowerUpperRange_11(lower, upper, ctx);
    }

    bool empty() const {
        return ind.empty();
    }
    std::vector<range<iterator>> partition() const {
        std::vector<range<iterator>> result;
        for (const auto& chunk : ind.getChunks(4096)) {
            result.emplace_back(iterator(chunk.begin()), iterator(chunk.end()));
        }
        return result;
    }
    void purge() {
        ind.clear();
    }
    iterator begin() const {
        return iterator(ind.begin());
    }
    iterator end() const {
        return iterator(ind.end());
    }
    void printStatistics(std::ostream& out) const {
        out << " arity 2 diagonal b-tree (one stored domain)\n";
        ind.printStats(out);
    }
};

using t_diagonal_u = t_diagonal_base<true>;
using t_diagonal_i = t_diagonal_base<false>;

}  // namespace souffle
