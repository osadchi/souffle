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
#include "souffle/datastructure/Table.h"
#include "souffle/utility/ParallelUtil.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <ostream>
#include <type_traits>
#include <variant>
#include <vector>

namespace souffle {

/**
 * A ternary relation whose second and third columns fit in 32 bits.
 *
 * The public tuple remains (a,b,c). Stable storage keeps (a,pack32(b,c)), and
 * the normal [a,b,c], reverse [c,a,b], and cross [a,c,b] B-tree indices contain
 * only a pointer. This keeps each additional index to one domain per tuple,
 * while preserving concurrent insertion and exact ordering.
 */
template <bool Col0Unsigned, bool Col1Unsigned, bool Col2Unsigned, bool HasReverse, bool HasCross>
struct t_compact_indirect_base {
    static_assert(sizeof(RamDomain) >= sizeof(std::uint64_t),
            "compact relations require 64-bit RamDomain");

    static constexpr Relation::arity_type Arity = 3;
    static constexpr std::size_t LaneCount = 64;
    using t_tuple = Tuple<RamDomain, 3>;
    using t_key = Tuple<RamDomain, 2>;

    static std::uint32_t encode32(RamDomain value, bool isUnsigned) {
        if (isUnsigned) {
            const auto wide = ramBitCast<RamUnsigned>(value);
            assert(wide <= std::numeric_limits<std::uint32_t>::max());
            return static_cast<std::uint32_t>(wide);
        }
        const auto wide = ramBitCast<RamSigned>(value);
        assert(wide >= std::numeric_limits<std::int32_t>::min() &&
                wide <= std::numeric_limits<std::int32_t>::max());
        return static_cast<std::uint32_t>(static_cast<std::int32_t>(wide)) ^ 0x80000000U;
    }

    static RamDomain decode32(std::uint32_t encoded, bool isUnsigned) {
        if (isUnsigned) return ramBitCast<RamDomain>(static_cast<RamUnsigned>(encoded));
        const std::uint32_t raw = encoded ^ 0x80000000U;
        const RamSigned value = raw <= 0x7fffffffU
                                        ? static_cast<RamSigned>(raw)
                                        : static_cast<RamSigned>(static_cast<std::uint64_t>(raw) -
                                                  (std::uint64_t{1} << 32));
        return ramBitCast<RamDomain>(value);
    }

    static RamDomain pack(RamDomain second, RamDomain third) {
        const RamUnsigned high = encode32(second, Col1Unsigned);
        const RamUnsigned low = encode32(third, Col2Unsigned);
        return ramBitCast<RamDomain>((high << 32) | low);
    }
    static std::uint32_t packedSecond(const t_key& value) {
        return static_cast<std::uint32_t>(ramBitCast<RamUnsigned>(value[1]) >> 32);
    }
    static std::uint32_t packedThird(const t_key& value) {
        return static_cast<std::uint32_t>(ramBitCast<RamUnsigned>(value[1]));
    }
    static t_key key(const t_tuple& tuple) {
        t_key result;
        result[0] = tuple[0];
        result[1] = pack(tuple[1], tuple[2]);
        return result;
    }
    static t_tuple expand(const t_key& packed) {
        t_tuple result;
        result[0] = packed[0];
        result[1] = decode32(packedSecond(packed), Col1Unsigned);
        result[2] = decode32(packedThird(packed), Col2Unsigned);
        return result;
    }

    static int compareFirst(RamDomain a, RamDomain b) {
        if constexpr (Col0Unsigned) {
            const auto av = ramBitCast<RamUnsigned>(a);
            const auto bv = ramBitCast<RamUnsigned>(b);
            return av < bv ? -1 : av > bv ? 1 : 0;
        }
        return a < b ? -1 : a > b ? 1 : 0;
    }

    struct master_comparator {
        int operator()(const t_key* a, const t_key* b) const {
            const int first = compareFirst((*a)[0], (*b)[0]);
            if (first != 0) return first;
            const auto av = ramBitCast<RamUnsigned>((*a)[1]);
            const auto bv = ramBitCast<RamUnsigned>((*b)[1]);
            return av < bv ? -1 : av > bv ? 1 : 0;
        }
        bool less(const t_key* a, const t_key* b) const {
            return (*this)(a, b) < 0;
        }
        bool equal(const t_key* a, const t_key* b) const {
            return (*this)(a, b) == 0;
        }
    };

    struct reverse_comparator {
        int operator()(const t_key* a, const t_key* b) const {
            const auto aThird = packedThird(*a);
            const auto bThird = packedThird(*b);
            if (aThird != bThird) return aThird < bThird ? -1 : 1;
            const int first = compareFirst((*a)[0], (*b)[0]);
            if (first != 0) return first;
            const auto aSecond = packedSecond(*a);
            const auto bSecond = packedSecond(*b);
            return aSecond < bSecond ? -1 : aSecond > bSecond ? 1 : 0;
        }
        bool less(const t_key* a, const t_key* b) const {
            return (*this)(a, b) < 0;
        }
        bool equal(const t_key* a, const t_key* b) const {
            return (*this)(a, b) == 0;
        }
    };

    struct cross_comparator {
        int operator()(const t_key* a, const t_key* b) const {
            const int first = compareFirst((*a)[0], (*b)[0]);
            if (first != 0) return first;
            const auto aThird = packedThird(*a);
            const auto bThird = packedThird(*b);
            if (aThird != bThird) return aThird < bThird ? -1 : 1;
            const auto aSecond = packedSecond(*a);
            const auto bSecond = packedSecond(*b);
            return aSecond < bSecond ? -1 : aSecond > bSecond ? 1 : 0;
        }
        bool less(const t_key* a, const t_key* b) const {
            return (*this)(a, b) < 0;
        }
        bool equal(const t_key* a, const t_key* b) const {
            return (*this)(a, b) == 0;
        }
    };

    using master_index = btree_set<const t_key*, master_comparator>;
    using reverse_index = btree_set<const t_key*, reverse_comparator>;
    using cross_index = btree_set<const t_key*, cross_comparator>;
    master_index master;
    reverse_index reverse;
    cross_index cross;
    std::array<Table<t_key, 256>, LaneCount> dataTables;
    std::array<Lock, LaneCount> insertLocks;

    class iterator {
        using master_iterator = typename master_index::iterator;
        using reverse_iterator = typename reverse_index::iterator;
        using cross_iterator = typename cross_index::iterator;
        std::variant<master_iterator, reverse_iterator, cross_iterator> nested;
        mutable t_tuple value{};

        const t_key* current() const {
            if (nested.index() == 0) return *std::get<0>(nested);
            if (nested.index() == 1) return *std::get<1>(nested);
            return *std::get<2>(nested);
        }

    public:
        using iterator_category = std::forward_iterator_tag;
        using value_type = t_tuple;
        using difference_type = std::ptrdiff_t;
        using pointer = const t_tuple*;
        using reference = const t_tuple&;

        iterator() = default;
        explicit iterator(master_iterator it) : nested(it) {}
        explicit iterator(reverse_iterator it) : nested(it) {}
        explicit iterator(cross_iterator it) : nested(it) {}

        bool operator==(const iterator& other) const {
            if (nested.index() != other.nested.index()) return false;
            if (nested.index() == 0) return std::get<0>(nested) == std::get<0>(other.nested);
            if (nested.index() == 1) return std::get<1>(nested) == std::get<1>(other.nested);
            return std::get<2>(nested) == std::get<2>(other.nested);
        }
        bool operator!=(const iterator& other) const {
            return !(*this == other);
        }
        reference operator*() const {
            value = expand(*current());
            return value;
        }
        pointer operator->() const {
            (void)operator*();
            return &value;
        }
        iterator& operator++() {
            if (nested.index() == 0) ++std::get<0>(nested);
            else if (nested.index() == 1) ++std::get<1>(nested);
            else ++std::get<2>(nested);
            return *this;
        }
        iterator operator++(int) {
            iterator old(*this);
            ++(*this);
            return old;
        }
    };

    struct context {
        typename master_index::operation_hints masterLower;
        typename master_index::operation_hints masterUpper;
        typename reverse_index::operation_hints reverseLower;
        typename reverse_index::operation_hints reverseUpper;
        typename cross_index::operation_hints crossLower;
        typename cross_index::operation_hints crossUpper;
    };
    context createContext() const {
        return context();
    }

    bool insert(const t_tuple& tuple) {
        context ctx;
        return insert(tuple, ctx);
    }
    bool insert(const t_tuple& tuple, context& ctx) {
        const t_key compact = key(tuple);
        std::size_t hash = std::hash<RamDomain>{}(compact[0]);
        hash ^= std::hash<RamDomain>{}(compact[1]) + 0x9e3779b9U + (hash << 6U) + (hash >> 2U);
        const std::size_t lane = hash & (LaneCount - 1);
        auto lease = insertLocks[lane].acquire();
        const t_key* probe = &compact;
        if (master.contains(probe, ctx.masterLower)) return false;
        const t_key* stored = &dataTables[lane].insert(compact);
        master.insert(stored, ctx.masterLower);
        if constexpr (HasReverse) reverse.insert(stored, ctx.reverseLower);
        if constexpr (HasCross) cross.insert(stored, ctx.crossLower);
        return true;
    }
    bool insert(const RamDomain* tuple) {
        return insert(tuple[0], tuple[1], tuple[2]);
    }
    bool insert(RamDomain first, RamDomain second, RamDomain third) {
        t_tuple tuple;
        tuple[0] = first;
        tuple[1] = second;
        tuple[2] = third;
        return insert(tuple);
    }

    bool contains(const t_tuple& tuple, context& ctx) const {
        const t_key compact = key(tuple);
        const t_key* probe = &compact;
        return master.contains(probe, ctx.masterLower);
    }
    bool contains(const t_tuple& tuple) const {
        context ctx;
        return contains(tuple, ctx);
    }
    std::size_t size() const {
        return master.size();
    }
    iterator find(const t_tuple& tuple, context& ctx) const {
        const t_key compact = key(tuple);
        const t_key* probe = &compact;
        return iterator(master.find(probe, ctx.masterLower));
    }
    iterator find(const t_tuple& tuple) const {
        context ctx;
        return find(tuple, ctx);
    }

private:
    range<iterator> masterBounded(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        const t_key lowerKey = key(lower);
        const t_key upperKey = key(upper);
        const t_key* lowerProbe = &lowerKey;
        const t_key* upperProbe = &upperKey;
        return make_range(iterator(master.lower_bound(lowerProbe, ctx.masterLower)),
                iterator(master.upper_bound(upperProbe, ctx.masterUpper)));
    }
    range<iterator> reverseBounded(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        const t_key lowerKey = key(lower);
        const t_key upperKey = key(upper);
        const t_key* lowerProbe = &lowerKey;
        const t_key* upperProbe = &upperKey;
        return make_range(iterator(reverse.lower_bound(lowerProbe, ctx.reverseLower)),
                iterator(reverse.upper_bound(upperProbe, ctx.reverseUpper)));
    }
    range<iterator> crossBounded(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        const t_key lowerKey = key(lower);
        const t_key upperKey = key(upper);
        const t_key* lowerProbe = &lowerKey;
        const t_key* upperProbe = &upperKey;
        return make_range(iterator(cross.lower_bound(lowerProbe, ctx.crossLower)),
                iterator(cross.upper_bound(upperProbe, ctx.crossUpper)));
    }

public:
    range<iterator> lowerUpperRange_000(const t_tuple&, const t_tuple&, context&) const {
        return make_range(begin(), end());
    }
    range<iterator> lowerUpperRange_100(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        return masterBounded(lower, upper, ctx);
    }
    range<iterator> lowerUpperRange_110(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        return masterBounded(lower, upper, ctx);
    }
    range<iterator> lowerUpperRange_111(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        return masterBounded(lower, upper, ctx);
    }
    range<iterator> lowerUpperRange_001(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        return reverseBounded(lower, upper, ctx);
    }
    range<iterator> lowerUpperRange_101(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        return crossBounded(lower, upper, ctx);
    }

    bool empty() const {
        return master.empty();
    }
    std::vector<range<iterator>> partition() const {
        std::vector<range<iterator>> result;
        for (const auto& chunk : master.getChunks(4096)) {
            result.emplace_back(iterator(chunk.begin()), iterator(chunk.end()));
        }
        return result;
    }
    void purge() {
        master.clear();
        if constexpr (HasReverse) reverse.clear();
        if constexpr (HasCross) cross.clear();
        for (auto& table : dataTables) table.clear();
    }
    iterator begin() const {
        return iterator(master.begin());
    }
    iterator end() const {
        return iterator(master.end());
    }
    void printStatistics(std::ostream& out) const {
        out << " arity 3 compact indirect b-tree (two stored domains)\n";
        master.printStats(out);
        if constexpr (HasReverse) reverse.printStats(out);
        if constexpr (HasCross) cross.printStats(out);
    }
};

/** Compact direct B-tree for relations that only need the [a,b,c] order. */
template <bool Col0Unsigned, bool Col1Unsigned, bool Col2Unsigned>
struct t_compact_master_base {
    using codec = t_compact_indirect_base<Col0Unsigned, Col1Unsigned, Col2Unsigned, false, false>;
    static constexpr Relation::arity_type Arity = 3;
    using t_tuple = typename codec::t_tuple;
    using t_key = typename codec::t_key;

    struct comparator {
        int operator()(const t_key& a, const t_key& b) const {
            const int first = codec::compareFirst(a[0], b[0]);
            if (first != 0) return first;
            const auto av = ramBitCast<RamUnsigned>(a[1]);
            const auto bv = ramBitCast<RamUnsigned>(b[1]);
            return av < bv ? -1 : av > bv ? 1 : 0;
        }
        bool less(const t_key& a, const t_key& b) const {
            return (*this)(a, b) < 0;
        }
        bool equal(const t_key& a, const t_key& b) const {
            return (*this)(a, b) == 0;
        }
    };

    using index = btree_set<t_key, comparator>;
    index master;

    class iterator {
        using nested_iterator = typename index::iterator;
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
            value = codec::expand(*nested);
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
        typename index::operation_hints lower;
        typename index::operation_hints upper;
    };
    context createContext() const {
        return context();
    }

    bool insert(const t_tuple& tuple) {
        context ctx;
        return insert(tuple, ctx);
    }
    bool insert(const t_tuple& tuple, context& ctx) {
        return master.insert(codec::key(tuple), ctx.lower);
    }
    bool insert(const RamDomain* tuple) {
        return insert(tuple[0], tuple[1], tuple[2]);
    }
    bool insert(RamDomain first, RamDomain second, RamDomain third) {
        t_tuple tuple;
        tuple[0] = first;
        tuple[1] = second;
        tuple[2] = third;
        return insert(tuple);
    }
    bool contains(const t_tuple& tuple, context& ctx) const {
        return master.contains(codec::key(tuple), ctx.lower);
    }
    bool contains(const t_tuple& tuple) const {
        context ctx;
        return contains(tuple, ctx);
    }
    std::size_t size() const {
        return master.size();
    }
    iterator find(const t_tuple& tuple, context& ctx) const {
        return iterator(master.find(codec::key(tuple), ctx.lower));
    }
    iterator find(const t_tuple& tuple) const {
        context ctx;
        return find(tuple, ctx);
    }

private:
    range<iterator> bounded(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        return make_range(iterator(master.lower_bound(codec::key(lower), ctx.lower)),
                iterator(master.upper_bound(codec::key(upper), ctx.upper)));
    }

public:
    range<iterator> lowerUpperRange_000(const t_tuple&, const t_tuple&, context&) const {
        return make_range(begin(), end());
    }
    range<iterator> lowerUpperRange_100(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        return bounded(lower, upper, ctx);
    }
    range<iterator> lowerUpperRange_110(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        return bounded(lower, upper, ctx);
    }
    range<iterator> lowerUpperRange_111(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        return bounded(lower, upper, ctx);
    }
    bool empty() const {
        return master.empty();
    }
    std::vector<range<iterator>> partition() const {
        std::vector<range<iterator>> result;
        for (const auto& chunk : master.getChunks(4096)) {
            result.emplace_back(iterator(chunk.begin()), iterator(chunk.end()));
        }
        return result;
    }
    void purge() {
        master.clear();
    }
    iterator begin() const {
        return iterator(master.begin());
    }
    iterator end() const {
        return iterator(master.end());
    }
    void printStatistics(std::ostream& out) const {
        out << " arity 3 compact direct b-tree (two stored domains)\n";
        master.printStats(out);
    }
};

template <bool Col0Unsigned, bool Col1Unsigned, bool Col2Unsigned, bool HasReverse, bool HasCross>
using t_compact_select = std::conditional_t<!HasReverse && !HasCross,
        t_compact_master_base<Col0Unsigned, Col1Unsigned, Col2Unsigned>,
        t_compact_indirect_base<Col0Unsigned, Col1Unsigned, Col2Unsigned, HasReverse, HasCross>>;

template <bool HasReverse, bool HasCross>
using t_compact_uuu = t_compact_select<true, true, true, HasReverse, HasCross>;
template <bool HasReverse, bool HasCross>
using t_compact_uui = t_compact_select<true, true, false, HasReverse, HasCross>;
template <bool HasReverse, bool HasCross>
using t_compact_uiu = t_compact_select<true, false, true, HasReverse, HasCross>;
template <bool HasReverse, bool HasCross>
using t_compact_uii = t_compact_select<true, false, false, HasReverse, HasCross>;
template <bool HasReverse, bool HasCross>
using t_compact_iuu = t_compact_select<false, true, true, HasReverse, HasCross>;
template <bool HasReverse, bool HasCross>
using t_compact_iui = t_compact_select<false, true, false, HasReverse, HasCross>;
template <bool HasReverse, bool HasCross>
using t_compact_iiu = t_compact_select<false, false, true, HasReverse, HasCross>;
template <bool HasReverse, bool HasCross>
using t_compact_iii = t_compact_select<false, false, false, HasReverse, HasCross>;

}  // namespace souffle
