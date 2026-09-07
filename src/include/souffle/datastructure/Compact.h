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
#include <mutex>
#include <ostream>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

namespace souffle {

/**
 * A binary relation grouped by its first column.
 *
 * Recursive graph analyses commonly store millions of pairs (node,state) and
 * only ever enumerate states for an exact node.  A B-tree repeats the node in
 * every tuple and pays tree-node overhead for every state.  This representation
 * stores the node once and keeps its states in a compact open-addressed set.
 * It supports the complete scan, exact lookup, and first-column prefix lookup
 * used by generated Souffle code.
 */
struct t_compact_pair {
    static constexpr Relation::arity_type Arity = 2;
    static constexpr std::size_t ShardCount = 256;
    using t_tuple = Tuple<RamDomain, 2>;

    struct flat_set {
        std::vector<RamDomain> slots;
        std::vector<std::uint64_t> occupied;
        std::size_t count = 0;

        bool isOccupied(std::size_t index) const {
            return (occupied[index >> 6U] & (std::uint64_t{1} << (index & 63U))) != 0;
        }
        void markOccupied(std::size_t index) {
            occupied[index >> 6U] |= std::uint64_t{1} << (index & 63U);
        }
        static std::size_t hash(RamDomain value) {
            std::size_t result = std::hash<RamDomain>{}(value);
            result ^= result >> 33U;
            result *= static_cast<std::size_t>(0xff51afd7ed558ccdULL);
            result ^= result >> 33U;
            return result;
        }
        void allocate(std::size_t capacity) {
            slots.assign(capacity, RamDomain{});
            occupied.assign((capacity + 63U) / 64U, 0);
        }
        std::size_t findSlot(RamDomain value) const {
            if (slots.empty()) return 0;
            const std::size_t mask = slots.size() - 1U;
            std::size_t index = hash(value) & mask;
            while (isOccupied(index)) {
                if (slots[index] == value) return index;
                index = (index + 1U) & mask;
            }
            return slots.size();
        }
        void grow() {
            std::vector<RamDomain> oldSlots = std::move(slots);
            std::vector<std::uint64_t> oldOccupied = std::move(occupied);
            allocate(oldSlots.empty() ? 4U : oldSlots.size() * 2U);
            count = 0;
            for (std::size_t i = 0; i < oldSlots.size(); ++i) {
                if ((oldOccupied[i >> 6U] & (std::uint64_t{1} << (i & 63U))) != 0) {
                    insert(oldSlots[i]);
                }
            }
        }
        bool insert(RamDomain value) {
            if (slots.empty() || (count + 1U) * 10U >= slots.size() * 7U) grow();
            const std::size_t mask = slots.size() - 1U;
            std::size_t index = hash(value) & mask;
            while (isOccupied(index)) {
                if (slots[index] == value) return false;
                index = (index + 1U) & mask;
            }
            slots[index] = value;
            markOccupied(index);
            ++count;
            return true;
        }
        bool contains(RamDomain value) const {
            const std::size_t index = findSlot(value);
            return index < slots.size();
        }
        std::size_t firstOccupied(std::size_t from = 0) const {
            while (from < slots.size() && !isOccupied(from)) ++from;
            return from;
        }
    };

    using group_map = std::unordered_map<RamDomain, flat_set>;
    struct shard {
        mutable std::mutex lock;
        group_map groups;
    };
    std::array<shard, ShardCount> shards;
    std::atomic<std::size_t> tupleCount{0};

    class iterator {
        enum class mode { global, group };
        const t_compact_pair* owner = nullptr;
        mode kind = mode::global;
        std::size_t shardIndex = ShardCount;
        std::size_t shardLimit = ShardCount;
        group_map::const_iterator groupIt{};
        const flat_set* fixedGroup = nullptr;
        RamDomain fixedFirst = 0;
        std::size_t slotIndex = 0;
        std::size_t slotLimit = 0;
        mutable t_tuple value{};

        void normalizeGlobal() {
            while (shardIndex < shardLimit) {
                const auto& groups = owner->shards[shardIndex].groups;
                while (groupIt != groups.end()) {
                    slotIndex = groupIt->second.firstOccupied(slotIndex);
                    if (slotIndex < groupIt->second.slots.size()) return;
                    ++groupIt;
                    slotIndex = 0;
                }
                ++shardIndex;
                if (shardIndex < shardLimit) {
                    groupIt = owner->shards[shardIndex].groups.begin();
                }
            }
        }
        void normalizeGroup() {
            if (fixedGroup != nullptr) slotIndex = fixedGroup->firstOccupied(slotIndex);
            if (slotIndex > slotLimit) slotIndex = slotLimit;
        }

    public:
        using iterator_category = std::forward_iterator_tag;
        using value_type = t_tuple;
        using difference_type = std::ptrdiff_t;
        using pointer = const t_tuple*;
        using reference = const t_tuple&;

        iterator() = default;
        static iterator globalBegin(
                const t_compact_pair* relation, std::size_t firstShard, std::size_t endShard) {
            iterator result;
            result.owner = relation;
            result.kind = mode::global;
            result.shardIndex = firstShard;
            result.shardLimit = endShard;
            if (firstShard < endShard) {
                result.groupIt = relation->shards[firstShard].groups.begin();
                result.normalizeGlobal();
            }
            return result;
        }
        static iterator globalEnd(const t_compact_pair* relation, std::size_t endShard) {
            iterator result;
            result.owner = relation;
            result.kind = mode::global;
            result.shardIndex = endShard;
            result.shardLimit = endShard;
            return result;
        }
        static iterator groupBegin(RamDomain first, const flat_set* group) {
            iterator result;
            result.kind = mode::group;
            result.fixedFirst = first;
            result.fixedGroup = group;
            result.slotIndex = 0;
            result.slotLimit = group == nullptr ? 0 : group->slots.size();
            result.normalizeGroup();
            return result;
        }
        static iterator groupAt(RamDomain first, const flat_set* group, std::size_t slot) {
            iterator result;
            result.kind = mode::group;
            result.fixedFirst = first;
            result.fixedGroup = group;
            result.slotIndex = slot;
            result.slotLimit = slot + 1U;
            return result;
        }
        static iterator groupEnd(RamDomain first, const flat_set* group, std::size_t limit) {
            iterator result;
            result.kind = mode::group;
            result.fixedFirst = first;
            result.fixedGroup = group;
            result.slotIndex = limit;
            result.slotLimit = limit;
            return result;
        }
        bool operator==(const iterator& other) const {
            if (kind != other.kind) return false;
            if (kind == mode::global) {
                if (owner != other.owner || shardIndex != other.shardIndex ||
                        shardLimit != other.shardLimit) {
                    return false;
                }
                if (shardIndex >= shardLimit) return true;
                return groupIt == other.groupIt && slotIndex == other.slotIndex;
            }
            return fixedGroup == other.fixedGroup && slotIndex == other.slotIndex &&
                   slotLimit == other.slotLimit;
        }
        bool operator!=(const iterator& other) const {
            return !(*this == other);
        }
        reference operator*() const {
            if (kind == mode::global) {
                value[0] = groupIt->first;
                value[1] = groupIt->second.slots[slotIndex];
            } else {
                value[0] = fixedFirst;
                value[1] = fixedGroup->slots[slotIndex];
            }
            return value;
        }
        pointer operator->() const {
            (void)operator*();
            return &value;
        }
        iterator& operator++() {
            ++slotIndex;
            if (kind == mode::global) {
                normalizeGlobal();
            } else if (slotIndex < slotLimit) {
                normalizeGroup();
            } else {
                slotIndex = slotLimit;
            }
            return *this;
        }
        iterator operator++(int) {
            iterator old(*this);
            ++(*this);
            return old;
        }
    };

    struct context {};
    context createContext() const {
        return {};
    }
    static std::size_t shardFor(RamDomain first) {
        return std::hash<RamDomain>{}(first) & (ShardCount - 1U);
    }
    bool insert(const t_tuple& tuple) {
        context ctx;
        return insert(tuple, ctx);
    }
    bool insert(const t_tuple& tuple, context&) {
        auto& target = shards[shardFor(tuple[0])];
        std::lock_guard<std::mutex> guard(target.lock);
        auto [position, insertedGroup] = target.groups.try_emplace(tuple[0]);
        if (insertedGroup) position->second.slots.reserve(4);
        if (!position->second.insert(tuple[1])) return false;
        tupleCount.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    bool insert(const RamDomain* tuple) {
        return insert(tuple[0], tuple[1]);
    }
    bool insert(RamDomain first, RamDomain second) {
        t_tuple tuple{{first, second}};
        return insert(tuple);
    }
    const flat_set* findGroup(RamDomain first) const {
        const auto& groups = shards[shardFor(first)].groups;
        const auto found = groups.find(first);
        return found == groups.end() ? nullptr : &found->second;
    }
    bool contains(const t_tuple& tuple, context&) const {
        const flat_set* group = findGroup(tuple[0]);
        return group != nullptr && group->contains(tuple[1]);
    }
    bool contains(const t_tuple& tuple) const {
        context ctx;
        return contains(tuple, ctx);
    }
    std::size_t size() const {
        return tupleCount.load(std::memory_order_relaxed);
    }
    iterator find(const t_tuple& tuple, context&) const {
        const flat_set* group = findGroup(tuple[0]);
        if (group == nullptr) return end();
        const std::size_t slot = group->findSlot(tuple[1]);
        return slot < group->slots.size() ? iterator::groupAt(tuple[0], group, slot) : end();
    }
    iterator find(const t_tuple& tuple) const {
        context ctx;
        return find(tuple, ctx);
    }
    range<iterator> lowerUpperRange_00(const t_tuple&, const t_tuple&, context&) const {
        return make_range(begin(), end());
    }
    range<iterator> lowerUpperRange_10(
            const t_tuple& lower, const t_tuple&, context&) const {
        const flat_set* group = findGroup(lower[0]);
        if (group == nullptr) return make_range(end(), end());
        return make_range(iterator::groupBegin(lower[0], group),
                iterator::groupEnd(lower[0], group, group->slots.size()));
    }
    range<iterator> lowerUpperRange_11(
            const t_tuple& lower, const t_tuple&, context&) const {
        const flat_set* group = findGroup(lower[0]);
        if (group == nullptr) return make_range(end(), end());
        const std::size_t slot = group->findSlot(lower[1]);
        if (slot >= group->slots.size()) return make_range(end(), end());
        return make_range(iterator::groupAt(lower[0], group, slot),
                iterator::groupEnd(lower[0], group, slot + 1U));
    }
    bool empty() const {
        return size() == 0;
    }
    std::vector<range<iterator>> partition() const {
        std::vector<range<iterator>> result;
        result.reserve(ShardCount);
        for (std::size_t index = 0; index < ShardCount; ++index) {
            if (!shards[index].groups.empty()) {
                result.emplace_back(iterator::globalBegin(this, index, index + 1U),
                        iterator::globalEnd(this, index + 1U));
            }
        }
        return result;
    }
    void purge() {
        for (auto& target : shards) {
            std::lock_guard<std::mutex> guard(target.lock);
            target.groups.clear();
        }
        tupleCount.store(0, std::memory_order_relaxed);
    }
    iterator begin() const {
        return iterator::globalBegin(this, 0, ShardCount);
    }
    iterator end() const {
        return iterator::globalEnd(this, ShardCount);
    }
    void printStatistics(std::ostream& out) const {
        out << " arity 2 compact grouped hash relation tuples " << size() << "\n";
    }
};

/**
 * Compact storage for register def-use tuples
 * (EA_def, Register, EA_used, OperandIndex).
 *
 * The generated analysis needs three different orders.  Normal B-tree
 * relations store all four domains in every index and again in main/delta/new.
 * Store one packed three-domain record and put only stable pointers in the
 * indices.  Register and operand index are 32-bit identifiers and therefore
 * share one RamDomain without loss.
 */
struct t_compact_def_used {
    static constexpr Relation::arity_type Arity = 4;
    static constexpr std::size_t LaneCount = 64;
    using t_tuple = Tuple<RamDomain, 4>;
    using t_key = Tuple<RamDomain, 3>;  // def, used, packed(register,index)

    static std::uint32_t encodeSigned32(RamDomain value) {
        const auto wide = ramBitCast<RamSigned>(value);
        assert(wide >= std::numeric_limits<std::int32_t>::min() &&
                wide <= std::numeric_limits<std::int32_t>::max());
        return static_cast<std::uint32_t>(static_cast<std::int32_t>(wide)) ^ 0x80000000U;
    }
    static RamDomain decodeSigned32(std::uint32_t encoded) {
        const std::uint32_t raw = encoded ^ 0x80000000U;
        const RamSigned value = raw <= 0x7fffffffU
                                        ? static_cast<RamSigned>(raw)
                                        : static_cast<RamSigned>(static_cast<std::uint64_t>(raw) -
                                                  (std::uint64_t{1} << 32));
        return ramBitCast<RamDomain>(value);
    }
    static std::uint32_t encodeUnsigned32(RamDomain value) {
        const auto wide = ramBitCast<RamUnsigned>(value);
        assert(wide <= std::numeric_limits<std::uint32_t>::max());
        return static_cast<std::uint32_t>(wide);
    }
    static RamDomain packEncoded(std::uint32_t reg, std::uint32_t index) {
        return ramBitCast<RamDomain>((static_cast<RamUnsigned>(reg) << 32) | index);
    }
    static RamDomain pack(RamDomain reg, RamDomain index) {
        return packEncoded(encodeSigned32(reg), encodeUnsigned32(index));
    }
    static std::uint32_t packedReg(const t_key& value) {
        return static_cast<std::uint32_t>(ramBitCast<RamUnsigned>(value[2]) >> 32);
    }
    static std::uint32_t packedIndex(const t_key& value) {
        return static_cast<std::uint32_t>(ramBitCast<RamUnsigned>(value[2]));
    }
    static t_key key(const t_tuple& tuple) {
        return t_key{{tuple[0], tuple[2], pack(tuple[1], tuple[3])}};
    }
    static t_tuple expand(const t_key& compact) {
        return t_tuple{{compact[0], decodeSigned32(packedReg(compact)), compact[1],
                ramBitCast<RamDomain>(static_cast<RamUnsigned>(packedIndex(compact)))}};
    }
    static int compareUnsigned(RamDomain a, RamDomain b) {
        const auto av = ramBitCast<RamUnsigned>(a);
        const auto bv = ramBitCast<RamUnsigned>(b);
        return av < bv ? -1 : av > bv ? 1 : 0;
    }
    static int compare32(std::uint32_t a, std::uint32_t b) {
        return a < b ? -1 : a > b ? 1 : 0;
    }

    // Original selected orders: [0,2], [2,1,3,0], and [0,1].
    struct def_used_comparator {
        int operator()(const t_key* a, const t_key* b) const {
            int result = compareUnsigned((*a)[0], (*b)[0]);
            if (result != 0) return result;
            result = compareUnsigned((*a)[1], (*b)[1]);
            if (result != 0) return result;
            result = compare32(packedReg(*a), packedReg(*b));
            if (result != 0) return result;
            return compare32(packedIndex(*a), packedIndex(*b));
        }
        bool less(const t_key* a, const t_key* b) const { return (*this)(a, b) < 0; }
        bool equal(const t_key* a, const t_key* b) const { return (*this)(a, b) == 0; }
    };
    struct used_reg_comparator {
        int operator()(const t_key* a, const t_key* b) const {
            int result = compareUnsigned((*a)[1], (*b)[1]);
            if (result != 0) return result;
            result = compare32(packedReg(*a), packedReg(*b));
            if (result != 0) return result;
            result = compare32(packedIndex(*a), packedIndex(*b));
            if (result != 0) return result;
            return compareUnsigned((*a)[0], (*b)[0]);
        }
        bool less(const t_key* a, const t_key* b) const { return (*this)(a, b) < 0; }
        bool equal(const t_key* a, const t_key* b) const { return (*this)(a, b) == 0; }
    };
    struct def_reg_comparator {
        int operator()(const t_key* a, const t_key* b) const {
            int result = compareUnsigned((*a)[0], (*b)[0]);
            if (result != 0) return result;
            result = compare32(packedReg(*a), packedReg(*b));
            if (result != 0) return result;
            result = compareUnsigned((*a)[1], (*b)[1]);
            if (result != 0) return result;
            return compare32(packedIndex(*a), packedIndex(*b));
        }
        bool less(const t_key* a, const t_key* b) const { return (*this)(a, b) < 0; }
        bool equal(const t_key* a, const t_key* b) const { return (*this)(a, b) == 0; }
    };

    using def_used_index = btree_set<const t_key*, def_used_comparator>;
    using used_reg_index = btree_set<const t_key*, used_reg_comparator>;
    using def_reg_index = btree_set<const t_key*, def_reg_comparator>;
    def_used_index byDefUsed;
    used_reg_index byUsedReg;
    def_reg_index byDefReg;
    std::array<Table<t_key, 256>, LaneCount> dataTables;
    std::array<Lock, LaneCount> insertLocks;
    std::array<t_key*, LaneCount> unpublished{};

    class iterator {
        using iter0 = typename def_used_index::iterator;
        using iter1 = typename used_reg_index::iterator;
        using iter2 = typename def_reg_index::iterator;
        std::variant<iter0, iter1, iter2> nested;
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
        explicit iterator(iter0 it) : nested(it) {}
        explicit iterator(iter1 it) : nested(it) {}
        explicit iterator(iter2 it) : nested(it) {}
        bool operator==(const iterator& other) const {
            if (nested.index() != other.nested.index()) return false;
            if (nested.index() == 0) return std::get<0>(nested) == std::get<0>(other.nested);
            if (nested.index() == 1) return std::get<1>(nested) == std::get<1>(other.nested);
            return std::get<2>(nested) == std::get<2>(other.nested);
        }
        bool operator!=(const iterator& other) const { return !(*this == other); }
        reference operator*() const { value = expand(*current()); return value; }
        pointer operator->() const { (void)operator*(); return &value; }
        iterator& operator++() {
            if (nested.index() == 0) ++std::get<0>(nested);
            else if (nested.index() == 1) ++std::get<1>(nested);
            else ++std::get<2>(nested);
            return *this;
        }
        iterator operator++(int) { iterator old(*this); ++(*this); return old; }
    };

    struct context {
        typename def_used_index::operation_hints defUsedLower, defUsedUpper;
        typename used_reg_index::operation_hints usedRegLower, usedRegUpper;
        typename def_reg_index::operation_hints defRegLower, defRegUpper;
    };
    context createContext() const { return {}; }

    bool insert(const t_tuple& tuple) { context ctx; return insert(tuple, ctx); }
    bool insert(const t_tuple& tuple, context& ctx) {
        const t_key compact = key(tuple);
        std::size_t hash = std::hash<RamDomain>{}(compact[0]);
        hash ^= std::hash<RamDomain>{}(compact[1]) + 0x9e3779b9U + (hash << 6U) + (hash >> 2U);
        hash ^= std::hash<RamDomain>{}(compact[2]) + 0x9e3779b9U + (hash << 6U) + (hash >> 2U);
        const std::size_t lane = hash & (LaneCount - 1U);
        [[maybe_unused]] auto lease = insertLocks[lane].acquire();
        // Different lanes mutate the same B-tree. Its ordinary contains() is
        // a quiescent-phase lookup, not a safe precheck for concurrent insert.
        // Let the concurrent master insert decide uniqueness. On rejection it
        // does not retain this pointer, so reuse that unpublished slot under
        // the lane lock instead of allocating storage for every duplicate.
        auto*& pending = unpublished[lane];
        if (pending == nullptr) {
            // Table's underlying object is mutable; its API returns const T&.
            pending = const_cast<t_key*>(&dataTables[lane].insert(compact));
        } else {
            *pending = compact;
        }
        const t_key* stored = pending;
        if (!byDefUsed.insert(stored, ctx.defUsedLower)) return false;
        pending = nullptr;  // Published tuples are immutable from this point.
        byUsedReg.insert(stored, ctx.usedRegLower);
        byDefReg.insert(stored, ctx.defRegLower);
        return true;
    }
    bool insert(const RamDomain* tuple) {
        return insert(t_tuple{{tuple[0], tuple[1], tuple[2], tuple[3]}});
    }
    bool insert(RamDomain a, RamDomain b, RamDomain c, RamDomain d) {
        return insert(t_tuple{{a, b, c, d}});
    }
    bool contains(const t_tuple& tuple, context& ctx) const {
        const t_key compact = key(tuple); const t_key* probe = &compact;
        return byDefUsed.contains(probe, ctx.defUsedLower);
    }
    bool contains(const t_tuple& tuple) const { context ctx; return contains(tuple, ctx); }
    std::size_t size() const { return byDefUsed.size(); }
    iterator find(const t_tuple& tuple, context& ctx) const {
        const t_key compact = key(tuple); const t_key* probe = &compact;
        return iterator(byDefUsed.find(probe, ctx.defUsedLower));
    }
    iterator find(const t_tuple& tuple) const { context ctx; return find(tuple, ctx); }

private:
    range<iterator> defUsedBounded(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        const t_key lo = key(lower), hi = key(upper); const t_key* lp = &lo; const t_key* hp = &hi;
        return make_range(iterator(byDefUsed.lower_bound(lp, ctx.defUsedLower)), iterator(byDefUsed.upper_bound(hp, ctx.defUsedUpper)));
    }
    range<iterator> usedRegBounded(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        const t_key lo = key(lower), hi = key(upper); const t_key* lp = &lo; const t_key* hp = &hi;
        return make_range(iterator(byUsedReg.lower_bound(lp, ctx.usedRegLower)), iterator(byUsedReg.upper_bound(hp, ctx.usedRegUpper)));
    }
    range<iterator> defRegBounded(const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        const t_key lo = key(lower), hi = key(upper); const t_key* lp = &lo; const t_key* hp = &hi;
        return make_range(iterator(byDefReg.lower_bound(lp, ctx.defRegLower)), iterator(byDefReg.upper_bound(hp, ctx.defRegUpper)));
    }

    // A generated partial range represents an unbound signed column with the
    // 64-bit MIN/MAX RamDomain sentinels.  They are not relation values and
    // must not pass through the 32-bit register encoder: truncating them turns
    // MIN into encoded zero (0x80000000) and MAX into encoded -1 (0x7fffffff),
    // reversing the range.  Build the three ranges with an unbound register
    // directly in the encoded key space instead.
    range<iterator> defOnlyBounded(
            const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        const t_key lo{{lower[0], ramBitCast<RamDomain>(RamUnsigned{0}),
                packEncoded(0, 0)}};
        const t_key hi{{upper[0], ramBitCast<RamDomain>(MAX_RAM_UNSIGNED),
                packEncoded(std::numeric_limits<std::uint32_t>::max(),
                        std::numeric_limits<std::uint32_t>::max())}};
        const t_key* lp = &lo;
        const t_key* hp = &hi;
        return make_range(iterator(byDefReg.lower_bound(lp, ctx.defRegLower)),
                iterator(byDefReg.upper_bound(hp, ctx.defRegUpper)));
    }
    range<iterator> defUsedOnlyBounded(
            const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        const t_key lo{{lower[0], lower[2], packEncoded(0, 0)}};
        const t_key hi{{upper[0], upper[2],
                packEncoded(std::numeric_limits<std::uint32_t>::max(),
                        std::numeric_limits<std::uint32_t>::max())}};
        const t_key* lp = &lo;
        const t_key* hp = &hi;
        return make_range(iterator(byDefUsed.lower_bound(lp, ctx.defUsedLower)),
                iterator(byDefUsed.upper_bound(hp, ctx.defUsedUpper)));
    }
    range<iterator> usedOnlyBounded(
            const t_tuple& lower, const t_tuple& upper, context& ctx) const {
        const t_key lo{{ramBitCast<RamDomain>(RamUnsigned{0}), lower[2],
                packEncoded(0, 0)}};
        const t_key hi{{ramBitCast<RamDomain>(MAX_RAM_UNSIGNED), upper[2],
                packEncoded(std::numeric_limits<std::uint32_t>::max(),
                        std::numeric_limits<std::uint32_t>::max())}};
        const t_key* lp = &lo;
        const t_key* hp = &hi;
        return make_range(iterator(byUsedReg.lower_bound(lp, ctx.usedRegLower)),
                iterator(byUsedReg.upper_bound(hp, ctx.usedRegUpper)));
    }

public:
    range<iterator> lowerUpperRange_0000(const t_tuple&, const t_tuple&, context&) const { return make_range(begin(), end()); }
    range<iterator> lowerUpperRange_1000(const t_tuple& l, const t_tuple& u, context& c) const { return defOnlyBounded(l,u,c); }
    range<iterator> lowerUpperRange_1010(const t_tuple& l, const t_tuple& u, context& c) const { return defUsedOnlyBounded(l,u,c); }
    range<iterator> lowerUpperRange_1111(const t_tuple& l, const t_tuple& u, context& c) const { return defUsedBounded(l,u,c); }
    range<iterator> lowerUpperRange_1100(const t_tuple& l, const t_tuple& u, context& c) const { return defRegBounded(l,u,c); }
    range<iterator> lowerUpperRange_1110(const t_tuple& l, const t_tuple& u, context& c) const { return defRegBounded(l,u,c); }
    range<iterator> lowerUpperRange_0110(const t_tuple& l, const t_tuple& u, context& c) const { return usedRegBounded(l,u,c); }
    range<iterator> lowerUpperRange_0111(const t_tuple& l, const t_tuple& u, context& c) const { return usedRegBounded(l,u,c); }
    range<iterator> lowerUpperRange_0010(const t_tuple& l, const t_tuple& u, context& c) const { return usedOnlyBounded(l,u,c); }
    bool empty() const { return byDefUsed.empty(); }
    std::vector<range<iterator>> partition() const {
        std::vector<range<iterator>> result;
        for (const auto& chunk : byDefUsed.getChunks(4096)) result.emplace_back(iterator(chunk.begin()), iterator(chunk.end()));
        return result;
    }
    void purge() {
        byDefUsed.clear(); byUsedReg.clear(); byDefReg.clear();
        unpublished.fill(nullptr);
        for (auto& table : dataTables) table.clear();
    }
    iterator begin() const { return iterator(byDefUsed.begin()); }
    iterator end() const { return iterator(byDefUsed.end()); }
    void printStatistics(std::ostream& out) const {
        out << " arity 4 compact register def-use relation tuples " << size() << "\n";
    }
};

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
    std::array<t_key*, LaneCount> unpublished{};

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
        [[maybe_unused]] auto lease = insertLocks[lane].acquire();
        // As for def-use storage, contains() cannot race with other lanes'
        // inserts. Reuse only a slot rejected by the concurrent master index;
        // successfully published pointers remain immutable in every index.
        auto*& pending = unpublished[lane];
        if (pending == nullptr) {
            pending = const_cast<t_key*>(&dataTables[lane].insert(compact));
        } else {
            *pending = compact;
        }
        const t_key* stored = pending;
        if (!master.insert(stored, ctx.masterLower)) return false;
        pending = nullptr;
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
        unpublished.fill(nullptr);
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
