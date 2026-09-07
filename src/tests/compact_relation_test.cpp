/*
 * Souffle - A Datalog Compiler
 * Copyright (c) 2026, The Souffle Developers. All rights reserved
 * Licensed under the Universal Permissive License v 1.0 as shown at:
 * https://opensource.org/licenses/UPL
 */

#include "souffle/RamTypes.h"

#if RAM_DOMAIN_SIZE == 64
#include "souffle/datastructure/Compact.h"
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << std::endl;
        std::exit(1);
    }
}

template <class Relation, class MakeTuple, class CheckIndices>
void exercise(const char* name, MakeTuple makeTuple, CheckIndices checkIndices) {
    constexpr int Count = 65521;
    Relation relation;
    for (int round = 0; round < 3; ++round) {
        std::cerr << name << " round " << round << std::endl;
        std::atomic<std::size_t> inserted{0};
        // Equal tuples share a lane, but concurrent different-lane insertions
        // split the SAME master tree. A plain contains() here is not safe.
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            auto context = relation.createContext();
#ifdef _OPENMP
#pragma omp for schedule(static, 1)
#endif
            for (int i = 0; i < Count * 8; ++i) {
                const int id = static_cast<int>((static_cast<long long>(i) * 48271) % Count);
                if (relation.insert(makeTuple(id), context)) {
                    inserted.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        if (inserted != Count) {
            std::cerr << "inserted=" << inserted.load() << " expected=" << Count << std::endl;
        }
        require(inserted == Count, "duplicate insertion returned true or unique tuple was lost");
        require(relation.size() == Count, "master size");
        std::size_t stored = 0;
        for (const auto& lane : relation.dataTables)
            stored += lane.size();
        require(stored <= Count + Relation::LaneCount, "duplicate storage must stay bounded per lane");
        require(static_cast<std::size_t>(std::distance(relation.begin(), relation.end())) == Count,
                "master iteration");
        auto context = relation.createContext();
        for (int i = 0; i < Count; ++i) {
            const auto tuple = makeTuple(i);
            require(relation.contains(tuple, context), "missing tuple after concurrent insertion");
            require(!relation.insert(tuple, context), "duplicate after quiescence");
        }
        checkIndices(relation);
        relation.purge();
        require(relation.empty(), "purge master");
        for (const auto& lane : relation.dataTables)
            require(lane.size() == 0, "purge tuple storage");
        // The next round reuses the relation with NEW operation contexts. Any
        // unpublished per-lane slots must have been reset together with storage.
    }
    std::cerr << "PASS " << name << std::endl;
}
}  // namespace

int main() {
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(32);
#endif
    exercise<souffle::t_compact_def_used>(
            "def_used",
            [](int id) {
                return souffle::t_compact_def_used::t_tuple{{0x140000000LL + id * 16LL, id % 32 - 16,
                        0x180000000LL + ((id * 17LL) % 65521) * 8, id % 4}};
            },
            [](const auto& relation) {
                require(relation.byUsedReg.size() == relation.size(), "used/reg index size");
                require(relation.byDefReg.size() == relation.size(), "def/reg index size");
                for (const auto* key : relation.byDefUsed) {
                    require(relation.byUsedReg.contains(key), "used/reg index tuple");
                    require(relation.byDefReg.contains(key), "def/reg index tuple");
                }
            });
    using Indirect = souffle::t_compact_indirect_base<true, false, false, true, true>;
    exercise<Indirect>(
            "indirect",
            [](int id) { return Indirect::t_tuple{{0x180000000LL + id * 16LL, id % 193 - 96, id % 7 - 3}}; },
            [](const auto& relation) {
                require(relation.reverse.size() == relation.size(), "reverse index size");
                require(relation.cross.size() == relation.size(), "cross index size");
                for (const auto* key : relation.master) {
                    require(relation.reverse.contains(key), "reverse index tuple");
                    require(relation.cross.contains(key), "cross index tuple");
                }
            });
    return 0;
}
#else
int main() {
    return 0;
}  // Compact relations are selected only with 64-bit domains.
#endif
