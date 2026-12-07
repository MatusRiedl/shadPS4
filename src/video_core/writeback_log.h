// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <mutex>
#include <string>
#include "common/types.h"

namespace VideoCore {

/// Overtime: the last GPU results written into guest memory. When a shader's code turns out to be
/// missing, the log names the write that covered its address.
class WritebackLog {
public:
    enum class Path : u32 { CollectorImage, LinearImage, ImageEdge, Buffer, Count };

    struct Entry {
        VAddr address;
        u64 size;
        u64 time_us;
    };

    static constexpr const char* Name(Path path) {
        constexpr std::array names{"collector image", "linear image", "image edge", "buffer"};
        return names[static_cast<u32>(path)];
    }

    static u64 NowUs() {
        return std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    void Add(Path path, VAddr address, u64 size) {
        std::scoped_lock lk{mutex};
        auto& ring = rings[static_cast<u32>(path)];
        ring.entries[ring.next++ % ring.entries.size()] = {address, size, NowUs()};
    }

    /// Calls func(path, entry) for the newest write of each path that touched the range.
    void ForEachLast(VAddr address, u64 size, auto&& func) {
        std::scoped_lock lk{mutex};
        for (u32 i = 0; i < rings.size(); ++i) {
            const auto& ring = rings[i];
            const u64 count = std::min<u64>(ring.next, ring.entries.size());
            for (u64 k = 1; k <= count; ++k) {
                const auto& entry = ring.entries[(ring.next - k) % ring.entries.size()];
                if (entry.address < address + size && address < entry.address + entry.size) {
                    func(static_cast<Path>(i), entry);
                    break;
                }
            }
        }
    }

    /// How far back each ring reaches.
    std::string Coverage(u64 now_us) {
        std::scoped_lock lk{mutex};
        std::string text;
        for (u32 i = 0; i < rings.size(); ++i) {
            const auto& ring = rings[i];
            const u64 oldest = ring.next > ring.entries.size() ? ring.next : 0;
            text += i == 0 ? "" : ", ";
            text += Name(static_cast<Path>(i));
            text += ring.next == 0
                        ? " none"
                        : " since " +
                              std::to_string((now_us - ring.entries[oldest % ring.entries.size()]
                                                           .time_us) /
                                             1000) +
                              " ms";
        }
        return text;
    }

private:
    struct Ring {
        std::array<Entry, 4096> entries{};
        u64 next{};
    };
    std::mutex mutex;
    std::array<Ring, static_cast<u32>(Path::Count)> rings{};
};

inline WritebackLog writeback_log;

} // namespace VideoCore
