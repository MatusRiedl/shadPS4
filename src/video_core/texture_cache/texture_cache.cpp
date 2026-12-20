// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>
#include <xxhash.h>

#include "common/assert.h"
#include "common/debug.h"
#include "common/div_ceil.h"
#include "common/hash.h"
#include "common/overtime_switch.h"
#include "core/emulator_settings.h"
#include "core/memory.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/page_manager.h"
#include "video_core/renderer_vulkan/liverpool_to_vk.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/texture_cache/host_compatibility.h"
#include "video_core/texture_cache/texture_cache.h"
#include "video_core/texture_cache/tile_manager.h"
#include "video_core/writeback_log.h"

namespace VideoCore {

// Overtime (tests): OVERTIME_GC_LOG=<file> writes one CSV row a second: VRAM used and the
// collector marks in MiB, then the images registered, freed and read back and the GPU waits
// (scheduler.Finish) the collector made in that second.
namespace {
struct GcLog {
    std::FILE* file{};
    std::chrono::steady_clock::time_point start{}, last{};
    u64 registered{}, freed{}, downloaded{}, finishes{};

    GcLog() {
        const char* path = std::getenv("OVERTIME_GC_LOG");
        if (path && path[0] != 0) {
            file = std::fopen(path, "w");
        }
        if (file) {
            std::fputs("t_s,used_mb,trigger_mb,pressure_mb,critical_mb,registered,freed,"
                       "downloaded,finishes\n",
                       file);
            start = last = std::chrono::steady_clock::now();
        }
    }

    void Row(u64 used, u64 trigger, u64 pressure, u64 critical) {
        const auto now = std::chrono::steady_clock::now();
        if (!file || now - last < std::chrono::seconds(1)) {
            return;
        }
        last = now;
        std::fprintf(file, "%.1f,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
                     std::chrono::duration<double>(now - start).count(),
                     static_cast<unsigned long long>(used >> 20),
                     static_cast<unsigned long long>(trigger >> 20),
                     static_cast<unsigned long long>(pressure >> 20),
                     static_cast<unsigned long long>(critical >> 20),
                     static_cast<unsigned long long>(registered),
                     static_cast<unsigned long long>(freed),
                     static_cast<unsigned long long>(downloaded),
                     static_cast<unsigned long long>(finishes));
        std::fflush(file);
        registered = freed = downloaded = finishes = 0;
    }
};
GcLog gc_log;
} // namespace

static constexpr u32 MAX_IMAGES = std::numeric_limits<u16>::max();
static constexpr u32 MAX_IMAGE_VIEWS = std::numeric_limits<u16>::max();
static constexpr u32 MAX_SAMPLERS = std::numeric_limits<u16>::max();
static constexpr u64 KEEP_WITH_SHADER_SIZE = 1_MB;

static u64 HashBackingMemory(VAddr virtual_addr, u64 size) {
    static constexpr std::array<u8, Core::GUEST_PAGE_SIZE> zeros{};
    auto* state = XXH3_createState();
    const auto& backing_pages = Core::Memory::Instance()->GetAddressSpace().BackingPages();
    XXH3_64bits_reset(state);
    while (size) {
        const u64 page = virtual_addr >> Core::GUEST_PAGE_BITS;
        const u64 offset_in_page = virtual_addr & (Core::GUEST_PAGE_SIZE - 1);
        const u64 hash_size = std::min<u64>(Core::GUEST_PAGE_SIZE - offset_in_page, size);
        if (auto* entry = backing_pages.find(page); entry && *entry) {
            XXH3_64bits_update(state, *entry + offset_in_page, hash_size);
        } else {
            XXH3_64bits_update(state, zeros.data(), hash_size);
        }
        size -= hash_size;
        virtual_addr += hash_size;
    }
    const u64 hash = XXH3_64bits_digest(state);
    XXH3_freeState(state);
    return hash;
}

// Overtime: the shader code in guest memory [addr, addr + size) as offsets from addr, sorted:
// for each shader header ("OrbShdr") the 64 KB before it (how far SearchBinaryInfo looks back
// from a program's code) up to 64 bytes after it. A header split across two pages is not seen.
static std::vector<std::pair<u64, u64>> FindShaderRanges(VAddr addr, u64 size) {
    constexpr auto& sig = AmdGpu::BinaryInfo::signature_ref;
    constexpr u64 reach = 0x4000 * sizeof(u32);
    std::vector<std::pair<u64, u64>> out;
    const auto& backing_pages = Core::Memory::Instance()->GetAddressSpace().BackingPages();
    u64 pos = 0;
    while (pos < size) {
        const VAddr va = addr + pos;
        const u64 page = va >> Core::GUEST_PAGE_BITS;
        const u64 offset_in_page = va & (Core::GUEST_PAGE_SIZE - 1);
        const u64 part = std::min<u64>(Core::GUEST_PAGE_SIZE - offset_in_page, size - pos);
        if (auto* entry = backing_pages.find(page); entry && *entry) {
            const u8* begin = *entry + offset_in_page;
            const u8* end = begin + part;
            for (const u8* hit = std::search(begin, end, sig.begin(), sig.end()); hit != end;
                 hit = std::search(hit + 1, end, sig.begin(), sig.end())) {
                const u64 at = pos + static_cast<u64>(hit - begin);
                const u64 from = at > reach ? at - reach : 0;
                const u64 to = std::min<u64>(at + 64, size);
                if (!out.empty() && from <= out.back().second) {
                    out.back().second = std::max(out.back().second, to);
                } else {
                    out.emplace_back(from, to);
                }
            }
        }
        pos += part;
    }
    return out;
}

// Overtime: how the collector tiled the images it wrote back, by address, to tell when an image is
// loaded from that memory with other tiling parameters (its tiles come out scrambled). GPU thread.
namespace {
struct TiledAs {
    u32 size, width, height, pitch, bits, levels;
    AmdGpu::TileMode tile_mode;
    u32 bank_swizzle;
    bool alt_tile, is_target;
};
absl::flat_hash_map<VAddr, TiledAs> collected_as;

TiledAs TilingOf(const Image& image) {
    const auto& info = image.info;
    return {info.guest_size,
            info.size.width,
            info.size.height,
            static_cast<u32>(info.mips_layout[0].pitch) >> (info.props.is_block ? 2 : 0),
            info.num_bits,
            info.resources.levels,
            info.tile_mode,
            info.bank_swizzle,
            info.alt_tile,
            image.usage.render_target != 0};
}

void NoteCollected(const Image& image) {
    if (collected_as.size() > 16384) {
        collected_as.clear();
    }
    collected_as[image.info.guest_address] = TilingOf(image);
}

void CheckReload(const Image& image) {
    const auto it = collected_as.find(image.info.guest_address);
    if (it == collected_as.end()) {
        return;
    }
    const TiledAs was = it->second;
    const TiledAs now = TilingOf(image);
    collected_as.erase(it);
    static u32 reloads = 0, mismatches = 0;
    ++reloads;
    if (was.pitch == now.pitch && was.bits == now.bits && was.tile_mode == now.tile_mode &&
        was.bank_swizzle == now.bank_swizzle && was.alt_tile == now.alt_tile) {
        if (reloads % 256 == 0) {
            LOG_WARNING(Core, "Overtime collector: {} reloads, {} with other tiling", reloads,
                        mismatches);
        }
        return;
    }
    if (++mismatches <= 64 || mismatches % 256 == 0) {
        const auto text = [](const TiledAs& t) {
            return fmt::format("{:#x} {}x{} pitch {} bits {} mips {} tile {} alt {} swizzle {}{}",
                               t.size, t.width, t.height, t.pitch, t.bits, t.levels,
                               static_cast<u32>(t.tile_mode), t.alt_tile, t.bank_swizzle,
                               t.is_target ? " target" : "");
        };
        LOG_WARNING(Core,
                    "Overtime collector: {:#x} was written back as {} and is loaded as {} "
                    "({} of {} reloads)",
                    image.info.guest_address, text(was), text(now), mismatches, reloads);
    }
}
} // namespace

// Overtime (tests only): OVERTIME_TEXDUMP=<existing folder> saves the tiled bytes of every image the
// collector writes back, and of every image later loaded from memory one of them covered, with a
// log of the overlaps. To decode offline which step damages a texture. GPU thread only.
namespace {
struct TexDump {
    static constexpr u64 MAX_IMAGE = 24_MB;
    static constexpr u64 MAX_TOTAL = 6_GB;
    struct Entry {
        u64 seq;
        VAddr addr;
        u64 size;
        u64 hash;
        std::string what;
    };
    std::string dir;
    std::FILE* log{};
    u64 seq{}, total{};
    std::vector<Entry> written;

    TexDump() {
        const char* path = std::getenv("OVERTIME_TEXDUMP");
        if (path && path[0] != 0) {
            dir = path;
            log = std::fopen((dir + "/log.txt").c_str(), "w");
        }
    }

    bool On() const {
        return log != nullptr;
    }

    static std::string Describe(const Image& image) {
        const auto& i = image.info;
        return fmt::format("{:x}_{:x}_{}_{}x{}x{}_p{}_lp{}x{}_b{}_m{}_l{}_t{}_a{}_s{}_f{:x}_{}{}{}",
                           i.guest_address, i.guest_size, vk::to_string(i.pixel_format),
                           i.size.width, i.size.height, i.size.depth, i.pitch,
                           u32(i.mips_layout[0].pitch), u32(i.mips_layout[0].height), i.num_bits,
                           i.resources.levels, i.resources.layers, static_cast<u32>(i.tile_mode),
                           u32(i.alt_tile), u32(i.bank_swizzle), static_cast<u32>(image.flags),
                           image.usage.render_target ? "R" : "", image.usage.storage ? "S" : "",
                           image.usage.texture ? "T" : "");
    }

    void Line(const std::string& text) {
        std::fprintf(log, "%llu %s\n", static_cast<unsigned long long>(WritebackLog::NowUs()),
                     text.c_str());
        std::fflush(log);
    }

    void Save(u64 id, const char* kind, const std::string& what, const u8* data, u64 size) {
        if (size > MAX_IMAGE || total + size > MAX_TOTAL) {
            return;
        }
        total += size;
        const auto name = fmt::format("{}/{:05}_{}_{}.bin", dir, id, kind, what);
        if (std::FILE* f = std::fopen(name.c_str(), "wb")) {
            std::fwrite(data, 1, size, f);
            std::fclose(f);
        }
    }

    static std::vector<u8> ReadBacking(VAddr addr, u64 size) {
        std::vector<u8> out(size);
        const auto& pages = Core::Memory::Instance()->GetAddressSpace().BackingPages();
        for (u64 pos = 0; pos < size;) {
            const VAddr va = addr + pos;
            const u64 in_page = va & (Core::GUEST_PAGE_SIZE - 1);
            const u64 part = std::min<u64>(Core::GUEST_PAGE_SIZE - in_page, size - pos);
            if (auto* entry = pages.find(va >> Core::GUEST_PAGE_BITS); entry && *entry) {
                std::memcpy(out.data() + pos, *entry + in_page, part);
            }
            pos += part;
        }
        return out;
    }

    void OnWritten(u64 id, VAddr addr, u64 size, const std::string& what, const u8* data) {
        Save(id, "w", what, data, size);
        if (written.size() >= 8192) {
            written.erase(written.begin(), written.begin() + 4096);
        }
        written.push_back({id, addr, size, HashBackingMemory(addr, size), what});
    }

    void OnLoad(const Image& image) {
        const VAddr addr = image.info.guest_address;
        const u64 size = image.info.guest_size;
        std::string hits;
        u32 count = 0;
        for (auto it = written.rbegin(); it != written.rend() && count < 8; ++it) {
            if (it->addr < addr + size && addr < it->addr + it->size) {
                ++count;
                hits += fmt::format(" | {} {} {}", it->seq, it->what,
                                    it->size > MAX_IMAGE                               ? "big"
                                    : HashBackingMemory(it->addr, it->size) == it->hash ? "same"
                                                                                        : "CHANGED");
            }
        }
        if (count == 0) {
            return;
        }
        const u64 id = ++seq;
        const auto what = Describe(image);
        Line(fmt::format("LOAD {} {} over{}", id, what, hits));
        if (size <= MAX_IMAGE) {
            const auto data = ReadBacking(addr, size);
            Save(id, "r", what, data.data(), size);
        }
    }
};
TexDump tex_dump;
} // namespace

TextureCache::TextureCache(const Vulkan::Instance& instance_, Vulkan::Scheduler& scheduler_,
                           Vulkan::Runtime& runtime_, AmdGpu::Liverpool* liverpool_,
                           BufferCache& buffer_cache_, PageManager& page_manager_)
    : instance{instance_}, scheduler{scheduler_}, runtime{runtime_}, liverpool{liverpool_},
      buffer_cache{buffer_cache_}, page_manager{page_manager_}, slot_images{MAX_IMAGES},
      slot_image_views{MAX_IMAGE_VIEWS}, slot_samplers{MAX_SAMPLERS},
      blit_helper{instance, scheduler},
      tile_manager{instance, scheduler, runtime, buffer_cache.GetStreamBuffer()},
      readback_linear_images{EmulatorSettings.IsReadbackLinearImagesEnabled()} {

    u32 max_samplers = instance.GetMaxSamplerAllocationCount();
    trigger_gc_samplers = max_samplers * 3 / 4;
    pressure_gc_samplers = max_samplers * 7 / 8;
    critical_gc_samplers = max_samplers * 15 / 16;

    // Set up garbage collection parameters.
    if (!instance.CanReportMemoryUsage()) {
        trigger_gc_memory = 0;
        pressure_gc_memory = DEFAULT_PRESSURE_GC_MEMORY;
        critical_gc_memory = DEFAULT_CRITICAL_GC_MEMORY;
        return;
    }

    const s64 device_local_memory = static_cast<s64>(instance.GetTotalMemoryBudget());
    const s64 min_spacing_expected = device_local_memory - 1_GB;
    const s64 min_spacing_critical = device_local_memory - 512_MB;
    const s64 mem_threshold = std::min<s64>(device_local_memory, TARGET_GC_THRESHOLD);
    const s64 min_vacancy_expected = (6 * mem_threshold) / 10;
    const s64 min_vacancy_critical = (2 * mem_threshold) / 10;
    const s64 min_pressure_floor =
        std::clamp<s64>(device_local_memory / 4, 256_MB, DEFAULT_PRESSURE_GC_MEMORY);
    const s64 min_critical_floor =
        std::clamp<s64>(device_local_memory / 2, 512_MB, DEFAULT_CRITICAL_GC_MEMORY);
    pressure_gc_memory = static_cast<u64>(
        std::max<s64>(std::min(device_local_memory - min_vacancy_expected, min_spacing_expected),
                      min_pressure_floor));
    critical_gc_memory = static_cast<u64>(
        std::max<s64>(std::min(device_local_memory - min_vacancy_critical, min_spacing_critical),
                      min_critical_floor));
    trigger_gc_memory = static_cast<u64>((device_local_memory - mem_threshold) / 2);
}

TextureCache::~TextureCache() = default;

void TextureCache::ProcessDownloadImages() {
    std::unique_lock lk{download_images_mutex};
    if (download_images.empty()) {
        return;
    }
    for (const ImageId image_id : download_images) {
        DownloadImageMemory(image_id);
    }
    download_images.clear();
    scheduler.Finish();
    scheduler.PopPendingOperations();
}

void TextureCache::DownloadImageMemory(ImageId image_id, DownloadMemoryFlags flags,
                                       std::optional<GuestState> guest_state) {
    Image& image = slot_images[image_id];
    if (False(image.flags & ImageFlagBits::GpuModified)) {
        return;
    }
    const auto image_addr = image.info.guest_address;
    const auto image_size = image.info.guest_size;
    const auto image_mips = image.info.resources.levels;
    const auto is_sync = True(flags & DownloadMemoryFlags::Sync);
    const auto is_priority = True(flags & DownloadMemoryFlags::Priority);
    const auto discard_buffer_cache = True(flags & DownloadMemoryFlags::DiscardBufferCache);
    ASSERT(!(is_sync && is_priority));

    u32 copy_size = 0;
    boost::container::small_vector<vk::BufferImageCopy, 8> buffer_copies;
    for (u32 mip = 0; mip < image_mips; ++mip) {
        const u32 width = std::max(image.info.size.width >> mip, 1u);
        const u32 height = std::max(image.info.size.height >> mip, 1u);
        const u32 depth =
            image.info.props.is_volume ? std::max(image.info.size.depth >> mip, 1u) : 1u;
        const auto [mip_size, mip_pitch, mip_height, mip_offset] = image.info.mips_layout[mip];
        const u32 extent_width = mip_pitch ? std::min<u32>(mip_pitch, width) : width;
        const u32 extent_height = mip_height ? std::min<u32>(mip_height, height) : height;
        buffer_copies.push_back(vk::BufferImageCopy{
            .bufferOffset = mip_offset,
            .bufferRowLength = mip_pitch,
            .bufferImageHeight = mip_height,
            .imageSubresource{
                .aspectMask = image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil,
                .mipLevel = mip,
                .baseArrayLayer = 0,
                .layerCount = image.info.resources.layers,
            },
            .imageOffset = {0, 0, 0},
            .imageExtent = {extent_width, extent_height, depth},
        });
        copy_size += mip_size;
    }
    if (buffer_copies.empty()) {
        return;
    }
    ASSERT(copy_size <= image.info.guest_size);
    const auto download =
        runtime.GetStagingPool().Request(copy_size, MemoryType::HostCached, 16, !is_sync);

    tile_manager.TileImage(image, buffer_copies, download.buffer, download.offset);

    u64 dump_id = 0;
    std::string dump_what;
    if (tex_dump.On() && discard_buffer_cache) {
        dump_id = ++tex_dump.seq;
        dump_what = TexDump::Describe(image);
        std::string others;
        ForEachImageInRegion(image_addr, image_size, [&](ImageId id, Image& other) {
            if (id != image_id) {
                others += fmt::format(" | {}{}", TexDump::Describe(other),
                                      other.tick_accessed_last > image.tick_accessed_last
                                          ? " newer"
                                          : " older");
            }
        });
        tex_dump.Line(fmt::format("WRITE {} {} live{}", dump_id, dump_what, others));
    }

    const auto write_data = [this, image_addr, image_size, copy_size, download,
                             discard_buffer_cache, is_sync, guest_state, dump_id, dump_what] {
        download.Invalidate();
        // Overtime: the collector stops watching an image's pages before the GPU has copied it, so
        // the guest may have put other data there in the meantime, and that data is the newer.
        if (guest_state && HashBackingMemory(image_addr, image_size) != guest_state->hash) {
            // Not when the difference can be a write of our own (an aliased image, a readback).
            bool own_write = false;
            writeback_log.ForEachLast(image_addr, image_size, [&](auto, const auto& entry) {
                own_write |= entry.time_us >= guest_state->time_us;
            });
            static u32 reused = 0;
            if (!own_write) {
                if (++reused <= 32 || reused % 256 == 0) {
                    LOG_WARNING(Core,
                                "Overtime collector: the guest reused {:#x} + {:#x} during the "
                                "copy, image not written back ({} so far)",
                                image_addr, image_size, reused);
                }
                if (dump_id) {
                    tex_dump.Line(fmt::format("REUSED {}", dump_id));
                }
                if (!is_sync) {
                    runtime.GetStagingPool().FreeDeferred(download);
                }
                return;
            }
        }
        writeback_log.Add(discard_buffer_cache ? WritebackLog::Path::CollectorImage
                                               : WritebackLog::Path::LinearImage,
                          image_addr, copy_size);
        if (discard_buffer_cache) {
            // Overtime: the guest can put shader code where a collected image lived without the
            // image being marked dirty. A whole write-back puts old pixels over that code
            // ("Shader binary info not found"); refusing the whole write-back loses the image's
            // pixels (garbled jersey names and faces). So the image is written back around it: the
            // 64 KB before each shader header (the reach of SearchBinaryInfo) and the header stay.
            const auto shaders = FindShaderRanges(image_addr, copy_size);
            if (shaders.empty()) {
                buffer_cache.WriteAndUnmarkGpuModified(image_addr, download.mapped, copy_size);
            } else {
                u64 at = 0;
                const auto write_part = [&](u64 end) {
                    if (end > at) {
                        buffer_cache.WriteAndUnmarkGpuModified(
                            image_addr + at, static_cast<const u8*>(download.mapped) + at,
                            end - at);
                    }
                };
                for (const auto& [begin, end] : shaders) {
                    write_part(begin);
                    at = std::max(at, end);
                }
                write_part(copy_size);
                if (dump_id) {
                    std::string parts;
                    for (const auto& [begin, end] : shaders) {
                        parts += fmt::format(" {:x}-{:x}", begin, end);
                    }
                    tex_dump.Line(fmt::format("AROUND {}{}", dump_id, parts));
                }
                static u32 kept = 0;
                if (++kept <= 32 || kept % 256 == 0) {
                    LOG_WARNING(Core,
                                "Overtime collector: {:#x} + {:#x} written back around {} shader(s) "
                                "at {:#x} ({} so far)",
                                image_addr, copy_size, shaders.size(),
                                image_addr + shaders.front().second - 64, kept);
                }
            }
            if (dump_id) {
                tex_dump.OnWritten(dump_id, image_addr, copy_size, dump_what,
                                   static_cast<const u8*>(download.mapped));
            }
        } else {
            Core::Memory::Instance()->TryWriteBacking(std::bit_cast<u8*>(image_addr),
                                                      download.mapped, copy_size);
        }
        if (!is_sync) {
            runtime.GetStagingPool().FreeDeferred(download);
        }
    };

    if (is_priority) {
        scheduler.DeferPriorityOperation(std::move(write_data));
    } else if (is_sync) {
        scheduler.Finish();
        write_data();
    } else {
        scheduler.DeferOperation(std::move(write_data));
    }
}

void TextureCache::MarkAsMaybeDirty(ImageId image_id, Image& image) {
    if (image.cpu_hash == 0) {
        // Initialize hash
        const u8* addr = std::bit_cast<u8*>(image.info.guest_address);
        image.cpu_hash = XXH3_64bits(addr, image.info.guest_size);
    }
    image.flags |= ImageFlagBits::MaybeCpuDirty;
    UntrackImage(image_id);
}

void TextureCache::InvalidateMemory(VAddr addr, size_t size) {
    const auto pages_start = PageManager::GetPageAddr(addr);
    const auto pages_end = PageManager::GetNextPageAddr(addr + size - 1);

    SmallVector<ImageId, 8> image_ids;
    ForEachImageInRegion(pages_start, pages_end - pages_start,
                         [&](ImageId image_id, Image&) { image_ids.push_back(image_id); });

    for (const auto image_id : image_ids) {
        Image& image = slot_images[image_id];
        std::scoped_lock lk{image.mutex};

        const auto image_begin = image.info.guest_address;
        const auto image_end = image.info.guest_address + image.info.guest_size;
        if (image.Overlaps(addr, size)) {
            // Modified region overlaps image, so the image was definitely accessed by this fault.
            // Untrack the image, so that the range is unprotected and the guest can write freely.
            image.flags |= ImageFlagBits::CpuDirty;
            UntrackImage(image_id);
        } else if (pages_end < image_end) {
            // This page access may or may not modify the image.
            // We should not mark it as dirty now. If it really was modified
            // it will receive more invalidations on its other pages.
            // Remove tracking from this page only.
            UntrackImageHead(image_id);
        } else if (image_begin < pages_start) {
            // This page access does not modify the image but the page should be untracked.
            // We should not mark this image as dirty now. If it really was modified
            // it will receive more invalidations on its other pages.
            UntrackImageTail(image_id);
        } else {
            // Image begins and ends on this page so it can not receive any more invalidations.
            // We will check it's hash later to see if it really was modified.
            MarkAsMaybeDirty(image_id, image);
        }
    }
}

void TextureCache::InvalidateMemoryFromGPU(VAddr address, size_t max_size) {
    // Mark the image at the written address, then follow images stored right after it
    // (e.g. the chroma planes after a luma plane).
    const VAddr end = address + max_size;
    VAddr next = address;
    while (next < end) {
        VAddr next_end = 0;
        ForEachImageWithAddress(next, [&](ImageId image_id, Image& image) {
            if (image.info.guest_address != next) {
                return;
            }
            // Ensure image is reuploaded when accessed again.
            image.flags |= ImageFlagBits::GpuDirty;
            next_end = std::max<VAddr>(next_end, next + image.info.guest_size);
        });
        next = next_end > next ? next_end : end;
    }
}

void TextureCache::MarkAsMaybeGpuDirty(VAddr addr, size_t size) {
    ForEachImageInRegion(addr, size, [&](ImageId image_id, Image& image) {
        if (image.gpu_hash == 0) {
            // Read backing pages directly, without faulting through the guest readback path.
            image.gpu_hash = HashBackingMemory(image.info.guest_address, image.info.guest_size);
        }
    });
}

void TextureCache::UnmapMemory(VAddr cpu_addr, size_t size) {
    SmallVector<ImageId, 16> deleted_images;
    ForEachImageInRegion(cpu_addr, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
    for (const ImageId id : deleted_images) {
        // TODO: Download image data back to host.
        FreeImage(id);
    }
}

ImageId TextureCache::ResolveDepthOverlap(const ImageInfo& requested_info, BindingType binding,
                                          ImageId cache_image_id) {
    auto& cache_image = slot_images[cache_image_id];

    if (!cache_image.info.props.is_depth && !requested_info.props.is_depth) {
        return {};
    }

    const bool stencil_match =
        requested_info.props.has_stencil == cache_image.info.props.has_stencil;
    const bool bpp_match = requested_info.num_bits == cache_image.info.num_bits;

    // If an image in the cache has less slices we need to expand it
    bool recreate = !cache_image.info.resources.Contains(requested_info.resources);

    switch (binding) {
    case BindingType::Texture:
        // The guest requires a depth sampled texture, but cache can offer only Rxf. Need to
        // recreate the image.
        recreate |= requested_info.props.is_depth && !cache_image.info.props.is_depth;
        break;
    case BindingType::Storage:
        // If the guest is going to use previously created depth as storage, the image needs to be
        // recreated. (TODO: Probably a case with linear rgba8 aliasing is legit)
        recreate |= cache_image.info.props.is_depth;
        break;
    case BindingType::RenderTarget:
        // Render target can have only Rxf format. If the cache contains only Dx[S8] we need to
        // re-create the image.
        ASSERT(!requested_info.props.is_depth);
        recreate |= cache_image.info.props.is_depth;
        break;
    case BindingType::DepthTarget:
        // The guest has requested previously allocated texture to be bound as a depth target.
        // In this case we need to convert Rx float to a Dx[S8] as requested
        recreate |= !cache_image.info.props.is_depth;

        // The guest is trying to bind a depth target and cache has it. Need to be sure that aspects
        // and bpp match
        recreate |= cache_image.info.props.is_depth && !(stencil_match && bpp_match);
        break;
    default:
        break;
    }

    if (recreate) {
        auto new_info = requested_info;
        new_info.resources = std::max(requested_info.resources, cache_image.info.resources);
        new_info.UpdateSize();
        const auto new_image_id = slot_images.Insert(instance, runtime, slot_image_views, new_info);
        RegisterImage(new_image_id);

        // Inherit image usage
        auto& new_image = slot_images[new_image_id];
        new_image.usage = cache_image.usage;
        if (new_info.num_samples == 1 &&
            (new_info.resources.layers > cache_image.info.resources.layers ||
             new_info.resources.levels > cache_image.info.resources.levels)) {
            RefreshImage(new_image);
        }
        new_image.flags &= ~ImageFlagBits::Dirty;
        // When creating a depth buffer through overlap resolution don't clear it on first use.
        new_image.info.meta_info.htile_clear_mask = 0;
        runtime.CopyColorAndDepth(&cache_image, &new_image);

        // Free the cache image.
        FreeImage(cache_image_id);
        return new_image_id;
    }

    // Will be handled by view
    return cache_image_id;
}

std::tuple<ImageId, int, int> TextureCache::ResolveOverlap(const ImageInfo& image_info,
                                                           BindingType binding,
                                                           ImageId cache_image_id,
                                                           ImageId merged_image_id) {
    static constexpr u64 NUM_FRAMES_BEFORE_REMOVAL = 32;

    auto& cache_image = slot_images[cache_image_id];
    const bool safe_to_delete =
        scheduler.CurrentTick() - cache_image.tick_accessed_last > NUM_FRAMES_BEFORE_REMOVAL;

    // Equal address
    if (image_info.guest_address == cache_image.info.guest_address) {
        const u32 lhs_block_size = image_info.num_bits * image_info.num_samples;
        const u32 rhs_block_size = cache_image.info.num_bits * cache_image.info.num_samples;
        if (!image_info.HasSameBlockLayout(cache_image.info) || lhs_block_size != rhs_block_size) {
            // Very likely this kind of overlap is caused by allocation from a pool.
            if (safe_to_delete) {
                FreeImage(cache_image_id);
            }
            return {merged_image_id, -1, -1};
        }

        if (const auto depth_image_id = ResolveDepthOverlap(image_info, binding, cache_image_id)) {
            return {depth_image_id, -1, -1};
        }

        // Compressed view of uncompressed image with same block size.
        if (image_info.props.is_block && !cache_image.info.props.is_block) {
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        if (image_info.guest_size == cache_image.info.guest_size &&
            (image_info.type == AmdGpu::ImageType::Color3D ||
             cache_image.info.type == AmdGpu::ImageType::Color3D)) {
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        const bool pow2_padding_only =
            image_info.props.is_pow2 != cache_image.info.props.is_pow2 &&
            image_info.tile_mode == cache_image.info.tile_mode &&
            image_info.size == cache_image.info.size &&
            image_info.pitch == cache_image.info.pitch && image_info.resources.levels == 1 &&
            cache_image.info.resources.levels == 1 && image_info.resources.layers == 1 &&
            cache_image.info.resources.layers == 1;

        // Overtime: the same surface asked for in another compatible format with more mips or layers
        // (e.g. 2 mips of R8G8B8A8Unorm over 1 mip of R8G8B8A8Srgb). A view cannot serve it: FindImage
        // would free the cached image and fill the new one from stale guest memory, losing what the
        // GPU drew (goalie pads in close-ups). Expand it instead, which carries the pixels over.
        if (!merged_image_id && image_info.pixel_format != cache_image.info.pixel_format &&
            image_info.type == cache_image.info.type && image_info.size == cache_image.info.size &&
            image_info.tile_mode == cache_image.info.tile_mode &&
            !cache_image.info.resources.Contains(image_info.resources) &&
            IsVulkanFormatCompatible(cache_image.info.pixel_format, image_info.pixel_format)) {
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        // Size and resources are less than or equal, use image view.
        if (image_info.pixel_format != cache_image.info.pixel_format ||
            image_info.guest_size <= cache_image.info.guest_size || pow2_padding_only) {
            auto result_id = merged_image_id ? merged_image_id : cache_image_id;
            const auto& result_image = slot_images[result_id];
            const bool is_compatible =
                IsVulkanFormatCompatible(result_image.info.pixel_format, image_info.pixel_format);
            return {is_compatible ? result_id : ImageId{}, -1, -1};
        }

        // Size and resources are greater, expand the image.
        if (image_info.type == cache_image.info.type &&
            !cache_image.info.resources.Contains(image_info.resources)) {
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        // Size is greater but resources are not, because the tiling mode is different.
        // Likely the address is reused for a image with a different tiling mode.
        if (image_info.tile_mode != cache_image.info.tile_mode) {
            if (safe_to_delete) {
                FreeImage(cache_image_id);
            }
            return {merged_image_id, -1, -1};
        }

        // Enhanced debug logging for unreachable case
        // Calculate expected size based on format and dimensions
        u64 expected_size =
            (static_cast<u64>(image_info.size.width) * static_cast<u64>(image_info.size.height) *
             static_cast<u64>(image_info.size.depth) * static_cast<u64>(image_info.num_bits) / 8);
        LOG_ERROR(Render_Vulkan,
                  "Unresolvable image overlap with equal memory address:\n"
                  "=== OLD IMAGE (cached) ===\n"
                  "  Address:        {:#x}\n"
                  "  Size:           {:#x} bytes\n"
                  "  Format:         {}\n"
                  "  Type:           {}\n"
                  "  Width:          {}\n"
                  "  Height:         {}\n"
                  "  Depth:          {}\n"
                  "  Pitch:          {}\n"
                  "  Mip levels:     {}\n"
                  "  Array layers:   {}\n"
                  "  Samples:        {}\n"
                  "  Tile mode:      {:#x}\n"
                  "  Block size:     {} bits\n"
                  "  Is block-comp:  {}\n"
                  "  Guest size:     {:#x}\n"
                  "  Last accessed:  tick {}\n"
                  "  Safe to delete: {}\n"
                  "  isPow2:         {}\n"
                  "  Alt tile:       {}\n"
                  "\n"
                  "=== NEW IMAGE (requested) ===\n"
                  "  Address:        {:#x}\n"
                  "  Size:           {:#x} bytes\n"
                  "  Format:         {}\n"
                  "  Type:           {}\n"
                  "  Width:          {}\n"
                  "  Height:         {}\n"
                  "  Depth:          {}\n"
                  "  Pitch:          {}\n"
                  "  Mip levels:     {}\n"
                  "  Array layers:   {}\n"
                  "  Samples:        {}\n"
                  "  Tile mode:      {:#x}\n"
                  "  Block size:     {} bits\n"
                  "  Is block-comp:  {}\n"
                  "  Guest size:     {:#x}\n"
                  "  isPow2:         {}\n"
                  "  Alt tile:       {}\n"
                  "\n"
                  "=== COMPARISON ===\n"
                  "  Same format:           {}\n"
                  "  Same type:             {}\n"
                  "  Same tile mode:        {}\n"
                  "  Same block size:       {}\n"
                  "  Same BlockDim:         {}\n"
                  "  Same pitch:            {}\n"
                  "  Same pow2:             {}\n"
                  "  Same alt tile:         {}\n"
                  "  Old resources <= new:  {} (old: {}, new: {})\n"
                  "  Old size <= new size:  {}\n"
                  "  Expected size (calc):  {} bytes\n"
                  "  Size ratio (new/expected): {:.2f}x\n"
                  "  Size ratio (new/old):  {:.2f}x\n"
                  "  Old vs expected diff:  {} bytes ({:+.2f}%)\n"
                  "  New vs expected diff:  {} bytes ({:+.2f}%)\n"
                  "  Merged image ID:       {}\n"
                  "  Binding type:          {}\n"
                  "  Current tick:          {}\n"
                  "  Age (ticks since last access): {}",

                  // Old image details
                  cache_image.info.guest_address, cache_image.info.guest_size,
                  vk::to_string(cache_image.info.pixel_format),
                  static_cast<int>(cache_image.info.type), cache_image.info.size.width,
                  cache_image.info.size.height, cache_image.info.size.depth, cache_image.info.pitch,
                  cache_image.info.resources.levels, cache_image.info.resources.layers,
                  cache_image.info.num_samples, static_cast<u32>(cache_image.info.tile_mode),
                  cache_image.info.num_bits, +cache_image.info.props.is_block,
                  cache_image.info.guest_size, cache_image.tick_accessed_last, safe_to_delete,
                  bool(cache_image.info.props.is_pow2), cache_image.info.alt_tile,

                  // New image details
                  image_info.guest_address, image_info.guest_size,
                  vk::to_string(image_info.pixel_format), static_cast<int>(image_info.type),
                  image_info.size.width, image_info.size.height, image_info.size.depth,
                  image_info.pitch, image_info.resources.levels, image_info.resources.layers,
                  image_info.num_samples, static_cast<u32>(image_info.tile_mode),
                  image_info.num_bits, image_info.props.is_block, image_info.guest_size,
                  bool(image_info.props.is_pow2), image_info.alt_tile,

                  // Comparison
                  (image_info.pixel_format == cache_image.info.pixel_format),
                  (image_info.type == cache_image.info.type),
                  (image_info.tile_mode == cache_image.info.tile_mode),
                  (image_info.num_bits == cache_image.info.num_bits),
                  (image_info.BlockDim() == cache_image.info.BlockDim()),
                  (image_info.pitch == cache_image.info.pitch),
                  (image_info.props.is_pow2 == cache_image.info.props.is_pow2),
                  (image_info.alt_tile == cache_image.info.alt_tile),
                  (cache_image.info.resources <= image_info.resources),
                  cache_image.info.resources.levels, image_info.resources.levels,
                  (cache_image.info.guest_size <= image_info.guest_size), expected_size,

                  // Size ratios
                  static_cast<double>(image_info.guest_size) / expected_size,
                  static_cast<double>(image_info.guest_size) / cache_image.info.guest_size,

                  // Difference between actual and expected sizes with percentages
                  static_cast<s64>(cache_image.info.guest_size) - static_cast<s64>(expected_size),
                  (static_cast<double>(cache_image.info.guest_size) / expected_size - 1.0) * 100.0,

                  static_cast<s64>(image_info.guest_size) - static_cast<s64>(expected_size),
                  (static_cast<double>(image_info.guest_size) / expected_size - 1.0) * 100.0,

                  merged_image_id.index, static_cast<int>(binding), scheduler.CurrentTick(),
                  scheduler.CurrentTick() - cache_image.tick_accessed_last);

        UNREACHABLE_MSG("Encountered unresolvable image overlap with equal memory address.");
    }

    // Right overlap, the image requested is a possible subresource of the image from cache.
    if (image_info.guest_address > cache_image.info.guest_address) {
        if (auto mip = image_info.MipOf(cache_image.info); mip >= 0) {
            if (auto slice = image_info.SliceOf(cache_image.info, mip); slice >= 0) {
                return {cache_image_id, mip, slice};
            }
        }

        // Image isn't a subresource but a chance overlap.
        if (safe_to_delete) {
            FreeImage(cache_image_id);
        }

        return {{}, -1, -1};
    } else {
        // Left overlap, the image from cache is a possible subresource of the image requested
        if (auto mip = cache_image.info.MipOf(image_info); mip >= 0) {
            if (auto slice = cache_image.info.SliceOf(image_info, mip); slice >= 0) {
                // We have a larger image created and a separate one, representing a subres of it
                // bound as render target. In this case we need to rebind render target.
                if (cache_image.binding.is_target) {
                    cache_image.binding.needs_rebind = 1u;
                    if (merged_image_id) {
                        GetImage(merged_image_id).binding.is_target = 1u;
                    }

                    FreeImage(cache_image_id);
                    return {merged_image_id, -1, -1};
                }

                // If we don't have an allocated image, we create one here
                // Otherwise it's later created from guest memory and the GPU data is lost
                // And reads/writes go to different images.
                if (!merged_image_id) {
                    merged_image_id =
                        slot_images.Insert(instance, runtime, slot_image_views, image_info);
                    RegisterImage(merged_image_id);
                    RefreshImage(slot_images[merged_image_id]);
                    TrackImage(merged_image_id);
                }
                auto& merged_image = slot_images[merged_image_id];
                runtime.CopyMip(&cache_image, &merged_image, mip, slice);
                FreeImage(cache_image_id);
            }
        }
    }

    return {merged_image_id, -1, -1};
}

ImageId TextureCache::ExpandImage(const ImageInfo& info, ImageId image_id) {
    const auto new_image_id = slot_images.Insert(instance, runtime, slot_image_views, info);
    RegisterImage(new_image_id);

    auto& src_image = slot_images[image_id];
    auto& new_image = slot_images[new_image_id];

    // Only carry over the old contents when they hold GPU-written data that guest memory lacks.
    // A CPU-dirty source is stale (e.g. a streamed texture rewritten in a reused pool slot);
    // copying it would overwrite the fresh upload with old data.
    const bool src_has_gpu_data = src_image.HasGpuValidData();

    RefreshImage(new_image);

    if (src_image.binding.is_bound || src_image.binding.is_target) {
        src_image.binding.needs_rebind = 1u;
    }

    TrackImage(new_image_id);
    new_image.flags &= ~ImageFlagBits::Dirty;
    if (src_has_gpu_data) {
        runtime.CopyImage(&src_image, &new_image);
    }
    FreeImage(image_id);

    return new_image_id;
}

ImageId TextureCache::FindImage(ImageDesc& desc, bool exact_fmt) {
    const auto& info = desc.info;

    ASSERT(info.guest_address != 0);

    SmallVector<ImageId, 8> image_ids;
    ForEachImageInRegion(info.guest_address, info.guest_size,
                         [&](ImageId image_id, Image& image) { image_ids.push_back(image_id); });

    ImageId image_id{};

    ImageId subrect_source{};
    // Check for a perfect match first
    for (const auto& cache_id : image_ids) {
        auto& cache_image = slot_images[cache_id];
        if (cache_image.info.guest_address != info.guest_address) {
            continue;
        }
        if (desc.IsSubrectTexture(cache_image.info) && cache_image.HasGpuValidData()) {
            subrect_source = cache_id;
        }
        if (cache_image.info.guest_size != info.guest_size) {
            continue;
        }
        if (cache_image.info.size != info.size) {
            continue;
        }
        if (!IsVulkanFormatCompatible(cache_image.info.pixel_format, info.pixel_format) ||
            (cache_image.info.type != info.type && info.size != Extent3D{1, 1, 1})) {
            continue;
        }
        if (exact_fmt && info.pixel_format != cache_image.info.pixel_format) {
            continue;
        }
        image_id = cache_id;
    }

    if (!image_id) {
        image_id = subrect_source;
    }

    // Try to resolve overlaps (if any)
    int view_mip{-1};
    int view_slice{-1};
    if (!image_id) {
        for (const auto& cache_id : image_ids) {
            view_mip = -1;
            view_slice = -1;

            const auto& merged_info = image_id ? slot_images[image_id].info : info;
            auto [overlap_image_id, overlap_view_mip, overlap_view_slice] =
                ResolveOverlap(merged_info, desc.type, cache_id, image_id);
            if (overlap_image_id) {
                image_id = overlap_image_id;
                view_mip = overlap_view_mip;
                view_slice = overlap_view_slice;
            }
        }
    }

    if (image_id) {
        Image& image_resolved = slot_images[image_id];
        if (exact_fmt && info.pixel_format != image_resolved.info.pixel_format) {
            // Cannot reuse this image as we need the exact requested format.
            image_id = {};
        } else if (!image_resolved.info.resources.Contains(info.resources)) {
            // The image was clearly picked up wrong.
            const auto& old = image_resolved.info;
            LOG_WARNING(Render_Vulkan,
                        "Image overlap resolve failed: {:#x} {} {}x{} mips {} layers {} tile {} "
                        "gpu data {} -> {:#x} {} {}x{} mips {} layers {} tile {}",
                        old.guest_address, vk::to_string(old.pixel_format), old.size.width,
                        old.size.height, old.resources.levels, old.resources.layers,
                        static_cast<u32>(old.tile_mode), image_resolved.HasGpuValidData(),
                        info.guest_address, vk::to_string(info.pixel_format), info.size.width,
                        info.size.height, info.resources.levels, info.resources.layers,
                        static_cast<u32>(info.tile_mode));
            FreeImage(image_id);
            image_id = {};
        }
    }
    // Create and register a new image
    if (!image_id) {
        image_id = slot_images.Insert(instance, runtime, slot_image_views, info);
        RegisterImage(image_id);
    }

    Image& image = slot_images[image_id];
    image.tick_accessed_last = scheduler.CurrentTick();
    TouchImage(image);

    // If the image requested is a subresource of the image from cache record its location.
    if (view_mip > 0) {
        desc.view_info.range.base.level = view_mip;
    }
    if (view_slice > 0) {
        desc.view_info.range.base.layer = view_slice;
    }

    return image_id;
}

ImageId TextureCache::FindImageFromRange(VAddr address, size_t size, bool ensure_valid) {
    SmallVector<ImageId, 4> image_ids;
    ForEachImageWithAddress(address, [&](ImageId image_id, Image& image) {
        if (ensure_valid && !image.HasGpuValidData()) {
            return;
        }
        image_ids.push_back(image_id);
    });
    if (image_ids.size() == 1) {
        // Sometimes image size might not exactly match with requested buffer size
        // If we only found 1 candidate image use it without too many questions.
        Image& image = slot_images[image_ids[0]];
        TouchImage(image);
        return image_ids.back();
    }
    if (!image_ids.empty()) {
        for (s32 i = 0; i < image_ids.size(); ++i) {
            Image& image = slot_images[image_ids[i]];
            if (image.info.guest_size == size) {
                TouchImage(image);
                return image_ids[i];
            }
        }
        LOG_WARNING(Render_Vulkan,
                    "Failed to find exact image match for copy addr={:#x}, size={:#x}", address,
                    size);
    }
    return {};
}

ImageView& TextureCache::FindTexture(ImageId image_id, const ImageDesc& desc) {
    Image& image = slot_images[image_id];
    if (desc.type == BindingType::Storage) {
        image.flags |= ImageFlagBits::GpuModified;
        if (readback_linear_images && (!image.info.props.is_tiled || image.info.size.width <= 8) &&
            image.info.guest_address != 0) {
            std::unique_lock lk{download_images_mutex};
            download_images.emplace(image_id);
        }
    }
    UpdateImage(image_id);
    return image.FindView(desc.view_info);
}

void TextureCache::RegisterMeta(VAddr address, MetaDataInfo info) {
    const auto it = surface_metas.find(address);
    if (it == surface_metas.end()) {
        surface_metas.emplace(address, info);
        return;
    }

    auto& registered = it->second;
    if (registered.type != info.type || registered.owner_uid != info.owner_uid) {
        registered = info;
        return;
    }

    // Preserve the current clear state when the same render target is rebound.
    registered.owner_id = info.owner_id;
    registered.num_samples = info.num_samples;
}

void TextureCache::UnregisterMeta(VAddr address, u64 owner_uid) {
    const auto it = surface_metas.find(address);
    if (it != surface_metas.end() && it->second.owner_uid == owner_uid) {
        surface_metas.erase(address);
    }
}

ImageView& TextureCache::FindRenderTarget(ImageId image_id, const ImageDesc& desc) {
    Image& image = slot_images[image_id];
    image.flags |= ImageFlagBits::GpuModified;
    if (readback_linear_images && (!image.info.props.is_tiled || image.info.size.width <= 8)) {
        std::unique_lock lk{download_images_mutex};
        download_images.emplace(image_id);
    }
    image.usage.render_target = 1u;
    UpdateImage(image_id);

    // Register meta data for this color buffer
    const VAddr cmask_addr = desc.info.meta_info.cmask_addr;
    if (image.info.meta_info.cmask_addr != cmask_addr) {
        UnregisterMeta(image.info.meta_info.cmask_addr, image.image_uid);
        image.info.meta_info.cmask_addr = cmask_addr;
    }
    if (cmask_addr) {
        RegisterMeta(cmask_addr, MetaDataInfo{
                                     .type = MetaType::CMask,
                                     .owner_id = image_id,
                                     .owner_uid = image.image_uid,
                                     .num_samples = image.info.num_samples,
                                 });
    }

    const VAddr fmask_addr = desc.info.meta_info.fmask_addr;
    if (image.info.meta_info.fmask_addr != fmask_addr) {
        UnregisterMeta(image.info.meta_info.fmask_addr, image.image_uid);
        image.info.meta_info.fmask_addr = fmask_addr;
    }
    if (fmask_addr) {
        RegisterMeta(fmask_addr, MetaDataInfo{
                                     .type = MetaType::FMask,
                                     .owner_id = image_id,
                                     .owner_uid = image.image_uid,
                                     .num_samples = image.info.num_samples,
                                 });
    }

    return image.FindView(desc.view_info, false);
}

ImageView& TextureCache::FindDepthTarget(ImageId image_id, const ImageDesc& desc) {
    Image& image = slot_images[image_id];
    image.flags |= ImageFlagBits::GpuModified;
    image.usage.depth_target = 1u;
    UpdateImage(image_id);

    // Register meta data for this depth buffer
    const VAddr htile_addr = desc.info.meta_info.htile_addr;
    if (image.info.meta_info.htile_addr != htile_addr) {
        UnregisterMeta(image.info.meta_info.htile_addr, image.image_uid);
        image.info.meta_info.htile_addr = htile_addr;
    }
    if (htile_addr) {
        RegisterMeta(htile_addr, MetaDataInfo{
                                     .type = MetaType::HTile,
                                     .owner_id = image_id,
                                     .owner_uid = image.image_uid,
                                     .num_samples = image.info.num_samples,
                                     .clear_mask = image.info.meta_info.htile_clear_mask,
                                 });
    }

    AssociateStencil(image_id, desc.info);

    return image.FindView(desc.view_info, false);
}

void TextureCache::AssociateStencil(ImageId depth_id, const ImageInfo& depth_info) {
    if (depth_info.stencil_addr == 0 || depth_info.stencil_addr == depth_info.guest_address) {
        return;
    }
    ImageId stencil_id{};
    ForEachImageInRegion(
        depth_info.stencil_addr, depth_info.stencil_size, [&](ImageId image_id, Image& image) {
            if (image.info.guest_address != depth_info.stencil_addr) {
                return;
            }
            if (image.info.pixel_format == vk::Format::eUndefined ||
                Vulkan::LiverpoolToVK::IsFormatStencilCompatible(image.info.pixel_format)) {
                stencil_id = image_id;
            }
        });
    if (!stencil_id) {
        ImageInfo info{};
        info.guest_address = depth_info.stencil_addr;
        info.guest_size = depth_info.stencil_size;
        info.size = depth_info.size;
        stencil_id = slot_images.Insert(instance, runtime, slot_image_views, info);
        RegisterImage(stencil_id);
    }
    Image& stencil_image = slot_images[stencil_id];
    TouchImage(stencil_image);
    stencil_image.AssociateDepth(depth_id, slot_images[depth_id].image_uid);
}

void TextureCache::RefreshImage(Image& image) {
    if (False(image.flags & ImageFlagBits::Dirty) || image.info.num_samples > 1) {
        return;
    }

    RENDERER_TRACE;
    TRACE_HINT(fmt::format("{:x}:{:x}", image.info.guest_address, image.info.guest_size));

    if (True(image.flags & ImageFlagBits::MaybeCpuDirty) &&
        False(image.flags & ImageFlagBits::CpuDirty)) {
        // The image size should be less than page size to be considered MaybeCpuDirty
        // So this calculation should be very uncommon and reasonably fast
        // For now we'll just check up to 64 first pixels
        const auto addr = std::bit_cast<u8*>(image.info.guest_address);
        const u32 w = std::min(image.info.size.width, u32(8));
        const u32 h = std::min(image.info.size.height, u32(8));

        const u32 s_w = image.info.props.is_block ? Common::DivCeil(w, 4u) : w;
        const u32 s_h = image.info.props.is_block ? Common::DivCeil(h, 4u) : h;
        const u32 size = s_w * s_h * (image.info.num_bits / 8);
        const u64 hash = XXH3_64bits(addr, size);
        if (image.cpu_hash == hash) {
            image.flags &= ~ImageFlagBits::MaybeCpuDirty;
            return;
        }
        image.cpu_hash = hash;
    }

    image.gpu_hash = 0;
    CheckReload(image);
    if (tex_dump.On()) {
        tex_dump.OnLoad(image);
    }

    const u32 num_layers = image.info.resources.layers;
    const u32 num_mips = image.info.resources.levels;

    SmallVector<vk::BufferImageCopy, 14> image_copies;
    for (u32 m = 0; m < num_mips; m++) {
        const u32 width = std::max(image.info.size.width >> m, 1u);
        const u32 height = std::max(image.info.size.height >> m, 1u);
        const u32 depth =
            image.info.props.is_volume ? std::max(image.info.size.depth >> m, 1u) : 1u;
        const auto [mip_size, mip_pitch, mip_height, mip_offset] = image.info.mips_layout[m];
        const u32 extent_width = mip_pitch ? std::min<u32>(mip_pitch, width) : width;
        const u32 extent_height = mip_height ? std::min<u32>(mip_height, height) : height;
        image_copies.push_back({
            .bufferOffset = mip_offset,
            .bufferRowLength = mip_pitch,
            .bufferImageHeight = mip_height,
            .imageSubresource{
                .aspectMask = image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil,
                .mipLevel = m,
                .baseArrayLayer = 0,
                .layerCount = num_layers,
            },
            .imageOffset = {0, 0, 0},
            .imageExtent = {extent_width, extent_height, depth},
        });
    }

    if (image_copies.empty()) {
        image.flags &= ~ImageFlagBits::Dirty;
        return;
    }

    scheduler.EndRendering();

    const auto [in_buffer, in_offset] =
        buffer_cache.ObtainBufferForImage(image.info.guest_address, image.info.guest_size);
    const auto [buffer, offset] = tile_manager.DetileImage(in_buffer, in_offset, image.info);
    for (auto& copy : image_copies) {
        copy.bufferOffset += offset;
    }

    runtime.UploadImage(&image, buffer, image_copies);
}

vk::Sampler TextureCache::GetSampler(const AmdGpu::Sampler& sharp,
                                     AmdGpu::BorderColorBuffer border_color_base,
                                     const bool is_depth) {
    // Compare and plain uses of one S# need separate samplers.
    const u64 hash = HashCombine(XXH3_64bits(&sharp, sizeof(sharp)), is_depth);
    const auto [it, new_sampler] = samplers.try_emplace(hash);
    if (new_sampler) {
        it->second = slot_samplers.Insert(instance, sharp, border_color_base, is_depth);
        Sampler& sampler = slot_samplers[it->second];
        sampler.hash = hash;
        sampler_lru_cache.Insert(sampler, gc_tick);
    }

    Sampler& sampler = slot_samplers[it->second];
    sampler_lru_cache.Touch(sampler, gc_tick);
    return sampler.Handle();
}

void TextureCache::RegisterImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered),
               "Trying to register an already registered image");
    image.flags |= ImageFlagBits::Registered;
    ++registry_generation;
    ++gc_log.registered;
    image.memory_usage_counter = &total_used_memory;
    total_used_memory += Common::AlignUp(image.SizeBytes(), 1024);
    image_lru_cache.Insert(image, gc_tick);
    const auto& info = image.info;
    ASSERT_MSG((info.guest_address & 0xff) == 0, "Trying to register an unaligned image");
    ForEachPage(info.guest_address, info.guest_size, [this, image_id, info](u64 page) {
        page_table[page].entries.emplace_back(BucketEntry{
            .key = u32(info.guest_address >> 8),
            .size = info.guest_size,
            .id = image_id,
        });
    });
}

void TextureCache::UnregisterImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(True(image.flags & ImageFlagBits::Registered),
               "Trying to unregister an already unregistered image");
    image.flags &= ~ImageFlagBits::Registered;
    ++registry_generation;
    image.memory_usage_counter = nullptr;
    image_lru_cache.Free(image);
    total_used_memory -= Common::AlignUp(image.SizeBytes(), 1024);
    ForEachPage(image.info.guest_address, image.info.guest_size, [this, image_id](u64 page) {
        const auto page_it = page_table.find(page);
        ASSERT_MSG(page_it, "Unregistering unregistered page={:#x}", page << Traits::PAGE_BITS);
        auto& entries = page_it->entries;
        const auto vector_it = std::ranges::find(entries, image_id, &BucketEntry::id);
        ASSERT_MSG(vector_it != entries.end(), "Unregistering unregistered image in page={:#x}",
                   page << Traits::PAGE_BITS);
        entries.erase(vector_it);
    });
}

void TextureCache::TrackImage(ImageId image_id) {
    auto& image = slot_images[image_id];
    if (False(image.flags & ImageFlagBits::Registered)) {
        return;
    }
    const auto image_begin = image.info.guest_address;
    const auto image_end = image.info.guest_address + image.info.guest_size;
    if (image_begin == image.track_addr && image_end == image.track_addr_end) {
        return;
    }

    std::scoped_lock lk{image.mutex};
    if (image.IsUntracked()) {
        page_manager.UpdatePageWatchers(image_begin, image.info.guest_size, PageOp::Track);
    } else {
        if (image_begin < image.track_addr) {
            page_manager.UpdatePageWatchers(image_begin, image.track_addr - image_begin,
                                            PageOp::Track);
        }
        if (image.track_addr_end < image_end) {
            page_manager.UpdatePageWatchers(image.track_addr_end, image_end - image.track_addr_end,
                                            PageOp::Track);
        }
    }
    image.track_addr = image_begin;
    image.track_addr_end = image_end;
    MarkDirtyIfEdgesModified(image);
    image.head_hash = 0;
    image.tail_hash = 0;
}

void TextureCache::UntrackImage(ImageId image_id) {
    auto& image = slot_images[image_id];
    if (image.IsUntracked()) {
        return;
    }
    const auto addr = image.track_addr;
    const auto size = image.track_addr_end - image.track_addr;
    if (size != 0) {
        page_manager.UpdatePageWatchers(addr, size, PageOp::Untrack);
    }
    image.track_addr = 0;
    image.track_addr_end = 0;
}

void TextureCache::UntrackImageHead(ImageId image_id) {
    auto& image = slot_images[image_id];
    const auto image_begin = image.info.guest_address;
    if (image.IsUntracked() || image_begin < image.track_addr) {
        return;
    }
    const auto addr = page_manager.GetNextPageAddr(image_begin);
    const auto size = addr - image_begin;
    image.head_hash = HashBackingMemory(image_begin, size);
    page_manager.UpdatePageWatchers(image_begin, size, PageOp::Untrack);

    image.track_addr = addr;
    if (image.track_addr == image.track_addr_end) {
        // This image spans only 2 pages and both are modified,
        // but the image itself was not directly affected.
        // Cehck its hash later.
        MarkAsMaybeDirty(image_id, image);
    }
}

void TextureCache::UntrackImageTail(ImageId image_id) {
    auto& image = slot_images[image_id];
    const auto image_end = image.info.guest_address + image.info.guest_size;
    if (image.IsUntracked() || image.track_addr_end < image_end) {
        return;
    }
    ASSERT(image.track_addr_end != 0);
    const auto addr = page_manager.GetPageAddr(image_end);
    const auto size = image_end - addr;
    image.tail_hash = HashBackingMemory(addr, size);
    image.track_addr_end = addr;
    if (image.track_addr == image.track_addr_end) {
        // This image spans only 2 pages and both are modified,
        // but the image itself was not directly affected.
        // Cehck its hash later.
        MarkAsMaybeDirty(image_id, image);
    }
    page_manager.UpdatePageWatchers(addr, size, PageOp::Untrack);
}

void TextureCache::MarkDirtyIfEdgesModified(Image& image) {
    const auto image_begin = image.info.guest_address;
    const auto image_end = image.info.guest_address + image.info.guest_size;
    if (image.head_hash != 0) {
        const auto head_end = page_manager.GetNextPageAddr(image_begin);
        if (HashBackingMemory(image_begin, head_end - image_begin) != image.head_hash) {
            image.flags |= ImageFlagBits::CpuDirty;
        }
    }
    if (image.tail_hash != 0) {
        const auto tail_begin = page_manager.GetPageAddr(image_end);
        if (HashBackingMemory(tail_begin, image_end - tail_begin) != image.tail_hash) {
            image.flags |= ImageFlagBits::CpuDirty;
        }
    }
}

void TextureCache::GarbageCollectImages() {
    if (instance.CanReportMemoryUsage()) {
        total_used_memory = instance.GetDeviceMemoryUsage();
    }
    // Overtime (OVERTIME_GC_SECONDS, on unless "0"): the collector rule of thegh0sts' native port
    // (NHL-19-PS4-PORT-WINDOWS, gpu/shadps4 texture_cache.cpp, GPL-2.0-or-later), written for this
    // tree. gc_tick counts guest submissions, hundreds a second, and the usage compared is all of
    // the process's VRAM, which stays over the trigger on a discrete card. An age of 16 ticks
    // (a few frames) then freed every texture that left the screen for a moment and uploaded it
    // again when the camera turned back. Ages are seconds now: 20 unused below the pressure mark,
    // 5 over it, 1 over the critical mark, and by submissions as before only when that was not
    // enough or the driver's budget is nearly used up. Cards under 8 GB had their pressure mark
    // at about 40 % of the budget; they get marks at 70 / 85 / 95 % of the driver's current
    // budget instead (OVERTIME_VRAM_BUDGET_MB=N: of N MiB, for tests on a big card).
    static const bool seconds_rule = Overtime::SwitchOn("OVERTIME_GC_SECONDS");
    static const u64 forced_budget = [] {
        const char* env = std::getenv("OVERTIME_VRAM_BUDGET_MB");
        return env ? std::strtoull(env, nullptr, 10) << 20 : 0;
    }();
    const u64 second = static_cast<u64>(std::chrono::duration_cast<std::chrono::seconds>(
                                            std::chrono::steady_clock::now().time_since_epoch())
                                            .count());
    if (seconds_rule && second != gc_second) {
        gc_second = second;
        gc_tick_at_second[second % gc_tick_at_second.size()] = gc_tick;
        if (instance.CanReportMemoryUsage() && !instance.IsIntegrated()) {
            const u64 driver_budget = instance.GetDeviceMemoryBudgetNow();
            const bool small_vram =
                static_cast<s64>(instance.GetTotalMemoryBudget()) < TARGET_GC_THRESHOLD;
            const u64 budget = forced_budget ? forced_budget : small_vram ? driver_budget : 0;
            if (budget != 0) {
                trigger_gc_memory = budget / 10 * 7;
                pressure_gc_memory = budget / 100 * 85;
                critical_gc_memory = budget / 100 * 95;
            }
            // Nearly all of what the driver gives this process is in use: no time to keep
            // textures for seconds, the ages are submissions for the next two seconds.
            if (driver_budget != 0 && total_used_memory >= driver_budget / 100 * 92) {
                vram_short_until = second + 2;
            }
        }
    }
    gc_log.Row(total_used_memory, trigger_gc_memory, pressure_gc_memory, critical_gc_memory);
    if (total_used_memory < trigger_gc_memory) {
        return;
    }
    bool pressured = false;
    bool aggresive = false;
    u64 ticks_to_destroy = 0;
    u64 below_tick = 0;
    size_t num_deletions = 0;
    boost::container::small_vector<std::pair<ImageId, GuestState>, 8> download_queue;
    boost::container::small_vector<ImageId, 8> maybe_download;

    // gc_tick at the start of that second (an older one when no submission came in it; 0, so
    // nothing is old enough, until the emulator has run that long).
    const auto tick_seconds_ago = [&](u64 seconds) {
        return gc_tick_at_second[(second - seconds) % gc_tick_at_second.size()];
    };
    // emergency: still over the critical mark after freeing what was unused for a second.
    const auto configure = [&](bool allow_aggressive, bool emergency = false) {
        pressured = total_used_memory >= pressure_gc_memory;
        aggresive = allow_aggressive && total_used_memory >= critical_gc_memory;
        ticks_to_destroy = aggresive ? 160 : pressured ? 80 : 16;
        ticks_to_destroy = std::min(ticks_to_destroy, gc_tick);
        below_tick = gc_tick - ticks_to_destroy;
        if (seconds_rule) {
            if (!pressured && !aggresive) {
                below_tick = std::min(below_tick, tick_seconds_ago(20));
            } else if (!emergency && second >= vram_short_until) {
                below_tick = std::min(below_tick, tick_seconds_ago(aggresive ? 1 : 5));
            }
        }
        num_deletions = aggresive ? 40 : pressured ? 20 : 10;
    };
    const auto clean_up = [&](Image& image) {
        if (num_deletions == 0) {
            return true;
        }
        // An edge write means the guest reused the memory, so the image is freed without download.
        MarkDirtyIfEdgesModified(image);
        const bool download = image.HasGpuValidData();
        if (download && (!pressured || !image.CanBeDownloaded())) {
            return false;
        }
        // Overtime: guest memory under a GPU-drawn image can hold shader bytes: a program the guest
        // put there (live) or one left from before the image (dead). The write-back leaves them
        // alone, so with dead bytes the image loses those pixels for good: the 64x32 maps that place
        // the name and the numbers on a jersey lost nearly all of their 4 KB. A small image frees
        // next to nothing, so it stays in VRAM; it is freed as usual once the guest writes there.
        if (download && image.info.guest_size <= KEEP_WITH_SHADER_SIZE) {
            if (second < image.gc_keep_until) {
                return false;
            }
            if (!FindShaderRanges(image.info.guest_address, image.info.guest_size).empty()) {
                static u32 kept = 0;
                if (image.gc_keep_until == 0 && (++kept <= 8 || kept % 64 == 0)) {
                    LOG_WARNING(Core,
                                "Overtime collector: {:#x} + {:#x} stays in VRAM, shader bytes in "
                                "its memory ({} images so far)",
                                image.info.guest_address, image.info.guest_size, kept);
                }
                // Looked at again in 5 s: the collector passes here hundreds of times a second.
                image.gc_keep_until = second + 5;
                return false;
            }
        }
        --num_deletions;
        ++gc_log.freed;
        const auto image_id = slot_images.GetSlotId(image);
        if (download) {
            ++gc_log.downloaded;
            GuestState guest_state{};
            if (image.gpu_hash == 0) {
                guest_state = {HashBackingMemory(image.info.guest_address, image.info.guest_size),
                               WritebackLog::NowUs()};
            }
            UntrackImage(image_id);
            UnregisterImage(image_id);
            if (image.gpu_hash != 0) {
                buffer_cache.ReadMemory(image.info.guest_address, image.info.guest_size, false,
                                        true, true);
                maybe_download.push_back(image_id);
            } else {
                download_queue.emplace_back(image_id, guest_state);
            }
        } else {
            FreeImage(image_id);
        }
        if (total_used_memory < critical_gc_memory) {
            if (aggresive) {
                num_deletions >>= 2;
                aggresive = false;
                return false;
            }
            if (pressured && total_used_memory < pressure_gc_memory) {
                num_deletions >>= 1;
                pressured = false;
            }
        }
        return false;
    };

    // Try to remove anything old enough and not high priority.
    configure(false);
    image_lru_cache.ForEachItemBelow(below_tick, clean_up);

    if (total_used_memory >= critical_gc_memory) {
        // If we are still over the critical limit, run an aggressive GC
        configure(true);
        image_lru_cache.ForEachItemBelow(below_tick, clean_up);
    }
    if (seconds_rule && total_used_memory >= critical_gc_memory) {
        // Still over it: what was used a moment ago goes too (out of memory otherwise).
        configure(true, true);
        image_lru_cache.ForEachItemBelow(below_tick, clean_up);
    }

    if (!maybe_download.empty()) {
        // wait for memory reads to finish
        ++gc_log.finishes;
        scheduler.Finish();
        scheduler.PopPendingOperations();

        for (const auto& image_id : maybe_download) {
            const auto& image = slot_images[image_id];
            const u64 hash = HashBackingMemory(image.info.guest_address, image.info.guest_size);
            if (image.gpu_hash == hash) {
                download_queue.emplace_back(image_id, GuestState{hash, WritebackLog::NowUs()});
            } else {
                if (tex_dump.On()) {
                    tex_dump.Line(fmt::format("DROPPED {}", TexDump::Describe(image)));
                }
                DeleteImage(image_id);
            }
        }
    }

    for (const auto& [image_id, guest_state] : download_queue) {
        buffer_cache.ReadEdgeImagePages(slot_images[image_id]);
    }
    for (const auto& [image_id, guest_state] : download_queue) {
        NoteCollected(slot_images[image_id]);
        DownloadImageMemory(image_id, DownloadMemoryFlags::DiscardBufferCache, guest_state);
    }

    if (!download_queue.empty()) {
        // We need to make downloads synchronous. It is possible that the contents
        // of the image are requested before they are downloaded in which case
        // outdated buffer cache contents are used instead.
        ++gc_log.finishes;
        scheduler.Finish();
        scheduler.PopPendingOperations();
    }

    for (const auto& [image_id, guest_state] : download_queue) {
        DeleteImage(image_id);
    }
}

void TextureCache::GarbageCollectSamplers() {
    total_used_samplers = samplers.size();
    if (total_used_samplers < trigger_gc_samplers) {
        return;
    }
    bool pressured = false;
    bool aggresive = false;
    u64 ticks_to_destroy = 0;
    size_t num_deletions = 0;

    const auto configure = [&](bool allow_aggressive) {
        pressured = total_used_samplers >= pressure_gc_samplers;
        aggresive = allow_aggressive && total_used_samplers >= critical_gc_samplers;
        ticks_to_destroy = aggresive ? 160 : pressured ? 80 : 16;
        ticks_to_destroy = std::min(ticks_to_destroy, gc_tick);
        num_deletions = aggresive ? 40 : pressured ? 20 : 10;
    };
    const auto clean_up = [&](Sampler& sampler) {
        if (num_deletions == 0) {
            return true;
        }
        --num_deletions;
        sampler_lru_cache.Free(sampler);
        samplers.erase(sampler.hash);
        const auto sampler_id = slot_samplers.GetSlotId(sampler);
        slot_samplers.Erase(sampler_id);
        return false;
    };

    // Try to remove anything old enough and not high priority.
    configure(false);
    sampler_lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up);

    if (total_used_samplers >= critical_gc_samplers) {
        // If we are still over the critical limit, run an aggressive GC
        configure(true);
        sampler_lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up);
    }
}

void TextureCache::RunGarbageCollector() {
    GarbageCollectImages();
    GarbageCollectSamplers();
    ++gc_tick;
}

void TextureCache::TouchImage(Image& image) {
    image_lru_cache.Touch(image, gc_tick);
}

bool TextureCache::IsPerfectMatch(ImageId image_id, const ImageDesc& desc) {
    // The same tests as the perfect match in FindImage.
    const auto& info = desc.info;
    const auto& cache_info = slot_images[image_id].info;
    return cache_info.guest_address == info.guest_address &&
           cache_info.guest_size == info.guest_size && cache_info.size == info.size &&
           IsVulkanFormatCompatible(cache_info.pixel_format, info.pixel_format) &&
           (cache_info.type == info.type || info.size == Extent3D{1, 1, 1});
}

void TextureCache::TouchFoundImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    image.tick_accessed_last = scheduler.CurrentTick();
    TouchImage(image);
}

void TextureCache::DeleteImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(image.IsUntracked(), "Image was not untracked");
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered), "Image was not unregistered");

    // Remove any registered meta areas.
    const auto& meta_info = image.info.meta_info;
    if (meta_info.cmask_addr) {
        UnregisterMeta(meta_info.cmask_addr, image.image_uid);
    }
    if (meta_info.fmask_addr) {
        UnregisterMeta(meta_info.fmask_addr, image.image_uid);
    }
    if (meta_info.htile_addr) {
        UnregisterMeta(meta_info.htile_addr, image.image_uid);
    }

    {
        std::unique_lock lk{download_images_mutex};
        if (download_images.contains(image_id)) {
            download_images.erase(image_id);
        }
    }

    // Reclaim image and any image views it references.
    scheduler.DeferOperation([this, image_id] {
        Image& image = slot_images[image_id];
        for (auto& backing : image.backing_images) {
            for (const ImageViewId image_view_id : backing.image_view_ids) {
                slot_image_views.Erase(image_view_id);
            }
        }
        slot_images.Erase(image_id);
    });
}

} // namespace VideoCore
