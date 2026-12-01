
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/byte_reader.hpp"
#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_dynamic_entry.hpp"
#include "e3fc/formats/elf/elf_program_header.hpp"

namespace e3fc::formats::elf {

[[nodiscard]]
Result<std::vector<Elf64DynamicEntry>>
parse_elf64_dynamic_entries(
    const binary::BinaryImage& image,
    const Elf64ProgramHeader& segment)
{
    constexpr std::uint32_t pt_dynamic = 2;
    constexpr std::size_t dynamic_entry_size = 16;

    // Only PT_DYNAMIC segments contain dynamic entries.
    if (segment.type != pt_dynamic) {
        return make_error<std::vector<Elf64DynamicEntry>>(
            ErrorCode::invalid_argument,
            "Program header is not a PT_DYNAMIC segment."
        );
    }

    // Validate offsets and sizes before converting to size_t.
    if (segment.offset > std::numeric_limits<std::size_t>::max() ||
        segment.file_size > std::numeric_limits<std::size_t>::max()) {

        return make_error<std::vector<Elf64DynamicEntry>>(
            ErrorCode::out_of_bounds,
            "Dynamic segment range is too large."
        );
    }

    const std::size_t offset =
        static_cast<std::size_t>(segment.offset);

    const std::size_t size =
        static_cast<std::size_t>(segment.file_size);

    const auto data = image.bytes();

    if (offset > data.size() ||
        size > data.size() - offset) {

        return make_error<std::vector<Elf64DynamicEntry>>(
            ErrorCode::out_of_bounds,
            "Dynamic segment extends beyond the binary."
        );
    }

    if (size == 0 || size % dynamic_entry_size != 0) {
        return make_error<std::vector<Elf64DynamicEntry>>(
            ErrorCode::malformed_binary,
            "Invalid dynamic entry table size."
        );
    }

    ByteReader reader(data);

    auto seek_result = reader.seek(offset);

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    const std::size_t entry_count =
        size / dynamic_entry_size;

    std::vector<Elf64DynamicEntry> entries;
    entries.reserve(entry_count);

    bool terminated = false;

    for (std::size_t index = 0; index < entry_count; ++index) {
        auto tag = reader.read_u64_le();
        auto value = reader.read_u64_le();

        if (!tag || !value) {
            return make_error<std::vector<Elf64DynamicEntry>>(
                ErrorCode::malformed_binary,
                "Could not read an ELF64 dynamic entry."
            );
        }

        Elf64DynamicEntry entry{
            .tag = std::bit_cast<std::int64_t>(*tag),
            .value = *value
        };

        entries.push_back(entry);

        // DT_NULL terminates the logical dynamic array.
        if (entry.tag == 0) {
            terminated = true;
            break;
        }
    }

    if (!terminated) {
        return make_error<std::vector<Elf64DynamicEntry>>(
            ErrorCode::malformed_binary,
            "Dynamic entry table has no DT_NULL terminator."
        );
    }

    return entries;
}

} // namespace e3fc::formats::elf
