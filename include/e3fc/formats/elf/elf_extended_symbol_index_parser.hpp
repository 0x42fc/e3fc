// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/byte_reader.hpp"
#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_section_header.hpp"

namespace e3fc::formats::elf {

inline constexpr std::uint32_t SHT_SYMTAB_SHNDX = 18;

[[nodiscard]]
inline Result<std::vector<std::uint32_t>>
parse_elf64_extended_symbol_indices(
    const e3fc::binary::BinaryImage& image,
    const Elf64SectionHeader& index_section,
    std::size_t expected_symbol_count)
{
    if (index_section.type != SHT_SYMTAB_SHNDX) {
        return make_error<std::vector<std::uint32_t>>(
            ErrorCode::malformed_binary,
            "Section is not SHT_SYMTAB_SHNDX");
    }

    if (index_section.entry_size != sizeof(std::uint32_t)) {
        return make_error<std::vector<std::uint32_t>>(
            ErrorCode::malformed_binary,
            "Invalid extended symbol index entry size");
    }

    if (index_section.size % sizeof(std::uint32_t) != 0) {
        return make_error<std::vector<std::uint32_t>>(
            ErrorCode::malformed_binary,
            "Extended symbol index table size is not divisible by 4");
    }

    const std::uint64_t entry_count =
        index_section.size / sizeof(std::uint32_t);

    if (entry_count != expected_symbol_count) {
        return make_error<std::vector<std::uint32_t>>(
            ErrorCode::malformed_binary,
            "Extended symbol index count does not match symbol count");
    }

    const auto bytes = image.bytes();

    if (index_section.offset > bytes.size() ||
        index_section.size > bytes.size() - index_section.offset) {
        return make_error<std::vector<std::uint32_t>>(
            ErrorCode::out_of_bounds,
            "Extended symbol index table exceeds binary bounds");
    }

    if (index_section.size >
            std::numeric_limits<std::size_t>::max() ||
        index_section.offset >
            std::numeric_limits<std::size_t>::max()) {
        return make_error<std::vector<std::uint32_t>>(
            ErrorCode::out_of_bounds,
            "Extended symbol index table is too large");
    }

    const auto table_bytes = bytes.subspan(
        static_cast<std::size_t>(index_section.offset),
        static_cast<std::size_t>(index_section.size));

    ByteReader reader(table_bytes);

    std::vector<std::uint32_t> indices;
    indices.reserve(expected_symbol_count);

    for (std::size_t i = 0; i < expected_symbol_count; ++i) {
        auto index = reader.read_u32_le();

        if (!index) {
            return std::unexpected(index.error());
        }

        indices.push_back(*index);
    }

    return indices;
}

} // namespace e3fc::formats::elf
