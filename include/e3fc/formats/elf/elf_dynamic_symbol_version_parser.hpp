// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/byte_reader.hpp"
#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_dynamic_symbol_version.hpp"
#include "e3fc/formats/elf/elf_program_header.hpp"
#include "e3fc/formats/elf/elf_virtual_address_mapper.hpp"

namespace e3fc::formats::elf
{

[[nodiscard]]
inline Result<std::vector<Elf64SymbolVersion>>
parse_elf64_symbol_versions(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    std::uint64_t virtual_address,
    std::uint64_t symbol_count)
{
    constexpr std::uint64_t entry_size = 2;

    if (symbol_count >
        std::numeric_limits<std::size_t>::max()) {

        return make_error<std::vector<Elf64SymbolVersion>>(
            ErrorCode::out_of_bounds,
            "Symbol-version count exceeds host limits."
        );
    }

    if (symbol_count >
        std::numeric_limits<std::uint64_t>::max() / entry_size) {

        return make_error<std::vector<Elf64SymbolVersion>>(
            ErrorCode::out_of_bounds,
            "Symbol-version table size overflows."
        );
    }

    const std::uint64_t table_size =
        symbol_count * entry_size;

    std::vector<Elf64SymbolVersion> versions;

    if (symbol_count == 0) {
        return versions;
    }

    auto offset_result =
        map_elf64_virtual_address_to_file_offset(
            image,
            program_headers,
            virtual_address,
            table_size
        );

    if (!offset_result) {
        return std::unexpected(offset_result.error());
    }

    if (*offset_result >
        std::numeric_limits<std::size_t>::max()) {

        return make_error<std::vector<Elf64SymbolVersion>>(
            ErrorCode::out_of_bounds,
            "Symbol-version table offset exceeds host limits."
        );
    }

    ByteReader reader(image.bytes());

    auto seek_result =
        reader.seek(static_cast<std::size_t>(*offset_result));

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    versions.reserve(static_cast<std::size_t>(symbol_count));

    for (std::uint64_t index = 0;
         index < symbol_count;
         ++index) {

        auto raw_value = reader.read_u16_le();

        if (!raw_value) {
            return std::unexpected(raw_value.error());
        }

        versions.push_back({
            .raw_value = *raw_value
        });
    }

    return versions;
}

} // namespace e3fc::formats::elf
