// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_header.hpp"
#include "e3fc/formats/elf/elf_section_header.hpp"
#include "e3fc/formats/elf/elf_string_table.hpp"

namespace e3fc::formats::elf {

[[nodiscard]]
Result<ElfStringTable> parse_elf64_section_name_table(
    const binary::BinaryImage& image,
    const Elf64Header& elf_header,
    const std::vector<Elf64SectionHeader>& sections)
{
    constexpr std::uint32_t sht_null = 0;
    constexpr std::uint32_t sht_strtab = 3;
    constexpr std::uint16_t shn_xindex = 0xFFFF;

    std::size_t table_index =
        elf_header.section_name_string_table_index;

    // SHN_XINDEX means the actual index is stored in sh_link
    // of section header zero.
    if (elf_header.section_name_string_table_index == shn_xindex) {
        if (sections.empty()) {
            return make_error<ElfStringTable>(
                ErrorCode::malformed_binary,
                "Extended section-name index requires section header zero."
            );
        }

        const auto& section_zero = sections[0];

        if (section_zero.type != sht_null) {
            return make_error<ElfStringTable>(
                ErrorCode::malformed_binary,
                "Section header zero must have type SHT_NULL."
            );
        }

        const std::uint64_t extended_index = section_zero.link;

        if (extended_index >
            std::numeric_limits<std::size_t>::max()) {

            return make_error<ElfStringTable>(
                ErrorCode::out_of_bounds,
                "Extended section-name index is too large."
            );
        }

        table_index = static_cast<std::size_t>(extended_index);
    }

    // Validate the resolved index.
    if (table_index >= sections.size()) {
        return make_error<ElfStringTable>(
            ErrorCode::out_of_bounds,
            "Section-name string table index is outside the section table."
        );
    }

    const auto& section = sections[table_index];

    if (section.type != sht_strtab) {
        return make_error<ElfStringTable>(
            ErrorCode::malformed_binary,
            "Section-name table does not have type SHT_STRTAB."
        );
    }

    const auto data = image.bytes();
    const std::uint64_t file_size = data.size();

    if (section.offset > file_size ||
        section.size > file_size - section.offset) {

        return make_error<ElfStringTable>(
            ErrorCode::out_of_bounds,
            "Section-name string table extends beyond the file."
        );
    }

    if (section.size == 0) {
        return make_error<ElfStringTable>(
            ErrorCode::malformed_binary,
            "Section-name string table is empty."
        );
    }

    const std::size_t offset =
        static_cast<std::size_t>(section.offset);

    const std::size_t size =
        static_cast<std::size_t>(section.size);

    const auto* characters =
        reinterpret_cast<const char*>(data.data() + offset);

    const std::string_view table_data(characters, size);

    if (table_data.front() != '\0') {
        return make_error<ElfStringTable>(
            ErrorCode::malformed_binary,
            "Section-name string table does not begin with a null byte."
        );
    }

    return ElfStringTable(table_data);
}

} // namespace e3fc::formats::elf
