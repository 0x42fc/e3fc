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
#include "e3fc/formats/elf/elf_header.hpp"
#include "e3fc/formats/elf/elf_section_header.hpp"

namespace e3fc::formats::elf {

[[nodiscard]]
Result<std::vector<Elf64SectionHeader>> parse_elf64_section_headers(
    const binary::BinaryImage& image,
    const Elf64Header& elf_header)
{
    constexpr std::size_t expected_entry_size = 64;
    constexpr std::uint64_t extended_section_count_threshold = 0xFF00;

    const auto data = image.bytes();

    // No section-header table exists.
    if (elf_header.section_header_offset == 0) {
        if (elf_header.section_header_count != 0) {
            return make_error<std::vector<Elf64SectionHeader>>(
                ErrorCode::malformed_binary,
                "Section count is nonzero but section table offset is zero."
            );
        }

        return std::vector<Elf64SectionHeader>{};
    }

    // Validate the section-header entry size.
    if (elf_header.section_header_entry_size != expected_entry_size) {
        return make_error<std::vector<Elf64SectionHeader>>(
            ErrorCode::malformed_binary,
            "Invalid ELF64 section header entry size."
        );
    }

    // Validate the table offset.
    if (elf_header.section_header_offset >
        std::numeric_limits<std::size_t>::max()) {

        return make_error<std::vector<Elf64SectionHeader>>(
            ErrorCode::out_of_bounds,
            "Section header table offset is too large."
        );
    }

    const std::size_t table_offset =
        static_cast<std::size_t>(elf_header.section_header_offset);

    if (table_offset > data.size()) {
        return make_error<std::vector<Elf64SectionHeader>>(
            ErrorCode::out_of_bounds,
            "Section header table starts outside the binary."
        );
    }

    const std::size_t remaining_bytes =
        data.size() - table_offset;

    if (remaining_bytes < expected_entry_size) {
        return make_error<std::vector<Elf64SectionHeader>>(
            ErrorCode::malformed_binary,
            "Section header zero is incomplete."
        );
    }

    // Read one ELF64 section header.
    auto read_section_header =
        [](ByteReader& reader) -> Result<Elf64SectionHeader> {

        Elf64SectionHeader header{};

        auto name = reader.read_u32_le();
        auto type = reader.read_u32_le();

        auto flags = reader.read_u64_le();
        auto address = reader.read_u64_le();
        auto offset = reader.read_u64_le();
        auto size = reader.read_u64_le();

        auto link = reader.read_u32_le();
        auto info = reader.read_u32_le();

        auto address_alignment = reader.read_u64_le();
        auto entry_size = reader.read_u64_le();

        if (!name || !type ||
            !flags || !address || !offset || !size ||
            !link || !info ||
            !address_alignment || !entry_size) {

            return make_error<Elf64SectionHeader>(
                ErrorCode::malformed_binary,
                "Could not read an ELF64 section header."
            );
        }

        header.name = *name;
        header.type = *type;

        header.flags = *flags;
        header.address = *address;
        header.offset = *offset;
        header.size = *size;

        header.link = *link;
        header.info = *info;

        header.address_alignment = *address_alignment;
        header.entry_size = *entry_size;

        return header;
    };

    ByteReader reader(data);

    auto seek_result = reader.seek(table_offset);

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    // Section header zero is required for extended numbering.
    auto section_zero_result = read_section_header(reader);

    if (!section_zero_result) {
        return std::unexpected(section_zero_result.error());
    }

    const auto& section_zero = *section_zero_result;

    if (section_zero.type != 0) {
        return make_error<std::vector<Elf64SectionHeader>>(
            ErrorCode::malformed_binary,
            "Section header zero must have type SHT_NULL."
        );
    }

    // Determine the actual number of section headers.
    std::size_t entry_count = elf_header.section_header_count;

    if (elf_header.section_header_count == 0) {
        const std::uint64_t extended_count = section_zero.size;

        if (extended_count < extended_section_count_threshold) {
            return make_error<std::vector<Elf64SectionHeader>>(
                ErrorCode::malformed_binary,
                "Invalid extended section-header count."
            );
        }

        if (extended_count >
            std::numeric_limits<std::size_t>::max()) {

            return make_error<std::vector<Elf64SectionHeader>>(
                ErrorCode::out_of_bounds,
                "Extended section-header count is too large."
            );
        }

        entry_count = static_cast<std::size_t>(extended_count);
    }

    // Validate the complete table without multiplying entry_count.
    if (entry_count > remaining_bytes / expected_entry_size) {
        return make_error<std::vector<Elf64SectionHeader>>(
            ErrorCode::malformed_binary,
            "Section header table is incomplete."
        );
    }

    // Return to the beginning and parse every section header.
    seek_result = reader.seek(table_offset);

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    std::vector<Elf64SectionHeader> headers;
    headers.reserve(entry_count);

    for (std::size_t index = 0; index < entry_count; ++index) {
        auto header_result = read_section_header(reader);

        if (!header_result) {
            return std::unexpected(header_result.error());
        }

        headers.push_back(*header_result);
    }

    return headers;
}

} // namespace e3fc::formats::elf
