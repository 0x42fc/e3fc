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
#include "e3fc/formats/elf/elf_program_header.hpp"

namespace e3fc::formats::elf {

[[nodiscard]]
Result<std::vector<Elf64ProgramHeader>> parse_elf64_program_headers(
    const binary::BinaryImage& image,
    const Elf64Header& elf_header)
{
    constexpr std::size_t expected_entry_size = 56;
    constexpr std::size_t expected_section_entry_size = 64;

    constexpr std::uint16_t PN_XNUM = 0xFFFF;
    constexpr std::uint32_t SHT_NULL = 0;

    const auto data = image.bytes();

    // A zero program-header count means there are no program headers.
    if (elf_header.program_header_count == 0) {
        return std::vector<Elf64ProgramHeader>{};
    }

    std::size_t entry_count = elf_header.program_header_count;

    // PN_XNUM indicates that the actual count is in section header zero.
    if (elf_header.program_header_count == PN_XNUM) {

        if (elf_header.section_header_offset == 0) {
            return make_error<std::vector<Elf64ProgramHeader>>(
                ErrorCode::malformed_binary,
                "Extended program-header count requires section header zero."
            );
        }

        if (elf_header.section_header_entry_size !=
            expected_section_entry_size) {

            return make_error<std::vector<Elf64ProgramHeader>>(
                ErrorCode::malformed_binary,
                "Invalid section header entry size for extended program count."
            );
        }

        if (elf_header.section_header_offset >
            std::numeric_limits<std::size_t>::max()) {

            return make_error<std::vector<Elf64ProgramHeader>>(
                ErrorCode::out_of_bounds,
                "Section header table offset is too large."
            );
        }

        const std::size_t section_table_offset =
            static_cast<std::size_t>(
                elf_header.section_header_offset
            );

        if (section_table_offset > data.size() ||
            data.size() - section_table_offset <
                expected_section_entry_size) {

            return make_error<std::vector<Elf64ProgramHeader>>(
                ErrorCode::malformed_binary,
                "Section header zero is incomplete."
            );
        }

        ByteReader section_reader(data);

        auto seek_result =
            section_reader.seek(section_table_offset);

        if (!seek_result) {
            return std::unexpected(seek_result.error());
        }

        // Read section header zero up to sh_info.
        auto name = section_reader.read_u32_le();
        auto type = section_reader.read_u32_le();

        auto flags = section_reader.read_u64_le();
        auto address = section_reader.read_u64_le();
        auto offset = section_reader.read_u64_le();
        auto size = section_reader.read_u64_le();

        auto link = section_reader.read_u32_le();
        auto info = section_reader.read_u32_le();

        if (!name || !type ||
            !flags || !address || !offset || !size ||
            !link || !info) {

            return make_error<std::vector<Elf64ProgramHeader>>(
                ErrorCode::malformed_binary,
                "Could not read section header zero."
            );
        }

        if (*type != SHT_NULL) {
            return make_error<std::vector<Elf64ProgramHeader>>(
                ErrorCode::malformed_binary,
                "Section header zero must have type SHT_NULL."
            );
        }

        const std::uint64_t extended_count = *info;

        if (extended_count < PN_XNUM) {
            return make_error<std::vector<Elf64ProgramHeader>>(
                ErrorCode::malformed_binary,
                "Invalid extended program-header count."
            );
        }

        if (extended_count >
            std::numeric_limits<std::size_t>::max()) {

            return make_error<std::vector<Elf64ProgramHeader>>(
                ErrorCode::out_of_bounds,
                "Extended program-header count is too large."
            );
        }

        entry_count = static_cast<std::size_t>(extended_count);
    }

    // Validate program-header entry size.
    if (elf_header.program_header_entry_size != expected_entry_size) {
        return make_error<std::vector<Elf64ProgramHeader>>(
            ErrorCode::malformed_binary,
            "Invalid ELF64 program header entry size."
        );
    }

    // Validate program-header table offset.
    if (elf_header.program_header_offset >
        std::numeric_limits<std::size_t>::max()) {

        return make_error<std::vector<Elf64ProgramHeader>>(
            ErrorCode::out_of_bounds,
            "Program header table offset is too large."
        );
    }

    const std::size_t table_offset =
        static_cast<std::size_t>(
            elf_header.program_header_offset
        );

    if (table_offset > data.size()) {
        return make_error<std::vector<Elf64ProgramHeader>>(
            ErrorCode::out_of_bounds,
            "Program header table starts outside the binary."
        );
    }

    const std::size_t remaining_bytes =
        data.size() - table_offset;

    if (entry_count > remaining_bytes / expected_entry_size) {
        return make_error<std::vector<Elf64ProgramHeader>>(
            ErrorCode::malformed_binary,
            "Program header table is incomplete."
        );
    }

    ByteReader reader(data);

    auto seek_result = reader.seek(table_offset);

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    std::vector<Elf64ProgramHeader> headers;
    headers.reserve(entry_count);

    for (std::size_t index = 0; index < entry_count; ++index) {
        Elf64ProgramHeader header{};

        auto type = reader.read_u32_le();
        auto flags = reader.read_u32_le();

        auto offset = reader.read_u64_le();
        auto virtual_address = reader.read_u64_le();
        auto physical_address = reader.read_u64_le();

        auto file_size = reader.read_u64_le();
        auto memory_size = reader.read_u64_le();
        auto alignment = reader.read_u64_le();

        if (!type || !flags ||
            !offset || !virtual_address || !physical_address ||
            !file_size || !memory_size || !alignment) {

            return make_error<std::vector<Elf64ProgramHeader>>(
                ErrorCode::malformed_binary,
                "Could not read an ELF64 program header."
            );
        }

        header.type = *type;
        header.flags = *flags;

        header.offset = *offset;
        header.virtual_address = *virtual_address;
        header.physical_address = *physical_address;

        header.file_size = *file_size;
        header.memory_size = *memory_size;
        header.alignment = *alignment;

        headers.push_back(header);
    }

    return headers;
}

} // namespace e3fc::formats::elf
