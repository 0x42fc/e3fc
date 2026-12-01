// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>
#include <cstddef>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/byte_reader.hpp"
#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_header.hpp"

namespace e3fc::formats::elf {

[[nodiscard]]
Result<Elf64Header> parse_elf64_header(
    const binary::BinaryImage& image)
{
    constexpr std::size_t elf64_header_size = 64;

    const auto data = image.bytes();

    if (data.size() < elf64_header_size) {
        return make_error<Elf64Header>(
            ErrorCode::malformed_binary,
            "ELF64 header is incomplete."
        );
    }

    ByteReader reader(data);

    auto identification = reader.read_bytes(16);

    if (!identification) {
        return std::unexpected(identification.error());
    }

    Elf64Header header;

    for (std::size_t index = 0; index < 16; ++index) {
        header.identification[index] =
            std::to_integer<std::uint8_t>((*identification)[index]);
    }

    // Validate the ELF magic signature.
    if (header.identification[0] != 0x7F ||
        header.identification[1] != 'E'  ||
        header.identification[2] != 'L'  ||
        header.identification[3] != 'F') {

        return make_error<Elf64Header>(
            ErrorCode::malformed_binary,
            "Invalid ELF magic signature."
        );
    }

    // ELFCLASS64 identifies a 64-bit ELF file.
    if (header.identification[4] != 2) {
        return make_error<Elf64Header>(
            ErrorCode::unsupported_format,
            "File is not ELF64."
        );
    }

    // This implementation currently supports little-endian ELF.
    if (header.identification[5] != 1) {
        return make_error<Elf64Header>(
            ErrorCode::unsupported_format,
            "Unsupported ELF byte order."
        );
    }

    if (header.identification[6] != 1) {
        return make_error<Elf64Header>(
            ErrorCode::malformed_binary,
            "Unsupported ELF identification version."
        );
    }

    // Read the remaining ELF64 header fields.
    auto file_type = reader.read_u16_le();
    auto machine = reader.read_u16_le();
    auto version = reader.read_u32_le();

    auto entry_point = reader.read_u64_le();
    auto program_header_offset = reader.read_u64_le();
    auto section_header_offset = reader.read_u64_le();

    auto flags = reader.read_u32_le();

    auto header_size = reader.read_u16_le();
    auto program_header_entry_size = reader.read_u16_le();
    auto program_header_count = reader.read_u16_le();

    auto section_header_entry_size = reader.read_u16_le();
    auto section_header_count = reader.read_u16_le();
    auto section_name_string_table_index = reader.read_u16_le();

    if (!file_type || !machine || !version ||
        !entry_point || !program_header_offset ||
        !section_header_offset || !flags ||
        !header_size || !program_header_entry_size ||
        !program_header_count || !section_header_entry_size ||
        !section_header_count || !section_name_string_table_index) {

        return make_error<Elf64Header>(
            ErrorCode::malformed_binary,
            "Could not read all ELF64 header fields."
        );
    }

    header.file_type = *file_type;
    header.machine = *machine;
    header.version = *version;

    header.entry_point = *entry_point;
    header.program_header_offset = *program_header_offset;
    header.section_header_offset = *section_header_offset;

    header.flags = *flags;

    header.header_size = *header_size;
    header.program_header_entry_size = *program_header_entry_size;
    header.program_header_count = *program_header_count;

    header.section_header_entry_size = *section_header_entry_size;
    header.section_header_count = *section_header_count;
    header.section_name_string_table_index =
        *section_name_string_table_index;

    if (header.version != 1) {
        return make_error<Elf64Header>(
            ErrorCode::malformed_binary,
            "Invalid ELF header version."
        );
    }

    if (header.header_size != elf64_header_size) {
        return make_error<Elf64Header>(
            ErrorCode::malformed_binary,
            "Invalid ELF64 header size."
        );
    }

    return header;
}

} // namespace e3fc::formats::elf
