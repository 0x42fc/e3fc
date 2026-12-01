// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_dynamic_info.hpp"
#include "e3fc/formats/elf/elf_program_header.hpp"
#include "e3fc/formats/elf/elf_virtual_address_mapper.hpp"

namespace e3fc::formats::elf {

struct Elf64DynamicStringTable {
    std::uint64_t virtual_address = 0;

    // Owns the dynamic string-table bytes.
    std::string contents;

    [[nodiscard]]
    Result<std::string> get_string(std::uint64_t offset) const
    {
        if (offset > std::numeric_limits<std::size_t>::max()) {
            return make_error<std::string>(
                ErrorCode::out_of_bounds,
                "Dynamic string-table offset is too large."
            );
        }

        const std::size_t string_offset =
            static_cast<std::size_t>(offset);

        if (string_offset >= contents.size()) {
            return make_error<std::string>(
                ErrorCode::out_of_bounds,
                "Dynamic string-table offset is outside the table."
            );
        }

        const std::size_t terminator =
            contents.find('\0', string_offset);

        if (terminator == std::string::npos) {
            return make_error<std::string>(
                ErrorCode::malformed_binary,
                "Dynamic string is not null-terminated."
            );
        }

        return contents.substr(
            string_offset,
            terminator - string_offset
        );
    }
};

[[nodiscard]]
Result<Elf64DynamicStringTable> parse_elf64_dynamic_string_table(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    const Elf64DynamicInfo& dynamic_info)
{
    if (!dynamic_info.string_table_address ||
        !dynamic_info.string_table_size) {

        return make_error<Elf64DynamicStringTable>(
            ErrorCode::malformed_binary,
            "Dynamic string-table metadata is incomplete."
        );
    }

    const std::uint64_t virtual_address =
        *dynamic_info.string_table_address;

    const std::uint64_t table_size =
        *dynamic_info.string_table_size;

    if (table_size == 0) {
        return make_error<Elf64DynamicStringTable>(
            ErrorCode::malformed_binary,
            "Dynamic string table is empty."
        );
    }

    if (table_size > std::numeric_limits<std::size_t>::max()) {
        return make_error<Elf64DynamicStringTable>(
            ErrorCode::out_of_bounds,
            "Dynamic string table is too large."
        );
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

    if (*offset_result > std::numeric_limits<std::size_t>::max()) {
        return make_error<Elf64DynamicStringTable>(
            ErrorCode::out_of_bounds,
            "Dynamic string-table file offset is too large."
        );
    }

    const auto data = image.bytes();

    const std::size_t offset =
        static_cast<std::size_t>(*offset_result);

    const std::size_t size =
        static_cast<std::size_t>(table_size);

    if (offset > data.size() ||
        size > data.size() - offset) {

        return make_error<Elf64DynamicStringTable>(
            ErrorCode::out_of_bounds,
            "Dynamic string table extends beyond the file."
        );
    }

    const auto* characters =
        reinterpret_cast<const char*>(data.data() + offset);

    std::string owned_contents(characters, size);

    if (owned_contents.front() != '\0') {
        return make_error<Elf64DynamicStringTable>(
            ErrorCode::malformed_binary,
            "Dynamic string table does not begin with a null byte."
        );
    }

    return Elf64DynamicStringTable{
        .virtual_address = virtual_address,
        .contents = std::move(owned_contents)
    };
}

} // namespace e3fc::formats::elf
