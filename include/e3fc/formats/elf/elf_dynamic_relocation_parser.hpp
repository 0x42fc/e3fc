// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/byte_reader.hpp"
#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_dynamic_info.hpp"
#include "e3fc/formats/elf/elf_dynamic_relocation.hpp"
#include "e3fc/formats/elf/elf_program_header.hpp"
#include "e3fc/formats/elf/elf_virtual_address_mapper.hpp"

namespace e3fc::formats::elf {

struct Elf64DynamicRelocations {
    // Regular REL relocation table.
    std::optional<std::vector<Elf64Relocation>> rel;

    // Regular RELA relocation table.
    std::optional<std::vector<Elf64RelocationAddend>> rela;

    // PLT relocation table, using the format specified by DT_PLTREL.
    std::optional<std::vector<Elf64Relocation>> plt_rel;

    std::optional<std::vector<Elf64RelocationAddend>> plt_rela;
};

namespace detail {

[[nodiscard]]
inline Result<std::vector<Elf64Relocation>>
parse_elf64_rel_table(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    std::uint64_t address,
    std::uint64_t size,
    std::uint64_t entry_size)
{
    constexpr std::size_t expected_entry_size = 16;

    if (entry_size != expected_entry_size) {
        return make_error<std::vector<Elf64Relocation>>(
            ErrorCode::malformed_binary,
            "Invalid ELF64 REL entry size."
        );
    }

    if (size % expected_entry_size != 0) {
        return make_error<std::vector<Elf64Relocation>>(
            ErrorCode::malformed_binary,
            "REL table size is not divisible by its entry size."
        );
    }

    if (size > std::numeric_limits<std::size_t>::max()) {
        return make_error<std::vector<Elf64Relocation>>(
            ErrorCode::out_of_bounds,
            "REL table is too large."
        );
    }

    if (size == 0) {
        return std::vector<Elf64Relocation>{};
    }

    auto offset_result =
        map_elf64_virtual_address_to_file_offset(
            image,
            program_headers,
            address,
            size
        );

    if (!offset_result) {
        return std::unexpected(offset_result.error());
    }

    ByteReader reader(image.bytes());

    auto seek_result = reader.seek(
        static_cast<std::size_t>(*offset_result)
    );

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    const std::size_t entry_count =
        static_cast<std::size_t>(size / expected_entry_size);

    std::vector<Elf64Relocation> relocations;
    relocations.reserve(entry_count);

    for (std::size_t index = 0; index < entry_count; ++index) {
        auto offset = reader.read_u64_le();
        auto info = reader.read_u64_le();

        if (!offset || !info) {
            return make_error<std::vector<Elf64Relocation>>(
                ErrorCode::malformed_binary,
                "Could not read an ELF64 REL relocation."
            );
        }

        relocations.push_back({
            .offset = *offset,
            .info = *info
        });
    }

    return relocations;
}

[[nodiscard]]
inline Result<std::vector<Elf64RelocationAddend>>
parse_elf64_rela_table(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    std::uint64_t address,
    std::uint64_t size,
    std::uint64_t entry_size)
{
    constexpr std::size_t expected_entry_size = 24;

    if (entry_size != expected_entry_size) {
        return make_error<std::vector<Elf64RelocationAddend>>(
            ErrorCode::malformed_binary,
            "Invalid ELF64 RELA entry size."
        );
    }

    if (size % expected_entry_size != 0) {
        return make_error<std::vector<Elf64RelocationAddend>>(
            ErrorCode::malformed_binary,
            "RELA table size is not divisible by its entry size."
        );
    }

    if (size > std::numeric_limits<std::size_t>::max()) {
        return make_error<std::vector<Elf64RelocationAddend>>(
            ErrorCode::out_of_bounds,
            "RELA table is too large."
        );
    }

    if (size == 0) {
        return std::vector<Elf64RelocationAddend>{};
    }

    auto offset_result =
        map_elf64_virtual_address_to_file_offset(
            image,
            program_headers,
            address,
            size
        );

    if (!offset_result) {
        return std::unexpected(offset_result.error());
    }

    ByteReader reader(image.bytes());

    auto seek_result = reader.seek(
        static_cast<std::size_t>(*offset_result)
    );

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    const std::size_t entry_count =
        static_cast<std::size_t>(size / expected_entry_size);

    std::vector<Elf64RelocationAddend> relocations;
    relocations.reserve(entry_count);

    for (std::size_t index = 0; index < entry_count; ++index) {
        auto offset = reader.read_u64_le();
        auto info = reader.read_u64_le();
        auto addend = reader.read_u64_le();

        if (!offset || !info || !addend) {
            return make_error<std::vector<Elf64RelocationAddend>>(
                ErrorCode::malformed_binary,
                "Could not read an ELF64 RELA relocation."
            );
        }

        relocations.push_back({
            .offset = *offset,
            .info = *info,
            .addend = std::bit_cast<std::int64_t>(*addend)
        });
    }

    return relocations;
}

} // namespace detail

[[nodiscard]]
inline Result<Elf64DynamicRelocations>
parse_elf64_dynamic_relocations(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    const Elf64DynamicInfo& dynamic_info)
{
    constexpr std::uint64_t dt_rel = 17;
    constexpr std::uint64_t dt_rela = 7;

    Elf64DynamicRelocations result{};

    // Parse the regular REL table.
    const bool has_rel_metadata =
        dynamic_info.rel_table_address.has_value() ||
        dynamic_info.rel_table_size.has_value() ||
        dynamic_info.rel_entry_size.has_value();

    if (has_rel_metadata) {
        if (!dynamic_info.rel_table_address ||
            !dynamic_info.rel_table_size ||
            !dynamic_info.rel_entry_size) {

            return make_error<Elf64DynamicRelocations>(
                ErrorCode::malformed_binary,
                "Incomplete DT_REL metadata."
            );
        }

        auto relocations =
            detail::parse_elf64_rel_table(
                image,
                program_headers,
                *dynamic_info.rel_table_address,
                *dynamic_info.rel_table_size,
                *dynamic_info.rel_entry_size
            );

        if (!relocations) {
            return std::unexpected(relocations.error());
        }

        result.rel = std::move(*relocations);
    }

    // Parse the regular RELA table.
    const bool has_rela_metadata =
        dynamic_info.rela_table_address.has_value() ||
        dynamic_info.rela_table_size.has_value() ||
        dynamic_info.rela_entry_size.has_value();

    if (has_rela_metadata) {
        if (!dynamic_info.rela_table_address ||
            !dynamic_info.rela_table_size ||
            !dynamic_info.rela_entry_size) {

            return make_error<Elf64DynamicRelocations>(
                ErrorCode::malformed_binary,
                "Incomplete DT_RELA metadata."
            );
        }

        auto relocations =
            detail::parse_elf64_rela_table(
                image,
                program_headers,
                *dynamic_info.rela_table_address,
                *dynamic_info.rela_table_size,
                *dynamic_info.rela_entry_size
            );

        if (!relocations) {
            return std::unexpected(relocations.error());
        }

        result.rela = std::move(*relocations);
    }

    // Parse the PLT relocation table.
    const bool has_plt_metadata =
        dynamic_info.plt_relocation_table_address.has_value() ||
        dynamic_info.plt_relocation_table_size.has_value() ||
        dynamic_info.plt_relocation_type.has_value();

    if (has_plt_metadata) {
        if (!dynamic_info.plt_relocation_table_address ||
            !dynamic_info.plt_relocation_table_size ||
            !dynamic_info.plt_relocation_type) {

            return make_error<Elf64DynamicRelocations>(
                ErrorCode::malformed_binary,
                "Incomplete PLT relocation metadata."
            );
        }

        if (*dynamic_info.plt_relocation_type == dt_rel) {
            auto relocations =
                detail::parse_elf64_rel_table(
                    image,
                    program_headers,
                    *dynamic_info.plt_relocation_table_address,
                    *dynamic_info.plt_relocation_table_size,
                    16
                );

            if (!relocations) {
                return std::unexpected(relocations.error());
            }

            result.plt_rel = std::move(*relocations);
        }
        else if (*dynamic_info.plt_relocation_type == dt_rela) {
            auto relocations =
                detail::parse_elf64_rela_table(
                    image,
                    program_headers,
                    *dynamic_info.plt_relocation_table_address,
                    *dynamic_info.plt_relocation_table_size,
                    24
                );

            if (!relocations) {
                return std::unexpected(relocations.error());
            }

            result.plt_rela = std::move(*relocations);
        }
        else {
            return make_error<Elf64DynamicRelocations>(
                ErrorCode::malformed_binary,
                "Unsupported DT_PLTREL relocation format."
            );
        }
    }

    return result;
}

} // namespace e3fc::formats::elf
