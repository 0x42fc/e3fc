// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/byte_reader.hpp"
#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_dynamic_string_table.hpp"
#include "e3fc/formats/elf/elf_dynamic_symbol_version.hpp"
#include "e3fc/formats/elf/elf_program_header.hpp"
#include "e3fc/formats/elf/elf_virtual_address_mapper.hpp"

namespace e3fc::formats::elf
{

namespace detail
{

struct Elf64RawVersionDefinition
{
    std::uint16_t version = 0;
    std::uint16_t flags = 0;
    std::uint16_t index = 0;
    std::uint16_t auxiliary_count = 0;
    std::uint32_t hash = 0;
    std::uint32_t auxiliary_offset = 0;
    std::uint32_t next_offset = 0;
};

struct Elf64RawVersionDefinitionAuxiliary
{
    std::uint32_t name_offset = 0;
    std::uint32_t next_offset = 0;
};

[[nodiscard]]
inline Result<Elf64RawVersionDefinition>
read_elf64_version_definition(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    std::uint64_t address)
{
    constexpr std::uint64_t structure_size = 20;

    auto offset_result =
        map_elf64_virtual_address_to_file_offset(
            image,
            program_headers,
            address,
            structure_size
        );

    if (!offset_result) {
        return std::unexpected(offset_result.error());
    }

    if (*offset_result > std::numeric_limits<std::size_t>::max()) {
        return make_error<Elf64RawVersionDefinition>(
            ErrorCode::out_of_bounds,
            "Version definition offset exceeds host limits."
        );
    }

    ByteReader reader(image.bytes());

    auto seek_result =
        reader.seek(static_cast<std::size_t>(*offset_result));

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    auto version = reader.read_u16_le();
    auto flags = reader.read_u16_le();
    auto index = reader.read_u16_le();
    auto auxiliary_count = reader.read_u16_le();
    auto hash = reader.read_u32_le();
    auto auxiliary_offset = reader.read_u32_le();
    auto next_offset = reader.read_u32_le();

    if (!version || !flags || !index ||
        !auxiliary_count || !hash ||
        !auxiliary_offset || !next_offset) {

        return make_error<Elf64RawVersionDefinition>(
            ErrorCode::malformed_binary,
            "Incomplete ELF version definition entry."
        );
    }

    return Elf64RawVersionDefinition{
        .version = *version,
        .flags = *flags,
        .index = *index,
        .auxiliary_count = *auxiliary_count,
        .hash = *hash,
        .auxiliary_offset = *auxiliary_offset,
        .next_offset = *next_offset
    };
}

[[nodiscard]]
inline Result<Elf64RawVersionDefinitionAuxiliary>
read_elf64_version_definition_auxiliary(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    std::uint64_t address)
{
    constexpr std::uint64_t structure_size = 8;

    auto offset_result =
        map_elf64_virtual_address_to_file_offset(
            image,
            program_headers,
            address,
            structure_size
        );

    if (!offset_result) {
        return std::unexpected(offset_result.error());
    }

    if (*offset_result > std::numeric_limits<std::size_t>::max()) {
        return make_error<Elf64RawVersionDefinitionAuxiliary>(
            ErrorCode::out_of_bounds,
            "Version definition auxiliary offset exceeds host limits."
        );
    }

    ByteReader reader(image.bytes());

    auto seek_result =
        reader.seek(static_cast<std::size_t>(*offset_result));

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    auto name_offset = reader.read_u32_le();
    auto next_offset = reader.read_u32_le();

    if (!name_offset || !next_offset) {
        return make_error<Elf64RawVersionDefinitionAuxiliary>(
            ErrorCode::malformed_binary,
            "Incomplete ELF version definition auxiliary entry."
        );
    }

    return Elf64RawVersionDefinitionAuxiliary{
        .name_offset = *name_offset,
        .next_offset = *next_offset
    };
}

} // namespace detail

[[nodiscard]]
inline Result<std::vector<Elf64VersionDefinition>>
parse_elf64_version_definitions(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    const Elf64DynamicStringTable& string_table,
    std::uint64_t virtual_address,
    std::uint64_t definition_count)
{
    constexpr std::uint64_t definition_entry_size = 20;
    constexpr std::uint64_t auxiliary_entry_size = 8;

    const std::uint64_t maximum =
        std::numeric_limits<std::uint64_t>::max();

    if (definition_count >
        std::numeric_limits<std::size_t>::max()) {

        return make_error<std::vector<Elf64VersionDefinition>>(
            ErrorCode::out_of_bounds,
            "Version definition count exceeds host limits."
        );
    }

    if (definition_count >
        image.bytes().size() / definition_entry_size) {

        return make_error<std::vector<Elf64VersionDefinition>>(
            ErrorCode::malformed_binary,
            "Version definition count exceeds possible file bounds."
        );
    }

    std::vector<Elf64VersionDefinition> definitions;

    definitions.reserve(
        static_cast<std::size_t>(definition_count)
    );

    std::unordered_set<std::uint64_t> visited_definitions;

    std::uint64_t current_address = virtual_address;

    for (std::uint64_t index = 0;
         index < definition_count;
         ++index) {

        if (!visited_definitions.insert(current_address).second) {
            return make_error<std::vector<Elf64VersionDefinition>>(
                ErrorCode::malformed_binary,
                "Cycle detected in ELF version definition entries."
            );
        }

        auto raw_result =
            detail::read_elf64_version_definition(
                image,
                program_headers,
                current_address
            );

        if (!raw_result) {
            return std::unexpected(raw_result.error());
        }

        const auto& raw = *raw_result;

        Elf64VersionDefinition definition{};

        definition.version = raw.version;
        definition.flags = raw.flags;
        definition.index = raw.index;
        definition.auxiliary_count = raw.auxiliary_count;
        definition.hash = raw.hash;
        definition.auxiliary_offset = raw.auxiliary_offset;
        definition.next_offset = raw.next_offset;

        if (raw.auxiliary_count != 0) {
            if (raw.auxiliary_offset == 0) {
                return make_error<std::vector<Elf64VersionDefinition>>(
                    ErrorCode::malformed_binary,
                    "Version definition has auxiliaries but no auxiliary offset."
                );
            }

            if (raw.auxiliary_count >
                image.bytes().size() / auxiliary_entry_size) {

                return make_error<std::vector<Elf64VersionDefinition>>(
                    ErrorCode::malformed_binary,
                    "Version definition auxiliary count exceeds file bounds."
                );
            }

            if (raw.auxiliary_offset > maximum - current_address) {
                return make_error<std::vector<Elf64VersionDefinition>>(
                    ErrorCode::out_of_bounds,
                    "Version definition auxiliary address overflows."
                );
            }

            std::uint64_t auxiliary_address =
                current_address + raw.auxiliary_offset;

            std::unordered_set<std::uint64_t> visited_auxiliaries;

            definition.auxiliaries.reserve(raw.auxiliary_count);

            for (std::uint64_t auxiliary_index = 0;
                 auxiliary_index < raw.auxiliary_count;
                 ++auxiliary_index) {

                if (!visited_auxiliaries.insert(
                        auxiliary_address).second) {

                    return make_error<std::vector<Elf64VersionDefinition>>(
                        ErrorCode::malformed_binary,
                        "Cycle detected in version definition auxiliaries."
                    );
                }

                auto auxiliary_result =
                    detail::read_elf64_version_definition_auxiliary(
                        image,
                        program_headers,
                        auxiliary_address
                    );

                if (!auxiliary_result) {
                    return std::unexpected(auxiliary_result.error());
                }

                const auto& raw_auxiliary = *auxiliary_result;

                auto name_result =
                    string_table.get_string(
                        raw_auxiliary.name_offset
                    );

                if (!name_result) {
                    return std::unexpected(name_result.error());
                }

                definition.auxiliaries.push_back({
                    .name_offset = raw_auxiliary.name_offset,
                    .next_offset = raw_auxiliary.next_offset,
                    .name = std::move(*name_result)
                });

                const bool is_last_auxiliary =
                    auxiliary_index + 1 == raw.auxiliary_count;

                if (is_last_auxiliary) {
                    if (raw_auxiliary.next_offset != 0) {
                        return make_error<std::vector<Elf64VersionDefinition>>(
                            ErrorCode::malformed_binary,
                            "Final version definition auxiliary has a nonzero next offset."
                        );
                    }
                } else {
                    if (raw_auxiliary.next_offset == 0) {
                        return make_error<std::vector<Elf64VersionDefinition>>(
                            ErrorCode::malformed_binary,
                            "Version definition auxiliary chain ended prematurely."
                        );
                    }

                    if (raw_auxiliary.next_offset >
                        maximum - auxiliary_address) {

                        return make_error<std::vector<Elf64VersionDefinition>>(
                            ErrorCode::out_of_bounds,
                            "Version definition auxiliary address overflows."
                        );
                    }

                    auxiliary_address += raw_auxiliary.next_offset;
                }
            }
        }

        definitions.push_back(std::move(definition));

        const bool is_last_definition =
            index + 1 == definition_count;

        if (is_last_definition) {
            if (raw.next_offset != 0) {
                return make_error<std::vector<Elf64VersionDefinition>>(
                    ErrorCode::malformed_binary,
                    "Final version definition has a nonzero next offset."
                );
            }
        } else {
            if (raw.next_offset == 0) {
                return make_error<std::vector<Elf64VersionDefinition>>(
                    ErrorCode::malformed_binary,
                    "Version definition chain ended prematurely."
                );
            }

            if (raw.next_offset > maximum - current_address) {
                return make_error<std::vector<Elf64VersionDefinition>>(
                    ErrorCode::out_of_bounds,
                    "Version definition address overflows."
                );
            }

            current_address += raw.next_offset;
        }
    }

    return definitions;
}

} // namespace e3fc::formats::elf
