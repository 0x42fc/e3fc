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

struct Elf64RawVersionRequirement
{
    std::uint16_t version = 0;
    std::uint16_t auxiliary_count = 0;
    std::uint32_t file_name_offset = 0;
    std::uint32_t auxiliary_offset = 0;
    std::uint32_t next_offset = 0;
};

struct Elf64RawVersionRequirementAuxiliary
{
    std::uint32_t hash = 0;
    std::uint16_t flags = 0;
    std::uint16_t other = 0;
    std::uint32_t name_offset = 0;
    std::uint32_t next_offset = 0;
};

[[nodiscard]]
inline Result<Elf64RawVersionRequirement>
read_elf64_version_requirement(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    std::uint64_t address)
{
    constexpr std::uint64_t structure_size = 16;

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
        return make_error<Elf64RawVersionRequirement>(
            ErrorCode::out_of_bounds,
            "Version requirement offset exceeds host limits."
        );
    }

    ByteReader reader(image.bytes());

    auto seek_result =
        reader.seek(static_cast<std::size_t>(*offset_result));

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    auto version = reader.read_u16_le();
    auto auxiliary_count = reader.read_u16_le();
    auto file_name_offset = reader.read_u32_le();
    auto auxiliary_offset = reader.read_u32_le();
    auto next_offset = reader.read_u32_le();

    if (!version || !auxiliary_count ||
        !file_name_offset || !auxiliary_offset ||
        !next_offset) {

        return make_error<Elf64RawVersionRequirement>(
            ErrorCode::malformed_binary,
            "Incomplete ELF version requirement entry."
        );
    }

    return Elf64RawVersionRequirement{
        .version = *version,
        .auxiliary_count = *auxiliary_count,
        .file_name_offset = *file_name_offset,
        .auxiliary_offset = *auxiliary_offset,
        .next_offset = *next_offset
    };
}

[[nodiscard]]
inline Result<Elf64RawVersionRequirementAuxiliary>
read_elf64_version_requirement_auxiliary(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    std::uint64_t address)
{
    constexpr std::uint64_t structure_size = 16;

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
        return make_error<Elf64RawVersionRequirementAuxiliary>(
            ErrorCode::out_of_bounds,
            "Version requirement auxiliary offset exceeds host limits."
        );
    }

    ByteReader reader(image.bytes());

    auto seek_result =
        reader.seek(static_cast<std::size_t>(*offset_result));

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    auto hash = reader.read_u32_le();
    auto flags = reader.read_u16_le();
    auto other = reader.read_u16_le();
    auto name_offset = reader.read_u32_le();
    auto next_offset = reader.read_u32_le();

    if (!hash || !flags || !other ||
        !name_offset || !next_offset) {

        return make_error<Elf64RawVersionRequirementAuxiliary>(
            ErrorCode::malformed_binary,
            "Incomplete ELF version requirement auxiliary entry."
        );
    }

    return Elf64RawVersionRequirementAuxiliary{
        .hash = *hash,
        .flags = *flags,
        .other = *other,
        .name_offset = *name_offset,
        .next_offset = *next_offset
    };
}

} // namespace detail

[[nodiscard]]
inline Result<std::vector<Elf64VersionRequirement>>
parse_elf64_version_requirements(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    const Elf64DynamicStringTable& string_table,
    std::uint64_t virtual_address,
    std::uint64_t requirement_count)
{
    constexpr std::uint64_t requirement_entry_size = 16;
    constexpr std::uint64_t auxiliary_entry_size = 16;

    const std::uint64_t maximum =
        std::numeric_limits<std::uint64_t>::max();

    if (requirement_count >
        std::numeric_limits<std::size_t>::max()) {

        return make_error<std::vector<Elf64VersionRequirement>>(
            ErrorCode::out_of_bounds,
            "Version requirement count exceeds host limits."
        );
    }

    if (requirement_count >
        image.bytes().size() / requirement_entry_size) {

        return make_error<std::vector<Elf64VersionRequirement>>(
            ErrorCode::malformed_binary,
            "Version requirement count exceeds possible file bounds."
        );
    }

    std::vector<Elf64VersionRequirement> requirements;
    requirements.reserve(static_cast<std::size_t>(requirement_count));

    std::unordered_set<std::uint64_t> visited_requirements;

    std::uint64_t current_address = virtual_address;

    for (std::uint64_t index = 0;
         index < requirement_count;
         ++index) {

        if (!visited_requirements.insert(current_address).second) {
            return make_error<std::vector<Elf64VersionRequirement>>(
                ErrorCode::malformed_binary,
                "Cycle detected in ELF version requirement entries."
            );
        }

        auto raw_result =
            detail::read_elf64_version_requirement(
                image,
                program_headers,
                current_address
            );

        if (!raw_result) {
            return std::unexpected(raw_result.error());
        }

        const auto& raw = *raw_result;

        auto file_name_result =
            string_table.get_string(raw.file_name_offset);

        if (!file_name_result) {
            return std::unexpected(file_name_result.error());
        }

        Elf64VersionRequirement requirement{};

        requirement.version = raw.version;
        requirement.auxiliary_count = raw.auxiliary_count;
        requirement.file_name_offset = raw.file_name_offset;
        requirement.auxiliary_offset = raw.auxiliary_offset;
        requirement.next_offset = raw.next_offset;
        requirement.file_name = std::move(*file_name_result);

        if (raw.auxiliary_count != 0) {
            if (raw.auxiliary_offset == 0) {
                return make_error<std::vector<Elf64VersionRequirement>>(
                    ErrorCode::malformed_binary,
                    "Version requirement has auxiliaries but no auxiliary offset."
                );
            }

            if (raw.auxiliary_count >
                image.bytes().size() / auxiliary_entry_size) {

                return make_error<std::vector<Elf64VersionRequirement>>(
                    ErrorCode::malformed_binary,
                    "Version requirement auxiliary count exceeds file bounds."
                );
            }

            if (raw.auxiliary_offset > maximum - current_address) {
                return make_error<std::vector<Elf64VersionRequirement>>(
                    ErrorCode::out_of_bounds,
                    "Version requirement auxiliary address overflows."
                );
            }

            std::uint64_t auxiliary_address =
                current_address + raw.auxiliary_offset;

            std::unordered_set<std::uint64_t> visited_auxiliaries;

            requirement.auxiliaries.reserve(raw.auxiliary_count);

            for (std::uint64_t auxiliary_index = 0;
                 auxiliary_index < raw.auxiliary_count;
                 ++auxiliary_index) {

                if (!visited_auxiliaries.insert(auxiliary_address).second) {
                    return make_error<std::vector<Elf64VersionRequirement>>(
                        ErrorCode::malformed_binary,
                        "Cycle detected in version requirement auxiliaries."
                    );
                }

                auto auxiliary_result =
                    detail::read_elf64_version_requirement_auxiliary(
                        image,
                        program_headers,
                        auxiliary_address
                    );

                if (!auxiliary_result) {
                    return std::unexpected(auxiliary_result.error());
                }

                const auto& raw_auxiliary = *auxiliary_result;

                auto name_result =
                    string_table.get_string(raw_auxiliary.name_offset);

                if (!name_result) {
                    return std::unexpected(name_result.error());
                }

                requirement.auxiliaries.push_back({
                    .hash = raw_auxiliary.hash,
                    .flags = raw_auxiliary.flags,
                    .other = raw_auxiliary.other,
                    .name_offset = raw_auxiliary.name_offset,
                    .next_offset = raw_auxiliary.next_offset,
                    .name = std::move(*name_result)
                });

                const bool is_last_auxiliary =
                    auxiliary_index + 1 == raw.auxiliary_count;

                if (is_last_auxiliary) {
                    if (raw_auxiliary.next_offset != 0) {
                        return make_error<std::vector<Elf64VersionRequirement>>(
                            ErrorCode::malformed_binary,
                            "Final version requirement auxiliary has a nonzero next offset."
                        );
                    }
                } else {
                    if (raw_auxiliary.next_offset == 0) {
                        return make_error<std::vector<Elf64VersionRequirement>>(
                            ErrorCode::malformed_binary,
                            "Version requirement auxiliary chain ended prematurely."
                        );
                    }

                    if (raw_auxiliary.next_offset >
                        maximum - auxiliary_address) {

                        return make_error<std::vector<Elf64VersionRequirement>>(
                            ErrorCode::out_of_bounds,
                            "Version requirement auxiliary address overflows."
                        );
                    }

                    auxiliary_address += raw_auxiliary.next_offset;
                }
            }
        }

        requirements.push_back(std::move(requirement));

        const bool is_last_requirement =
            index + 1 == requirement_count;

        if (is_last_requirement) {
            if (raw.next_offset != 0) {
                return make_error<std::vector<Elf64VersionRequirement>>(
                    ErrorCode::malformed_binary,
                    "Final version requirement has a nonzero next offset."
                );
            }
        } else {
            if (raw.next_offset == 0) {
                return make_error<std::vector<Elf64VersionRequirement>>(
                    ErrorCode::malformed_binary,
                    "Version requirement chain ended prematurely."
                );
            }

            if (raw.next_offset > maximum - current_address) {
                return make_error<std::vector<Elf64VersionRequirement>>(
                    ErrorCode::out_of_bounds,
                    "Version requirement address overflows."
                );
            }

            current_address += raw.next_offset;
        }
    }

    return requirements;
}

} // namespace e3fc::formats::elf
