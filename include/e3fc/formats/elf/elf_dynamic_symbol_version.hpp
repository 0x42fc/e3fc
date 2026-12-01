// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace e3fc::formats::elf
{

inline constexpr std::uint16_t elf64_version_hidden_mask = 0x8000;
inline constexpr std::uint16_t elf64_version_index_mask = 0x7FFF;

inline constexpr std::uint16_t elf64_version_local = 0;
inline constexpr std::uint16_t elf64_version_global = 1;

// One entry in the .gnu.version table.
// There is one entry for each dynamic symbol.
struct Elf64SymbolVersion
{
    std::uint16_t raw_value = 0;

    [[nodiscard]]
    constexpr std::uint16_t index() const noexcept
    {
        return raw_value & elf64_version_index_mask;
    }

    [[nodiscard]]
    constexpr bool is_hidden() const noexcept
    {
        return (raw_value & elf64_version_hidden_mask) != 0;
    }
};

// One auxiliary record describing a required symbol version.
struct Elf64VersionRequirementAuxiliary
{
    std::uint32_t hash = 0;
    std::uint16_t flags = 0;
    std::uint16_t other = 0;
    std::uint32_t name_offset = 0;
    std::uint32_t next_offset = 0;

    std::string name;
};

// One entry in the version requirement table (.gnu.version_r).
struct Elf64VersionRequirement
{
    std::uint16_t version = 0;
    std::uint16_t auxiliary_count = 0;
    std::uint32_t file_name_offset = 0;
    std::uint32_t auxiliary_offset = 0;
    std::uint32_t next_offset = 0;

    std::string file_name;
    std::vector<Elf64VersionRequirementAuxiliary> auxiliaries;
};

// One auxiliary record describing a defined symbol version.
struct Elf64VersionDefinitionAuxiliary
{
    std::uint32_t name_offset = 0;
    std::uint32_t next_offset = 0;

    std::string name;
};

// One entry in the version definition table (.gnu.version_d).
struct Elf64VersionDefinition
{
    std::uint16_t version = 0;
    std::uint16_t flags = 0;
    std::uint16_t index = 0;
    std::uint16_t auxiliary_count = 0;
    std::uint32_t hash = 0;
    std::uint32_t auxiliary_offset = 0;
    std::uint32_t next_offset = 0;

    std::vector<Elf64VersionDefinitionAuxiliary> auxiliaries;
};

// Collected dynamic symbol version information.
struct Elf64DynamicSymbolVersionInfo
{
    std::vector<Elf64SymbolVersion> symbol_versions;

    std::vector<Elf64VersionRequirement> requirements;

    std::vector<Elf64VersionDefinition> definitions;
};

} // namespace e3fc::formats::elf