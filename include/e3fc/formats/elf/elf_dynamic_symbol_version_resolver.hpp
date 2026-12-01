// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_dynamic_symbol_table_analyzer.hpp"
#include "e3fc/formats/elf/elf_dynamic_symbol_version.hpp"

namespace e3fc::formats::elf
{

enum class Elf64DynamicSymbolVersionStatus : std::uint8_t
{
    local,
    global,
    requirement,
    definition,
    unresolved
};

struct Elf64ResolvedDynamicSymbolVersion
{
    std::uint32_t symbol_index = 0;

    std::uint16_t version_index = 0;
    bool hidden = false;

    Elf64DynamicSymbolVersionStatus status =
        Elf64DynamicSymbolVersionStatus::unresolved;

    std::optional<std::string> version_name;
    std::optional<std::string> library_name;

    std::optional<std::uint32_t> hash;
    std::optional<std::uint16_t> flags;
};

namespace detail
{

struct Elf64VersionIndexEntry
{
    Elf64DynamicSymbolVersionStatus status =
        Elf64DynamicSymbolVersionStatus::unresolved;

    std::string version_name;

    std::optional<std::string> library_name;

    std::uint32_t hash = 0;
    std::uint16_t flags = 0;
};

} // namespace detail

[[nodiscard]]
inline Result<std::vector<Elf64ResolvedDynamicSymbolVersion>>
resolve_elf64_dynamic_symbol_versions(
    const Elf64DynamicSymbolTable& symbol_table,
    const Elf64DynamicSymbolVersionInfo& version_info)
{
    using VersionIndexMap =
        std::unordered_map<std::uint16_t, detail::Elf64VersionIndexEntry>;

    VersionIndexMap version_indices;

    // 1. Build the version-index map from imported requirements.

    for (const auto& requirement : version_info.requirements) {

        for (const auto& auxiliary : requirement.auxiliaries) {

            // VNA_OTHER contains the version index.
            const std::uint16_t version_index =
                auxiliary.other & elf64_version_index_mask;

            if (version_index < 2) {
                return make_error<
                    std::vector<Elf64ResolvedDynamicSymbolVersion>>(
                    ErrorCode::malformed_binary,
                    "Version requirement uses a reserved version index."
                );
            }

            detail::Elf64VersionIndexEntry entry{};

            entry.status =
                Elf64DynamicSymbolVersionStatus::requirement;

            entry.version_name = auxiliary.name;
            entry.library_name = requirement.file_name;
            entry.hash = auxiliary.hash;
            entry.flags = auxiliary.flags;

            const auto [iterator, inserted] =
                version_indices.emplace(
                    version_index,
                    std::move(entry)
                );

            if (!inserted) {
                return make_error<
                    std::vector<Elf64ResolvedDynamicSymbolVersion>>(
                    ErrorCode::malformed_binary,
                    "Duplicate ELF version requirement index."
                );
            }
        }
    }

    // 2. Add version definitions from the binary itself.

    for (const auto& definition : version_info.definitions) {

        const std::uint16_t version_index =
            definition.index & elf64_version_index_mask;

        // Index zero is local. Index one is the global/base index.
        // They are reserved and do not identify named symbol versions.
        if (version_index < 2) {
            continue;
        }

        if (definition.auxiliaries.empty()) {
            return make_error<
                std::vector<Elf64ResolvedDynamicSymbolVersion>>(
                ErrorCode::malformed_binary,
                "Version definition has no auxiliary version name."
            );
        }

        detail::Elf64VersionIndexEntry entry{};

        entry.status =
            Elf64DynamicSymbolVersionStatus::definition;

        // The first Verdaux record contains the version name.
        entry.version_name = definition.auxiliaries.front().name;
        entry.hash = definition.hash;
        entry.flags = definition.flags;

        const auto [iterator, inserted] =
            version_indices.emplace(
                version_index,
                std::move(entry)
            );

        if (!inserted) {
            return make_error<
                std::vector<Elf64ResolvedDynamicSymbolVersion>>(
                ErrorCode::malformed_binary,
                "Duplicate ELF version definition index."
            );
        }
    }

    // 3. Validate the symbol-version table size.

    if (version_info.symbol_versions.size() !=
        symbol_table.symbols.size()) {

        return make_error<
            std::vector<Elf64ResolvedDynamicSymbolVersion>>(
            ErrorCode::malformed_binary,
            "Symbol-version count does not match dynamic symbol count."
        );
    }

    // 4. Resolve each dynamic symbol's version index.

    std::vector<Elf64ResolvedDynamicSymbolVersion> resolved;

    resolved.reserve(symbol_table.symbols.size());

    for (std::size_t position = 0;
         position < symbol_table.symbols.size();
         ++position) {

        const auto& symbol =
            symbol_table.symbols[position];

        const auto& symbol_version =
            version_info.symbol_versions[position];

        if (symbol.index != position) {
            return make_error<
                std::vector<Elf64ResolvedDynamicSymbolVersion>>(
                ErrorCode::malformed_binary,
                "Dynamic symbol indices do not match their table positions."
            );
        }

        Elf64ResolvedDynamicSymbolVersion result{};

        result.symbol_index = symbol.index;
        result.version_index = symbol_version.index();
        result.hidden = symbol_version.is_hidden();

        // Version index zero represents a local symbol.
        if (result.version_index == elf64_version_local) {
            result.status =
                Elf64DynamicSymbolVersionStatus::local;

            resolved.push_back(std::move(result));
            continue;
        }

        // Version index one represents the global version.
        if (result.version_index == elf64_version_global) {
            result.status =
                Elf64DynamicSymbolVersionStatus::global;

            resolved.push_back(std::move(result));
            continue;
        }

        // Look up imported or exported version information.
        const auto iterator =
            version_indices.find(result.version_index);

        if (iterator == version_indices.end()) {
            result.status =
                Elf64DynamicSymbolVersionStatus::unresolved;

            resolved.push_back(std::move(result));
            continue;
        }

        const auto& version_entry = iterator->second;

        result.status = version_entry.status;
        result.version_name = version_entry.version_name;
        result.library_name = version_entry.library_name;
        result.hash = version_entry.hash;
        result.flags = version_entry.flags;

        resolved.push_back(std::move(result));
    }

    return resolved;
}

} // namespace e3fc::formats::elf
