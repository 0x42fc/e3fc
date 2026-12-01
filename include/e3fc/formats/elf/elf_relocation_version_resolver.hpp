// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_relocation_symbol_resolver.hpp"
#include "e3fc/formats/elf/elf_dynamic_symbol_version_resolver.hpp"

namespace e3fc::formats::elf
{

struct Elf64VersionedRelocation
{
    Elf64ResolvedRelocation relocation;

    // Present when the relocation references a symbol
    // with available version information.
    std::optional<Elf64ResolvedDynamicSymbolVersion>
        symbol_version;
};

struct Elf64VersionedDynamicRelocations
{
    std::optional<std::vector<Elf64VersionedRelocation>> rel;
    std::optional<std::vector<Elf64VersionedRelocation>> rela;

    std::optional<std::vector<Elf64VersionedRelocation>> plt_rel;
    std::optional<std::vector<Elf64VersionedRelocation>> plt_rela;
};

[[nodiscard]]
inline Result<Elf64VersionedDynamicRelocations>
resolve_elf64_relocation_versions(
    const Elf64ResolvedDynamicRelocations& relocations,
    const std::optional<
        std::vector<Elf64ResolvedDynamicSymbolVersion>>& symbol_versions)
{
    auto resolve_table =
        [&](const std::optional<
                std::vector<Elf64ResolvedRelocation>>& source)
            -> Result<std::optional<
                std::vector<Elf64VersionedRelocation>>> {

        if (!source) {
            return std::optional<
                std::vector<Elf64VersionedRelocation>>{};
        }

        std::vector<Elf64VersionedRelocation> resolved;

        resolved.reserve(source->size());

        for (const auto& relocation : *source) {

            Elf64VersionedRelocation versioned{};

            versioned.relocation = relocation;

            // Symbol index zero does not identify an imported
            // or exported symbol requiring version association.
            if (relocation.symbol_index != 0 && symbol_versions) {

                const std::uint32_t symbol_index =
                    relocation.symbol_index;

                if (symbol_index >= symbol_versions->size()) {
                    return make_error<
                        std::optional<
                            std::vector<Elf64VersionedRelocation>>>(
                        ErrorCode::malformed_binary,
                        "Relocation references an unavailable symbol version."
                    );
                }

                const auto& symbol_version =
                    (*symbol_versions)[symbol_index];

                if (symbol_version.symbol_index != symbol_index) {
                    return make_error<
                        std::optional<
                            std::vector<Elf64VersionedRelocation>>>(
                        ErrorCode::malformed_binary,
                        "Symbol-version index does not match its table position."
                    );
                }

                versioned.symbol_version = symbol_version;
            }

            resolved.push_back(std::move(versioned));
        }

        return std::optional<
            std::vector<Elf64VersionedRelocation>>{
                std::move(resolved)
            };
    };

    Elf64VersionedDynamicRelocations result{};

    auto rel_result = resolve_table(relocations.rel);

    if (!rel_result) {
        return std::unexpected(rel_result.error());
    }

    result.rel = std::move(*rel_result);

    auto rela_result = resolve_table(relocations.rela);

    if (!rela_result) {
        return std::unexpected(rela_result.error());
    }

    result.rela = std::move(*rela_result);

    auto plt_rel_result = resolve_table(relocations.plt_rel);

    if (!plt_rel_result) {
        return std::unexpected(plt_rel_result.error());
    }

    result.plt_rel = std::move(*plt_rel_result);

    auto plt_rela_result = resolve_table(relocations.plt_rela);

    if (!plt_rela_result) {
        return std::unexpected(plt_rela_result.error());
    }

    result.plt_rela = std::move(*plt_rela_result);

    return result;
}

} // namespace e3fc::formats::elf
