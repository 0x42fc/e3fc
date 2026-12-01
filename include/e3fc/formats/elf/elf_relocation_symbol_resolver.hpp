// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_dynamic_relocation.hpp"
#include "e3fc/formats/elf/elf_dynamic_relocation_parser.hpp"
#include "e3fc/formats/elf/elf_dynamic_symbol_table_analyzer.hpp"
#include "e3fc/formats/elf/elf_relocation_analyzer.hpp"

namespace e3fc::formats::elf {

enum class Elf64RelocationSymbolStatus : std::uint8_t {
    not_required,
    resolved,
    symbol_table_unavailable
};

struct Elf64ResolvedRelocation {
    std::uint64_t offset = 0;
    std::uint64_t raw_info = 0;

    std::uint32_t symbol_index = 0;
    std::uint32_t relocation_type = 0;

    std::optional<std::int64_t> addend;

    Elf64RelocationSymbolStatus symbol_status =
        Elf64RelocationSymbolStatus::not_required;

    std::optional<Elf64DynamicSymbol> symbol;

    // Available when the machine architecture is x86-64.
    std::optional<Elf64X86_64RelocationAnalysis>
        x86_64_analysis;
};

struct Elf64ResolvedDynamicRelocations {
    std::optional<std::vector<Elf64ResolvedRelocation>> rel;
    std::optional<std::vector<Elf64ResolvedRelocation>> rela;

    std::optional<std::vector<Elf64ResolvedRelocation>> plt_rel;
    std::optional<std::vector<Elf64ResolvedRelocation>> plt_rela;
};

namespace detail {

[[nodiscard]]
inline Result<Elf64ResolvedRelocation>
resolve_elf64_relocation_symbol(
    std::uint64_t offset,
    std::uint64_t raw_info,
    std::optional<std::int64_t> addend,
    const std::vector<Elf64DynamicSymbol>* symbols,
    std::uint16_t machine)
{
    constexpr std::uint16_t em_x86_64 = 62;

    const auto decoded =
        decode_elf64_relocation_info(raw_info);

    Elf64ResolvedRelocation result{};

    result.offset = offset;
    result.raw_info = raw_info;
    result.symbol_index = decoded.symbol_index;
    result.relocation_type = decoded.type;
    result.addend = addend;

    // A zero symbol index means this relocation does not
    // reference a dynamic symbol.
    if (decoded.symbol_index == 0) {
        result.symbol_status =
            Elf64RelocationSymbolStatus::not_required;
    }
    else if (symbols == nullptr) {
        // Preserve the reference if the dynamic symbol table
        // could not be discovered.
        result.symbol_status =
            Elf64RelocationSymbolStatus::symbol_table_unavailable;
    }
    else {
        if (decoded.symbol_index >= symbols->size()) {
            return make_error<Elf64ResolvedRelocation>(
                ErrorCode::out_of_bounds,
                "Relocation references a nonexistent dynamic symbol."
            );
        }

        const auto& symbol = (*symbols)[decoded.symbol_index];

        if (symbol.index != decoded.symbol_index) {
            return make_error<Elf64ResolvedRelocation>(
                ErrorCode::malformed_binary,
                "Dynamic symbol index does not match its table position."
            );
        }

        result.symbol = symbol;

        result.symbol_status =
            Elf64RelocationSymbolStatus::resolved;
    }

    // Decode architecture-specific relocation semantics.
    if (machine == em_x86_64) {
        if (addend) {
            const Elf64RelocationAddend relocation{
                .offset = offset,
                .info = raw_info,
                .addend = *addend
            };

            result.x86_64_analysis =
                analyze_elf64_x86_64_relocation(relocation);
        }
        else {
            const Elf64Relocation relocation{
                .offset = offset,
                .info = raw_info
            };

            result.x86_64_analysis =
                analyze_elf64_x86_64_relocation(relocation);
        }
    }

    return result;
}

[[nodiscard]]
inline Result<std::vector<Elf64ResolvedRelocation>>
resolve_elf64_rel_symbols(
    const std::vector<Elf64Relocation>& relocations,
    const std::vector<Elf64DynamicSymbol>* symbols,
    std::uint16_t machine)
{
    std::vector<Elf64ResolvedRelocation> result;
    result.reserve(relocations.size());

    for (const auto& relocation : relocations) {
        auto resolved =
            resolve_elf64_relocation_symbol(
                relocation.offset,
                relocation.info,
                std::nullopt,
                symbols,
                machine
            );

        if (!resolved) {
            return std::unexpected(resolved.error());
        }

        result.push_back(std::move(*resolved));
    }

    return result;
}

[[nodiscard]]
inline Result<std::vector<Elf64ResolvedRelocation>>
resolve_elf64_rela_symbols(
    const std::vector<Elf64RelocationAddend>& relocations,
    const std::vector<Elf64DynamicSymbol>* symbols,
    std::uint16_t machine)
{
    std::vector<Elf64ResolvedRelocation> result;
    result.reserve(relocations.size());

    for (const auto& relocation : relocations) {
        auto resolved =
            resolve_elf64_relocation_symbol(
                relocation.offset,
                relocation.info,
                relocation.addend,
                symbols,
                machine
            );

        if (!resolved) {
            return std::unexpected(resolved.error());
        }

        result.push_back(std::move(*resolved));
    }

    return result;
}

} // namespace detail

[[nodiscard]]
inline Result<Elf64ResolvedDynamicRelocations>
resolve_elf64_dynamic_relocation_symbols(
    const Elf64DynamicRelocations& relocations,
    const std::optional<Elf64DynamicSymbolTable>& symbol_table,
    std::uint16_t machine)
{
    Elf64ResolvedDynamicRelocations result{};

    const std::vector<Elf64DynamicSymbol>* symbols =
        symbol_table
            ? &symbol_table->symbols
            : nullptr;

    if (relocations.rel) {
        auto resolved =
            detail::resolve_elf64_rel_symbols(
                *relocations.rel,
                symbols,
                machine
            );

        if (!resolved) {
            return std::unexpected(resolved.error());
        }

        result.rel = std::move(*resolved);
    }

    if (relocations.rela) {
        auto resolved =
            detail::resolve_elf64_rela_symbols(
                *relocations.rela,
                symbols,
                machine
            );

        if (!resolved) {
            return std::unexpected(resolved.error());
        }

        result.rela = std::move(*resolved);
    }

    if (relocations.plt_rel) {
        auto resolved =
            detail::resolve_elf64_rel_symbols(
                *relocations.plt_rel,
                symbols,
                machine
            );

        if (!resolved) {
            return std::unexpected(resolved.error());
        }

        result.plt_rel = std::move(*resolved);
    }

    if (relocations.plt_rela) {
        auto resolved =
            detail::resolve_elf64_rela_symbols(
                *relocations.plt_rela,
                symbols,
                machine
            );

        if (!resolved) {
            return std::unexpected(resolved.error());
        }

        result.plt_rela = std::move(*resolved);
    }

    return result;
}

} // namespace e3fc::formats::elf
