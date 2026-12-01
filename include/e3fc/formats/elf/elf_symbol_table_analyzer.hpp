// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <utility>

#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_extended_symbol_index_parser.hpp"
#include "e3fc/formats/elf/elf_symbol.hpp"
#include "e3fc/formats/elf/elf_symbol_parser.hpp"
#include "e3fc/formats/elf/elf_symbol_section_index_resolver.hpp"
#include "e3fc/formats/elf/elf_symbol_section_validator.hpp"

namespace e3fc::formats::elf {

struct Elf64ResolvedSymbol {
    Elf64Symbol symbol;
    std::uint32_t resolved_section_index;
};

[[nodiscard]]
inline Result<std::vector<Elf64ResolvedSymbol>>
analyze_elf64_symbol_table(
    const e3fc::binary::BinaryImage& image,
    const std::vector<Elf64SectionHeader>& sections,
    std::size_t symbol_table_section_index)
{
    if (symbol_table_section_index >= sections.size()) {
        return make_error<std::vector<Elf64ResolvedSymbol>>(
            ErrorCode::out_of_bounds,
            "Symbol table section index is out of bounds");
    }

    const auto& symbol_section = sections[symbol_table_section_index];

    if (symbol_section.type != 2 && symbol_section.type != 11) {
        return make_error<std::vector<Elf64ResolvedSymbol>>(
            ErrorCode::malformed_binary,
            "Section is not an ELF symbol table");
    }

    auto parsed_symbols = parse_elf64_symbols(image, symbol_section);

    if (!parsed_symbols) {
        return std::unexpected(parsed_symbols.error());
    }

    const Elf64SectionHeader* extended_index_section = nullptr;

    for (const auto& section : sections) {
        if (section.type != SHT_SYMTAB_SHNDX ||
            section.link != symbol_table_section_index) {
            continue;
        }

        if (extended_index_section != nullptr) {
            return make_error<std::vector<Elf64ResolvedSymbol>>(
                ErrorCode::malformed_binary,
                "Multiple extended index tables reference this symbol table");
        }

        extended_index_section = &section;
    }

    std::vector<std::uint32_t> extended_indices;

    if (extended_index_section != nullptr) {
        auto parsed_indices = parse_elf64_extended_symbol_indices(
            image,
            *extended_index_section,
            parsed_symbols->size());

        if (!parsed_indices) {
            return std::unexpected(parsed_indices.error());
        }

        extended_indices = std::move(*parsed_indices);
    }

    auto resolved_indices = resolve_elf64_symbol_section_indices(
        *parsed_symbols,
        extended_indices);

    if (!resolved_indices) {
        return std::unexpected(resolved_indices.error());
    }

    auto validation = validate_elf64_symbol_section_indices(
        *parsed_symbols,
        *resolved_indices,
        sections.size());

    if (!validation) {
        return std::unexpected(validation.error());
    }

    std::vector<Elf64ResolvedSymbol> result;
    result.reserve(parsed_symbols->size());

    for (std::size_t i = 0; i < parsed_symbols->size(); ++i) {
        result.push_back({
            .symbol = (*parsed_symbols)[i],
            .resolved_section_index = (*resolved_indices)[i]
        });
    }

    return result;
}

} // namespace e3fc::formats::elf