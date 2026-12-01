// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_symbol_table_analyzer.hpp"
#include "e3fc/formats/elf/elf_symbol_name_resolver.hpp"
#include "e3fc/formats/elf/elf_symbol_info_builder.hpp"

namespace e3fc::formats::elf {

[[nodiscard]]
inline Result<std::vector<Elf64SymbolInfo>>
analyze_elf64_symbol_table_info(
    const e3fc::binary::BinaryImage& image,
    const std::vector<Elf64SectionHeader>& sections,
    std::size_t symbol_table_section_index)
{
    if (symbol_table_section_index >= sections.size()) {
        return make_error<std::vector<Elf64SymbolInfo>>(
            ErrorCode::out_of_bounds,
            "Symbol table section index is out of bounds");
    }

    auto analyzed_symbols = analyze_elf64_symbol_table(
        image, sections, symbol_table_section_index);

    if (!analyzed_symbols) {
        return std::unexpected(analyzed_symbols.error());
    }

    std::vector<Elf64Symbol> symbols;
    std::vector<std::uint32_t> resolved_indices;

    symbols.reserve(analyzed_symbols->size());
    resolved_indices.reserve(analyzed_symbols->size());

    for (const auto& entry : *analyzed_symbols) {
        symbols.push_back(entry.symbol);
        resolved_indices.push_back(entry.resolved_section_index);
    }

    auto named_symbols = resolve_elf64_symbol_names(
        image,
        sections[symbol_table_section_index],
        sections,
        symbols);

    if (!named_symbols) {
        return std::unexpected(named_symbols.error());
    }

    return build_elf64_symbol_info(
        *named_symbols,
        resolved_indices);
}

} // namespace e3fc::formats::elf