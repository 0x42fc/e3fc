// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_symbol_info.hpp"
#include "e3fc/formats/elf/elf_symbol_table_info_analyzer.hpp"

namespace e3fc::formats::elf {

struct Elf64SymbolTableInfo {
    std::size_t section_index = 0;
    std::vector<Elf64SymbolInfo> symbols;
};

[[nodiscard]]
inline Result<std::vector<Elf64SymbolTableInfo>>
inspect_elf64_symbol_tables(
    const e3fc::binary::BinaryImage& image,
    const std::vector<Elf64SectionHeader>& sections)
{
    std::vector<Elf64SymbolTableInfo> result;

    for (std::size_t i = 0; i < sections.size(); ++i) {
        const auto type = sections[i].type;

        if (type != 2 && type != 11) {
            continue;
        }

        auto analyzed = analyze_elf64_symbol_table_info(
            image, sections, i);

        if (!analyzed) {
            return std::unexpected(analyzed.error());
        }

        result.push_back({
            .section_index = i,
            .symbols = std::move(*analyzed)
        });
    }

    return result;
}

} // namespace e3fc::formats::elf