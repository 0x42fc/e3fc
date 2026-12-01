// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <utility>

#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_symbol_info.hpp"
#include "e3fc/formats/elf/elf_symbol_name_resolver.hpp"
#include "e3fc/formats/elf/elf_symbol_attributes.hpp"

namespace e3fc::formats::elf {

[[nodiscard]]
inline Result<std::vector<Elf64SymbolInfo>>
build_elf64_symbol_info(
    const std::vector<Elf64NamedSymbol>& named_symbols,
    const std::vector<std::uint32_t>& resolved_indices)
{
    if (named_symbols.size() != resolved_indices.size()) {
        return make_error<std::vector<Elf64SymbolInfo>>(
            ErrorCode::malformed_binary,
            "Named symbol and resolved index counts do not match");
    }

    std::vector<Elf64SymbolInfo> result;
    result.reserve(named_symbols.size());

    for (std::size_t i = 0; i < named_symbols.size(); ++i) {
        const auto& named_symbol = named_symbols[i];

        Elf64SymbolInfo info{
            .symbol = named_symbol.symbol,
            .name = named_symbol.name,
            .attributes = decode_elf64_symbol_attributes(named_symbol.symbol),
            .resolved_section_index = resolved_indices[i]
        };

        result.push_back(std::move(info));
    }

    return result;
}

} // namespace e3fc::formats::elf