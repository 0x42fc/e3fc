// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>
#include <vector>

#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_symbol.hpp"

namespace e3fc::formats::elf {

inline constexpr std::uint16_t ELF_SHN_XINDEX = 0xFFFF;

[[nodiscard]]
inline Result<std::vector<std::uint32_t>>
resolve_elf64_symbol_section_indices(
    const std::vector<Elf64Symbol>& symbols,
    const std::vector<std::uint32_t>& extended_indices)
{
    bool requires_extended_indices = false;

    for (const auto& symbol : symbols) {
        if (symbol.section_index == ELF_SHN_XINDEX) {
            requires_extended_indices = true;
            break;
        }
    }

    if (requires_extended_indices &&
        extended_indices.size() != symbols.size()) {
        return make_error<std::vector<std::uint32_t>>(
            ErrorCode::malformed_binary,
            "Extended symbol index count does not match symbol count");
    }

    if (!extended_indices.empty() &&
        extended_indices.size() != symbols.size()) {
        return make_error<std::vector<std::uint32_t>>(
            ErrorCode::malformed_binary,
            "Extended symbol index count does not match symbol count");
    }

    std::vector<std::uint32_t> resolved_indices;
    resolved_indices.reserve(symbols.size());

    for (std::size_t i = 0; i < symbols.size(); ++i) {
        const auto raw_index = symbols[i].section_index;

        if (raw_index == ELF_SHN_XINDEX) {
            resolved_indices.push_back(extended_indices[i]);
        } else {
            resolved_indices.push_back(raw_index);
        }
    }

    return resolved_indices;
}

} // namespace e3fc::formats::elf