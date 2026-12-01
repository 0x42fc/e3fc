// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_symbol.hpp"
#include "e3fc/formats/elf/elf_symbol_section_index_resolver.hpp"

namespace e3fc::formats::elf {

inline constexpr std::uint16_t ELF_SHN_UNDEF = 0x0000;
inline constexpr std::uint16_t ELF_SHN_LORESERVE = 0xFF00;

[[nodiscard]]
inline Result<void> validate_elf64_symbol_section_indices(
    const std::vector<Elf64Symbol>& symbols,
    const std::vector<std::uint32_t>& resolved_indices,
    std::size_t section_count)
{
    if (symbols.size() != resolved_indices.size()) {
        return std::unexpected(e3fc::Error{
            .code = e3fc::ErrorCode::malformed_binary,
            .message = "Symbol and resolved index counts do not match"
        });
    }

    for (std::size_t i = 0; i < symbols.size(); ++i) {
        const std::uint16_t raw_index = symbols[i].section_index;
        const std::uint32_t resolved_index = resolved_indices[i];

        if (raw_index == ELF_SHN_UNDEF) {
            continue;
        }

        if (raw_index == ELF_SHN_XINDEX) {
            if (resolved_index >= section_count) {
                return std::unexpected(e3fc::Error{
                    .code = e3fc::ErrorCode::malformed_binary,
                    .message = "Extended symbol section index is out of bounds"
                });
            }

            continue;
        }

        if (raw_index >= ELF_SHN_LORESERVE) {
            continue;
        }

        if (resolved_index >= section_count) {
            return std::unexpected(e3fc::Error{
                .code = e3fc::ErrorCode::malformed_binary,
                .message = "Symbol references a nonexistent section"
            });
        }
    }

    return {};
}

} // namespace e3fc::formats::elf