// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>

#include "e3fc/formats/elf/elf_symbol.hpp"

namespace e3fc::formats::elf {

enum class ElfSymbolSectionIndexType {
    undefined,
    absolute,
    common,
    extended,
    ordinary,
    reserved
};

struct ElfSymbolSectionIndex {
    ElfSymbolSectionIndexType type =
        ElfSymbolSectionIndexType::undefined;

    std::uint16_t raw_value = 0;
};

[[nodiscard]]
constexpr ElfSymbolSectionIndex decode_elf64_symbol_section_index(
    const Elf64Symbol& symbol) noexcept
{
    const std::uint16_t index = symbol.section_index;

    ElfSymbolSectionIndex result{};
    result.raw_value = index;

    if (index == 0x0000) {
        result.type = ElfSymbolSectionIndexType::undefined;
    }
    else if (index == 0xFFF1) {
        result.type = ElfSymbolSectionIndexType::absolute;
    }
    else if (index == 0xFFF2) {
        result.type = ElfSymbolSectionIndexType::common;
    }
    else if (index == 0xFFFF) {
        result.type = ElfSymbolSectionIndexType::extended;
    }
    else if (index < 0xFF00) {
        result.type = ElfSymbolSectionIndexType::ordinary;
    }
    else {
        result.type = ElfSymbolSectionIndexType::reserved;
    }

    return result;
}

} // namespace e3fc::formats::elf
