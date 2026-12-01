// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>

#include "e3fc/formats/elf/elf_symbol.hpp"

namespace e3fc::formats::elf {

enum class ElfSymbolVisibility : std::uint8_t {
    default_visibility = 0,
    internal = 1,
    hidden = 2,
    protected_visibility = 3
};

[[nodiscard]]
constexpr ElfSymbolVisibility decode_elf64_symbol_visibility(
    const Elf64Symbol& symbol) noexcept
{
    const auto visibility =
        static_cast<std::uint8_t>(symbol.other & 0x03);

    return static_cast<ElfSymbolVisibility>(visibility);
}

} // namespace e3fc::formats::elf
