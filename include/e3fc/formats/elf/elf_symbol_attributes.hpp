// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>

#include "e3fc/formats/elf/elf_symbol.hpp"

namespace e3fc::formats::elf {

enum class ElfSymbolBinding : std::uint8_t {
    local = 0,
    global = 1,
    weak = 2,
    gnu_unique = 10,
    unknown = 255
};

enum class ElfSymbolType : std::uint8_t {
    no_type = 0,
    object = 1,
    function = 2,
    section = 3,
    file = 4,
    common = 5,
    tls = 6,
    gnu_ifunc = 10,
    unknown = 255
};

enum class ElfSymbolVisibility : std::uint8_t {
    default_visibility = 0,
    internal = 1,
    hidden = 2,
    protected_visibility = 3
};

struct Elf64SymbolAttributes {
    std::uint8_t raw_binding = 0;
    std::uint8_t raw_type = 0;
    std::uint8_t raw_visibility = 0;

    ElfSymbolBinding binding = ElfSymbolBinding::unknown;
    ElfSymbolType type = ElfSymbolType::unknown;
    ElfSymbolVisibility visibility =
        ElfSymbolVisibility::default_visibility;
};

[[nodiscard]]
constexpr Elf64SymbolAttributes decode_elf64_symbol_attributes(
    const Elf64Symbol& symbol) noexcept
{
    Elf64SymbolAttributes attributes{};

    attributes.raw_binding =
        static_cast<std::uint8_t>(symbol.info >> 4);

    attributes.raw_type =
        static_cast<std::uint8_t>(symbol.info & 0x0F);

    attributes.raw_visibility =
        static_cast<std::uint8_t>(symbol.other & 0x03);

    switch (attributes.raw_binding) {
        case 0:
            attributes.binding = ElfSymbolBinding::local;
            break;
        case 1:
            attributes.binding = ElfSymbolBinding::global;
            break;
        case 2:
            attributes.binding = ElfSymbolBinding::weak;
            break;
        case 10:
            attributes.binding = ElfSymbolBinding::gnu_unique;
            break;
        default:
            attributes.binding = ElfSymbolBinding::unknown;
            break;
    }

    switch (attributes.raw_type) {
        case 0:
            attributes.type = ElfSymbolType::no_type;
            break;
        case 1:
            attributes.type = ElfSymbolType::object;
            break;
        case 2:
            attributes.type = ElfSymbolType::function;
            break;
        case 3:
            attributes.type = ElfSymbolType::section;
            break;
        case 4:
            attributes.type = ElfSymbolType::file;
            break;
        case 5:
            attributes.type = ElfSymbolType::common;
            break;
        case 6:
            attributes.type = ElfSymbolType::tls;
            break;
        case 10:
            attributes.type = ElfSymbolType::gnu_ifunc;
            break;
        default:
            attributes.type = ElfSymbolType::unknown;
            break;
    }

    attributes.visibility =
        static_cast<ElfSymbolVisibility>(attributes.raw_visibility);

    return attributes;
}

} // namespace e3fc::formats::elf
