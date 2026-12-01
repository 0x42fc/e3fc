// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.
#pragma once

#include <cstdint>
#include <string>

#include "e3fc/formats/elf/elf_symbol.hpp"
#include "e3fc/formats/elf/elf_symbol_attributes.hpp"

namespace e3fc::formats::elf {

struct Elf64SymbolInfo {
    Elf64Symbol symbol;
    std::string name;
    Elf64SymbolAttributes attributes;
    std::uint32_t resolved_section_index = 0;
};

} // namespace e3fc::formats::elf