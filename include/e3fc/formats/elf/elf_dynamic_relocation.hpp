// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>

namespace e3fc::formats::elf {

// ELF64 REL relocation entry.
struct Elf64Relocation {
    // Virtual address of the location to modify.
    std::uint64_t offset = 0;

    // Encoded symbol index and relocation type.
    std::uint64_t info = 0;
};

// ELF64 RELA relocation entry.
struct Elf64RelocationAddend {
    // Virtual address of the location to modify.
    std::uint64_t offset = 0;

    // Encoded symbol index and relocation type.
    std::uint64_t info = 0;

    // Explicit signed relocation addend.
    std::int64_t addend = 0;
};

// Decoded components of r_info.
struct Elf64RelocationInfo {
    std::uint32_t symbol_index = 0;
    std::uint32_t type = 0;
};

// Decode the ELF64 r_info field.
//
// Upper 32 bits: symbol table index.
// Lower 32 bits: relocation type.
[[nodiscard]]
constexpr Elf64RelocationInfo decode_elf64_relocation_info(
    std::uint64_t info) noexcept
{
    return {
        .symbol_index = static_cast<std::uint32_t>(info >> 32),
        .type = static_cast<std::uint32_t>(info)
    };
}

static_assert(sizeof(Elf64Relocation) == 16);
static_assert(sizeof(Elf64RelocationAddend) == 24);

static_assert(offsetof(Elf64Relocation, info) == 8);
static_assert(offsetof(Elf64RelocationAddend, addend) == 16);

} // namespace e3fc::formats::elf
