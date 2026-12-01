// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/byte_reader.hpp"
#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_section_header.hpp"
#include "e3fc/formats/elf/elf_symbol.hpp"

namespace e3fc::formats::elf {

[[nodiscard]]
Result<std::vector<Elf64Symbol>> parse_elf64_symbols(
    const binary::BinaryImage& image,
    const Elf64SectionHeader& section)
{
    constexpr std::uint32_t SHT_SYMTAB = 2;
    constexpr std::uint32_t SHT_DYNSYM = 11;
    constexpr std::uint64_t ELF64_SYMBOL_SIZE = 24;

    // 1. Check the section type.
    if (section.type != SHT_SYMTAB &&
        section.type != SHT_DYNSYM) {
        return make_error<std::vector<Elf64Symbol>>(
            ErrorCode::invalid_argument,
            "Section is not an ELF symbol table."
        );
    }

    // 2. Check the symbol entry size.
    if (section.entry_size != ELF64_SYMBOL_SIZE) {
        return make_error<std::vector<Elf64Symbol>>(
            ErrorCode::malformed_binary,
            "Invalid ELF64 symbol entry size."
        );
    }

    // 3. Check that the section size contains complete entries.
    if (section.size % ELF64_SYMBOL_SIZE != 0) {
        return make_error<std::vector<Elf64Symbol>>(
            ErrorCode::malformed_binary,
            "Symbol table size is not divisible by 24."
        );
    }

    // 4. Check the section's file range.
    const auto data = image.bytes();

    if (section.offset > data.size() ||
        section.size > data.size() - section.offset) {
        return make_error<std::vector<Elf64Symbol>>(
            ErrorCode::out_of_bounds,
            "ELF symbol table extends beyond the file."
        );
    }

    // 5. Calculate the number of symbol entries.
    const auto symbol_count =
        section.size / ELF64_SYMBOL_SIZE;

    std::vector<Elf64Symbol> symbols;

    if (symbol_count > symbols.max_size()) {
        return make_error<std::vector<Elf64Symbol>>(
            ErrorCode::out_of_bounds,
            "ELF symbol table contains too many entries."
        );
    }

    symbols.reserve(static_cast<std::size_t>(symbol_count));

    // 6. Start reading at the symbol table offset.
    ByteReader reader(data);

    auto seek_result = reader.seek(
        static_cast<std::size_t>(section.offset)
    );

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    // 7. Parse every ELF64 symbol entry.
    for (std::uint64_t i = 0; i < symbol_count; ++i) {
        Elf64Symbol symbol{};

        auto name = reader.read_u32_le();
        if (!name) {
            return std::unexpected(name.error());
        }

        auto info = reader.read_u8();
        if (!info) {
            return std::unexpected(info.error());
        }

        auto other = reader.read_u8();
        if (!other) {
            return std::unexpected(other.error());
        }

        auto section_index = reader.read_u16_le();
        if (!section_index) {
            return std::unexpected(section_index.error());
        }

        auto value = reader.read_u64_le();
        if (!value) {
            return std::unexpected(value.error());
        }

        auto size = reader.read_u64_le();
        if (!size) {
            return std::unexpected(size.error());
        }

        symbol.name = *name;
        symbol.info = *info;
        symbol.other = *other;
        symbol.section_index = *section_index;
        symbol.value = *value;
        symbol.size = *size;

        symbols.push_back(symbol);
    }

    return symbols;
}

} // namespace e3fc::formats::elf
