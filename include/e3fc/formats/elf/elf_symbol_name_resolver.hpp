// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_section_header.hpp"
#include "e3fc/formats/elf/elf_symbol.hpp"

namespace e3fc::formats::elf {

struct Elf64NamedSymbol {
    Elf64Symbol symbol{};

    std::string name;
};

[[nodiscard]]
Result<std::vector<Elf64NamedSymbol>> resolve_elf64_symbol_names(
    const binary::BinaryImage& image,
    const Elf64SectionHeader& symbol_section,
    const std::vector<Elf64SectionHeader>& sections,
    const std::vector<Elf64Symbol>& symbols)
{
    constexpr std::uint32_t SHT_SYMTAB = 2;
    constexpr std::uint32_t SHT_DYNSYM = 11;
    constexpr std::uint32_t SHT_STRTAB = 3;
    constexpr std::uint64_t ELF64_SYMBOL_SIZE = 24;

    using NamedSymbols = std::vector<Elf64NamedSymbol>;

    // 1. Verify that this is a symbol-table section.
    if (symbol_section.type != SHT_SYMTAB &&
        symbol_section.type != SHT_DYNSYM) {
        return make_error<NamedSymbols>(
            ErrorCode::invalid_argument,
            "Section is not an ELF symbol table."
        );
    }

    // 2. Verify the symbol-table entry size.
    if (symbol_section.entry_size != ELF64_SYMBOL_SIZE ||
        symbol_section.size % ELF64_SYMBOL_SIZE != 0) {
        return make_error<NamedSymbols>(
            ErrorCode::malformed_binary,
            "Invalid ELF64 symbol table layout."
        );
    }

    // 3. Verify that the supplied symbols match the section.
    const auto expected_count =
        symbol_section.size / ELF64_SYMBOL_SIZE;

    if (expected_count != symbols.size()) {
        return make_error<NamedSymbols>(
            ErrorCode::invalid_argument,
            "Symbol count does not match the symbol table."
        );
    }

    // 4. Find the associated string table using sh_link.
    if (symbol_section.link >= sections.size()) {
        return make_error<NamedSymbols>(
            ErrorCode::malformed_binary,
            "Symbol table string-table index is out of range."
        );
    }

    const auto& string_section =
        sections[symbol_section.link];

    if (string_section.type != SHT_STRTAB) {
        return make_error<NamedSymbols>(
            ErrorCode::malformed_binary,
            "Symbol table link does not reference a string table."
        );
    }

    // 5. Validate the string table's file range.
    const auto data = image.bytes();

    if (string_section.offset > data.size() ||
        string_section.size > data.size() - string_section.offset) {
        return make_error<NamedSymbols>(
            ErrorCode::out_of_bounds,
            "Symbol string table extends beyond the file."
        );
    }

    if (string_section.size == 0) {
        return make_error<NamedSymbols>(
            ErrorCode::malformed_binary,
            "Symbol string table is empty."
        );
    }

    const auto string_table = data.subspan(
        static_cast<std::size_t>(string_section.offset),
        static_cast<std::size_t>(string_section.size)
    );

    // 6. ELF string tables must begin with a null byte.
    if (string_table[0] != std::byte{0}) {
        return make_error<NamedSymbols>(
            ErrorCode::malformed_binary,
            "Symbol string table does not begin with a null byte."
        );
    }

    // 7. Resolve every symbol name.
    NamedSymbols named_symbols;
    named_symbols.reserve(symbols.size());

    for (const auto& symbol : symbols) {
        const auto name_offset =
            static_cast<std::size_t>(symbol.name);

        if (name_offset >= string_table.size()) {
            return make_error<NamedSymbols>(
                ErrorCode::malformed_binary,
                "Symbol name offset is outside the string table."
            );
        }

        // Find the null terminator.
        std::size_t name_length = 0;

        while (name_offset + name_length < string_table.size() &&
               string_table[name_offset + name_length] != std::byte{0}) {
            ++name_length;
        }

        if (name_offset + name_length >= string_table.size()) {
            return make_error<NamedSymbols>(
                ErrorCode::malformed_binary,
                "Symbol name has no null terminator."
            );
        }

        const auto* name_data =
            reinterpret_cast<const char*>(
                string_table.data() + name_offset
            );

        Elf64NamedSymbol named_symbol{};

        named_symbol.symbol = symbol;
        named_symbol.name = std::string(name_data, name_length);

        named_symbols.push_back(std::move(named_symbol));
    }

    return named_symbols;
}

} // namespace e3fc::formats::elf
