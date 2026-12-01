// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>
#include <optional>
#include <unordered_set>
#include <vector>

#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_dynamic_entry.hpp"
#include "e3fc/formats/elf/elf_dynamic_info.hpp"

namespace e3fc::formats::elf {

[[nodiscard]]
inline Result<Elf64DynamicInfo> parse_elf64_dynamic_info(
    const std::vector<Elf64DynamicEntry>& entries)
{
    constexpr std::int64_t dt_null = 0;
    constexpr std::int64_t dt_needed = 1;

    constexpr std::int64_t dt_pltrelsz = 2;
    constexpr std::int64_t dt_pltgot = 3;
    constexpr std::int64_t dt_hash = 4;
    constexpr std::int64_t dt_strtab = 5;
    constexpr std::int64_t dt_symtab = 6;

    constexpr std::int64_t dt_rela = 7;
    constexpr std::int64_t dt_relasz = 8;
    constexpr std::int64_t dt_relaent = 9;
    constexpr std::int64_t dt_strsz = 10;
    constexpr std::int64_t dt_syment = 11;

    constexpr std::int64_t dt_init = 12;
    constexpr std::int64_t dt_fini = 13;
    constexpr std::int64_t dt_soname = 14;
    constexpr std::int64_t dt_rpath = 15;
    constexpr std::int64_t dt_symbolic = 16;

    constexpr std::int64_t dt_rel = 17;
    constexpr std::int64_t dt_relsz = 18;
    constexpr std::int64_t dt_relent = 19;

    constexpr std::int64_t dt_pltrel = 20;
    constexpr std::int64_t dt_debug = 21;
    constexpr std::int64_t dt_textrel = 22;
    constexpr std::int64_t dt_jmprel = 23;
    constexpr std::int64_t dt_bind_now = 24;

    constexpr std::int64_t dt_init_array = 25;
    constexpr std::int64_t dt_fini_array = 26;
    constexpr std::int64_t dt_init_arraysz = 27;
    constexpr std::int64_t dt_fini_arraysz = 28;
    constexpr std::int64_t dt_runpath = 29;
    constexpr std::int64_t dt_flags = 30;

    constexpr std::int64_t dt_preinit_array = 32;
    constexpr std::int64_t dt_preinit_arraysz = 33;

    constexpr std::int64_t dt_gnu_hash = 0x6FFFFEF5;
    constexpr std::int64_t dt_versym = 0x6FFFFFF0;

    constexpr std::int64_t dt_relacount = 0x6FFFFFF9;
    constexpr std::int64_t dt_relcount = 0x6FFFFFFA;
    constexpr std::int64_t dt_flags_1 = 0x6FFFFFFB;

    constexpr std::int64_t dt_verdef = 0x6FFFFFFC;
    constexpr std::int64_t dt_verdefnum = 0x6FFFFFFD;
    constexpr std::int64_t dt_verneed = 0x6FFFFFFE;
    constexpr std::int64_t dt_verneednum = 0x6FFFFFFF;

    constexpr std::uint64_t df_symbolic = 0x2;
    constexpr std::uint64_t df_textrel = 0x4;
    constexpr std::uint64_t df_bind_now = 0x8;
    constexpr std::uint64_t df_1_now = 0x1;

    if (entries.empty() || entries.back().tag != dt_null) {
        return make_error<Elf64DynamicInfo>(
            ErrorCode::malformed_binary,
            "Dynamic entries are missing their DT_NULL terminator."
        );
    }

    Elf64DynamicInfo info{};

    // Track recognized singleton tags to detect duplicates.
    std::unordered_set<std::int64_t> seen_tags;

    auto set_value =
        [&](std::optional<std::uint64_t>& destination,
            std::int64_t tag,
            std::uint64_t value) -> bool {

        if (!seen_tags.insert(tag).second) {
            return false;
        }

        destination = value;
        return true;
    };

    auto set_flag =
        [&](bool& destination, std::int64_t tag) -> bool {

        if (!seen_tags.insert(tag).second) {
            return false;
        }

        destination = true;
        return true;
    };

    auto duplicate_error = [] {
        return make_error<Elf64DynamicInfo>(
            ErrorCode::malformed_binary,
            "Duplicate singleton ELF dynamic entry."
        );
    };

    for (std::size_t index = 0; index < entries.size(); ++index) {
        const auto& entry = entries[index];

        const std::int64_t tag = entry.tag;
        const std::uint64_t value = entry.value;

        // DT_NULL terminates the dynamic array.
        if (tag == dt_null) {
            if (index != entries.size() - 1) {
                return make_error<Elf64DynamicInfo>(
                    ErrorCode::malformed_binary,
                    "Dynamic entries follow the DT_NULL terminator."
                );
            }

            continue;
        }

        switch (tag) {

        case dt_needed:
            info.needed_offsets.push_back(value);
            break;

        case dt_pltrelsz:
            if (!set_value(info.plt_relocation_table_size, tag, value))
                return duplicate_error();
            break;

        case dt_pltgot:
            if (!set_value(info.plt_got_address, tag, value))
                return duplicate_error();
            break;

        case dt_hash:
            if (!set_value(info.hash_table_address, tag, value))
                return duplicate_error();
            break;

        case dt_strtab:
            if (!set_value(info.string_table_address, tag, value))
                return duplicate_error();
            break;

        case dt_symtab:
            if (!set_value(info.symbol_table_address, tag, value))
                return duplicate_error();
            break;

        case dt_rela:
            if (!set_value(info.rela_table_address, tag, value))
                return duplicate_error();
            break;

        case dt_relasz:
            if (!set_value(info.rela_table_size, tag, value))
                return duplicate_error();
            break;

        case dt_relaent:
            if (!set_value(info.rela_entry_size, tag, value))
                return duplicate_error();
            break;

        case dt_strsz:
            if (!set_value(info.string_table_size, tag, value))
                return duplicate_error();
            break;

        case dt_syment:
            if (!set_value(info.symbol_entry_size, tag, value))
                return duplicate_error();
            break;

        case dt_init:
            if (!set_value(info.init_function_address, tag, value))
                return duplicate_error();
            break;

        case dt_fini:
            if (!set_value(info.fini_function_address, tag, value))
                return duplicate_error();
            break;

        case dt_soname:
            if (!set_value(info.shared_object_name_offset, tag, value))
                return duplicate_error();
            break;

        case dt_rpath:
            if (!set_value(info.rpath_offset, tag, value))
                return duplicate_error();
            break;

        case dt_symbolic:
            if (!set_flag(info.symbolic, tag))
                return duplicate_error();
            break;

        case dt_rel:
            if (!set_value(info.rel_table_address, tag, value))
                return duplicate_error();
            break;

        case dt_relsz:
            if (!set_value(info.rel_table_size, tag, value))
                return duplicate_error();
            break;

        case dt_relent:
            if (!set_value(info.rel_entry_size, tag, value))
                return duplicate_error();
            break;

        case dt_pltrel:
            if (!set_value(info.plt_relocation_type, tag, value))
                return duplicate_error();
            break;

        case dt_debug:
            if (!set_value(info.debug_address, tag, value))
                return duplicate_error();
            break;

        case dt_textrel:
            if (!set_flag(info.text_relocations, tag))
                return duplicate_error();
            break;

        case dt_jmprel:
            if (!set_value(
                    info.plt_relocation_table_address, tag, value))
                return duplicate_error();
            break;

        case dt_bind_now:
            if (!set_flag(info.bind_now, tag))
                return duplicate_error();
            break;

        case dt_init_array:
            if (!set_value(info.init_array_address, tag, value))
                return duplicate_error();
            break;

        case dt_fini_array:
            if (!set_value(info.fini_array_address, tag, value))
                return duplicate_error();
            break;

        case dt_init_arraysz:
            if (!set_value(info.init_array_size, tag, value))
                return duplicate_error();
            break;

        case dt_fini_arraysz:
            if (!set_value(info.fini_array_size, tag, value))
                return duplicate_error();
            break;

        case dt_runpath:
            if (!set_value(info.runpath_offset, tag, value))
                return duplicate_error();
            break;

        case dt_flags:
            if (!set_value(info.flags, tag, value))
                return duplicate_error();
            break;

        case dt_preinit_array:
            if (!set_value(info.preinit_array_address, tag, value))
                return duplicate_error();
            break;

        case dt_preinit_arraysz:
            if (!set_value(info.preinit_array_size, tag, value))
                return duplicate_error();
            break;

        case dt_gnu_hash:
            if (!set_value(info.gnu_hash_table_address, tag, value))
                return duplicate_error();
            break;

        case dt_versym:
            if (!set_value(
                    info.version_symbol_table_address, tag, value))
                return duplicate_error();
            break;

        case dt_verneed:
            if (!set_value(
                    info.version_requirement_table_address, tag, value))
                return duplicate_error();
            break;

        case dt_verneednum:
            if (!set_value(
                    info.version_requirement_count, tag, value))
                return duplicate_error();
            break;

        case dt_verdef:
            if (!set_value(
                    info.version_definition_table_address, tag, value))
                return duplicate_error();
            break;

        case dt_verdefnum:
            if (!set_value(
                    info.version_definition_count, tag, value))
                return duplicate_error();
            break;

        case dt_relacount:
            if (!set_value(info.rela_count, tag, value))
                return duplicate_error();
            break;

        case dt_relcount:
            if (!set_value(info.rel_count, tag, value))
                return duplicate_error();
            break;

        case dt_flags_1:
            if (!set_value(info.flags_1, tag, value))
                return duplicate_error();
            break;

        default:
            // Preserve unrecognized tags in the original entry collection.
            break;
        }
    }

    // Decode flags that affect dynamic-linking behavior.
    if (info.flags) {
        info.symbolic |= (*info.flags & df_symbolic) != 0;
        info.text_relocations |= (*info.flags & df_textrel) != 0;
        info.bind_now |= (*info.flags & df_bind_now) != 0;
    }

    if (info.flags_1) {
        info.bind_now |= (*info.flags_1 & df_1_now) != 0;
    }

    return info;
}

} // namespace e3fc::formats::elf
