// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace e3fc::formats::elf {

struct Elf64DynamicInfo {
    // Shared-library dependencies.
    // Each value is an offset into the dynamic string table.
    std::vector<std::uint64_t> needed_offsets;

    // Shared-object name and search paths.
    std::optional<std::uint64_t> shared_object_name_offset;
    std::optional<std::uint64_t> rpath_offset;
    std::optional<std::uint64_t> runpath_offset;

    // Dynamic string table.
    // Address fields contain ELF virtual addresses.
    std::optional<std::uint64_t> string_table_address;
    std::optional<std::uint64_t> string_table_size;

    // Dynamic symbol table.
    std::optional<std::uint64_t> symbol_table_address;
    std::optional<std::uint64_t> symbol_entry_size;

    // Hash tables.
    std::optional<std::uint64_t> hash_table_address;
    std::optional<std::uint64_t> gnu_hash_table_address;

    // ELF dynamic symbol versioning.
    // Address fields contain ELF virtual addresses.

    // One version entry per dynamic symbol.
    std::optional<std::uint64_t> version_symbol_table_address;

    // Required versions imported from shared libraries.
    std::optional<std::uint64_t> version_requirement_table_address;
    std::optional<std::uint64_t> version_requirement_count;

    // Versions defined and exported by this binary.
    std::optional<std::uint64_t> version_definition_table_address;
    std::optional<std::uint64_t> version_definition_count;

    // RELA relocation table.
    std::optional<std::uint64_t> rela_table_address;
    std::optional<std::uint64_t> rela_table_size;
    std::optional<std::uint64_t> rela_entry_size;
    std::optional<std::uint64_t> rela_count;

    // REL relocation table.
    std::optional<std::uint64_t> rel_table_address;
    std::optional<std::uint64_t> rel_table_size;
    std::optional<std::uint64_t> rel_entry_size;
    std::optional<std::uint64_t> rel_count;

    // PLT relocation table.
    std::optional<std::uint64_t> plt_got_address;
    std::optional<std::uint64_t> plt_relocation_table_address;
    std::optional<std::uint64_t> plt_relocation_table_size;

    // DT_PLTREL value identifies the relocation format.
    // Common values: DT_REL (17), DT_RELA (7).
    std::optional<std::uint64_t> plt_relocation_type;

    // Initialization and finalization functions.
    std::optional<std::uint64_t> init_function_address;
    std::optional<std::uint64_t> fini_function_address;

    // Initialization and finalization arrays.
    std::optional<std::uint64_t> init_array_address;
    std::optional<std::uint64_t> init_array_size;

    std::optional<std::uint64_t> fini_array_address;
    std::optional<std::uint64_t> fini_array_size;

    std::optional<std::uint64_t> preinit_array_address;
    std::optional<std::uint64_t> preinit_array_size;

    // Other dynamic-linking information.
    std::optional<std::uint64_t> debug_address;
    std::optional<std::uint64_t> flags;
    std::optional<std::uint64_t> flags_1;

    bool bind_now = false;
    bool symbolic = false;
    bool text_relocations = false;
};

} // namespace e3fc::formats::elf
