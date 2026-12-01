// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "e3fc/formats/elf/elf_dynamic_relocation.hpp"

namespace e3fc::formats::elf {

enum class ElfX86_64RelocationType : std::uint32_t {
    none = 0,
    absolute_64 = 1,
    pc_relative_32 = 2,
    got_32 = 3,
    plt_32 = 4,
    copy = 5,
    global_data = 6,
    jump_slot = 7,
    relative = 8,
    got_pc_relative = 9,
    absolute_32 = 10,
    absolute_32_signed = 11,
    absolute_16 = 12,
    pc_relative_16 = 13,
    absolute_8 = 14,
    pc_relative_8 = 15,

    tls_module_64 = 16,
    tls_module_offset_64 = 17,
    tls_thread_offset_64 = 18,
    tls_global_dynamic = 19,
    tls_local_dynamic = 20,
    tls_module_offset_32 = 21,
    tls_got_thread_offset = 22,
    tls_thread_offset_32 = 23,

    pc_relative_64 = 24,
    got_offset_64 = 25,
    got_pc_32 = 26,

    size_32 = 32,
    size_64 = 33,
    got_pc_32_tls_descriptor = 34,
    tls_descriptor_call = 35,
    tls_descriptor = 36,
    indirect_relative = 37,

    got_pc_relative_relaxable = 41,
    rex_got_pc_relative_relaxable = 42
};

struct Elf64X86_64RelocationAnalysis {
    std::uint64_t offset = 0;

    // Original relocation information.
    std::uint64_t raw_info = 0;

    // Extracted from the upper and lower 32 bits of r_info.
    std::uint32_t symbol_index = 0;
    std::uint32_t raw_type = 0;

    // Raw type is retained even when it is unknown.
    ElfX86_64RelocationType type =
        ElfX86_64RelocationType::none;

    std::string_view name;

    // REL entries have no explicit addend.
    // RELA entries carry one.
    std::optional<std::int64_t> addend;

    [[nodiscard]]
    bool has_known_type() const noexcept
    {
        return !name.empty();
    }
};

[[nodiscard]]
constexpr std::string_view get_elf_x86_64_relocation_name(
    std::uint32_t type) noexcept
{
    switch (static_cast<ElfX86_64RelocationType>(type)) {

    case ElfX86_64RelocationType::none:
        return "R_X86_64_NONE";

    case ElfX86_64RelocationType::absolute_64:
        return "R_X86_64_64";

    case ElfX86_64RelocationType::pc_relative_32:
        return "R_X86_64_PC32";

    case ElfX86_64RelocationType::got_32:
        return "R_X86_64_GOT32";

    case ElfX86_64RelocationType::plt_32:
        return "R_X86_64_PLT32";

    case ElfX86_64RelocationType::copy:
        return "R_X86_64_COPY";

    case ElfX86_64RelocationType::global_data:
        return "R_X86_64_GLOB_DAT";

    case ElfX86_64RelocationType::jump_slot:
        return "R_X86_64_JUMP_SLOT";

    case ElfX86_64RelocationType::relative:
        return "R_X86_64_RELATIVE";

    case ElfX86_64RelocationType::got_pc_relative:
        return "R_X86_64_GOTPCREL";

    case ElfX86_64RelocationType::absolute_32:
        return "R_X86_64_32";

    case ElfX86_64RelocationType::absolute_32_signed:
        return "R_X86_64_32S";

    case ElfX86_64RelocationType::absolute_16:
        return "R_X86_64_16";

    case ElfX86_64RelocationType::pc_relative_16:
        return "R_X86_64_PC16";

    case ElfX86_64RelocationType::absolute_8:
        return "R_X86_64_8";

    case ElfX86_64RelocationType::pc_relative_8:
        return "R_X86_64_PC8";

    case ElfX86_64RelocationType::tls_module_64:
        return "R_X86_64_DTPMOD64";

    case ElfX86_64RelocationType::tls_module_offset_64:
        return "R_X86_64_DTPOFF64";

    case ElfX86_64RelocationType::tls_thread_offset_64:
        return "R_X86_64_TPOFF64";

    case ElfX86_64RelocationType::tls_global_dynamic:
        return "R_X86_64_TLSGD";

    case ElfX86_64RelocationType::tls_local_dynamic:
        return "R_X86_64_TLSLD";

    case ElfX86_64RelocationType::tls_module_offset_32:
        return "R_X86_64_DTPOFF32";

    case ElfX86_64RelocationType::tls_got_thread_offset:
        return "R_X86_64_GOTTPOFF";

    case ElfX86_64RelocationType::tls_thread_offset_32:
        return "R_X86_64_TPOFF32";

    case ElfX86_64RelocationType::pc_relative_64:
        return "R_X86_64_PC64";

    case ElfX86_64RelocationType::got_offset_64:
        return "R_X86_64_GOTOFF64";

    case ElfX86_64RelocationType::got_pc_32:
        return "R_X86_64_GOTPC32";

    case ElfX86_64RelocationType::size_32:
        return "R_X86_64_SIZE32";

    case ElfX86_64RelocationType::size_64:
        return "R_X86_64_SIZE64";

    case ElfX86_64RelocationType::got_pc_32_tls_descriptor:
        return "R_X86_64_GOTPC32_TLSDESC";

    case ElfX86_64RelocationType::tls_descriptor_call:
        return "R_X86_64_TLSDESC_CALL";

    case ElfX86_64RelocationType::tls_descriptor:
        return "R_X86_64_TLSDESC";

    case ElfX86_64RelocationType::indirect_relative:
        return "R_X86_64_IRELATIVE";

    case ElfX86_64RelocationType::got_pc_relative_relaxable:
        return "R_X86_64_GOTPCRELX";

    case ElfX86_64RelocationType::rex_got_pc_relative_relaxable:
        return "R_X86_64_REX_GOTPCRELX";
    }

    return {};
}

[[nodiscard]]
inline Elf64X86_64RelocationAnalysis analyze_elf64_x86_64_relocation(
    const Elf64Relocation& relocation)
{
    const Elf64RelocationInfo decoded =
        decode_elf64_relocation_info(relocation.info);

    return {
        .offset = relocation.offset,
        .raw_info = relocation.info,
        .symbol_index = decoded.symbol_index,
        .raw_type = decoded.type,
        .type = static_cast<ElfX86_64RelocationType>(decoded.type),
        .name = get_elf_x86_64_relocation_name(decoded.type),
        .addend = std::nullopt
    };
}

[[nodiscard]]
inline Elf64X86_64RelocationAnalysis analyze_elf64_x86_64_relocation(
    const Elf64RelocationAddend& relocation)
{
    const Elf64RelocationInfo decoded =
        decode_elf64_relocation_info(relocation.info);

    return {
        .offset = relocation.offset,
        .raw_info = relocation.info,
        .symbol_index = decoded.symbol_index,
        .raw_type = decoded.type,
        .type = static_cast<ElfX86_64RelocationType>(decoded.type),
        .name = get_elf_x86_64_relocation_name(decoded.type),
        .addend = relocation.addend
    };
}

[[nodiscard]]
inline std::vector<Elf64X86_64RelocationAnalysis>
analyze_elf64_x86_64_relocations(
    const std::vector<Elf64Relocation>& relocations)
{
    std::vector<Elf64X86_64RelocationAnalysis> result;
    result.reserve(relocations.size());

    for (const auto& relocation : relocations) {
        result.push_back(
            analyze_elf64_x86_64_relocation(relocation)
        );
    }

    return result;
}

[[nodiscard]]
inline std::vector<Elf64X86_64RelocationAnalysis>
analyze_elf64_x86_64_relocations(
    const std::vector<Elf64RelocationAddend>& relocations)
{
    std::vector<Elf64X86_64RelocationAnalysis> result;
    result.reserve(relocations.size());

    for (const auto& relocation : relocations) {
        result.push_back(
            analyze_elf64_x86_64_relocation(relocation)
        );
    }

    return result;
}

} // namespace e3fc::formats::elf
