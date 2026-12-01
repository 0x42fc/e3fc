// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <vector>

#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_section_header.hpp"
#include "e3fc/formats/elf/elf_section_info.hpp"
#include "e3fc/formats/elf/elf_string_table.hpp"

namespace e3fc::formats::elf {

[[nodiscard]]
Result<std::vector<Elf64SectionInfo>> build_elf64_section_info(
    const std::vector<Elf64SectionHeader>& sections,
    const ElfStringTable& string_table)
{
    std::vector<Elf64SectionInfo> result;
    result.reserve(sections.size());

    for (const auto& section : sections) {
        auto name = string_table.get_string(section.name);

        if (!name) {
            return std::unexpected(name.error());
        }

        Elf64SectionInfo info{};

        info.name = std::move(*name);
        info.type = section.type;
        info.flags = section.flags;
        info.address = section.address;
        info.offset = section.offset;
        info.size = section.size;
        info.address_alignment = section.address_alignment;
        info.entry_size = section.entry_size;

        result.push_back(std::move(info));
    }

    return result;
}

} // namespace e3fc::formats::elf
