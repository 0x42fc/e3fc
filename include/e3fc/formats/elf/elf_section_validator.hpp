// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_section_header.hpp"

namespace e3fc::formats::elf {

[[nodiscard]]
Result<void> validate_elf64_section(
    const binary::BinaryImage& image,
    const Elf64SectionHeader& section)
{
    constexpr std::uint32_t sht_null = 0;
    constexpr std::uint32_t sht_nobits = 8;

    // These section types do not represent file-backed section data.
    if (section.type == sht_null ||
        section.type == sht_nobits) {
        return {};
    }

    const std::uint64_t file_size = image.size();

    // Check the section's file range without overflowing.
    if (section.offset > file_size ||
        section.size > file_size - section.offset) {

        return make_error<void>(
            ErrorCode::out_of_bounds,
            "ELF section extends beyond the file."
        );
    }

    // Section alignment must be zero, one, or a power of two.
    if (section.address_alignment > 1) {
        if ((section.address_alignment &
             (section.address_alignment - 1)) != 0) {

            return make_error<void>(
                ErrorCode::malformed_binary,
                "Section alignment is not a power of two."
            );
        }
    }

    return {};
}

} // namespace e3fc::formats::elf
