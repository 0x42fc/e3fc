// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_program_header.hpp"

namespace e3fc::formats::elf {

[[nodiscard]]
Result<void> validate_elf64_segment(
    const binary::BinaryImage& image,
    const Elf64ProgramHeader& segment)
{
    constexpr std::uint32_t pt_load = 1;

    // This validator currently checks loadable segments only.
    if (segment.type != pt_load) {
        return {};
    }

    const std::uint64_t file_size = image.size();

    // File-backed data cannot extend beyond the binary.
    if (segment.offset > file_size ||
        segment.file_size > file_size - segment.offset) {

        return make_error<void>(
            ErrorCode::out_of_bounds,
            "ELF loadable segment extends beyond the file."
        );
    }

    // A loadable segment cannot require fewer file bytes
    // than the memory size it describes.
    if (segment.file_size > segment.memory_size) {
        return make_error<void>(
            ErrorCode::malformed_binary,
            "Segment file size exceeds its memory size."
        );
    }

    // ELF alignment must be zero, one, or a power of two.
    if (segment.alignment > 1) {
        if ((segment.alignment & (segment.alignment - 1)) != 0) {
            return make_error<void>(
                ErrorCode::malformed_binary,
                "Segment alignment is not a power of two."
            );
        }

        // File offset and virtual address must be congruent
        // modulo the required alignment.
        if ((segment.virtual_address % segment.alignment) !=
            (segment.offset % segment.alignment)) {

            return make_error<void>(
                ErrorCode::malformed_binary,
                "Segment offset and virtual address are misaligned."
            );
        }
    }

    return {};
}

} // namespace e3fc::formats::elf
