// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_program_header.hpp"

namespace e3fc::formats::elf {

[[nodiscard]]
Result<std::uint64_t> map_elf64_virtual_address_to_file_offset(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    std::uint64_t virtual_address,
    std::uint64_t byte_count)
{
    constexpr std::uint32_t pt_load = 1;

    if (byte_count == 0) {
        return make_error<std::uint64_t>(
            ErrorCode::invalid_argument,
            "Virtual address mapping requires a nonzero byte count."
        );
    }

    const auto data = image.bytes();
    const std::uint64_t image_size = data.size();

    std::optional<std::uint64_t> mapped_offset;

    for (const auto& segment : program_headers) {
        if (segment.type != pt_load) {
            continue;
        }

        // Check whether the requested address belongs to this segment.
        if (virtual_address < segment.virtual_address) {
            continue;
        }

        const std::uint64_t displacement =
            virtual_address - segment.virtual_address;

        // Only file-backed bytes can be translated to file offsets.
        if (displacement > segment.file_size ||
            byte_count > segment.file_size - displacement) {
            continue;
        }

        // Prevent overflow when calculating the file offset.
        if (segment.offset >
            std::numeric_limits<std::uint64_t>::max() - displacement) {

            return make_error<std::uint64_t>(
                ErrorCode::out_of_bounds,
                "Mapped file offset would overflow."
            );
        }

        const std::uint64_t candidate_offset =
            segment.offset + displacement;

        // Validate the resulting range against the actual file.
        if (candidate_offset > image_size ||
            byte_count > image_size - candidate_offset) {

            return make_error<std::uint64_t>(
                ErrorCode::out_of_bounds,
                "Mapped address extends beyond the binary."
            );
        }

        // Overlapping load segments must not produce conflicting mappings.
        if (mapped_offset &&
            *mapped_offset != candidate_offset) {

            return make_error<std::uint64_t>(
                ErrorCode::malformed_binary,
                "Virtual address has ambiguous file mappings."
            );
        }

        mapped_offset = candidate_offset;
    }

    if (!mapped_offset) {
        return make_error<std::uint64_t>(
            ErrorCode::out_of_bounds,
            "Virtual address is not backed by a PT_LOAD segment."
        );
    }

    return *mapped_offset;
}

} // namespace e3fc::formats::elf
