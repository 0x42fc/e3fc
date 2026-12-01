// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_program_header.hpp"

namespace e3fc::formats::elf
{

struct Elf64TlsSegmentInfo
{
    std::size_t program_header_index = 0;

    std::uint64_t virtual_address = 0;
    std::uint64_t file_offset = 0;

    // Initialized TLS template size.
    std::uint64_t file_size = 0;

    // Total TLS memory size, including zero-initialized data.
    std::uint64_t memory_size = 0;

    // Size of the zero-initialized TLS portion.
    std::uint64_t zero_fill_size = 0;

    // Original initialized TLS template bytes.
    std::vector<std::byte> template_data;
};

[[nodiscard]]
inline Result<std::vector<Elf64TlsSegmentInfo>>
analyze_elf64_tls_segments(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers)
{
    constexpr std::uint32_t pt_tls = 7;

    const std::uint64_t image_size = image.bytes().size();

    std::vector<Elf64TlsSegmentInfo> tls_segments;

    for (std::size_t index = 0;
         index < program_headers.size();
         ++index) {

        const auto& segment = program_headers[index];

        if (segment.type != pt_tls) {
            continue;
        }

        // Initialized data cannot exceed total TLS memory.
        if (segment.file_size > segment.memory_size) {
            return make_error<std::vector<Elf64TlsSegmentInfo>>(
                ErrorCode::malformed_binary,
                "TLS file size exceeds TLS memory size."
            );
        }

        // Validate the initialized TLS template range.
        if (segment.offset > image_size) {
            return make_error<std::vector<Elf64TlsSegmentInfo>>(
                ErrorCode::out_of_bounds,
                "TLS file offset exceeds binary size."
            );
        }

        if (segment.file_size > image_size - segment.offset) {
            return make_error<std::vector<Elf64TlsSegmentInfo>>(
                ErrorCode::out_of_bounds,
                "TLS template extends beyond binary bounds."
            );
        }

        if (segment.file_size >
            static_cast<std::uint64_t>(
                image.bytes().size())) {

            return make_error<std::vector<Elf64TlsSegmentInfo>>(
                ErrorCode::out_of_bounds,
                "TLS template exceeds host addressable size."
            );
        }

        Elf64TlsSegmentInfo tls{};

        tls.program_header_index = index;
        tls.virtual_address = segment.virtual_address;
        tls.file_offset = segment.offset;
        tls.file_size = segment.file_size;
        tls.memory_size = segment.memory_size;

        tls.zero_fill_size =
            segment.memory_size - segment.file_size;

        const auto template_bytes =
            image.bytes().subspan(
                static_cast<std::size_t>(segment.offset),
                static_cast<std::size_t>(segment.file_size)
            );

        tls.template_data.assign(
            template_bytes.begin(),
            template_bytes.end()
        );

        tls_segments.push_back(std::move(tls));
    }

    return tls_segments;
}

} // namespace e3fc::formats::elf
