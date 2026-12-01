// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "e3fc/core/byte_reader.hpp"
#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_gnu_property_parser.hpp"

namespace e3fc::formats::elf
{

inline constexpr std::uint32_t
    elf64_gnu_property_x86_feature_1_and = 0xC0000002;

inline constexpr std::uint32_t
    elf64_gnu_property_x86_feature_1_ibt = 0x00000001;

inline constexpr std::uint32_t
    elf64_gnu_property_x86_feature_1_shstk = 0x00000002;

inline constexpr std::uint32_t
    elf64_gnu_property_x86_feature_1_known_mask =
        elf64_gnu_property_x86_feature_1_ibt |
        elf64_gnu_property_x86_feature_1_shstk;

struct Elf64X86GnuFeatureProperties
{
    std::size_t program_header_index = 0;

    // Original 32-bit feature mask.
    std::uint32_t raw_value = 0;

    // Known feature bits.
    bool ibt_compatible = false;
    bool shstk_compatible = false;

    // Preserve feature bits not currently interpreted by e3fc.
    std::uint32_t unknown_bits = 0;
};

[[nodiscard]]
inline Result<std::vector<Elf64X86GnuFeatureProperties>>
analyze_elf64_x86_gnu_properties(
    const std::vector<Elf64GnuPropertySegment>& segments)
{
    constexpr std::size_t expected_data_size = 4;

    std::vector<Elf64X86GnuFeatureProperties> result;

    for (const auto& segment : segments) {

        for (const auto& property : segment.properties) {

            if (property.type !=
                elf64_gnu_property_x86_feature_1_and) {
                continue;
            }

            if (property.data_size != expected_data_size ||
                property.data.size() != expected_data_size) {

                return make_error<
                    std::vector<Elf64X86GnuFeatureProperties>>(
                    ErrorCode::malformed_binary,
                    "Invalid x86 GNU FEATURE_1_AND property size."
                );
            }

            ByteReader reader(
                std::span<const std::byte>(property.data)
            );

            auto feature_flags = reader.read_u32_le();

            if (!feature_flags) {
                return std::unexpected(feature_flags.error());
            }

            Elf64X86GnuFeatureProperties analysis{};

            analysis.program_header_index =
                segment.program_header_index;

            analysis.raw_value = *feature_flags;

            analysis.ibt_compatible =
                (*feature_flags &
                 elf64_gnu_property_x86_feature_1_ibt) != 0;

            analysis.shstk_compatible =
                (*feature_flags &
                 elf64_gnu_property_x86_feature_1_shstk) != 0;

            analysis.unknown_bits =
                *feature_flags &
                ~elf64_gnu_property_x86_feature_1_known_mask;

            result.push_back(analysis);
        }
    }

    return result;
}

} // namespace e3fc::formats::elf
