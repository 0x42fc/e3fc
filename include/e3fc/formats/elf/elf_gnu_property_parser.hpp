// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/byte_reader.hpp"
#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_program_header.hpp"

namespace e3fc::formats::elf
{

struct Elf64GnuProperty
{
    std::uint32_t type = 0;
    std::uint32_t data_size = 0;

    // Preserve the original property data.
    std::vector<std::byte> data;
};

struct Elf64GnuPropertySegment
{
    std::size_t program_header_index = 0;

    std::vector<Elf64GnuProperty> properties;
};

namespace detail
{

inline constexpr std::uint32_t pt_gnu_property = 0x6474E553;
inline constexpr std::uint32_t nt_gnu_property_type_0 = 5;

[[nodiscard]]
inline constexpr std::uint64_t align_elf64_property_size(
    std::uint64_t size) noexcept
{
    return (size + 7) & ~std::uint64_t{7};
}

[[nodiscard]]
inline constexpr std::uint64_t align_elf64_note_size(
    std::uint64_t size) noexcept
{
    return (size + 3) & ~std::uint64_t{3};
}

[[nodiscard]]
inline bool is_gnu_property_note_name(
    std::span<const std::byte> name) noexcept
{
    return name.size() == 4 &&
           name[0] == std::byte{0x47} &&
           name[1] == std::byte{0x4E} &&
           name[2] == std::byte{0x55} &&
           name[3] == std::byte{0x00};
}

[[nodiscard]]
inline Result<std::vector<Elf64GnuProperty>>
parse_elf64_gnu_property_descriptor(
    std::span<const std::byte> descriptor)
{
    constexpr std::uint64_t property_header_size = 8;
    constexpr std::uint64_t property_alignment = 8;

    if (descriptor.size() < property_header_size ||
        descriptor.size() % property_alignment != 0) {

        return make_error<std::vector<Elf64GnuProperty>>(
            ErrorCode::malformed_binary,
            "Invalid GNU property descriptor size."
        );
    }

    ByteReader reader(descriptor);

    std::vector<Elf64GnuProperty> properties;

    bool has_previous_type = false;
    std::uint32_t previous_type = 0;

    while (reader.remaining() != 0) {

        if (reader.remaining() < property_header_size) {
            return make_error<std::vector<Elf64GnuProperty>>(
                ErrorCode::malformed_binary,
                "Incomplete GNU property header."
            );
        }

        auto type = reader.read_u32_le();
        auto data_size = reader.read_u32_le();

        if (!type || !data_size) {
            return make_error<std::vector<Elf64GnuProperty>>(
                ErrorCode::malformed_binary,
                "Could not read GNU property header."
            );
        }

        // GNU property types must be unique and sorted.
        if (has_previous_type && *type <= previous_type) {
            return make_error<std::vector<Elf64GnuProperty>>(
                ErrorCode::malformed_binary,
                "GNU property types are duplicated or incorrectly ordered."
            );
        }

        const std::uint64_t aligned_data_size =
            align_elf64_property_size(*data_size);

        if (aligned_data_size > reader.remaining()) {
            return make_error<std::vector<Elf64GnuProperty>>(
                ErrorCode::malformed_binary,
                "GNU property data exceeds descriptor bounds."
            );
        }

        auto data_result = reader.read_bytes(*data_size);

        if (!data_result) {
            return std::unexpected(data_result.error());
        }

        Elf64GnuProperty property{};

        property.type = *type;
        property.data_size = *data_size;

        property.data.assign(
            data_result->begin(),
            data_result->end()
        );

        // Skip padding after property data.
        const std::uint64_t padding_size =
            aligned_data_size - *data_size;

        auto padding_result =
            reader.skip(static_cast<std::size_t>(padding_size));

        if (!padding_result) {
            return std::unexpected(padding_result.error());
        }

        previous_type = *type;
        has_previous_type = true;

        properties.push_back(std::move(property));
    }

    return properties;
}

} // namespace detail

[[nodiscard]]
inline Result<std::vector<Elf64GnuPropertySegment>>
parse_elf64_gnu_property_segments(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers)
{
    constexpr std::uint64_t note_header_size = 12;

    const std::uint64_t image_size = image.bytes().size();

    std::vector<Elf64GnuPropertySegment> result;

    for (std::size_t index = 0;
         index < program_headers.size();
         ++index) {

        const auto& segment = program_headers[index];

        if (segment.type != detail::pt_gnu_property) {
            continue;
        }

        if (segment.offset > image_size) {
            return make_error<std::vector<Elf64GnuPropertySegment>>(
                ErrorCode::out_of_bounds,
                "GNU property segment offset exceeds the binary."
            );
        }

        if (segment.file_size > image_size - segment.offset) {
            return make_error<std::vector<Elf64GnuPropertySegment>>(
                ErrorCode::out_of_bounds,
                "GNU property segment exceeds binary bounds."
            );
        }

        const std::size_t segment_offset =
            static_cast<std::size_t>(segment.offset);

        const std::size_t segment_size =
            static_cast<std::size_t>(segment.file_size);

        const std::size_t segment_end =
            segment_offset + segment_size;

        ByteReader reader(image.bytes());

        auto seek_result = reader.seek(segment_offset);

        if (!seek_result) {
            return std::unexpected(seek_result.error());
        }

        Elf64GnuPropertySegment property_segment{};

        property_segment.program_header_index = index;

        bool found_property_note = false;

        while (reader.position() < segment_end) {

            const std::size_t remaining =
                segment_end - reader.position();

            // A trailing region shorter than a note header
            // is accepted only if it contains zero padding.
            if (remaining < note_header_size) {

                auto trailing = reader.read_bytes(remaining);

                if (!trailing) {
                    return std::unexpected(trailing.error());
                }

                const bool all_zero = std::all_of(
                    trailing->begin(),
                    trailing->end(),
                    [](std::byte value) {
                        return value == std::byte{0};
                    }
                );

                if (!all_zero) {
                    return make_error<
                        std::vector<Elf64GnuPropertySegment>>(
                        ErrorCode::malformed_binary,
                        "Incomplete GNU property note header."
                    );
                }

                break;
            }

            // Read the ELF note header.
            auto name_size = reader.read_u32_le();
            auto descriptor_size = reader.read_u32_le();
            auto note_type = reader.read_u32_le();

            if (!name_size || !descriptor_size || !note_type) {
                return make_error<
                    std::vector<Elf64GnuPropertySegment>>(
                    ErrorCode::malformed_binary,
                    "Could not read GNU property note header."
                );
            }

            const std::uint64_t aligned_name_size =
                detail::align_elf64_note_size(*name_size);

            const std::uint64_t aligned_descriptor_size =
                detail::align_elf64_note_size(*descriptor_size);

            const std::uint64_t payload_size =
                aligned_name_size + aligned_descriptor_size;

            const std::size_t remaining_after_header =
                segment_end - reader.position();

            if (payload_size > remaining_after_header) {
                return make_error<
                    std::vector<Elf64GnuPropertySegment>>(
                    ErrorCode::malformed_binary,
                    "GNU property note exceeds segment bounds."
                );
            }

            // Read note owner name.
            auto name_result =
                reader.read_bytes(*name_size);

            if (!name_result) {
                return std::unexpected(name_result.error());
            }

            const bool is_gnu_property_note =
                *note_type == detail::nt_gnu_property_type_0 &&
                detail::is_gnu_property_note_name(*name_result);

            // Skip note-name padding.
            const std::uint64_t name_padding =
                aligned_name_size - *name_size;

            auto name_padding_result =
                reader.skip(static_cast<std::size_t>(name_padding));

            if (!name_padding_result) {
                return std::unexpected(name_padding_result.error());
            }

            // Read note descriptor.
            auto descriptor_result =
                reader.read_bytes(*descriptor_size);

            if (!descriptor_result) {
                return std::unexpected(descriptor_result.error());
            }

            if (is_gnu_property_note) {

                if (found_property_note) {
                    return make_error<
                        std::vector<Elf64GnuPropertySegment>>(
                        ErrorCode::malformed_binary,
                        "Multiple GNU property notes exist in one PT_GNU_PROPERTY segment."
                    );
                }

                auto properties_result =
                    detail::parse_elf64_gnu_property_descriptor(
                        *descriptor_result
                    );

                if (!properties_result) {
                    return std::unexpected(
                        properties_result.error()
                    );
                }

                property_segment.properties =
                    std::move(*properties_result);

                found_property_note = true;
            }

            // Skip descriptor note padding.
            const std::uint64_t descriptor_padding =
                aligned_descriptor_size - *descriptor_size;

            auto descriptor_padding_result =
                reader.skip(
                    static_cast<std::size_t>(descriptor_padding)
                );

            if (!descriptor_padding_result) {
                return std::unexpected(
                    descriptor_padding_result.error()
                );
            }
        }

        if (!found_property_note) {
            return make_error<std::vector<Elf64GnuPropertySegment>>(
                ErrorCode::malformed_binary,
                "PT_GNU_PROPERTY contains no GNU property note."
            );
        }

        result.push_back(std::move(property_segment));
    }

    return result;
}

} // namespace e3fc::formats::elf
