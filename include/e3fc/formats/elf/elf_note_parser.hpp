// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/byte_reader.hpp"
#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_program_header.hpp"

namespace e3fc::formats::elf
{

struct Elf64NoteRecord
{
    std::uint32_t name_size = 0;
    std::uint32_t descriptor_size = 0;
    std::uint32_t type = 0;

    // Raw note owner name, including any terminating NUL.
    std::vector<std::byte> name;

    // Raw note descriptor.
    std::vector<std::byte> descriptor;
};

struct Elf64NoteSegment
{
    std::size_t program_header_index = 0;

    std::vector<Elf64NoteRecord> notes;
};

namespace detail
{

[[nodiscard]]
inline Result<std::vector<Elf64NoteRecord>>
parse_elf64_note_segment(
    const binary::BinaryImage& image,
    const Elf64ProgramHeader& segment)
{
    constexpr std::uint32_t pt_note = 4;
    constexpr std::size_t note_header_size = 12;
    constexpr std::uint64_t alignment = 4;

    if (segment.type != pt_note) {
        return make_error<std::vector<Elf64NoteRecord>>(
            ErrorCode::invalid_argument,
            "Program header is not a PT_NOTE segment."
        );
    }

    const auto image_size = image.bytes().size();

    if (segment.offset > image_size) {
        return make_error<std::vector<Elf64NoteRecord>>(
            ErrorCode::out_of_bounds,
            "PT_NOTE file offset exceeds the binary."
        );
    }

    const auto file_offset =
        static_cast<std::size_t>(segment.offset);

    if (segment.file_size > image_size - file_offset) {
        return make_error<std::vector<Elf64NoteRecord>>(
            ErrorCode::out_of_bounds,
            "PT_NOTE segment extends beyond the binary."
        );
    }

    const std::size_t segment_end =
        file_offset + static_cast<std::size_t>(segment.file_size);

    ByteReader reader(image.bytes());

    auto seek_result = reader.seek(file_offset);

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    std::vector<Elf64NoteRecord> notes;

    while (reader.position() < segment_end) {

        const std::size_t remaining =
            segment_end - reader.position();

        // Allow a short trailing region only when it contains zeros.
        if (remaining < note_header_size) {

            auto trailing_bytes = reader.read_bytes(remaining);

            if (!trailing_bytes) {
                return std::unexpected(trailing_bytes.error());
            }

            const bool all_zero = std::all_of(
                trailing_bytes->begin(),
                trailing_bytes->end(),
                [](std::byte value) {
                    return value == std::byte{0};
                }
            );

            if (!all_zero) {
                return make_error<std::vector<Elf64NoteRecord>>(
                    ErrorCode::malformed_binary,
                    "Incomplete ELF note header."
                );
            }

            break;
        }

        // Read Elf64_Nhdr.
        auto name_size = reader.read_u32_le();
        auto descriptor_size = reader.read_u32_le();
        auto type = reader.read_u32_le();

        if (!name_size || !descriptor_size || !type) {
            return make_error<std::vector<Elf64NoteRecord>>(
                ErrorCode::malformed_binary,
                "Could not read ELF note header."
            );
        }

        // Note names and descriptors are independently aligned
        // to four-byte boundaries.
        const std::uint64_t aligned_name_size =
            (static_cast<std::uint64_t>(*name_size) + alignment - 1)
            & ~(alignment - 1);

        const std::uint64_t aligned_descriptor_size =
            (static_cast<std::uint64_t>(*descriptor_size) + alignment - 1)
            & ~(alignment - 1);

        const std::uint64_t payload_size =
            aligned_name_size + aligned_descriptor_size;

        const std::size_t remaining_after_header =
            segment_end - reader.position();

        if (payload_size > remaining_after_header) {
            return make_error<std::vector<Elf64NoteRecord>>(
                ErrorCode::malformed_binary,
                "ELF note name or descriptor exceeds segment bounds."
            );
        }

        // Read the unpadded note name.
        auto name_bytes = reader.read_bytes(*name_size);

        if (!name_bytes) {
            return std::unexpected(name_bytes.error());
        }

        Elf64NoteRecord note{};

        note.name_size = *name_size;
        note.descriptor_size = *descriptor_size;
        note.type = *type;

        note.name.assign(
            name_bytes->begin(),
            name_bytes->end()
        );

        // Skip name alignment padding.
        const std::size_t name_padding =
            static_cast<std::size_t>(
                aligned_name_size - *name_size
            );

        auto name_padding_result =
            reader.skip(name_padding);

        if (!name_padding_result) {
            return std::unexpected(name_padding_result.error());
        }

        // Read the unpadded descriptor.
        auto descriptor_bytes =
            reader.read_bytes(*descriptor_size);

        if (!descriptor_bytes) {
            return std::unexpected(descriptor_bytes.error());
        }

        note.descriptor.assign(
            descriptor_bytes->begin(),
            descriptor_bytes->end()
        );

        // Skip descriptor alignment padding.
        const std::size_t descriptor_padding =
            static_cast<std::size_t>(
                aligned_descriptor_size - *descriptor_size
            );

        auto descriptor_padding_result =
            reader.skip(descriptor_padding);

        if (!descriptor_padding_result) {
            return std::unexpected(
                descriptor_padding_result.error()
            );
        }

        notes.push_back(std::move(note));
    }

    return notes;
}

} // namespace detail

[[nodiscard]]
inline Result<std::vector<Elf64NoteSegment>>
parse_elf64_note_segments(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers)
{
    constexpr std::uint32_t pt_note = 4;

    std::vector<Elf64NoteSegment> result;

    for (std::size_t index = 0;
         index < program_headers.size();
         ++index) {

        const auto& segment = program_headers[index];

        if (segment.type != pt_note) {
            continue;
        }

        auto notes_result =
            detail::parse_elf64_note_segment(
                image,
                segment
            );

        if (!notes_result) {
            return std::unexpected(notes_result.error());
        }

        Elf64NoteSegment note_segment{};

        note_segment.program_header_index = index;
        note_segment.notes = std::move(*notes_result);

        result.push_back(std::move(note_segment));
    }

    return result;
}

} // namespace e3fc::formats::elf
