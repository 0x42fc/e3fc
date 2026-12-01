// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once
#include <utility>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "e3fc/formats/elf/elf_note_parser.hpp"

namespace e3fc::formats::elf
{

struct Elf64GnuBuildId
{
    std::size_t program_header_index = 0;

    // Raw build ID bytes.
    std::vector<std::byte> bytes;
};

namespace detail
{

[[nodiscard]]
inline bool is_elf64_gnu_note_owner(
    const std::vector<std::byte>& name) noexcept
{
    // GNU note owner name is "GNU\0".
    return name.size() == 4 &&
           name[0] == std::byte{0x47} &&
           name[1] == std::byte{0x4E} &&
           name[2] == std::byte{0x55} &&
           name[3] == std::byte{0x00};
}

} // namespace detail

[[nodiscard]]
inline std::vector<Elf64GnuBuildId>
parse_elf64_gnu_build_ids(
    const std::vector<Elf64NoteSegment>& note_segments)
{
    constexpr std::uint32_t nt_gnu_build_id = 3;

    std::vector<Elf64GnuBuildId> build_ids;

    for (const auto& segment : note_segments) {

        for (const auto& note : segment.notes) {

            if (note.type != nt_gnu_build_id) {
                continue;
            }

            if (!detail::is_elf64_gnu_note_owner(note.name)) {
                continue;
            }

            build_ids.push_back({
                .program_header_index =
                    segment.program_header_index,
                .bytes = note.descriptor
            });
        }
    }

    return build_ids;
}

} // namespace e3fc::formats::elf
