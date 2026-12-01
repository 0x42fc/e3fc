// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <array>
#include <cstdint>

namespace e3fc::formats::elf {

struct Elf64Header {
    std::array<std::uint8_t, 16> identification{};

    std::uint16_t file_type = 0;
    std::uint16_t machine = 0;
    std::uint32_t version = 0;

    std::uint64_t entry_point = 0;
    std::uint64_t program_header_offset = 0;
    std::uint64_t section_header_offset = 0;

    std::uint32_t flags = 0;

    std::uint16_t header_size = 0;
    std::uint16_t program_header_entry_size = 0;
    std::uint16_t program_header_count = 0;

    std::uint16_t section_header_entry_size = 0;
    std::uint16_t section_header_count = 0;
    std::uint16_t section_name_string_table_index = 0;
};

} // namespace e3fc::formats::elf
