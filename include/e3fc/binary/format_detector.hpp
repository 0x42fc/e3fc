// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>

#include "e3fc/binary/binary_format.hpp"
#include "e3fc/binary/binary_image.hpp"

namespace e3fc::binary {

[[nodiscard]]
BinaryFormat detect_binary_format(const BinaryImage& image) noexcept
{
    const auto data = image.bytes();

    // ELF identification starts with four signature bytes.
    constexpr std::uint8_t elf_signature[] = {
        0x7F, 0x45, 0x4C, 0x46
    };

    if (data.size() >= 4) {
        bool is_elf = true;

        for (std::size_t index = 0; index < 4; ++index) {
            if (std::to_integer<std::uint8_t>(data[index]) !=
                elf_signature[index]) {
                is_elf = false;
                break;
            }
        }

        if (is_elf) {
            return BinaryFormat::elf;
        }
    }

    // PE files begin with the DOS MZ signature.
    if (data.size() < 0x40) {
        return BinaryFormat::unknown;
    }

    const auto first_byte = std::to_integer<std::uint8_t>(data[0]);
    const auto second_byte = std::to_integer<std::uint8_t>(data[1]);

    if (first_byte != 0x4D || second_byte != 0x5A) {
        return BinaryFormat::unknown;
    }

    // The PE header offset is stored at DOS header offset 0x3C.
    const std::uint32_t pe_offset =
        std::to_integer<std::uint8_t>(data[0x3C]) |
        (static_cast<std::uint32_t>(
            std::to_integer<std::uint8_t>(data[0x3D])) << 8) |
        (static_cast<std::uint32_t>(
            std::to_integer<std::uint8_t>(data[0x3E])) << 16) |
        (static_cast<std::uint32_t>(
            std::to_integer<std::uint8_t>(data[0x3F])) << 24);

    if (pe_offset > data.size() ||
        data.size() - pe_offset < 4) {
        return BinaryFormat::unknown;
    }

    constexpr std::uint8_t pe_signature[] = {
        0x50, 0x45, 0x00, 0x00
    };

    for (std::size_t index = 0; index < 4; ++index) {
        if (std::to_integer<std::uint8_t>(
                data[pe_offset + index]) != pe_signature[index]) {
            return BinaryFormat::unknown;
        }
    }

    return BinaryFormat::pe;
}

} // namespace e3fc::binary
