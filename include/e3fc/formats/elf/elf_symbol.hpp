// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>

namespace e3fc::formats::elf {

struct Elf64Symbol {
    std::uint32_t name = 0;

    std::uint8_t info = 0;
    std::uint8_t other = 0;

    std::uint16_t section_index = 0;

    std::uint64_t value = 0;
    std::uint64_t size = 0;
};

} // namespace e3fc::formats::elf
