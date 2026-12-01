// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>
#include <string>

namespace e3fc::formats::elf {

struct Elf64SectionInfo {
    std::string name;

    std::uint32_t type = 0;
    std::uint64_t flags = 0;

    std::uint64_t address = 0;
    std::uint64_t offset = 0;
    std::uint64_t size = 0;

    std::uint64_t address_alignment = 0;
    std::uint64_t entry_size = 0;
};

} // namespace e3fc::formats::elf
