// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <string_view>

namespace e3fc::binary {

enum class BinaryFormat {
    unknown,
    elf,
    pe
};

/* 
             BinaryImage
                  |
                  v
          Format detection
                  |
             +----+----+
             |         |
             v         v
            ELF       PE
             |         |
             v         v
         ELF parser  PE parser
*/ 


[[nodiscard]]
constexpr std::string_view format_name(BinaryFormat format) noexcept
{
    switch (format) {
        case BinaryFormat::elf:
            return "ELF";

        case BinaryFormat::pe:
            return "PE";

        case BinaryFormat::unknown:
            return "Unknown";
    }

    return "Unknown";
}

} // namespace e3fc::binary

