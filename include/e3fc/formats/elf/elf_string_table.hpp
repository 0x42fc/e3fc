// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <string>
#include <string_view>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/result.hpp"

namespace e3fc::formats::elf {

class ElfStringTable {
public:
    explicit ElfStringTable(std::string_view data)
        : data_(data)
    {
    }

    [[nodiscard]]
    Result<std::string> get_string(std::size_t offset) const
    {
        if (offset >= data_.size()) {
            return make_error<std::string>(
                ErrorCode::out_of_bounds,
                "String-table offset is outside the table."
            );
        }

        const std::size_t end = data_.find('\0', offset);

        if (end == std::string_view::npos) {
            return make_error<std::string>(
                ErrorCode::malformed_binary,
                "String is not null-terminated."
            );
        }

        return std::string(data_.substr(offset, end - offset));
    }

private:
    std::string_view data_;
};

} // namespace e3fc::formats::elf
