// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "e3fc/core/result.hpp"

namespace e3fc::binary {

[[nodiscard]]
Result<std::vector<std::byte>> load_file(
    const std::filesystem::path& file_path)
{
    std::ifstream input(file_path, std::ios::binary);

    if (!input.is_open()) {
        return make_error<std::vector<std::byte>>(
            ErrorCode::io_error,
            "Could not open file: " + file_path.string()
        );
    }

    std::error_code filesystem_error;

    const std::uintmax_t file_size =
        std::filesystem::file_size(file_path, filesystem_error);

    if (filesystem_error) {
        return make_error<std::vector<std::byte>>(
            ErrorCode::io_error,
            "Could not determine file size: " + file_path.string()
        );
    }

    if (file_size > std::numeric_limits<std::size_t>::max()) {
        return make_error<std::vector<std::byte>>(
            ErrorCode::out_of_bounds,
            "File is too large for this system."
        );
    }

    if (file_size >
        static_cast<std::uintmax_t>(
            std::numeric_limits<std::streamsize>::max())) {

        return make_error<std::vector<std::byte>>(
            ErrorCode::out_of_bounds,
            "File exceeds the supported read size."
        );
    }

    std::vector<std::byte> file_data;

    if (file_size > file_data.max_size()) {
        return make_error<std::vector<std::byte>>(
            ErrorCode::out_of_bounds,
            "File exceeds the maximum supported buffer size."
        );
    }

    try {
        file_data.resize(static_cast<std::size_t>(file_size));
    }
    catch (const std::bad_alloc&) {
        return make_error<std::vector<std::byte>>(
            ErrorCode::internal_error,
            "Not enough memory to load the file."
        );
    }

    if (!file_data.empty()) {
        input.read(
            reinterpret_cast<char*>(file_data.data()),
            static_cast<std::streamsize>(file_data.size())
        );

        if (input.gcount() !=
            static_cast<std::streamsize>(file_data.size())) {

            return make_error<std::vector<std::byte>>(
                ErrorCode::io_error,
                "File could not be read completely."
            );
        }
    }

    return file_data;
}

} // namespace e3fc::binary
