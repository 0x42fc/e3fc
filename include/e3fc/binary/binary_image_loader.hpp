// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <filesystem>
#include <utility>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/binary/file_loader.hpp"
#include "e3fc/core/result.hpp"

namespace e3fc::binary {

[[nodiscard]]
Result<BinaryImage> load_binary_image(
    const std::filesystem::path& file_path)
{
    auto loaded_data = load_file(file_path);

    if (!loaded_data) {
        return std::unexpected(loaded_data.error());
    }

    return BinaryImage(std::move(*loaded_data));
}

} // namespace e3fc::binary
