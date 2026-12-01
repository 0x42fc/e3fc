// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace e3fc::binary {

class BinaryImage {
public:
    explicit BinaryImage(std::vector<std::byte> data)
        : data_(std::move(data))
    {
    }

    [[nodiscard]]
    std::size_t size() const noexcept
    {
        return data_.size();
    }

    [[nodiscard]]
    bool empty() const noexcept
    {
        return data_.empty();
    }

    [[nodiscard]]
    std::span<const std::byte> bytes() const noexcept
    {
        return data_;
    }

private:
    std::vector<std::byte> data_;
};

} // namespace e3fc::binary
