// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "e3fc/core/result.hpp"

namespace e3fc {

class ByteReader {
public:
    explicit ByteReader(std::span<const std::byte> data) noexcept
        : data_(data)
    {
    }

    [[nodiscard]]
    std::size_t position() const noexcept
    {
        return position_;
    }

    [[nodiscard]]
    std::size_t size() const noexcept
    {
        return data_.size();
    }

    [[nodiscard]]
    std::size_t remaining() const noexcept
    {
        return data_.size() - position_;
    }

    Result<void> seek(std::size_t new_position)
    {
        if (new_position > data_.size()) {
            return make_error<void>(
                ErrorCode::out_of_bounds,
                "Requested position is outside the binary."
            );
        }

        position_ = new_position;
        return {};
    }

    Result<void> skip(std::size_t byte_count)
    {
        if (byte_count > remaining()) {
            return make_error<void>(
                ErrorCode::out_of_bounds,
                "Cannot skip beyond the end of the binary."
            );
        }

        position_ += byte_count;
        return {};
    }

    Result<std::span<const std::byte>> read_bytes(
        std::size_t byte_count)
    {
        if (byte_count > remaining()) {
            return make_error<std::span<const std::byte>>(
                ErrorCode::out_of_bounds,
                "Not enough bytes available."
            );
        }

        auto result = data_.subspan(position_, byte_count);

        position_ += byte_count;

        return result;
    }

    Result<std::uint8_t> read_u8()
    {
        auto bytes = read_bytes(1);

        if (!bytes) {
            return std::unexpected(bytes.error());
        }

        return std::to_integer<std::uint8_t>((*bytes)[0]);
    }

    Result<std::uint16_t> read_u16_le()
    {
        return read_little_endian<std::uint16_t>();
    }

    Result<std::uint32_t> read_u32_le()
    {
        return read_little_endian<std::uint32_t>();
    }

    Result<std::uint64_t> read_u64_le()
    {
        return read_little_endian<std::uint64_t>();
    }

private:
    template <typename Integer>
    Result<Integer> read_little_endian()
    {
        auto bytes = read_bytes(sizeof(Integer));

        if (!bytes) {
            return std::unexpected(bytes.error());
        }

        std::uint64_t value = 0;

        for (std::size_t index = 0;
             index < sizeof(Integer);
             ++index) {

            const auto byte_value =
                std::to_integer<std::uint8_t>((*bytes)[index]);

            value |= static_cast<std::uint64_t>(byte_value)
                     << (index * 8);
        }

        return static_cast<Integer>(value);
    }

    std::span<const std::byte> data_;
    std::size_t position_ = 0;
};

} // namespace e3fc