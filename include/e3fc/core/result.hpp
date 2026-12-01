// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <expected>
#include <utility>

#include "e3fc/core/error.hpp"

namespace e3fc {

template <typename T>
using Result = std::expected<T, Error>;

template <typename T>
Result<T> make_error(ErrorCode code, std::string message)
{
    return std::unexpected(
        Error{
            .code = code,
            .message = std::move(message)
        }
    );
}

} // namespace e3fc