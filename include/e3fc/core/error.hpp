// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <string>

namespace e3fc {

enum class ErrorCode {
    invalid_argument,
    unsupported_format,
    malformed_binary,
    out_of_bounds,
    io_error,
    internal_error
};

struct Error {
    ErrorCode code;
    std::string message;
};

} // namespace e3fc