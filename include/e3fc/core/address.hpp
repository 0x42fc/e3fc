// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>

namespace e3fc {

struct FileOffset {
    std::uint64_t value;
};

struct VirtualAddress {
    std::uint64_t value;
};

struct RelativeVirtualAddress {
    std::uint64_t value;
};

} // namespace e3fc