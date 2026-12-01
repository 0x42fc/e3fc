// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <optional>
#include <string>
#include <vector>
#include <utility>

#include "e3fc/core/address.hpp"
#include "e3fc/core/error.hpp"

namespace e3fc {

enum class DiagnosticSeverity {
    note,
    warning,
    error
};

struct Diagnostic {
    DiagnosticSeverity severity;
    std::string message;

    std::optional<VirtualAddress> address;
};

class Diagnostics {
public:
    void add(Diagnostic diagnostic)
    {
        entries_.push_back(std::move(diagnostic));
    }

    [[nodiscard]]
    const std::vector<Diagnostic>& entries() const noexcept
    {
        return entries_;
    }

    [[nodiscard]]
    bool has_errors() const noexcept
    {
        for (const Diagnostic& diagnostic : entries_) {
            if (diagnostic.severity == DiagnosticSeverity::error) {
                return true;
            }
        }

        return false;
    }

private:
    std::vector<Diagnostic> entries_;
};

} // namespace e3fc