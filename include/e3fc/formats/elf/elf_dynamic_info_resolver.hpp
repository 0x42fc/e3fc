// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "e3fc/core/result.hpp"
#include "e3fc/formats/elf/elf_dynamic_info.hpp"
#include "e3fc/formats/elf/elf_dynamic_string_table.hpp"

namespace e3fc::formats::elf {

struct Elf64ResolvedDynamicInfo {
    std::vector<std::string> needed_libraries;

    std::optional<std::string> shared_object_name;

    std::optional<std::string> rpath;

    std::optional<std::string> runpath;
};

[[nodiscard]]
Result<Elf64ResolvedDynamicInfo> resolve_elf64_dynamic_info(
    const Elf64DynamicInfo& dynamic_info,
    const Elf64DynamicStringTable& string_table)
{
    Elf64ResolvedDynamicInfo resolved{};

    // Resolve one dynamic string-table offset.
    auto resolve_string =
        [&](std::uint64_t offset) -> Result<std::string> {

        if (offset > std::numeric_limits<std::size_t>::max()) {
            return make_error<std::string>(
                ErrorCode::out_of_bounds,
                "Dynamic string-table offset is too large."
            );
        }

        return string_table.get_string(offset);
    };

    // Resolve all DT_NEEDED entries.
    resolved.needed_libraries.reserve(
        dynamic_info.needed_offsets.size()
    );

    for (const auto offset : dynamic_info.needed_offsets) {
        auto name_result = resolve_string(offset);

        if (!name_result) {
            return std::unexpected(name_result.error());
        }

        resolved.needed_libraries.push_back(
            std::move(*name_result)
        );
    }

    // Resolve DT_SONAME.
    if (dynamic_info.shared_object_name_offset) {
        auto name_result =
            resolve_string(*dynamic_info.shared_object_name_offset);

        if (!name_result) {
            return std::unexpected(name_result.error());
        }

        resolved.shared_object_name =
            std::move(*name_result);
    }

    // Resolve DT_RPATH.
    if (dynamic_info.rpath_offset) {
        auto path_result =
            resolve_string(*dynamic_info.rpath_offset);

        if (!path_result) {
            return std::unexpected(path_result.error());
        }

        resolved.rpath =
            std::move(*path_result);
    }

    // Resolve DT_RUNPATH.
    if (dynamic_info.runpath_offset) {
        auto path_result =
            resolve_string(*dynamic_info.runpath_offset);

        if (!path_result) {
            return std::unexpected(path_result.error());
        }

        resolved.runpath =
            std::move(*path_result);
    }

    return resolved;
}

} // namespace e3fc::formats::elf
