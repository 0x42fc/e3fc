// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_program_header.hpp"

#include "e3fc/formats/elf/elf_dynamic_entry.hpp"
#include "e3fc/formats/elf/elf_dynamic_entry_parser.hpp"

#include "e3fc/formats/elf/elf_dynamic_info.hpp"
#include "e3fc/formats/elf/elf_dynamic_info_parser.hpp"
#include "e3fc/formats/elf/elf_dynamic_info_resolver.hpp"

#include "e3fc/formats/elf/elf_dynamic_string_table.hpp"

#include "e3fc/formats/elf/elf_dynamic_symbol_table_analyzer.hpp"
#include "e3fc/formats/elf/elf_dynamic_symbol_version.hpp"
#include "e3fc/formats/elf/elf_dynamic_symbol_version_parser.hpp"
#include "e3fc/formats/elf/elf_dynamic_symbol_version_resolver.hpp"
#include "e3fc/formats/elf/elf_dynamic_version_requirement_parser.hpp"
#include "e3fc/formats/elf/elf_dynamic_version_definition_parser.hpp"

#include "e3fc/formats/elf/elf_dynamic_relocation.hpp"
#include "e3fc/formats/elf/elf_dynamic_relocation_parser.hpp"
#include "e3fc/formats/elf/elf_relocation_analyzer.hpp"
#include "e3fc/formats/elf/elf_relocation_symbol_resolver.hpp"
#include "e3fc/formats/elf/elf_relocation_version_resolver.hpp"

namespace e3fc::formats::elf {

struct Elf64DynamicRelocationAnalysis {
    std::optional<std::vector<Elf64X86_64RelocationAnalysis>> rel;
    std::optional<std::vector<Elf64X86_64RelocationAnalysis>> rela;

    std::optional<std::vector<Elf64X86_64RelocationAnalysis>> plt_rel;
    std::optional<std::vector<Elf64X86_64RelocationAnalysis>> plt_rela;
};

struct Elf64DynamicAnalysis {
    std::size_t program_header_index = 0;

    // Original entries, including unknown tags.
    std::vector<Elf64DynamicEntry> entries;

    // Structured dynamic metadata.
    Elf64DynamicInfo info;

    // Owned dynamic strings.
    std::optional<Elf64DynamicStringTable> string_table;
    std::optional<Elf64ResolvedDynamicInfo> resolved_info;

    // SysV/GNU hash information and discovered dynamic symbols.
    Elf64DynamicHashAnalysis hash_tables;
    std::optional<Elf64DynamicSymbolTable> symbol_table;

    // Parsed dynamic symbol version information.
    std::optional<Elf64DynamicSymbolVersionInfo>
        symbol_version_info;

    // Version information resolved for each dynamic symbol.
    std::optional<std::vector<Elf64ResolvedDynamicSymbolVersion>>
        resolved_symbol_versions;

    // Raw relocation records.
    Elf64DynamicRelocations relocations;

    // x86-64-specific relocation interpretation.
    std::optional<Elf64DynamicRelocationAnalysis>
        x86_64_relocation_analysis;

    // Relocations connected to their dynamic symbols.
    Elf64ResolvedDynamicRelocations resolved_relocations;

    // Relocations connected to their symbol versions.
    Elf64VersionedDynamicRelocations versioned_relocations;
};

[[nodiscard]]
inline Result<std::vector<Elf64DynamicAnalysis>>
analyze_elf64_dynamic_segments(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    std::uint16_t machine = 0)
{
    constexpr std::uint32_t pt_dynamic = 2;
    constexpr std::uint16_t em_x86_64 = 62;

    std::vector<Elf64DynamicAnalysis> analyses;

    for (std::size_t index = 0;
         index < program_headers.size();
         ++index) {

        const auto& segment = program_headers[index];

        if (segment.type != pt_dynamic) {
            continue;
        }

        // 1. Parse raw dynamic entries.
        auto entries_result =
            parse_elf64_dynamic_entries(image, segment);

        if (!entries_result) {
            return std::unexpected(entries_result.error());
        }

        // 2. Decode recognized dynamic metadata.
        auto info_result =
            parse_elf64_dynamic_info(*entries_result);

        if (!info_result) {
            return std::unexpected(info_result.error());
        }

        Elf64DynamicAnalysis analysis{};

        analysis.program_header_index = index;
        analysis.entries = std::move(*entries_result);
        analysis.info = std::move(*info_result);

        const auto& info = analysis.info;

        // 3. Validate version-table metadata.

        const bool has_requirement_address =
            info.version_requirement_table_address.has_value();

        const bool has_requirement_count =
            info.version_requirement_count.has_value();

        if (has_requirement_address != has_requirement_count) {
            return make_error<std::vector<Elf64DynamicAnalysis>>(
                ErrorCode::malformed_binary,
                "ELF version requirement metadata is incomplete."
            );
        }

        const bool has_definition_address =
            info.version_definition_table_address.has_value();

        const bool has_definition_count =
            info.version_definition_count.has_value();

        if (has_definition_address != has_definition_count) {
            return make_error<std::vector<Elf64DynamicAnalysis>>(
                ErrorCode::malformed_binary,
                "ELF version definition metadata is incomplete."
            );
        }

        // 4. Resolve dynamic strings.
        const bool has_version_string_references =
            has_requirement_address ||
            has_definition_address;

        const bool has_string_references =
            !info.needed_offsets.empty() ||
            info.shared_object_name_offset.has_value() ||
            info.rpath_offset.has_value() ||
            info.runpath_offset.has_value() ||
            has_version_string_references;

        const bool has_string_table_metadata =
            info.string_table_address.has_value() ||
            info.string_table_size.has_value();

        if (has_string_references || has_string_table_metadata) {

            if (!info.string_table_address ||
                !info.string_table_size) {

                return make_error<std::vector<Elf64DynamicAnalysis>>(
                    ErrorCode::malformed_binary,
                    "Dynamic string-table metadata is incomplete."
                );
            }

            auto string_table_result =
                parse_elf64_dynamic_string_table(
                    image,
                    program_headers,
                    info
                );

            if (!string_table_result) {
                return std::unexpected(string_table_result.error());
            }

            analysis.string_table =
                std::move(*string_table_result);

            auto resolved_result =
                resolve_elf64_dynamic_info(
                    info,
                    *analysis.string_table
                );

            if (!resolved_result) {
                return std::unexpected(resolved_result.error());
            }

            analysis.resolved_info =
                std::move(*resolved_result);
        }

        // 5. Parse SysV and GNU hash tables.
        auto hash_result =
            analyze_elf64_dynamic_hash_tables(
                image,
                program_headers,
                info
            );

        if (!hash_result) {
            return std::unexpected(hash_result.error());
        }

        analysis.hash_tables = std::move(*hash_result);

        // 6. Validate dynamic symbol-table metadata.
        const bool has_symbol_address =
            info.symbol_table_address.has_value();

        const bool has_symbol_entry_size =
            info.symbol_entry_size.has_value();

        if (has_symbol_address != has_symbol_entry_size) {
            return make_error<std::vector<Elf64DynamicAnalysis>>(
                ErrorCode::malformed_binary,
                "Dynamic symbol-table metadata is incomplete."
            );
        }

        // A hash table describes the dynamic symbol table.
        if (analysis.hash_tables.symbol_count) {

            if (!has_symbol_address) {
                return make_error<std::vector<Elf64DynamicAnalysis>>(
                    ErrorCode::malformed_binary,
                    "Dynamic hash table exists without DT_SYMTAB metadata."
                );
            }

            if (!analysis.string_table) {
                return make_error<std::vector<Elf64DynamicAnalysis>>(
                    ErrorCode::malformed_binary,
                    "Dynamic symbols cannot be resolved without DT_STRTAB."
                );
            }

            // 7. Parse the dynamic symbol table.
            auto symbols_result =
                parse_elf64_dynamic_symbol_table(
                    image,
                    program_headers,
                    info,
                    *analysis.string_table,
                    *analysis.hash_tables.symbol_count
                );

            if (!symbols_result) {
                return std::unexpected(symbols_result.error());
            }

            analysis.symbol_table =
                std::move(*symbols_result);
        }

        // 8. Parse dynamic symbol version information.
        Elf64DynamicSymbolVersionInfo version_info{};

        bool has_version_information = false;

        // DT_VERSYM: one entry per dynamic symbol.
        if (info.version_symbol_table_address) {

            if (!analysis.hash_tables.symbol_count) {
                return make_error<std::vector<Elf64DynamicAnalysis>>(
                    ErrorCode::malformed_binary,
                    "DT_VERSYM exists but the dynamic symbol count is unknown."
                );
            }

            if (!analysis.symbol_table) {
                return make_error<std::vector<Elf64DynamicAnalysis>>(
                    ErrorCode::malformed_binary,
                    "DT_VERSYM exists but the dynamic symbol table is unavailable."
                );
            }

            auto versions_result =
                parse_elf64_symbol_versions(
                    image,
                    program_headers,
                    *info.version_symbol_table_address,
                    *analysis.hash_tables.symbol_count
                );

            if (!versions_result) {
                return std::unexpected(versions_result.error());
            }

            version_info.symbol_versions =
                std::move(*versions_result);

            has_version_information = true;
        }

        // DT_VERNEED / DT_VERNEEDNUM.
        if (info.version_requirement_table_address) {

            if (!analysis.string_table) {
                return make_error<std::vector<Elf64DynamicAnalysis>>(
                    ErrorCode::malformed_binary,
                    "Version requirements cannot be resolved without DT_STRTAB."
                );
            }

            auto requirements_result =
                parse_elf64_version_requirements(
                    image,
                    program_headers,
                    *analysis.string_table,
                    *info.version_requirement_table_address,
                    *info.version_requirement_count
                );

            if (!requirements_result) {
                return std::unexpected(requirements_result.error());
            }

            version_info.requirements =
                std::move(*requirements_result);

            has_version_information = true;
        }

        // DT_VERDEF / DT_VERDEFNUM.
        if (info.version_definition_table_address) {

            if (!analysis.string_table) {
                return make_error<std::vector<Elf64DynamicAnalysis>>(
                    ErrorCode::malformed_binary,
                    "Version definitions cannot be resolved without DT_STRTAB."
                );
            }

            auto definitions_result =
                parse_elf64_version_definitions(
                    image,
                    program_headers,
                    *analysis.string_table,
                    *info.version_definition_table_address,
                    *info.version_definition_count
                );

            if (!definitions_result) {
                return std::unexpected(definitions_result.error());
            }

            version_info.definitions =
                std::move(*definitions_result);

            has_version_information = true;
        }

        if (has_version_information) {
            analysis.symbol_version_info =
                std::move(version_info);
        }

        // 9. Resolve version indexes against requirements
        // and definitions for each dynamic symbol.
        if (info.version_symbol_table_address) {

            if (!analysis.symbol_version_info ||
                !analysis.symbol_table) {

                return make_error<std::vector<Elf64DynamicAnalysis>>(
                    ErrorCode::internal_error,
                    "Dynamic symbol versioning prerequisites are unavailable."
                );
            }

            auto resolved_versions_result =
                resolve_elf64_dynamic_symbol_versions(
                    *analysis.symbol_table,
                    *analysis.symbol_version_info
                );

            if (!resolved_versions_result) {
                return std::unexpected(
                    resolved_versions_result.error()
                );
            }

            analysis.resolved_symbol_versions =
                std::move(*resolved_versions_result);
        }

        // 10. Parse REL, RELA and PLT relocations.
        auto relocations_result =
            parse_elf64_dynamic_relocations(
                image,
                program_headers,
                info
            );

        if (!relocations_result) {
            return std::unexpected(relocations_result.error());
        }

        analysis.relocations =
            std::move(*relocations_result);

        // 11. Decode architecture-specific relocation types.
        if (machine == em_x86_64) {
            Elf64DynamicRelocationAnalysis decoded{};

            if (analysis.relocations.rel) {
                decoded.rel =
                    analyze_elf64_x86_64_relocations(
                        *analysis.relocations.rel
                    );
            }

            if (analysis.relocations.rela) {
                decoded.rela =
                    analyze_elf64_x86_64_relocations(
                        *analysis.relocations.rela
                    );
            }

            if (analysis.relocations.plt_rel) {
                decoded.plt_rel =
                    analyze_elf64_x86_64_relocations(
                        *analysis.relocations.plt_rel
                    );
            }

            if (analysis.relocations.plt_rela) {
                decoded.plt_rela =
                    analyze_elf64_x86_64_relocations(
                        *analysis.relocations.plt_rela
                    );
            }

            analysis.x86_64_relocation_analysis =
                std::move(decoded);
        }

        // 12. Resolve relocation symbol references.
        auto resolved_relocations_result =
            resolve_elf64_dynamic_relocation_symbols(
                analysis.relocations,
                analysis.symbol_table,
                machine
            );

        if (!resolved_relocations_result) {
            return std::unexpected(
                resolved_relocations_result.error()
            );
        }

        analysis.resolved_relocations =
            std::move(*resolved_relocations_result);

        // 13. Associate relocations with symbol versions.
        auto versioned_relocations_result =
            resolve_elf64_relocation_versions(
                analysis.resolved_relocations,
                analysis.resolved_symbol_versions
            );

        if (!versioned_relocations_result) {
            return std::unexpected(
                versioned_relocations_result.error()
            );
        }

        analysis.versioned_relocations =
            std::move(*versioned_relocations_result);

        analyses.push_back(std::move(analysis));
    }

    return analyses;
}

} // namespace e3fc::formats::elf
