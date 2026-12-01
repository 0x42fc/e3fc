// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <utility>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_header.hpp"
#include "e3fc/formats/elf/elf_header_parser.hpp"

#include "e3fc/formats/elf/elf_program_header.hpp"
#include "e3fc/formats/elf/elf_program_header_parser.hpp"
#include "e3fc/formats/elf/elf_segment_validator.hpp"

#include "e3fc/formats/elf/elf_section_header.hpp"
#include "e3fc/formats/elf/elf_section_header_parser.hpp"
#include "e3fc/formats/elf/elf_section_validator.hpp"

#include "e3fc/formats/elf/elf_section_info.hpp"
#include "e3fc/formats/elf/elf_section_info_builder.hpp"

#include "e3fc/formats/elf/elf_string_table_parser.hpp"
#include "e3fc/formats/elf/elf_symbol_tables_inspector.hpp"

#include "e3fc/formats/elf/elf_note_parser.hpp"
#include "e3fc/formats/elf/elf_gnu_build_id_parser.hpp"

#include "e3fc/formats/elf/elf_gnu_property_parser.hpp"
#include "e3fc/formats/elf/elf_gnu_property_analyzer.hpp"

#include "e3fc/formats/elf/elf_tls_analyzer.hpp"
#include "e3fc/formats/elf/elf_dynamic_analyzer.hpp"

#include "e3fc/formats/elf/elf_code_analyzer.hpp"

namespace e3fc::formats::elf {

struct Elf64Inspection {
    Elf64Header header{};

    std::vector<Elf64ProgramHeader> program_headers;

    std::vector<Elf64SectionInfo> sections;

    std::vector<Elf64SymbolTableInfo> symbol_tables;

    // ELF note segments.
    std::vector<Elf64NoteSegment> note_segments;

    // GNU Build IDs.
    std::vector<Elf64GnuBuildId> gnu_build_ids;

    // GNU property segments.
    std::vector<Elf64GnuPropertySegment> gnu_property_segments;

    // Decoded x86-64 GNU security properties.
    std::vector<Elf64X86GnuFeatureProperties>
        x86_gnu_feature_properties;

    // Thread-local storage segments.
    std::vector<Elf64TlsSegmentInfo> tls_segments;

    // Dynamic metadata, dependencies and relocations.
    std::vector<Elf64DynamicAnalysis> dynamic_segments;

    // Decoded instructions from executable sections.
    std::vector<Elf64CodeSectionAnalysis> code_sections;
};

[[nodiscard]]
inline Result<Elf64Inspection> inspect_elf64(
    const binary::BinaryImage& image)
{
    // 1. Parse ELF header.
    auto header_result = parse_elf64_header(image);

    if (!header_result) {
        return std::unexpected(header_result.error());
    }

    Elf64Inspection inspection{};
    inspection.header = *header_result;

    // 2. Parse program headers.
    auto program_headers_result =
        parse_elf64_program_headers(
            image,
            inspection.header
        );

    if (!program_headers_result) {
        return std::unexpected(program_headers_result.error());
    }

    // 3. Validate program headers.
    for (const auto& segment : *program_headers_result) {
        auto validation =
            validate_elf64_segment(image, segment);

        if (!validation) {
            return std::unexpected(validation.error());
        }
    }

    inspection.program_headers =
        std::move(*program_headers_result);

    // 4. Parse PT_NOTE segments.
    auto notes_result =
        parse_elf64_note_segments(
            image,
            inspection.program_headers
        );

    if (!notes_result) {
        return std::unexpected(notes_result.error());
    }

    inspection.note_segments =
        std::move(*notes_result);

    // 5. Extract GNU Build IDs.
    inspection.gnu_build_ids =
        parse_elf64_gnu_build_ids(
            inspection.note_segments
        );

    // 6. Parse PT_GNU_PROPERTY segments.
    auto properties_result =
        parse_elf64_gnu_property_segments(
            image,
            inspection.program_headers
        );

    if (!properties_result) {
        return std::unexpected(properties_result.error());
    }

    inspection.gnu_property_segments =
        std::move(*properties_result);

    // 7. Analyze x86-64 GNU feature properties.
    if (inspection.header.machine == 62) {
        auto feature_result =
            analyze_elf64_x86_gnu_properties(
                inspection.gnu_property_segments
            );

        if (!feature_result) {
            return std::unexpected(feature_result.error());
        }

        inspection.x86_gnu_feature_properties =
            std::move(*feature_result);
    }

    // 8. Analyze PT_TLS segments.
    auto tls_result =
        analyze_elf64_tls_segments(
            image,
            inspection.program_headers
        );

    if (!tls_result) {
        return std::unexpected(tls_result.error());
    }

    inspection.tls_segments =
        std::move(*tls_result);

    // 9. Analyze dynamic segments and relocations.
    auto dynamic_result =
        analyze_elf64_dynamic_segments(
            image,
            inspection.program_headers,
            inspection.header.machine
        );

    if (!dynamic_result) {
        return std::unexpected(dynamic_result.error());
    }

    inspection.dynamic_segments =
        std::move(*dynamic_result);

    // 10. Parse section headers.
    auto section_headers_result =
        parse_elf64_section_headers(
            image,
            inspection.header
        );

    if (!section_headers_result) {
        return std::unexpected(section_headers_result.error());
    }

    // Segment-based analysis is complete even without sections.
    if (section_headers_result->empty()) {
        return inspection;
    }

    // 11. Validate section headers.
    for (const auto& section : *section_headers_result) {
        auto validation =
            validate_elf64_section(image, section);

        if (!validation) {
            return std::unexpected(validation.error());
        }
    }

    // 12. Parse section-name string table.
    auto string_table_result =
        parse_elf64_section_name_table(
            image,
            inspection.header,
            *section_headers_result
        );

    if (!string_table_result) {
        return std::unexpected(string_table_result.error());
    }

    // 13. Build section information.
    auto section_info_result =
        build_elf64_section_info(
            *section_headers_result,
            *string_table_result
        );

    if (!section_info_result) {
        return std::unexpected(section_info_result.error());
    }

    inspection.sections =
        std::move(*section_info_result);

    // 14. Decode executable sections.
    auto code_result =
        analyze_elf64_executable_sections(
            image,
            inspection.sections,
            inspection.header.machine
        );

    if (!code_result) {
        return std::unexpected(code_result.error());
    }

    inspection.code_sections =
        std::move(*code_result);

    // 15. Inspect symbol tables.
    auto symbol_tables_result =
        inspect_elf64_symbol_tables(
            image,
            *section_headers_result
        );

    if (!symbol_tables_result) {
        return std::unexpected(symbol_tables_result.error());
    }

    inspection.symbol_tables =
        std::move(*symbol_tables_result);

    return inspection;
}

} // namespace e3fc::formats::elf
