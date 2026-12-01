// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "e3fc/architecture/x86_64/decoder.hpp"

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_section_info.hpp"

namespace e3fc::formats::elf
{

inline constexpr std::uint64_t elf_shf_execinstr = 0x4;
inline constexpr std::uint32_t elf_sht_nobits = 8;
inline constexpr std::uint16_t elf_em_x86_64 = 62;

struct Elf64CodeSectionAnalysis
{
    std::size_t section_index = 0;

    std::string section_name;

    std::uint64_t virtual_address = 0;
    std::uint64_t file_offset = 0;
    std::uint64_t file_size = 0;

    // Number of bytes successfully decoded.
    std::uint64_t decoded_size = 0;

    // Decoded instructions in their original order.
    std::vector<architecture::x86_64::X86Instruction>
        instructions;

    // False when decoding stopped at an unsupported or malformed
    // instruction. Successfully decoded instructions are preserved.
    bool decoding_complete = true;

    std::optional<std::string> decoding_error;
};

namespace detail
{

[[nodiscard]]
inline Result<Elf64CodeSectionAnalysis>
analyze_elf64_code_section(
    const binary::BinaryImage& image,
    const Elf64SectionInfo& section,
    std::size_t section_index)
{
    const std::uint64_t image_size = image.bytes().size();

    if (section.offset > image_size) {
        return make_error<Elf64CodeSectionAnalysis>(
            ErrorCode::out_of_bounds,
            "Executable section offset exceeds binary size."
        );
    }

    if (section.size > image_size - section.offset) {
        return make_error<Elf64CodeSectionAnalysis>(
            ErrorCode::out_of_bounds,
            "Executable section extends beyond binary bounds."
        );
    }

    if (section.size >
        std::numeric_limits<std::size_t>::max()) {

        return make_error<Elf64CodeSectionAnalysis>(
            ErrorCode::out_of_bounds,
            "Executable section exceeds host addressable size."
        );
    }

    if (section.size != 0 &&
        section.address >
            std::numeric_limits<std::uint64_t>::max() -
                (section.size - 1)) {

        return make_error<Elf64CodeSectionAnalysis>(
            ErrorCode::out_of_bounds,
            "Executable section virtual address range overflows."
        );
    }

    Elf64CodeSectionAnalysis analysis{};

    analysis.section_index = section_index;
    analysis.section_name = section.name;
    analysis.virtual_address = section.address;
    analysis.file_offset = section.offset;
    analysis.file_size = section.size;

    if (section.size == 0) {
        return analysis;
    }

    const auto section_bytes =
        image.bytes().subspan(
            static_cast<std::size_t>(section.offset),
            static_cast<std::size_t>(section.size)
        );

    std::size_t offset = 0;

    while (offset < section_bytes.size()) {

        const std::uint64_t instruction_address =
            section.address + static_cast<std::uint64_t>(offset);

        auto instruction_result =
            architecture::x86_64::decode_x86_64_instruction(
                section_bytes.subspan(offset),
                instruction_address
            );

        if (!instruction_result) {

            analysis.decoding_complete = false;

            analysis.decoding_error =
                instruction_result.error().message;

            break;
        }

        const auto& instruction = *instruction_result;

        if (instruction.length == 0 ||
            instruction.length > section_bytes.size() - offset) {

            analysis.decoding_complete = false;

            analysis.decoding_error =
                "Decoder returned an invalid instruction length.";

            break;
        }

        offset += instruction.length;

        analysis.decoded_size = offset;

        analysis.instructions.push_back(
            std::move(*instruction_result)
        );
    }

    return analysis;
}

} // namespace detail

[[nodiscard]]
inline Result<std::vector<Elf64CodeSectionAnalysis>>
analyze_elf64_executable_sections(
    const binary::BinaryImage& image,
    const std::vector<Elf64SectionInfo>& sections,
    std::uint16_t machine)
{
    std::vector<Elf64CodeSectionAnalysis> analyses;

    // This decoder currently targets x86-64 only.
    if (machine != elf_em_x86_64) {
        return analyses;
    }

    for (std::size_t index = 0;
         index < sections.size();
         ++index) {

        const auto& section = sections[index];

        // Ignore sections that are not executable.
        if ((section.flags & elf_shf_execinstr) == 0) {
            continue;
        }

        // SHT_NOBITS occupies memory but has no file contents.
        if (section.type == elf_sht_nobits) {
            continue;
        }

        auto analysis_result =
            detail::analyze_elf64_code_section(
                image,
                section,
                index
            );

        if (!analysis_result) {
            return std::unexpected(analysis_result.error());
        }

        analyses.push_back(
            std::move(*analysis_result)
        );
    }

    return analyses;
}

} // namespace e3fc::formats::elf
