// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "e3fc/binary/binary_image.hpp"
#include "e3fc/core/byte_reader.hpp"
#include "e3fc/core/result.hpp"

#include "e3fc/formats/elf/elf_dynamic_info.hpp"
#include "e3fc/formats/elf/elf_dynamic_string_table.hpp"
#include "e3fc/formats/elf/elf_program_header.hpp"
#include "e3fc/formats/elf/elf_symbol.hpp"
#include "e3fc/formats/elf/elf_virtual_address_mapper.hpp"

namespace e3fc::formats::elf {

struct Elf64SysvHashTable {
    std::uint32_t bucket_count = 0;
    std::uint32_t symbol_count = 0;

    std::vector<std::uint32_t> buckets;
    std::vector<std::uint32_t> chains;
};

struct Elf64GnuHashTable {
    std::uint32_t bucket_count = 0;
    std::uint32_t symbol_offset = 0;
    std::uint32_t bloom_size = 0;
    std::uint32_t bloom_shift = 0;

    std::vector<std::uint32_t> buckets;

    // Derived from the highest symbol index in the hash chains.
    std::uint64_t symbol_count = 0;
};

struct Elf64DynamicHashAnalysis {
    std::optional<Elf64SysvHashTable> sysv;
    std::optional<Elf64GnuHashTable> gnu;

    // Available when at least one supported hash table exists.
    std::optional<std::uint64_t> symbol_count;
};

struct Elf64DynamicSymbol {
    std::uint32_t index = 0;
    Elf64Symbol symbol{};
    std::string name;
};

struct Elf64DynamicSymbolTable {
    std::uint64_t virtual_address = 0;
    std::vector<Elf64DynamicSymbol> symbols;
};

namespace detail {

[[nodiscard]]
inline Result<std::uint32_t> read_elf64_u32_at_virtual_address(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    std::uint64_t address)
{
    auto offset_result =
        map_elf64_virtual_address_to_file_offset(
            image,
            program_headers,
            address,
            4
        );

    if (!offset_result) {
        return std::unexpected(offset_result.error());
    }

    if (*offset_result > std::numeric_limits<std::size_t>::max()) {
        return make_error<std::uint32_t>(
            ErrorCode::out_of_bounds,
            "Hash-table file offset is too large."
        );
    }

    ByteReader reader(image.bytes());

    auto seek_result =
        reader.seek(static_cast<std::size_t>(*offset_result));

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    return reader.read_u32_le();
}

[[nodiscard]]
inline Result<Elf64SysvHashTable> parse_elf64_sysv_hash_table(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    std::uint64_t address)
{
    constexpr std::uint64_t header_size = 8;
    constexpr std::uint64_t word_size = 4;

    auto header_offset =
        map_elf64_virtual_address_to_file_offset(
            image, program_headers, address, header_size);

    if (!header_offset) {
        return std::unexpected(header_offset.error());
    }

    if (*header_offset > std::numeric_limits<std::size_t>::max()) {
        return make_error<Elf64SysvHashTable>(
            ErrorCode::out_of_bounds,
            "SysV hash-table offset is too large."
        );
    }

    ByteReader header_reader(image.bytes());

    auto seek_result =
        header_reader.seek(static_cast<std::size_t>(*header_offset));

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    auto bucket_count = header_reader.read_u32_le();
    auto symbol_count = header_reader.read_u32_le();

    if (!bucket_count || !symbol_count) {
        return make_error<Elf64SysvHashTable>(
            ErrorCode::malformed_binary,
            "Incomplete SysV hash-table header."
        );
    }

    if (*bucket_count == 0 || *symbol_count == 0) {
        return make_error<Elf64SysvHashTable>(
            ErrorCode::malformed_binary,
            "Invalid SysV hash-table dimensions."
        );
    }

    const std::uint64_t word_count =
        static_cast<std::uint64_t>(*bucket_count) + *symbol_count;

    if (word_count >
        (std::numeric_limits<std::uint64_t>::max() - header_size) /
            word_size) {

        return make_error<Elf64SysvHashTable>(
            ErrorCode::out_of_bounds,
            "SysV hash-table size overflows."
        );
    }

    const std::uint64_t table_size =
        header_size + word_count * word_size;

    auto table_offset =
        map_elf64_virtual_address_to_file_offset(
            image, program_headers, address, table_size);

    if (!table_offset) {
        return std::unexpected(table_offset.error());
    }

    if (*table_offset > std::numeric_limits<std::size_t>::max()) {
        return make_error<Elf64SysvHashTable>(
            ErrorCode::out_of_bounds,
            "SysV hash-table offset exceeds host limits."
        );
    }

    ByteReader reader(image.bytes());

    seek_result =
        reader.seek(static_cast<std::size_t>(*table_offset));

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    // Consume the already-validated header.
    auto ignored_bucket_count = reader.read_u32_le();
    auto ignored_symbol_count = reader.read_u32_le();

    if (!ignored_bucket_count || !ignored_symbol_count) {
        return make_error<Elf64SysvHashTable>(
            ErrorCode::malformed_binary,
            "Could not reread SysV hash-table header."
        );
    }

    Elf64SysvHashTable table{};
    table.bucket_count = *bucket_count;
    table.symbol_count = *symbol_count;

    table.buckets.reserve(table.bucket_count);
    table.chains.reserve(table.symbol_count);

    for (std::uint32_t i = 0; i < table.bucket_count; ++i) {
        auto value = reader.read_u32_le();

        if (!value) {
            return std::unexpected(value.error());
        }

        if (*value >= table.symbol_count && *value != 0) {
            return make_error<Elf64SysvHashTable>(
                ErrorCode::malformed_binary,
                "SysV hash bucket references an invalid symbol."
            );
        }

        table.buckets.push_back(*value);
    }

    for (std::uint32_t i = 0; i < table.symbol_count; ++i) {
        auto value = reader.read_u32_le();

        if (!value) {
            return std::unexpected(value.error());
        }

        if (*value >= table.symbol_count && *value != 0) {
            return make_error<Elf64SysvHashTable>(
                ErrorCode::malformed_binary,
                "SysV hash chain references an invalid symbol."
            );
        }

        table.chains.push_back(*value);
    }

    return table;
}

[[nodiscard]]
inline Result<Elf64GnuHashTable> parse_elf64_gnu_hash_table(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    std::uint64_t address)
{
    constexpr std::uint64_t header_size = 16;
    constexpr std::uint64_t bloom_word_size = 8;
    constexpr std::uint64_t bucket_word_size = 4;

    auto header_offset =
        map_elf64_virtual_address_to_file_offset(
            image, program_headers, address, header_size);

    if (!header_offset) {
        return std::unexpected(header_offset.error());
    }

    if (*header_offset > std::numeric_limits<std::size_t>::max()) {
        return make_error<Elf64GnuHashTable>(
            ErrorCode::out_of_bounds,
            "GNU hash-table offset is too large."
        );
    }

    ByteReader header_reader(image.bytes());

    auto seek_result =
        header_reader.seek(static_cast<std::size_t>(*header_offset));

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    auto bucket_count = header_reader.read_u32_le();
    auto symbol_offset = header_reader.read_u32_le();
    auto bloom_size = header_reader.read_u32_le();
    auto bloom_shift = header_reader.read_u32_le();

    if (!bucket_count || !symbol_offset ||
        !bloom_size || !bloom_shift) {

        return make_error<Elf64GnuHashTable>(
            ErrorCode::malformed_binary,
            "Incomplete GNU hash-table header."
        );
    }

    if (*bucket_count == 0 || *bloom_size == 0) {
        return make_error<Elf64GnuHashTable>(
            ErrorCode::malformed_binary,
            "Invalid GNU hash-table dimensions."
        );
    }

    const std::uint64_t bloom_bytes =
        static_cast<std::uint64_t>(*bloom_size) * bloom_word_size;

    const std::uint64_t maximum =
        std::numeric_limits<std::uint64_t>::max();

    if (bloom_bytes > maximum - header_size) {
        return make_error<Elf64GnuHashTable>(
            ErrorCode::out_of_bounds,
            "GNU hash bloom-filter size overflows."
        );
    }

    const std::uint64_t bucket_offset =
        header_size + bloom_bytes;

    const std::uint64_t bucket_bytes =
        static_cast<std::uint64_t>(*bucket_count) * bucket_word_size;

    if (bucket_bytes > maximum - bucket_offset) {
        return make_error<Elf64GnuHashTable>(
            ErrorCode::out_of_bounds,
            "GNU hash bucket size overflows."
        );
    }

    const std::uint64_t prefix_size =
        bucket_offset + bucket_bytes;

    auto prefix_file_offset =
        map_elf64_virtual_address_to_file_offset(
            image, program_headers, address, prefix_size);

    if (!prefix_file_offset) {
        return std::unexpected(prefix_file_offset.error());
    }

    if (*prefix_file_offset > std::numeric_limits<std::size_t>::max()) {
        return make_error<Elf64GnuHashTable>(
            ErrorCode::out_of_bounds,
            "GNU hash-table file offset exceeds host limits."
        );
    }

    ByteReader reader(image.bytes());

    seek_result =
        reader.seek(static_cast<std::size_t>(*prefix_file_offset));

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    // Read the table header.
    for (int i = 0; i < 4; ++i) {
        auto ignored = reader.read_u32_le();

        if (!ignored) {
            return std::unexpected(ignored.error());
        }
    }

    // Validate and skip the bloom filter.
    for (std::uint32_t i = 0; i < *bloom_size; ++i) {
        auto ignored = reader.read_u64_le();

        if (!ignored) {
            return std::unexpected(ignored.error());
        }
    }

    Elf64GnuHashTable table{};
    table.bucket_count = *bucket_count;
    table.symbol_offset = *symbol_offset;
    table.bloom_size = *bloom_size;
    table.bloom_shift = *bloom_shift;
    table.symbol_count = *symbol_offset;

    table.buckets.reserve(table.bucket_count);

    for (std::uint32_t i = 0; i < table.bucket_count; ++i) {
        auto bucket = reader.read_u32_le();

        if (!bucket) {
            return std::unexpected(bucket.error());
        }

        if (*bucket != 0 && *bucket < table.symbol_offset) {
            return make_error<Elf64GnuHashTable>(
                ErrorCode::malformed_binary,
                "GNU hash bucket precedes the symbol offset."
            );
        }

        table.buckets.push_back(*bucket);
    }

    if (address > maximum - prefix_size) {
        return make_error<Elf64GnuHashTable>(
            ErrorCode::out_of_bounds,
            "GNU hash chain address overflows."
        );
    }

    const std::uint64_t chains_address =
        address + prefix_size;

    // The file size provides a finite upper bound. Each chain entry
    // is separately mapped to verify that it is file-backed.
    const std::size_t chain_limit =
        image.bytes().size() / sizeof(std::uint32_t);

    for (const std::uint32_t bucket : table.buckets) {
        if (bucket == 0) {
            continue;
        }

        std::uint64_t symbol_index = bucket;
        bool chain_terminated = false;

        for (std::size_t step = 0; step < chain_limit; ++step) {
            const std::uint64_t chain_index =
                symbol_index - table.symbol_offset;

            if (chain_index > (maximum - chains_address) / 4) {
                return make_error<Elf64GnuHashTable>(
                    ErrorCode::out_of_bounds,
                    "GNU hash chain address overflows."
                );
            }

            const std::uint64_t chain_address =
                chains_address + chain_index * 4;

            auto chain_result =
                read_elf64_u32_at_virtual_address(
                    image,
                    program_headers,
                    chain_address
                );

            if (!chain_result) {
                return std::unexpected(chain_result.error());
            }

            if (symbol_index >= maximum) {
                return make_error<Elf64GnuHashTable>(
                    ErrorCode::out_of_bounds,
                    "GNU hash symbol index overflows."
                );
            }

            table.symbol_count =
                std::max(table.symbol_count, symbol_index + 1);

            // Bit zero marks the final chain entry.
            if ((*chain_result & 1U) != 0) {
                chain_terminated = true;
                break;
            }

            if (symbol_index == std::numeric_limits<std::uint32_t>::max()) {
                return make_error<Elf64GnuHashTable>(
                    ErrorCode::out_of_bounds,
                    "GNU hash symbol index exceeds ELF limits."
                );
            }

            ++symbol_index;
        }

        if (!chain_terminated) {
            return make_error<Elf64GnuHashTable>(
                ErrorCode::malformed_binary,
                "GNU hash chain has no terminator within file bounds."
            );
        }
    }

    return table;
}

} // namespace detail

[[nodiscard]]
inline Result<Elf64DynamicHashAnalysis>
analyze_elf64_dynamic_hash_tables(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    const Elf64DynamicInfo& dynamic_info)
{
    Elf64DynamicHashAnalysis analysis{};

    if (dynamic_info.hash_table_address) {
        auto sysv_result =
            detail::parse_elf64_sysv_hash_table(
                image,
                program_headers,
                *dynamic_info.hash_table_address
            );

        if (!sysv_result) {
            return std::unexpected(sysv_result.error());
        }

        analysis.symbol_count = sysv_result->symbol_count;
        analysis.sysv = std::move(*sysv_result);
    }

    if (dynamic_info.gnu_hash_table_address) {
        auto gnu_result =
            detail::parse_elf64_gnu_hash_table(
                image,
                program_headers,
                *dynamic_info.gnu_hash_table_address
            );

        if (!gnu_result) {
            return std::unexpected(gnu_result.error());
        }

        if (analysis.symbol_count &&
            *analysis.symbol_count != gnu_result->symbol_count) {

            return make_error<Elf64DynamicHashAnalysis>(
                ErrorCode::malformed_binary,
                "SysV and GNU hash tables disagree on symbol count."
            );
        }

        analysis.symbol_count = gnu_result->symbol_count;
        analysis.gnu = std::move(*gnu_result);
    }

    return analysis;
}

[[nodiscard]]
inline Result<Elf64DynamicSymbolTable>
parse_elf64_dynamic_symbol_table(
    const binary::BinaryImage& image,
    const std::vector<Elf64ProgramHeader>& program_headers,
    const Elf64DynamicInfo& dynamic_info,
    const Elf64DynamicStringTable& string_table,
    std::uint64_t symbol_count)
{
    constexpr std::uint64_t expected_entry_size = 24;

    if (!dynamic_info.symbol_table_address ||
        !dynamic_info.symbol_entry_size) {

        return make_error<Elf64DynamicSymbolTable>(
            ErrorCode::malformed_binary,
            "Dynamic symbol-table metadata is incomplete."
        );
    }

    if (*dynamic_info.symbol_entry_size != expected_entry_size) {
        return make_error<Elf64DynamicSymbolTable>(
            ErrorCode::malformed_binary,
            "Invalid ELF64 dynamic symbol entry size."
        );
    }

    if (symbol_count >
        std::numeric_limits<std::size_t>::max()) {

        return make_error<Elf64DynamicSymbolTable>(
            ErrorCode::out_of_bounds,
            "Dynamic symbol count exceeds host limits."
        );
    }

    if (symbol_count >
        std::numeric_limits<std::uint64_t>::max() /
            expected_entry_size) {

        return make_error<Elf64DynamicSymbolTable>(
            ErrorCode::out_of_bounds,
            "Dynamic symbol-table size overflows."
        );
    }

    const std::uint64_t table_size =
        symbol_count * expected_entry_size;

    Elf64DynamicSymbolTable table{};
    table.virtual_address = *dynamic_info.symbol_table_address;

    if (symbol_count == 0) {
        return table;
    }

    auto offset_result =
        map_elf64_virtual_address_to_file_offset(
            image,
            program_headers,
            table.virtual_address,
            table_size
        );

    if (!offset_result) {
        return std::unexpected(offset_result.error());
    }

    if (*offset_result > std::numeric_limits<std::size_t>::max()) {
        return make_error<Elf64DynamicSymbolTable>(
            ErrorCode::out_of_bounds,
            "Dynamic symbol-table file offset is too large."
        );
    }

    ByteReader reader(image.bytes());

    auto seek_result =
        reader.seek(static_cast<std::size_t>(*offset_result));

    if (!seek_result) {
        return std::unexpected(seek_result.error());
    }

    table.symbols.reserve(static_cast<std::size_t>(symbol_count));

    for (std::uint64_t index = 0; index < symbol_count; ++index) {
        auto name = reader.read_u32_le();
        auto info = reader.read_u8();
        auto other = reader.read_u8();
        auto section_index = reader.read_u16_le();

        auto value = reader.read_u64_le();
        auto size = reader.read_u64_le();

        if (!name || !info || !other || !section_index ||
            !value || !size) {

            return make_error<Elf64DynamicSymbolTable>(
                ErrorCode::malformed_binary,
                "Could not read an ELF64 dynamic symbol."
            );
        }

        Elf64Symbol symbol{};

        symbol.name = *name;
        symbol.info = *info;
        symbol.other = *other;
        symbol.section_index = *section_index;
        symbol.value = *value;
        symbol.size = *size;

        auto resolved_name = string_table.get_string(symbol.name);

        if (!resolved_name) {
            return std::unexpected(resolved_name.error());
        }

        table.symbols.push_back({
            .index = static_cast<std::uint32_t>(index),
            .symbol = symbol,
            .name = std::move(*resolved_name)
        });
    }

    return table;
}

} // namespace e3fc::formats::elf
