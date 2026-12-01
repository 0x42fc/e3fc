// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "e3fc/binary/binary_image_loader.hpp"
#include "e3fc/formats/elf/elf_inspector.hpp"
#include "e3fc/architecture/x86_64/decoder.hpp"

namespace e3fc {

namespace {

namespace x86 = architecture::x86_64;
namespace elf = formats::elf;


// ELF metadata formatting

const char* elf_file_type_name(std::uint16_t type)
{
    switch (type) {
    case 0: return "ET_NONE";
    case 1: return "ET_REL";
    case 2: return "ET_EXEC";
    case 3: return "ET_DYN";
    case 4: return "ET_CORE";
    default: return "Unknown";
    }
}

const char* elf_machine_name(std::uint16_t machine)
{
    switch (machine) {
    case 62: return "AMD x86-64";
    default: return "Unknown";
    }
}

const char* version_status_name(
    elf::Elf64DynamicSymbolVersionStatus status)
{
    using Status = elf::Elf64DynamicSymbolVersionStatus;

    switch (status) {
    case Status::local:
        return "Local";

    case Status::global:
        return "Global";

    case Status::requirement:
        return "Imported requirement";

    case Status::definition:
        return "Exported definition";

    case Status::unresolved:
        return "Unresolved";
    }

    return "Unknown";
}

// Common formatting helpers

void print_hex_byte(std::byte byte)
{
    const auto value = std::to_integer<std::uint8_t>(byte);

    std::cout << std::hex
              << std::setw(2)
              << std::setfill('0')
              << static_cast<unsigned int>(value)
              << std::dec
              << std::setfill(' ');
}

void print_hex_bytes(const std::vector<std::byte>& bytes)
{
    for (const auto byte : bytes) {
        print_hex_byte(byte);
    }
}

void print_signed_hex(std::int64_t value)